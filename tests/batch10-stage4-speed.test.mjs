import assert from 'node:assert/strict';
import http from 'node:http';
import { describe, it } from 'node:test';
import {
  buildSdCppImgGenPayload,
  configureImageHubAdapters,
  generateStudioImage,
  invalidateNativeSdReadyCache,
  NATIVE_SD_BASE_POLL_INTERVAL_MS,
  NATIVE_SD_FINAL_POLL_INTERVAL_MS,
  resolveNativeSdPollIntervalMs,
  resolveResidualDrainDelayMs,
} from '../dist/index.js';

const PNG_1X1_B64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

function makeBaseSettings(overrides = {}) {
  return {
    imageBackend: 'sd',
    sdBaseUrl: 'http://127.0.0.1:8081',
    sdModelName: 'sdxl-base.safetensors',
    imgPositivePrompt: 'masterpiece, 1girl',
    imgNegativePrompt: 'lowres',
    imgPromptPrefix: '',
    imgWidth: 832,
    imgHeight: 1216,
    imgSteps: 20,
    imgCfgScale: 5.5,
    imgDistilledCfg: 3.5,
    imgDenoisingStrength: 0.65,
    imgSampler: 'euler',
    imgScheduler: 'simple',
    imgSeed: 42,
    activeLoras: [],
    sdStudio: {
      models: [],
      selectedModelId: '',
      stepCache: { mode: 'default' },
      vaeTiling: { enabled: 'default' },
      autoUpscale: false,
    },
    ...overrides,
  };
}

describe('Batch 10-B Stage 4 (rona-core-image-hub): MS-08, MS-13, MS-15, MS-16', () => {
  it('MS-08: adaptive native SD polling uses 260ms base and drops to 150ms at >=85% or final decode/VAE/postprocess stage', () => {
    assert.equal(NATIVE_SD_BASE_POLL_INTERVAL_MS, 260);
    assert.equal(NATIVE_SD_FINAL_POLL_INTERVAL_MS, 150);

    // Base / active sampling < 85%
    assert.equal(
      resolveNativeSdPollIntervalMs({
        percent: 10,
        hasEnteredSampling: false,
        isPostSamplingStage: false,
        idleForwardMs: 500,
        stage: 'conditioning',
      }),
      260
    );
    assert.equal(
      resolveNativeSdPollIntervalMs({
        percent: 60,
        hasEnteredSampling: true,
        isPostSamplingStage: false,
        idleForwardMs: 100,
        stage: 'sampling',
      }),
      260
    );

    // >= 85% drops to 150ms
    assert.equal(
      resolveNativeSdPollIntervalMs({
        percent: 85,
        hasEnteredSampling: true,
        isPostSamplingStage: false,
        idleForwardMs: 100,
        stage: 'sampling',
      }),
      150
    );

    // Final decode / VAE / postprocess stages drop to 150ms even if percent < 85
    for (const stage of ['vae_decode', 'tiling', 'encoding', 'upscaling', 'postprocess', 'decode']) {
      assert.equal(
        resolveNativeSdPollIntervalMs({
          percent: 70,
          hasEnteredSampling: true,
          isPostSamplingStage: stage === 'vae_decode' || stage === 'encoding',
          idleForwardMs: 100,
          stage,
        }),
        150,
        `stage=${stage} must poll at 150ms`
      );
    }
  });

  it('MS-13 / Batch 12: buildSdCppImgGenPayload keeps PNG lossless default without output_compression=25 and passes quality only for JPEG/WebP', () => {
    const pngPayload = buildSdCppImgGenPayload({
      settings: makeBaseSettings(),
      params: { prompt: 'sunlit garden' },
      usedSeed: 7,
      selectedModel: { kind: 'checkpoint', name: 'SDXL' },
      resolvedLoras: [],
      isNativeLoopback: true,
    });
    assert.equal(pngPayload.output_format, 'png');
    assert.equal('output_compression' in pngPayload, false);

    const jpegPayload = buildSdCppImgGenPayload({
      settings: makeBaseSettings(),
      params: { prompt: 'sunlit garden' },
      usedSeed: 7,
      selectedModel: { kind: 'checkpoint', name: 'SDXL' },
      resolvedLoras: [],
      outputFormat: 'jpeg',
      outputCompression: 88,
    });
    assert.equal(jpegPayload.output_format, 'jpeg');
    assert.equal(jpegPayload.output_compression, 88);

    const webpPayload = buildSdCppImgGenPayload({
      settings: makeBaseSettings(),
      params: { prompt: 'sunlit garden' },
      usedSeed: 7,
      selectedModel: { kind: 'checkpoint', name: 'SDXL' },
      resolvedLoras: [],
      outputFormat: 'webp',
    });
    assert.equal(webpPayload.output_format, 'webp');
    assert.equal(webpPayload.output_compression, 95);
  });

  it('MS-16: residual job drain delay ramps adaptively 100ms -> 150ms -> 250ms', () => {
    assert.equal(resolveResidualDrainDelayMs(0), 100);
    assert.equal(resolveResidualDrainDelayMs(1), 150);
    assert.equal(resolveResidualDrainDelayMs(2), 250);
    assert.equal(resolveResidualDrainDelayMs(5), 250);
  });

  it('MS-15 & MS-16: reuses cached ready state pre-submit, avoids 200ms post-completion polling when piggybacked summary exists, and converts 3 image inputs in parallel', async () => {
    let getSdServerStatusCalls = 0;
    let startSdServerCalls = 0;
    let activeImgFetches = 0;
    let maxConcurrentImgFetches = 0;

    const server = http.createServer((req, res) => {
      if (req.url?.startsWith('/img/')) {
        activeImgFetches += 1;
        if (activeImgFetches > maxConcurrentImgFetches) {
          maxConcurrentImgFetches = activeImgFetches;
        }
        setTimeout(() => {
          activeImgFetches -= 1;
          res.writeHead(200, { 'Content-Type': 'image/png' });
          res.end(Buffer.from(PNG_1X1_B64, 'base64'));
        }, 45);
        return;
      }
      if (req.url === '/sdcpp/v1/capabilities') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ upscalers: [], loras: [] }));
        return;
      }
      if (req.url === '/sdcpp/v1/img_gen') {
        req.resume();
        req.on('end', () => {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ id: 'job-ms15', poll_url: '/sdcpp/v1/jobs/job-ms15' }));
        });
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = server.address().port;
    const rootBase = `http://127.0.0.1:${port}`;

    invalidateNativeSdReadyCache();
    configureImageHubAdapters({
      native: {
        isNativeAndroidApp: () => true,
        getLocalSdAuthToken: () => 'sd-tok',
        setLocalSdAuthToken: () => {},
        KoraOnDevice: {
          async startSdServer() {
            startSdServerCalls += 1;
            return {
              ok: true,
              reused: startSdServerCalls > 1,
              baseUrl: rootBase,
              port,
              localApiToken: 'sd-tok',
              backend: 'OpenCL',
              availRamMb: 6144,
              totalRamMb: 12288,
            };
          },
          async getSdServerStatus() {
            getSdServerStatusCalls += 1;
            return {
              running: true,
              exitCode: -1,
              crashReason: '',
              port,
              baseUrl: rootBase,
              backend: 'OpenCL',
              modelName: 'sdxl',
              loadedComponents: '',
              stage: 'idle',
              timingCycleId: startSdServerCalls,
              timingCycleDone: true,
              timingSummary: 'TE 인코딩 0.4s · DiT 샘플링 2.1s · VAE 디코딩 0.5s',
              lastLog: '',
              logTail: '',
            };
          },
          async pollSdJob() {
            return {
              httpStatus: 200,
              status: 'completed',
              nativeDiag: {
                running: true,
                backend: 'OpenCL',
                timingCycleId: startSdServerCalls,
                timingCycleDone: true,
                timingSummary: 'TE 인코딩 0.4s · DiT 샘플링 2.1s · VAE 디코딩 0.5s',
              },
              result: {
                output_format: 'png',
                images: [{ index: 0, b64_json: PNG_1X1_B64 }],
              },
            };
          },
          async stopSdServer() {
            return { ok: true };
          },
        },
      },
      http: {
        isLocalOrLanUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')),
        isLoopbackHttpUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')),
        isPrivateOrLocalCleartextAllowed: () => true,
      },
      ai: {
        dedicateResourcesForLocalImageGeneration: async () => {},
        hasActiveLocalImageSlot: () => true,
      },
    });

    try {
      const settings = makeBaseSettings({ sdBaseUrl: rootBase });
      const res1 = await generateStudioImage(settings, {
        prompt: 'parallel inputs test',
        initImageDataUrl: `${rootBase}/img/init.png`,
        sdControlNetImageDataUrl: `${rootBase}/img/ctrl.png`,
        sdIpAdapterImageDataUrl: `${rootBase}/img/ip.png`,
      });
      assert.ok(res1.dataUrl.startsWith('data:image/png;base64,'));
      assert.equal(
        maxConcurrentImgFetches >= 2,
        true,
        `expected parallel Base64 conversions via Promise.all, got maxConcurrent=${maxConcurrentImgFetches}`
      );
      assert.equal(
        getSdServerStatusCalls,
        0,
        'cached ready state pre-submit + piggybacked timingSummary post-completion must avoid redundant getSdServerStatus bridge calls'
      );

      // Second generation on warm reused server also skips redundant pre-submit getSdServerStatus
      const res2 = await generateStudioImage(settings, { prompt: 'warm second turn' });
      assert.ok(res2.dataUrl.startsWith('data:image/png;base64,'));
      assert.equal(getSdServerStatusCalls, 0);
    } finally {
      invalidateNativeSdReadyCache();
      configureImageHubAdapters({
        native: { isNativeAndroidApp: () => false },
        http: { isLocalOrLanUrl: () => false, isLoopbackHttpUrl: () => false },
        ai: { hasActiveLocalImageSlot: () => false },
      });
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
  });

  it('MS-15: post-completion timingSummary polling caps at 1 immediate read + 1 short 45ms retry when summary is absent', async () => {
    let getSdServerStatusCalls = 0;
    const server = http.createServer((req, res) => {
      if (req.url === '/sdcpp/v1/capabilities') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ upscalers: [], loras: [] }));
        return;
      }
      if (req.url === '/sdcpp/v1/img_gen') {
        req.resume();
        req.on('end', () => {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ id: 'job-nosum', poll_url: '/sdcpp/v1/jobs/job-nosum' }));
        });
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = server.address().port;
    const rootBase = `http://127.0.0.1:${port}`;

    invalidateNativeSdReadyCache();
    configureImageHubAdapters({
      native: {
        isNativeAndroidApp: () => true,
        getLocalSdAuthToken: () => 'sd-tok',
        setLocalSdAuthToken: () => {},
        KoraOnDevice: {
          async startSdServer() {
            return {
              ok: true,
              reused: false,
              baseUrl: rootBase,
              port,
              localApiToken: 'sd-tok',
              backend: 'OpenCL',
            };
          },
          async getSdServerStatus() {
            getSdServerStatusCalls += 1;
            return {
              running: true,
              exitCode: -1,
              crashReason: '',
              port,
              baseUrl: rootBase,
              backend: 'OpenCL',
              modelName: 'sdxl',
              loadedComponents: '',
              stage: 'idle',
              timingCycleId: 0,
              timingCycleDone: false,
              timingSummary: '',
              lastLog: '',
              logTail: '',
            };
          },
          async pollSdJob() {
            return {
              httpStatus: 200,
              status: 'completed',
              result: {
                output_format: 'png',
                images: [{ index: 0, b64_json: PNG_1X1_B64 }],
              },
            };
          },
          async stopSdServer() {
            return { ok: true };
          },
        },
      },
      http: {
        isLocalOrLanUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')),
        isLoopbackHttpUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')),
        isPrivateOrLocalCleartextAllowed: () => true,
      },
      ai: {
        dedicateResourcesForLocalImageGeneration: async () => {},
        hasActiveLocalImageSlot: () => true,
      },
    });

    try {
      const t0 = Date.now();
      const res = await generateStudioImage(makeBaseSettings({ sdBaseUrl: rootBase }), {
        prompt: 'no summary test',
      });
      const elapsed = Date.now() - t0;
      assert.ok(res.dataUrl.startsWith('data:image/png;base64,'));
      // 0 pre-submit + 1 immediate post-completion + 1 short 45ms retry = 2 total (was 5 calls + 150-200ms)
      assert.equal(getSdServerStatusCalls, 2);
      assert.ok(elapsed < 180, `expected fast post-completion cap (<180ms), got ${elapsed}ms`);
    } finally {
      invalidateNativeSdReadyCache();
      configureImageHubAdapters({
        native: { isNativeAndroidApp: () => false },
        http: { isLocalOrLanUrl: () => false, isLoopbackHttpUrl: () => false },
        ai: { hasActiveLocalImageSlot: () => false },
      });
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
  });
});
