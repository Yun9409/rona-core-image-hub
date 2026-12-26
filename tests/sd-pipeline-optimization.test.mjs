import assert from 'node:assert/strict';
import http from 'node:http';
import { describe, it } from 'node:test';
import {
  applyLocalSdCppAutoUpscale,
  buildSdCppImgGenPayload,
  configureImageHubAdapters,
  extractSdCppUpscalers,
  generateStudioImage,
  resolveLocalSdCppUpscaleTileSize,
  resolveSdStudioSettings,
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
      generationOptions: {
        batchCount: 4,
      },
    },
    ...overrides,
  };
}

describe('@rona/core-image-hub SD pipeline optimization (v1.0.15)', () => {
  it('decodes checkpoint 832x1216 untiled on >=4GiB RAM while keeping DiT portrait tiling active', () => {
    const ckpt832 = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 832, imgHeight: 1216 }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(ckpt832.vae_tiling_params.enabled, false);

    const ckpt768 = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 768, imgHeight: 1280 }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious' },
      resolvedLoras: [],
      availRamMb: 4096,
    });
    assert.equal(ckpt768.vae_tiling_params.enabled, false);

    // Checkpoint above pixel limit (> 1,048,576) or long edge >= 1536 enables tiling
    const ckptOverPixels = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 1024, imgHeight: 1152 }),
      params: { prompt: 'tall' },
      usedSeed: 1,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(ckptOverPixels.vae_tiling_params.enabled, true);

    const ckptLongEdge1536 = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 512, imgHeight: 1536 }),
      params: { prompt: 'banner' },
      usedSeed: 1,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(ckptLongEdge1536.vae_tiling_params.enabled, true);

    // Low-RAM checkpoint still enables tiling at 832x1216
    const ckptLowRam = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 832, imgHeight: 1216 }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious' },
      resolvedLoras: [],
      availRamMb: 2048,
    });
    assert.equal(ckptLowRam.vae_tiling_params.enabled, true);

    // DiT portrait >= 1152 stays protected with tiling enabled
    const dit832 = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 832, imgHeight: 1216 }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: { kind: 'dit', ditArch: 'flux' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(dit832.vae_tiling_params.enabled, true);
  });

  it('scales default local ESRGAN upscale tile_size by available RAM and preserves custom overrides', () => {
    assert.equal(resolveLocalSdCppUpscaleTileSize(undefined, 6144), 384);
    assert.equal(resolveLocalSdCppUpscaleTileSize(128, 5120), 384);
    assert.equal(resolveLocalSdCppUpscaleTileSize(128, 4096), 256);
    assert.equal(resolveLocalSdCppUpscaleTileSize(undefined, 3072), 256);
    assert.equal(resolveLocalSdCppUpscaleTileSize(128, 2048), 128);
    assert.equal(resolveLocalSdCppUpscaleTileSize(undefined, undefined), 128);
    assert.equal(resolveLocalSdCppUpscaleTileSize(192, 6144), 192);
    assert.equal(resolveLocalSdCppUpscaleTileSize(512, 2048), 512);
  });

  it('uses webp intermediate format on mobile loopback 4x->2x upscale and falls back to png on HTTP 400', async () => {
    const receivedRequests = [];
    const server = http.createServer((req, res) => {
      let body = '';
      req.on('data', (chunk) => {
        body += chunk;
      });
      req.on('end', () => {
        const parsed = JSON.parse(body || '{}');
        receivedRequests.push(parsed);
        if (parsed.output_format === 'webp') {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'unsupported webp format' }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ images: [{ b64_json: PNG_1X1_B64 }] }));
      });
    });

    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    const rootBase = `http://127.0.0.1:${addr.port}`;
    configureImageHubAdapters({
      http: { isLocalOrLanUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')) },
    });

    try {
      const settings = makeBaseSettings({
        sdStudio: {
          autoUpscale: true,
          autoUpscaleScale: 2,
          hiresFix: { tileSize: 128, upscalerModel: '4x-UltraSharp.pth' },
        },
      });
      const sdStudio = resolveSdStudioSettings(settings.sdStudio);
      const out = await applyLocalSdCppAutoUpscale({
        result: {
          dataUrl: `data:image/png;base64,${PNG_1X1_B64}`,
          seed: 42,
          model: 'sdxl',
          backend: 'sd',
          width: 832,
          height: 1216,
        },
        rootBase,
        caps: {
          upscalers: [{ name: '4x-UltraSharp.pth', upscale_factor: 4 }],
        },
        sdStudio,
        settings,
        params: { prompt: 'test' },
        availRamMb: 6144,
        isNativeLoopbackSd: true,
      });

      assert.equal(receivedRequests.length, 2);
      assert.equal(receivedRequests[0].output_format, 'webp');
      assert.equal(receivedRequests[0].output_compression, 95);
      assert.equal(receivedRequests[0].tile_size, 384);
      assert.equal(receivedRequests[1].output_format, 'png');
      assert.equal(receivedRequests[1].output_compression, 100);
      assert.equal(receivedRequests[1].tile_size, 384);
      assert.ok(out.dataUrl.startsWith('data:image/png;base64,'));
    } finally {
      configureImageHubAdapters({ http: { isLocalOrLanUrl: () => false } });
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
  });

  it('defaults batch_count to 1 regardless of residual sdStudio batchCount and optimizes mobile loopback preview_interval', () => {
    const defaultPayload = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgSteps: 20,
        sdStudio: {
          generationOptions: { batchCount: 4 },
        },
      }),
      params: { prompt: 'single shot' },
      usedSeed: 7,
      selectedModel: { kind: 'checkpoint' },
      resolvedLoras: [],
      isNativeLoopback: true,
    });
    assert.equal(defaultPayload.batch_count, 1);
    assert.equal(defaultPayload.preview_interval, 4);

    const shortStepLoopback = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgSteps: 8 }),
      params: { prompt: 'fast shot', batchCount: 3 },
      usedSeed: 7,
      selectedModel: { kind: 'dit' },
      resolvedLoras: [],
      isNativeLoopback: true,
    });
    assert.equal(shortStepLoopback.batch_count, 3);
    assert.equal(shortStepLoopback.preview_interval, 2);

    const explicitStride = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgSteps: 20,
        sdStudio: { previewStride: 5 },
      }),
      params: { prompt: 'custom stride' },
      usedSeed: 7,
      selectedModel: { kind: 'checkpoint' },
      resolvedLoras: [],
      isNativeLoopback: true,
    });
    assert.equal(explicitStride.preview_interval, 5);
  });

  it('enables vae_tiling for Hires.fix target resolution and prioritizes latent interpolation over residual ESRGAN model', () => {
    const ckptSingle = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 832, imgHeight: 1216 }),
      params: { prompt: 'portrait' },
      usedSeed: 10,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(ckptSingle.vae_tiling_params.enabled, false);

    const ckptHires = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgWidth: 832,
        imgHeight: 1216,
        sdStudio: {
          hiresFix: {
            enabled: 'on',
            scale: 1.5,
            upscaler: 'Latent (bicubic antialiased)',
            upscalerModel: 'RealESRGAN_x4plus.pth',
          },
        },
      }),
      params: { prompt: 'portrait hires' },
      usedSeed: 10,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious' },
      resolvedLoras: [],
      availRamMb: 6144,
      isNativeLoopback: true,
    });
    assert.equal(ckptHires.vae_tiling_params.enabled, true);
    assert.equal(ckptHires.hires.upscaler, 'Latent (bicubic antialiased)');
    assert.equal(ckptHires.preview, 'none');

    const ckptHiresEsrgan = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgWidth: 832,
        imgHeight: 1216,
        sdStudio: {
          hiresFix: {
            enabled: 'on',
            scale: 1.5,
            upscaler: 'esrgan',
            upscalerModel: 'RealESRGAN_x4plus.pth',
          },
        },
      }),
      params: { prompt: 'portrait hires esrgan' },
      usedSeed: 10,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious', taePath: '/models/tae.safetensors' },
      resolvedLoras: [],
      availRamMb: 6144,
      isNativeLoopback: true,
    });
    assert.equal(ckptHiresEsrgan.hires.upscaler, 'RealESRGAN_x4plus.pth');
    assert.equal(ckptHiresEsrgan.preview, 'tae');
    assert.equal(ckptHiresEsrgan.preview_interval, 20);

    const ckptHiresNoneGuard = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgWidth: 832,
        imgHeight: 1216,
        sdStudio: {
          hiresFix: {
            enabled: 'on',
            scale: 1.5,
            upscaler: 'None',
          },
        },
      }),
      params: { prompt: 'portrait none guard' },
      usedSeed: 10,
      selectedModel: { kind: 'checkpoint', name: 'SDXL Illustrious' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(ckptHiresNoneGuard.hires.upscaler, 'Latent (bicubic antialiased)');
  });

  it('filters built-in non-model upscalers, prefers lightweight 6B on mobile loopback, sends real model name and WebP 95', async () => {
    const caps = {
      upscalers: [
        { name: 'None', model: false, image_upscale: false },
        { name: 'Lanczos', model: false, image_upscale: false },
        { name: 'Nearest', model: false, image_upscale: false },
        { name: 'Latent (bicubic)', model: false, image_upscale: false },
        { name: 'RealESRGAN_x4plus.pth', model: true, image_upscale: true, upscale_factor: 4 },
        { name: 'RealESRGAN_x4plus_anime_6B.pth', model: true, image_upscale: true, upscale_factor: 4 },
      ],
    };
    const filtered = extractSdCppUpscalers(caps);
    assert.deepEqual(
      filtered.map((u) => u.name),
      ['RealESRGAN_x4plus.pth', 'RealESRGAN_x4plus_anime_6B.pth']
    );

    const receivedRequests = [];
    const server = http.createServer((req, res) => {
      let body = '';
      req.on('data', (chunk) => {
        body += chunk;
      });
      req.on('end', () => {
        const parsed = JSON.parse(body || '{}');
        receivedRequests.push(parsed);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ images: [{ b64_json: PNG_1X1_B64 }] }));
      });
    });

    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    const rootBase = `http://127.0.0.1:${addr.port}`;
    configureImageHubAdapters({
      http: { isLocalOrLanUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')) },
    });

    try {
      const settings = makeBaseSettings({
        sdStudio: {
          autoUpscale: true,
          autoUpscaleScale: 4,
          hiresFix: { tileSize: 128, upscalerModel: '' },
        },
      });
      const sdStudio = resolveSdStudioSettings(settings.sdStudio);
      const phases = [];
      const out = await applyLocalSdCppAutoUpscale({
        result: {
          dataUrl: `data:image/png;base64,${PNG_1X1_B64}`,
          seed: 42,
          model: 'sdxl',
          backend: 'sd',
          width: 832,
          height: 1216,
        },
        rootBase,
        caps,
        sdStudio,
        settings,
        params: {
          prompt: 'test',
          onProgress: (p) => {
            if (p.phase) phases.push(p.phase);
          },
        },
        availRamMb: 6144,
        isNativeLoopbackSd: true,
      });

      assert.equal(receivedRequests.length, 1);
      assert.equal(receivedRequests[0].upscaler, 'RealESRGAN_x4plus_anime_6B.pth');
      assert.equal(receivedRequests[0].output_format, 'webp');
      assert.equal(receivedRequests[0].output_compression, 95);
      assert.match(out.timingSummary || '', /^업스케일 \d+\.\ds · ×4$/);
      assert.equal(phases.some((p) => /[()]/.test(p)), false);
    } finally {
      configureImageHubAdapters({ http: { isLocalOrLanUrl: () => false } });
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
  });

  it('does not invoke /sdcpp/v1/upscale when hiresFix is enabled alongside autoUpscale', async () => {
    let upscaleCalls = 0;
    let imgGenCalls = 0;
    const server = http.createServer((req, res) => {
      if (req.url === '/sdcpp/v1/capabilities') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            upscalers: [{ name: 'RealESRGAN_x4plus_anime_6B.pth', model: true, image_upscale: true, upscale_factor: 4 }],
          })
        );
        return;
      }
      if (req.url === '/sdcpp/v1/img_gen') {
        imgGenCalls += 1;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ id: 'job-1', poll_url: '/sdcpp/v1/jobs/job-1' }));
        return;
      }
      if (req.url?.startsWith('/sdcpp/v1/jobs/job-1')) {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            status: 'completed',
            result: { images: [{ index: 0, b64_json: PNG_1X1_B64 }] },
          })
        );
        return;
      }
      if (req.url === '/sdcpp/v1/upscale') {
        upscaleCalls += 1;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ images: [{ b64_json: PNG_1X1_B64 }] }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    const rootBase = `http://127.0.0.1:${addr.port}`;
    configureImageHubAdapters({
      http: { isLocalOrLanUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')) },
    });

    try {
      const settings = makeBaseSettings({
        imageBackend: 'sd',
        sdBaseUrl: rootBase,
        sdStudio: {
          autoUpscale: true,
          autoUpscaleScale: 2,
          hiresFix: {
            enabled: 'on',
            scale: 1.5,
            upscaler: 'Latent (bicubic antialiased)',
          },
        },
      });
      await generateStudioImage(settings, { prompt: 'hires without duplicate upscale' });
      assert.equal(imgGenCalls, 1);
      assert.equal(upscaleCalls, 0);
    } finally {
      configureImageHubAdapters({ http: { isLocalOrLanUrl: () => false } });
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
  });
});
