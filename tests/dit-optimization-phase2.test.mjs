import assert from 'node:assert/strict';
import http from 'node:http';
import { describe, it } from 'node:test';
import {
  appendHuggingFaceMirrorHint,
  autoPairFamilyEncodersAndVae,
  buildActiveSdPayloadExtensions,
  captureImageGenerationSnapshot,
  configureImageHubAdapters,
  createSdModelConfig,
  generateStudioImage,
  isTrustedHuggingFaceAuthHost,
  normalizeHuggingFaceMirrorBaseUrl,
  normalizeSdTaeDecodeMode,
  rewriteHuggingFaceMirrorUrl,
} from '../dist/index.js';

const FORBIDDEN_MARKETING_RE = /(공식|호환판|호환|완전판|최종|완전|완벽|초고도|원본\s*기준)/;
const PNG_1X1_B64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

function makeBaseSettings(overrides = {}) {
  return {
    imageBackend: 'sd',
    sdBaseUrl: 'http://127.0.0.1:8081',
    sdModelName: 'flux2-klein-4b.gguf',
    imgPositivePrompt: 'masterpiece, 1girl',
    imgNegativePrompt: 'lowres',
    imgPromptPrefix: 'best quality',
    imgWidth: 1024,
    imgHeight: 1024,
    imgSteps: 20,
    imgCfgScale: 4.5,
    imgDistilledCfg: 3.5,
    imgDenoisingStrength: 0.65,
    imgSampler: 'euler',
    imgScheduler: 'simple',
    imgSeed: 42,
    activeLoras: [],
    sdStudio: {
      models: [],
      selectedModelId: '',
      stepCache: { mode: 'cache-dit', residualDiffThreshold: 0.12 },
      vaeTiling: { enabled: 'default' },
    },
    ...overrides,
  };
}

describe('@rona/core-image-hub DiT optimization phase 2', () => {
  it('auto-pairs DiT family TAE files accurately and keeps TAE files out of vaePath', () => {
    const candidates = [
      { path: '/vault/vae/qwen_image_vae.safetensors', name: 'qwen_image_vae.safetensors', category: 'vae' },
      { path: '/vault/vae/wan_2.1_vae.safetensors', name: 'wan_2.1_vae.safetensors', category: 'vae' },
      { path: '/vault/vae/flux2_ae.safetensors', name: 'flux2_ae.safetensors', category: 'vae' },
      { path: '/vault/vae/taew2_1.safetensors', name: 'taew2_1.safetensors', category: 'vae' },
      { path: '/vault/vae/taeqi2_1.safetensors', name: 'taeqi2_1.safetensors', category: 'vae' },
      { path: '/vault/vae/taef1.safetensors', name: 'taef1.safetensors', category: 'vae' },
      { path: '/vault/vae/taef2.safetensors', name: 'taef2.safetensors', category: 'vae' },
      { path: '/vault/vae/tiny_klein3.safetensors', name: 'tiny_klein3.safetensors', category: 'vae' },
    ];

    // anima_qwen prefers taeqi2_1 over taew2_1
    const qwenPaired = autoPairFamilyEncodersAndVae(
      { name: 'Qwen-Image 2.1', kind: 'dit', ditArch: 'anima_qwen' },
      candidates
    );
    assert.equal(qwenPaired.vaePath, '/vault/vae/qwen_image_vae.safetensors');
    assert.equal(qwenPaired.taePath, '/vault/vae/taeqi2_1.safetensors');

    // anima_qwen falls back to taew2_1 when taeqi2_1 is absent
    const qwenFallback = autoPairFamilyEncodersAndVae(
      { name: 'Anima DiT', kind: 'dit', ditArch: 'anima_qwen' },
      candidates.filter((c) => c.name !== 'taeqi2_1.safetensors')
    );
    assert.equal(qwenFallback.taePath, '/vault/vae/taew2_1.safetensors');

    // wan prefers taew2_1
    const wanPaired = autoPairFamilyEncodersAndVae(
      { name: 'Wan 2.2 14B', kind: 'dit', ditArch: 'wan' },
      candidates
    );
    assert.equal(wanPaired.vaePath, '/vault/vae/wan_2.1_vae.safetensors');
    assert.equal(wanPaired.taePath, '/vault/vae/taew2_1.safetensors');

    // Flux Klein prioritizes tiny_klein3 over taef2/taef1
    const kleinPaired = autoPairFamilyEncodersAndVae(
      { name: 'FLUX.2 Klein 4B', kind: 'dit', ditArch: 'flux' },
      candidates
    );
    assert.equal(kleinPaired.vaePath, '/vault/vae/flux2_ae.safetensors');
    assert.equal(kleinPaired.taePath, '/vault/vae/tiny_klein3.safetensors');

    // Flux 2 / MOSS prefers taef2 over taef1 and never puts taef2 into vaePath
    const mossPaired = autoPairFamilyEncodersAndVae(
      { name: 'MOSS-Image', kind: 'dit', ditArch: 'moss' },
      candidates
    );
    assert.equal(mossPaired.vaePath, '/vault/vae/flux2_ae.safetensors');
    assert.equal(mossPaired.taePath, '/vault/vae/taef2.safetensors');

    // Flux 1 prefers taef1 and when only TAE exists, vaePath stays empty
    const flux1OnlyTae = autoPairFamilyEncodersAndVae(
      { name: 'FLUX.1 Schnell', kind: 'dit', ditArch: 'flux' },
      [
        { path: '/vault/vae/taef2.safetensors', name: 'taef2.safetensors', category: 'vae' },
        { path: '/vault/vae/taef1.safetensors', name: 'taef1.safetensors', category: 'vae' },
      ]
    );
    assert.equal(flux1OnlyTae.vaePath, undefined);
    assert.equal(flux1OnlyTae.taePath, '/vault/vae/taef1.safetensors');
  });

  it('defaults taeDecodeMode to preview_only and passes taePath + taeDecodeMode in sdcppExt.load', () => {
    assert.equal(normalizeSdTaeDecodeMode(undefined), 'preview_only');
    assert.equal(normalizeSdTaeDecodeMode('invalid'), 'preview_only');
    assert.equal(normalizeSdTaeDecodeMode('fast_decode'), 'fast_decode');

    const defaultModel = createSdModelConfig({
      name: 'FLUX.2 Klein 4B',
      kind: 'dit',
      ditArch: 'flux',
      diffusionModelPath: '/vault/checkpoints/flux2_klein_4b.gguf',
      vaePath: '/vault/vae/flux2_ae.safetensors',
      taePath: '/vault/vae/tiny_klein3.safetensors',
    });
    assert.equal(defaultModel.taeDecodeMode, 'preview_only');

    const extPreview = buildActiveSdPayloadExtensions(
      makeBaseSettings({
        sdStudio: {
          models: [defaultModel],
          selectedModelId: defaultModel.id,
        },
      })
    );
    assert.equal(extPreview.sdcppExt?.load?.taePath, '/vault/vae/tiny_klein3.safetensors');
    assert.equal(extPreview.sdcppExt?.load?.taeDecodeMode, 'preview_only');

    const fastModel = createSdModelConfig({
      ...defaultModel,
      taeDecodeMode: 'fast_decode',
    });
    const extFast = buildActiveSdPayloadExtensions(
      makeBaseSettings({
        sdStudio: {
          models: [fastModel],
          selectedModelId: fastModel.id,
        },
      })
    );
    assert.equal(extFast.sdcppExt?.load?.taePath, '/vault/vae/tiny_klein3.safetensors');
    assert.equal(extFast.sdcppExt?.load?.taeDecodeMode, 'fast_decode');
  });

  it('rewrites Hugging Face URLs to HTTPS mirrors safely and guards Bearer token hosts', () => {
    assert.equal(normalizeHuggingFaceMirrorBaseUrl(''), '');
    assert.equal(normalizeHuggingFaceMirrorBaseUrl('https://huggingface.co'), '');
    assert.equal(normalizeHuggingFaceMirrorBaseUrl('https://hf-mirror.com/'), 'https://hf-mirror.com');
    assert.equal(normalizeHuggingFaceMirrorBaseUrl('http://hf-mirror.com'), '');
    assert.equal(normalizeHuggingFaceMirrorBaseUrl('https://user:pass@hf-mirror.com'), '');

    const rawHf = 'https://huggingface.co/black-forest-labs/FLUX.2-dev/resolve/main/model.gguf?download=true';
    assert.equal(
      rewriteHuggingFaceMirrorUrl(rawHf, 'https://hf-mirror.com'),
      'https://hf-mirror.com/black-forest-labs/FLUX.2-dev/resolve/main/model.gguf?download=true'
    );
    // Rejects insecure HTTP mirror (leaves URL untouched)
    assert.equal(rewriteHuggingFaceMirrorUrl(rawHf, 'http://evil-mirror.example'), rawHf);
    // Leaves non-HF URLs untouched
    const civitaiUrl = 'https://civitai.com/api/download/models/12345';
    assert.equal(rewriteHuggingFaceMirrorUrl(civitaiUrl, 'https://hf-mirror.com'), civitaiUrl);

    // Trusted host security guard for HF Bearer token
    assert.equal(isTrustedHuggingFaceAuthHost('https://huggingface.co/api/whoami-v2'), true);
    assert.equal(isTrustedHuggingFaceAuthHost('https://cdn-lfs.huggingface.co/blob/abc'), true);
    assert.equal(isTrustedHuggingFaceAuthHost('http://huggingface.co/api/whoami-v2'), false);
    assert.equal(
      isTrustedHuggingFaceAuthHost('https://hf-mirror.com/repo/resolve/main/a.gguf', 'https://hf-mirror.com'),
      true
    );
    assert.equal(
      isTrustedHuggingFaceAuthHost('https://hf-mirror.com/repo/resolve/main/a.gguf', ''),
      false
    );
    assert.equal(
      isTrustedHuggingFaceAuthHost('https://evil.example/repo/resolve/main/a.gguf', 'https://hf-mirror.com'),
      false
    );
    assert.equal(
      isTrustedHuggingFaceAuthHost('http://hf-mirror.com/repo/resolve/main/a.gguf', 'http://hf-mirror.com'),
      false
    );

    // Network error hint appends cleanly without forbidden marketing words
    const hinted = appendHuggingFaceMirrorHint('요청 시간 초과 (SocketTimeoutException)', true, '');
    assert.ok(hinted.includes('hf-mirror.com'));
    assert.equal(FORBIDDEN_MARKETING_RE.test(hinted), false);

    // Non-network errors (e.g. disk full or 401 gated) do not get mirror hint
    const diskErr = appendHuggingFaceMirrorHint('저장 공간이 부족합니다', true, '');
    assert.equal(diskErr, '저장 공간이 부족합니다');
    const gatedErr = appendHuggingFaceMirrorHint('HTTP 401 unauthorized', true, '');
    assert.equal(gatedErr, 'HTTP 401 unauthorized');
  });

  it('captures immutable generation metadata snapshot unaffected by mid-render UI mutations', async () => {
    const snap = captureImageGenerationSnapshot(
      makeBaseSettings({
        imgSteps: 20,
        imgCfgScale: 4.0,
        imgSampler: 'euler',
        imgScheduler: 'beta',
        imgSeed: 777,
        sdStudio: {
          models: [],
          selectedModelId: '',
          stepCache: { mode: 'cache_dit' },
        },
      }),
      { prompt: 'sunlit forest', negativePrompt: 'blurry' }
    );
    assert.equal(Object.isFrozen(snap), true);
    assert.equal(snap.prompt, 'best quality, sunlit forest');
    assert.equal(snap.negativePrompt, 'blurry');
    assert.equal(snap.seed, 777);
    assert.equal(snap.steps, 20);
    assert.equal(snap.cfgScale, 4.0);
    assert.equal(snap.sampler, 'euler');
    assert.equal(snap.scheduler, 'beta');
    assert.equal(snap.effectiveCacheMode, 'cache-dit');
    assert.equal(snap.backend, 'sd');

    // Low-step (<= 8) bypass reflects effectiveCacheMode === 'none'
    const lowStepSnap = captureImageGenerationSnapshot(
      makeBaseSettings({
        imgSteps: 4,
        sdStudio: {
          models: [],
          selectedModelId: '',
          stepCache: { mode: 'spectrum' },
        },
      }),
      { prompt: 'fast portrait' }
    );
    assert.equal(lowStepSnap.effectiveCacheMode, 'none');

    // Live async test with mock local sdapi server + mid-flight settings/params mutation
    let releaseResponse;
    const serverStartedReq = new Promise((resolve) => {
      releaseResponse = resolve;
    });
    const server = http.createServer((req, res) => {
      if (req.url === '/sdcpp/v1/capabilities') {
        res.writeHead(404);
        res.end('not found');
        return;
      }
      if (req.url === '/sdapi/v1/txt2img') {
        req.resume();
        req.on('end', () => {
          setTimeout(() => {
            res.writeHead(200, {
              'Content-Type': 'application/json',
              Connection: 'close',
            });
            res.end(
              JSON.stringify({
                images: [PNG_1X1_B64],
                info: JSON.stringify({ seed: 987654 }),
              })
            );
          }, 40);
          releaseResponse();
        });
        return;
      }
      res.writeHead(404, { Connection: 'close' });
      res.end();
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = server.address().port;

    configureImageHubAdapters({
      http: { isLocalOrLanUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')) },
    });
    try {
      const mutableSettings = makeBaseSettings({
        sdBaseUrl: `http://127.0.0.1:${port}`,
        sdModelName: 'OriginalModel',
        imgSteps: 24,
        imgCfgScale: 5.5,
        imgSampler: 'res_multistep',
        imgScheduler: 'beta',
        imgSeed: -1,
        sdStudio: {
          models: [],
          selectedModelId: '',
          stepCache: { mode: 'spectrum' },
        },
      });
      const mutableParams = {
        prompt: 'original prompt, starry sky',
        negativePrompt: 'original negative',
      };

      const genPromise = generateStudioImage(mutableSettings, mutableParams);
      await Promise.race([
        serverStartedReq,
        genPromise.catch(() => {}),
      ]);

      // Mutate caller objects while rendering is still in-flight!
      mutableSettings.imgPromptPrefix = 'MUTATED PREFIX';
      mutableSettings.imgNegativePrompt = 'MUTATED NEGATIVE';
      mutableSettings.imgSteps = 4;
      mutableSettings.imgCfgScale = 1.0;
      mutableSettings.imgSampler = 'lcm';
      mutableSettings.imgScheduler = 'karras';
      mutableSettings.sdModelName = 'MutatedModel';
      mutableSettings.sdStudio.stepCache.mode = 'disabled';
      mutableParams.prompt = 'MUTATED PROMPT';
      mutableParams.negativePrompt = 'MUTATED NEGATIVE';

      const result = await genPromise;
      assert.ok(result.generationSnapshot);
      assert.equal(Object.isFrozen(result.generationSnapshot), true);
      assert.equal(result.generationSnapshot.prompt, 'best quality, original prompt, starry sky');
      assert.equal(result.generationSnapshot.negativePrompt, 'original negative');
      assert.equal(result.generationSnapshot.steps, 24);
      assert.equal(result.generationSnapshot.cfgScale, 5.5);
      assert.equal(result.generationSnapshot.sampler, 'res_multistep');
      assert.equal(result.generationSnapshot.scheduler, 'beta');
      assert.equal(result.generationSnapshot.effectiveCacheMode, 'spectrum');
      assert.equal(result.generationSnapshot.seed, 987654);
      assert.equal(result.generationSnapshot.backend, 'sd');
      assert.equal(result.generationSnapshot.model, 'OriginalModel');
    } finally {
      configureImageHubAdapters({ http: { isLocalOrLanUrl: () => false } });
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
  });
});
