import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  buildActiveSdPayloadExtensions,
  buildSdCppCacheOptionString,
  buildSdCppImgGenPayload,
  createDefaultSdModelWorkState,
  extractInlineLoraTagsFromPrompt,
  mergeInlinePromptLorasIntoResolved,
  normalizeSdModelWorkState,
  normalizeSdStepCacheMode,
  resolveSdStudioSettings,
  SD_STEP_CACHE_MODES,
} from '../dist/index.js';

function makeBaseSettings(overrides = {}) {
  return {
    imageBackend: 'sd',
    sdBaseUrl: 'http://127.0.0.1:8081',
    sdModelName: 'flux2-dev.gguf',
    imgPositivePrompt: 'masterpiece, 1girl',
    imgNegativePrompt: '',
    imgPromptPrefix: '',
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
      stepCache: { mode: 'default' },
      vaeTiling: { enabled: 'default' },
    },
    ...overrides,
  };
}

describe('@rona/core-image-hub DiT optimization phase 1', () => {
  it('supports cache-dit & spectrum modes and normalizes legacy cache_dit to cache-dit', () => {
    assert.ok(SD_STEP_CACHE_MODES.includes('cache-dit'));
    assert.ok(SD_STEP_CACHE_MODES.includes('spectrum'));
    assert.equal(SD_STEP_CACHE_MODES.includes('cache_dit'), false);

    assert.equal(normalizeSdStepCacheMode('cache_dit'), 'cache-dit');
    assert.equal(normalizeSdStepCacheMode('CACHE_DIT'), 'cache-dit');
    assert.equal(normalizeSdStepCacheMode('cache-dit'), 'cache-dit');
    assert.equal(normalizeSdStepCacheMode('spectrum'), 'spectrum');
    assert.equal(normalizeSdStepCacheMode('unknown_mode'), 'default');

    const resolvedStudio = resolveSdStudioSettings({
      stepCache: {
        mode: 'cache_dit',
        spectrumW: 0.5,
        spectrumM: 4,
        spectrumLam: 0.9,
        spectrumWindow: 3,
        spectrumFlex: 1.2,
        spectrumStopPercent: 0.9,
        allowLowStepCache: true,
      },
    });
    assert.equal(resolvedStudio.stepCache.mode, 'cache-dit');
    assert.equal(resolvedStudio.stepCache.spectrumW, 0.5);
    assert.equal(resolvedStudio.stepCache.spectrumM, 4);
    assert.equal(resolvedStudio.stepCache.spectrumLam, 0.9);
    assert.equal(resolvedStudio.stepCache.spectrumWindow, 3);
    assert.equal(resolvedStudio.stepCache.spectrumFlex, 1.2);
    assert.equal(resolvedStudio.stepCache.spectrumStopPercent, 0.9);
    assert.equal(resolvedStudio.stepCache.allowLowStepCache, true);

    const restoredWork = normalizeSdModelWorkState({
      stepCache: { mode: 'cache_dit', spectrumW: 0.4, allowLowStepCache: true },
    });
    assert.equal(restoredWork.stepCache.mode, 'cache-dit');
    assert.equal(restoredWork.stepCache.spectrumW, 0.4);
    assert.equal(restoredWork.stepCache.allowLowStepCache, true);
  });

  it('serializes cache_option accurately per mode and enforces start/end bounds', () => {
    // easycache / ucache with 0..1 ratios
    assert.equal(
      buildSdCppCacheOptionString(
        {
          reuseThreshold: 0.25,
          startPercent: 0.15,
          endPercent: 0.95,
          errorDecayRate: 0.8,
          relativeL1Threshold: 1,
        },
        'easycache'
      ),
      'threshold=0.25,start=0.15,end=0.95,decay=0.8,relative=1'
    );

    // 1..100 percentages automatically convert to 0..1 ratio
    assert.equal(
      buildSdCppCacheOptionString(
        {
          reuseThreshold: 0.2,
          startPercent: 15,
          endPercent: 90,
        },
        'ucache'
      ),
      'threshold=0.2,start=0.15,end=0.9'
    );

    // start >= end violates constraint -> omit start & end safely
    assert.equal(
      buildSdCppCacheOptionString(
        {
          reuseThreshold: 0.2,
          startPercent: 0.8,
          endPercent: 0.5,
        },
        'easycache'
      ),
      'threshold=0.2'
    );

    // dbcache / taylorseer / cache-dit (accepting legacy cache_dit too)
    assert.equal(
      buildSdCppCacheOptionString(
        {
          fnComputeBlocks: 8,
          bnComputeBlocks: 2,
          residualDiffThreshold: 0.12,
          maxWarmupSteps: 4,
        },
        'cache_dit'
      ),
      'Fn=8,Bn=2,threshold=0.12,warmup=4'
    );

    // spectrum
    assert.equal(
      buildSdCppCacheOptionString(
        {
          spectrumW: 0.5,
          spectrumM: 3,
          spectrumLam: 0.85,
          spectrumWindow: 4,
          spectrumFlex: 1.5,
          maxWarmupSteps: 5,
          spectrumStopPercent: 90,
        },
        'spectrum'
      ),
      'w=0.5,m=3,lam=0.85,window=4,flex=1.5,warmup=5,stop=0.9'
    );
  });

  it('auto-bypasses step cache when sample_steps <= 8 unless allowLowStepCache is true', () => {
    const lowStepSettings = makeBaseSettings({
      imgSteps: 8,
      sdStudio: {
        stepCache: {
          mode: 'cache_dit',
          residualDiffThreshold: 0.15,
          maxWarmupSteps: 3,
          scmMask: '1,1,0,1',
          scmPolicy: 'dynamic',
        },
      },
    });
    const lowPayload = buildSdCppImgGenPayload({
      settings: lowStepSettings,
      params: { prompt: 'a cat' },
      usedSeed: 123,
      selectedModel: null,
      resolvedLoras: [],
    });
    assert.equal('cache_mode' in lowPayload, false);
    assert.equal('cache_option' in lowPayload, false);

    const lowExt = buildActiveSdPayloadExtensions(lowStepSettings);
    assert.equal(lowExt.sdcppExt?.generate?.stepCache, undefined);

    // allowLowStepCache: true overrides guard
    const forcedSettings = makeBaseSettings({
      imgSteps: 6,
      sdStudio: {
        stepCache: {
          mode: 'cache_dit',
          residualDiffThreshold: 0.15,
          maxWarmupSteps: 2,
          scmMask: '1,0,1',
          scmPolicy: 'static',
          allowLowStepCache: true,
        },
      },
    });
    const forcedPayload = buildSdCppImgGenPayload({
      settings: forcedSettings,
      params: { prompt: 'a cat' },
      usedSeed: 123,
      selectedModel: null,
      resolvedLoras: [],
    });
    assert.equal(forcedPayload.cache_mode, 'cache-dit');
    assert.equal(forcedPayload.cache_option, 'threshold=0.15,warmup=2');
    assert.equal(forcedPayload.scm_mask, '1,0,1');
    assert.equal(forcedPayload.scm_policy_dynamic, false);

    const forcedExt = buildActiveSdPayloadExtensions(forcedSettings);
    assert.equal(forcedExt.sdcppExt?.generate?.stepCache?.mode, 'cache-dit');
    assert.equal(forcedExt.sdcppExt?.generate?.stepCache?.cacheOption, 'threshold=0.15,warmup=2');
    assert.equal(forcedExt.sdcppExt?.generate?.stepCache?.scmPolicyDynamic, false);

    // Normal steps (> 8) enables cache normally
    const normalSettings = makeBaseSettings({
      imgSteps: 20,
      sdStudio: {
        stepCache: {
          mode: 'spectrum',
          spectrumW: 0.4,
          maxWarmupSteps: 4,
          spectrumStopPercent: 0.85,
        },
      },
    });
    const normalPayload = buildSdCppImgGenPayload({
      settings: normalSettings,
      params: { prompt: 'a mountain' },
      usedSeed: 99,
      selectedModel: null,
      resolvedLoras: [],
    });
    assert.equal(normalPayload.cache_mode, 'spectrum');
    assert.equal(normalPayload.cache_option, 'w=0.4,warmup=4,stop=0.85');
  });

  it('auto-enables VAE tiling for portrait high-res (>= 1152 long edge) like 832x1216 and 768x1280', () => {
    const portrait832 = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 832, imgHeight: 1216 }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: { kind: 'dit', ditArch: 'flux' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(portrait832.vae_tiling_params.enabled, true);

    const portrait768 = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 768, imgHeight: 1280 }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: { kind: 'dit', ditArch: 'flux' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(portrait768.vae_tiling_params.enabled, true);

    // 1024x1024 on roomy RAM stays fast untiled
    const square1024 = buildSdCppImgGenPayload({
      settings: makeBaseSettings({ imgWidth: 1024, imgHeight: 1024 }),
      params: { prompt: 'square' },
      usedSeed: 1,
      selectedModel: { kind: 'dit', ditArch: 'flux' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(square1024.vae_tiling_params.enabled, false);

    // Explicit off still disables tiling
    const explicitOff = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgWidth: 832,
        imgHeight: 1216,
        sdStudio: { vaeTiling: { enabled: 'off' } },
      }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: { kind: 'dit', ditArch: 'flux' },
      resolvedLoras: [],
      availRamMb: 6144,
    });
    assert.equal(explicitOff.vae_tiling_params.enabled, false);
  });

  it('applies smart DiT distilled/fast sampling defaults without overwriting saved user workstate', () => {
    const klein = createDefaultSdModelWorkState({
      name: 'FLUX.2 Klein 4B',
      diffusionModelPath: 'flux2_klein_4b-Q4_0.gguf',
      kind: 'dit',
      ditArch: 'flux',
    });
    assert.equal(klein.steps, 4);
    assert.equal(klein.cfgScale, 1);
    assert.equal(klein.distilledCfg, 1);
    assert.equal(klein.sampler, 'euler');
    assert.equal(klein.scheduler, 'simple');
    assert.equal(klein.negativePrompt, '');

    const qwenTurbo = createDefaultSdModelWorkState({
      name: 'Qwen-Image 2.1 Turbo',
      kind: 'dit',
      ditArch: 'anima_qwen',
    });
    assert.equal(qwenTurbo.steps, 8);
    assert.equal(qwenTurbo.cfgScale, 1);
    assert.equal(qwenTurbo.distilledCfg, 1);
    assert.equal(qwenTurbo.sampler, 'euler');
    assert.equal(qwenTurbo.scheduler, 'simple');
    assert.equal(qwenTurbo.negativePrompt, '');

    const mossFast = createDefaultSdModelWorkState({
      name: 'MOSS-Image-4-step',
      kind: 'dit',
      ditArch: 'moss',
    });
    assert.equal(mossFast.steps, 4);
    assert.equal(mossFast.cfgScale, 1);
    assert.equal(mossFast.distilledCfg, 1);
    assert.equal(mossFast.sampler, 'euler');
    assert.equal(mossFast.scheduler, 'simple');

    const animaTurbo = createDefaultSdModelWorkState({
      name: 'Anima Turbo v1',
      kind: 'dit',
      ditArch: 'anima_qwen',
    });
    assert.equal(animaTurbo.steps, 10);
    assert.equal(animaTurbo.cfgScale, 1.5);
    assert.equal(animaTurbo.distilledCfg, 1);
    assert.equal(animaTurbo.sampler, 'euler');
    assert.equal(animaTurbo.scheduler, 'simple');

    const mossSft = createDefaultSdModelWorkState({
      name: 'MOSS-Image SFT',
      kind: 'dit',
      ditArch: 'moss',
    });
    assert.equal(mossSft.steps, 25);
    assert.equal(mossSft.cfgScale, 3.5);
    assert.equal(mossSft.sampler, 'euler');
    assert.equal(mossSft.scheduler, 'simple');
    assert.equal(mossSft.negativePrompt, '');

    // Saved user workstate is preserved
    const preserved = normalizeSdModelWorkState(
      { steps: 16, cfgScale: 5.0, sampler: 'dpm++2m' },
      { name: 'FLUX.2 Klein 9B', kind: 'dit', ditArch: 'flux' }
    );
    assert.equal(preserved.steps, 16);
    assert.equal(preserved.cfgScale, 5.0);
    assert.equal(preserved.sampler, 'dpm++2m');
  });

  it('extracts inline <lora:name:weight> tags, strips prompt, deduplicates, and warns without crashing when missing', () => {
    const parsed = extractInlineLoraTagsFromPrompt(
      '1girl, <lora:AnimeStyle:0.75>, blue sky, <lora:DetailFix:-0.25>, <lora:DefaultWeight>'
    );
    assert.equal(parsed.cleanedPrompt, '1girl, blue sky');
    assert.deepEqual(parsed.inlineLoras, [
      { name: 'AnimeStyle', weight: 0.75 },
      { name: 'DetailFix', weight: -0.25 },
      { name: 'DefaultWeight', weight: 1 },
    ]);

    const missingWarnings = [];
    const merged = mergeInlinePromptLorasIntoResolved({
      prompt: '1girl, <lora:animestyle:0.65>, <lora:AlreadySet:0.9>, <lora:GhostLora:0.5>, masterpiece',
      resolvedLoras: [{ path: 'sub/AlreadySet.safetensors', multiplier: 0.4 }],
      availableLoras: [
        { path: 'styles/AnimeStyle.safetensors', name: 'AnimeStyle' },
        { path: 'sub/AlreadySet.safetensors', name: 'AlreadySet' },
      ],
      onMissingInlineLora: (name) => missingWarnings.push(name),
    });
    assert.equal(merged.cleanedPrompt, '1girl, masterpiece');
    assert.deepEqual(merged.mergedLoras, [
      { path: 'sub/AlreadySet.safetensors', multiplier: 0.4 },
      { path: 'styles/AnimeStyle.safetensors', multiplier: 0.65 },
    ]);
    assert.deepEqual(missingWarnings, ['GhostLora']);

    // End-to-end inside buildSdCppImgGenPayload
    const payload = buildSdCppImgGenPayload({
      settings: makeBaseSettings(),
      params: { prompt: '1girl, <lora:animestyle:0.8>, sunlit forest' },
      usedSeed: 7,
      selectedModel: null,
      resolvedLoras: [],
      availableLoras: [{ path: 'styles/AnimeStyle.safetensors', name: 'AnimeStyle' }],
    });
    assert.equal(payload.prompt, '1girl, sunlit forest');
    assert.deepEqual(payload.lora, [{ path: 'styles/AnimeStyle.safetensors', multiplier: 0.8 }]);
  });
});
