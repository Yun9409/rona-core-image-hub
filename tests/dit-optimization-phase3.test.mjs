import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  buildActiveSdPayloadExtensions,
  buildSdCppImgGenPayload,
  computeAdaptiveDitFlowShift,
  createHttpStatusError,
  formatHttpStatusErrorMessage,
  getErrorHttpStatus,
  getMossRecommendedSlgConfig,
  isGatedAccessErrorMessage,
  isQwenImage21TurboModel,
  MOSS_RECOMMENDED_SLG,
  parseCustomSigmasList,
  QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS,
  sanitizeSdCppPromptAttention,
} from '../dist/index.js';

const FORBIDDEN_MARKETING_RE = /(공식|호환판|호환|완전판|최종|완전|완벽|초고도|원본\s*기준)/;

function makeBaseSettings(overrides = {}) {
  return {
    imageBackend: 'sd',
    sdBaseUrl: 'http://127.0.0.1:8081',
    sdModelName: 'flux2-klein-4b.gguf',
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
      advancedSampling: {},
    },
    ...overrides,
  };
}

describe('@rona/core-image-hub DiT optimization phase 3', () => {
  it('sanitizes natural-language colon numbers in parentheses while preserving valid A1111 weights', () => {
    // Dangerous time/ratio & key-value & runaway weights must be escaped
    assert.equal(
      sanitizeSdCppPromptAttention('a wall (clock showing 10:30) in sunlight'),
      'a wall \\(clock showing 10:30\\) in sunlight'
    );
    assert.equal(sanitizeSdCppPromptAttention('(10:30)'), '\\(10:30\\)');
    assert.equal(sanitizeSdCppPromptAttention('(aspect 16:9)'), '\\(aspect 16:9\\)');
    assert.equal(sanitizeSdCppPromptAttention('(ratio 16:9)'), '\\(ratio 16:9\\)');
    assert.equal(sanitizeSdCppPromptAttention('(aspect 4:3)'), '\\(aspect 4:3\\)');
    assert.equal(sanitizeSdCppPromptAttention('(age: 18)'), '\\(age: 18\\)');
    assert.equal(sanitizeSdCppPromptAttention('(ISO: 400)'), '\\(ISO: 400\\)');
    assert.equal(sanitizeSdCppPromptAttention('(f-stop: 1.8)'), '\\(f-stop: 1.8\\)');
    assert.equal(sanitizeSdCppPromptAttention('(overweight:6.5)'), '\\(overweight:6.5\\)');
    assert.equal(sanitizeSdCppPromptAttention('(huge:18)'), '\\(huge:18\\)');

    // Intentional A1111 weights (0 <= w <= 5, no space after ':', non-numeric prefix) preserved 100%
    assert.equal(sanitizeSdCppPromptAttention('(tag:1.2)'), '(tag:1.2)');
    assert.equal(sanitizeSdCppPromptAttention('(blue eyes:0.85)'), '(blue eyes:0.85)');
    assert.equal(
      sanitizeSdCppPromptAttention('(masterpiece, detailed:1.35)'),
      '(masterpiece, detailed:1.35)'
    );
    assert.equal(sanitizeSdCppPromptAttention('(smile:1.25)'), '(smile:1.25)');
    assert.equal(sanitizeSdCppPromptAttention('(flux2:1.1)'), '(flux2:1.1)');
    assert.equal(sanitizeSdCppPromptAttention('(zero:0)'), '(zero:0)');
    assert.equal(sanitizeSdCppPromptAttention('(max:5)'), '(max:5)');

    // Plain emphasis, non-numeric colon endings, and already escaped spans preserved 100%
    assert.equal(sanitizeSdCppPromptAttention('(smile)'), '(smile)');
    assert.equal(sanitizeSdCppPromptAttention('(camera: 50mm lens)'), '(camera: 50mm lens)');
    assert.equal(sanitizeSdCppPromptAttention('\\(10:30\\)'), '\\(10:30\\)');
    assert.equal(sanitizeSdCppPromptAttention('\\(age: 18\\)'), '\\(age: 18\\)');

    // Nested mix + idempotency
    const mixed =
      '(masterpiece, detailed:1.2), (clock at 10:30), (ISO: 400), (camera: 50mm lens), (smile), ((16:9):1.1)';
    const once = sanitizeSdCppPromptAttention(mixed);
    assert.equal(
      once,
      '(masterpiece, detailed:1.2), \\(clock at 10:30\\), \\(ISO: 400\\), (camera: 50mm lens), (smile), (\\(16:9\\):1.1)'
    );
    assert.equal(sanitizeSdCppPromptAttention(once), once);

    // Applied inside buildSdCppImgGenPayload for prompt & negative_prompt
    const payload = buildSdCppImgGenPayload({
      settings: makeBaseSettings(),
      params: {
        prompt: '(smile:1.25), (clock showing 10:30), (ISO: 400)',
        negativePrompt: '(ratio 16:9), (blurry:1.2)',
      },
      usedSeed: 1,
      selectedModel: null,
      resolvedLoras: [],
    });
    assert.equal(payload.prompt, '(smile:1.25), \\(clock showing 10:30\\), \\(ISO: 400\\)');
    assert.equal(payload.negative_prompt, '\\(ratio 16:9\\), (blurry:1.2)');
  });

  it('expands qwen-image-2.1-turbo preset in parseCustomSigmasList and auto-applies only at 8 steps', () => {
    const expected9 = [
      1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0,
    ];
    assert.deepEqual(QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS, expected9);
    assert.deepEqual(parseCustomSigmasList('qwen-image-2.1-turbo'), expected9);
    assert.deepEqual(parseCustomSigmasList('QWEN_IMAGE_2.1_TURBO'), expected9);
    assert.deepEqual(parseCustomSigmasList('1.0, 0.5, 0.0'), [1.0, 0.5, 0.0]);
    assert.equal(parseCustomSigmasList(''), undefined);

    const qwenTurboModel = {
      id: 'qwen-turbo',
      name: 'Qwen-Image 2.1 Turbo',
      kind: 'dit',
      ditArch: 'anima_qwen',
      tags: [],
      runtimeTags: [],
    };
    assert.equal(isQwenImage21TurboModel(qwenTurboModel), true);
    assert.equal(isQwenImage21TurboModel({ name: 'Qwen-Image 2.1 Base', kind: 'dit' }), false);

    // 8 steps + empty customSigmas -> auto-apply 9 sigmas in both native & PC extension payloads
    const settings8 = makeBaseSettings({
      imgSteps: 8,
      sdStudio: {
        models: [qwenTurboModel],
        selectedModelId: 'qwen-turbo',
        advancedSampling: {},
      },
    });
    const payload8 = buildSdCppImgGenPayload({
      settings: settings8,
      params: { prompt: 'crisp typography sign' },
      usedSeed: 7,
      selectedModel: qwenTurboModel,
      resolvedLoras: [],
    });
    assert.deepEqual(payload8.sample_params.custom_sigmas, expected9);

    const pcExt8 = buildActiveSdPayloadExtensions(settings8);
    assert.deepEqual(pcExt8.topLevel.custom_sigmas, expected9);
    assert.deepEqual(pcExt8.sdcppExt?.generate?.customSigmas, expected9);

    // Non-8 steps (e.g. 12) -> must NOT inject 9-element sigmas
    const settings12 = makeBaseSettings({
      imgSteps: 12,
      sdStudio: {
        models: [qwenTurboModel],
        selectedModelId: 'qwen-turbo',
        advancedSampling: {},
      },
    });
    const payload12 = buildSdCppImgGenPayload({
      settings: settings12,
      params: { prompt: 'crisp typography sign' },
      usedSeed: 7,
      selectedModel: qwenTurboModel,
      resolvedLoras: [],
    });
    assert.equal(payload12.sample_params.custom_sigmas, undefined);

    const pcExt12 = buildActiveSdPayloadExtensions(settings12);
    assert.equal(pcExt12.topLevel.custom_sigmas, undefined);
    assert.equal(pcExt12.sdcppExt?.generate?.customSigmas, undefined);

    // Manual customSigmas overrides auto sigmas
    const settingsManual = makeBaseSettings({
      imgSteps: 8,
      sdStudio: {
        models: [qwenTurboModel],
        selectedModelId: 'qwen-turbo',
        advancedSampling: { customSigmas: '1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.01, 0.0' },
      },
    });
    const payloadManual = buildSdCppImgGenPayload({
      settings: settingsManual,
      params: { prompt: 'manual sigmas' },
      usedSeed: 7,
      selectedModel: qwenTurboModel,
      resolvedLoras: [],
    });
    assert.deepEqual(payloadManual.sample_params.custom_sigmas, [
      1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.01, 0.0,
    ]);
  });

  it('computes adaptive DiT flow shift with manual override priority and exports MOSS SLG preset', () => {
    assert.equal(computeAdaptiveDitFlowShift(256, 256, 'flux'), 0.5);
    assert.equal(computeAdaptiveDitFlowShift(512, 512, 'flux'), 0.63);
    assert.equal(computeAdaptiveDitFlowShift(1024, 1024, 'moss'), 1.15);
    assert.equal(computeAdaptiveDitFlowShift(1024, 1536, 'flux'), 1.35);
    assert.equal(computeAdaptiveDitFlowShift(128, 128, 'flux'), 0.5);

    const fluxModel = {
      id: 'flux-k',
      name: 'FLUX.2 Klein 4B',
      kind: 'dit',
      ditArch: 'flux',
      tags: [],
      runtimeTags: [],
    };
    const sdxlModel = {
      id: 'sdxl-1',
      name: 'Illustrious XL',
      kind: 'checkpoint',
      checkpointArch: 'sdxl',
      tags: [],
      runtimeTags: [],
    };

    // autoFlowShift = true on Flow-Matching DiT -> computes flow_shift
    const autoPayload = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgWidth: 512,
        imgHeight: 512,
        sdStudio: {
          models: [fluxModel],
          selectedModelId: 'flux-k',
          advancedSampling: { autoFlowShift: true },
        },
      }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: fluxModel,
      resolvedLoras: [],
    });
    assert.equal(autoPayload.sample_params.flow_shift, 0.63);

    // Explicit manual flowShift ALWAYS overrides autoFlowShift
    const manualPayload = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgWidth: 512,
        imgHeight: 512,
        sdStudio: {
          models: [fluxModel],
          selectedModelId: 'flux-k',
          advancedSampling: { autoFlowShift: true, flowShift: 3.0 },
        },
      }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: fluxModel,
      resolvedLoras: [],
    });
    assert.equal(manualPayload.sample_params.flow_shift, 3.0);

    // Non-DiT (SDXL checkpoint) ignores autoFlowShift
    const sdxlPayload = buildSdCppImgGenPayload({
      settings: makeBaseSettings({
        imgWidth: 1024,
        imgHeight: 1024,
        sdStudio: {
          models: [sdxlModel],
          selectedModelId: 'sdxl-1',
          advancedSampling: { autoFlowShift: true },
        },
      }),
      params: { prompt: 'portrait' },
      usedSeed: 1,
      selectedModel: sdxlModel,
      resolvedLoras: [],
    });
    assert.equal(sdxlPayload.sample_params.flow_shift, undefined);

    // MOSS SLG preset values
    assert.deepEqual(MOSS_RECOMMENDED_SLG, {
      scale: 2.5,
      skipLayers: '22, 24, 26',
      layerStart: 0.01,
      layerEnd: 0.2,
    });
    assert.deepEqual(getMossRecommendedSlgConfig(), MOSS_RECOMMENDED_SLG);
  });

  it('formats surface HTTP status errors in natural Korean without raw HTTP XXX noise while preserving status detection', () => {
    for (const status of [0, 401, 403, 404, 409, 429, 500, 502, 503, 504]) {
      const msg = formatHttpStatusErrorMessage(status);
      assert.equal(/\bHTTP\s+\d+/i.test(msg), false, `status ${status} leaked raw HTTP code: ${msg}`);
      assert.equal(FORBIDDEN_MARKETING_RE.test(msg), false, `forbidden word in: ${msg}`);
    }

    const err401 = createHttpStatusError(401);
    assert.equal(getErrorHttpStatus(err401), 401);
    assert.equal(isGatedAccessErrorMessage(err401), true);
    assert.equal(isGatedAccessErrorMessage(err401.message), true);

    const err403 = createHttpStatusError(403);
    assert.equal(isGatedAccessErrorMessage('임의 메시지', 403), true);
    assert.equal(isGatedAccessErrorMessage(err403), true);

    const err502 = createHttpStatusError(502, 'HTTP 502');
    assert.equal(getErrorHttpStatus(err502), 502);
    assert.equal(/\bHTTP\s+502/i.test(err502.message), false);
    assert.equal(isGatedAccessErrorMessage(err502), false);
  });
});
