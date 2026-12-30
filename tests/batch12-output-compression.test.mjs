import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { buildSdCppImgGenPayload, resolveSdCppOutputOptions } from '../dist/index.js';

function makeSettings() {
  return {
    imageBackend: 'sd',
    sdBaseUrl: 'http://127.0.0.1:8081',
    sdModelName: 'sdxl-base.safetensors',
    imgPositivePrompt: 'masterpiece',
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
  };
}

describe('Batch 12: SD image output format & compression consistency', () => {
  it('omits output_compression for PNG outputs (lossless server default) even if quality is supplied', () => {
    assert.deepEqual(resolveSdCppOutputOptions(), { output_format: 'png' });
    assert.deepEqual(resolveSdCppOutputOptions('png', 25), { output_format: 'png' });
    assert.deepEqual(resolveSdCppOutputOptions('PNG', 80), { output_format: 'png' });
    assert.deepEqual(resolveSdCppOutputOptions('unknown', 50), { output_format: 'png' });
  });

  it('passes clamped quality (1..100) only for JPEG and WebP formats', () => {
    assert.deepEqual(resolveSdCppOutputOptions('jpeg'), { output_format: 'jpeg', output_compression: 92 });
    assert.deepEqual(resolveSdCppOutputOptions('jpg', 85), { output_format: 'jpeg', output_compression: 85 });
    assert.deepEqual(resolveSdCppOutputOptions('jpeg', 150), { output_format: 'jpeg', output_compression: 100 });
    assert.deepEqual(resolveSdCppOutputOptions('jpeg', 0), { output_format: 'jpeg', output_compression: 1 });

    assert.deepEqual(resolveSdCppOutputOptions('webp'), { output_format: 'webp', output_compression: 95 });
    assert.deepEqual(resolveSdCppOutputOptions('webp', 90), { output_format: 'webp', output_compression: 90 });
    assert.deepEqual(resolveSdCppOutputOptions('webp', -10), { output_format: 'webp', output_compression: 1 });
  });

  it('buildSdCppImgGenPayload integrates resolveSdCppOutputOptions for PNG, JPEG, and WebP', () => {
    const png = buildSdCppImgGenPayload({
      settings: makeSettings(),
      params: { prompt: 'blue sky' },
      usedSeed: 1,
      selectedModel: { kind: 'checkpoint', name: 'SDXL' },
      resolvedLoras: [],
    });
    assert.equal(png.output_format, 'png');
    assert.equal(png.output_compression, undefined);

    const jpg = buildSdCppImgGenPayload({
      settings: makeSettings(),
      params: { prompt: 'blue sky' },
      usedSeed: 1,
      selectedModel: { kind: 'checkpoint', name: 'SDXL' },
      resolvedLoras: [],
      outputFormat: 'jpeg',
      outputCompression: 90,
    });
    assert.equal(jpg.output_format, 'jpeg');
    assert.equal(jpg.output_compression, 90);

    const webp = buildSdCppImgGenPayload({
      settings: makeSettings(),
      params: { prompt: 'blue sky' },
      usedSeed: 1,
      selectedModel: { kind: 'checkpoint', name: 'SDXL' },
      resolvedLoras: [],
      outputFormat: 'webp',
      outputCompression: 96,
    });
    assert.equal(webp.output_format, 'webp');
    assert.equal(webp.output_compression, 96);
  });
});
