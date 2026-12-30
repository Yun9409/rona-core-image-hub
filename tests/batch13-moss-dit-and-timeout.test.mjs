import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  classifyCivitaiTarget,
  createSdModelConfig,
  isDitModelCandidate,
  matchesDitModelName,
} from '../dist/index.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const imageBackendsSrc = readFileSync(path.join(here, '..', 'src', 'imageBackends.ts'), 'utf8').replace(/\r\n/g, '\n');

describe('Batch 13: MOSS & DiT identifier classification regression', () => {
  it('classifies MOSS Civitai filenames with underscores, digits, and camelCase as sd_dit', () => {
    const cases = [
      { base: 'Other', name: 'MOSS Release', file: 'moss_v2_fp8.safetensors' },
      { base: 'Other', name: 'Custom', file: 'mossImage_int8.safetensors' },
      { base: 'MOSS', name: 'Community FineTune', file: 'anime_style_fp16.safetensors' },
      { base: 'MOSS-Image', name: 'V2', file: 'release_fp8_scaled.safetensors' },
      { base: 'Other', name: 'MOSS2', file: 'MOSSImage_v2_bf16.safetensors' },
      { base: 'Other', name: 'Flux', file: 'flux1_dev_fp8.safetensors' },
      { base: 'Other', name: 'Qwen', file: 'qwenImage_fp8_e4m3.safetensors' },
      { base: 'Other', name: 'ZImage', file: 'zimage_turbo_fp8.safetensors' },
      { base: 'Other', name: 'SD3', file: 'sd3_5_large_fp8.safetensors' },
      { base: 'Other', name: 'Chroma', file: 'chroma1_hd_fp8.safetensors' },
      { base: 'Other', name: 'HiDream', file: 'hidream_i1_dev_fp8.safetensors' },
      { base: 'Other', name: 'DiT', file: 'custom_dit_v2_int8.safetensors' },
    ];
    for (const tc of cases) {
      const cls = classifyCivitaiTarget('Checkpoint', tc.base, tc.name, tc.file);
      assert.equal(cls.targetRole, 'sd_dit', `Expected sd_dit for ${tc.base} / ${tc.name} / ${tc.file}`);
    }
  });

  it('does not misclassify classic SDXL / Illustrious / Animagine checkpoints as DiT', () => {
    const nonDit = [
      { base: 'Illustrious', name: 'Illustrious XL', file: 'illustrious_v1_fp16.safetensors' },
      { base: 'SDXL 1.0', name: 'Animagine XL 3.1', file: 'animagineXL_v31.safetensors' },
      { base: 'SDXL 1.0', name: 'Editorial Portrait', file: 'editorial_sdxl_v2.safetensors' },
      { base: 'Pony', name: 'Mossy Forest XL', file: 'mossy_forest_sdxl.safetensors' },
      { base: 'SD 1.5', name: 'Realistic Vision', file: 'realisticVisionV60B1.safetensors' },
    ];
    for (const tc of nonDit) {
      const cls = classifyCivitaiTarget('Checkpoint', tc.base, tc.name, tc.file);
      assert.equal(cls.targetRole, 'sd_checkpoint', `Expected sd_checkpoint for ${tc.base} / ${tc.name} / ${tc.file}`);
      assert.equal(
        isDitModelCandidate({ baseModel: tc.base, name: tc.name, checkpointPath: tc.file }),
        false,
        `Expected non-DiT for ${tc.file}`
      );
    }
  });

  it('detects DiT and sets q4_0 default weightType in createSdModelConfig for MOSS underscore/camelCase names', () => {
    for (const file of ['moss_v2_fp8.safetensors', 'mossImage_int8.safetensors', 'MOSS_Image_fp16.safetensors']) {
      assert.equal(matchesDitModelName(file), true, `matchesDitModelName failed for ${file}`);
      assert.equal(isDitModelCandidate({ name: file }), true);
      assert.equal(isDitModelCandidate({ checkpointPath: file }), true);
      const cfg = createSdModelConfig({ name: file, checkpointPath: file });
      assert.equal(cfg.kind, 'dit');
      assert.equal(cfg.weightType, 'q4_0');
    }
    assert.equal(
      isDitModelCandidate({ baseModel: 'MOSS', name: 'MyCustomTune', checkpointPath: 'custom_fp8.safetensors' }),
      true
    );
  });

  it('relaxes premature fixed timeouts in imageBackends.ts while preserving AbortSignal cancellation', () => {
    assert.match(imageBackendsSrc, /async function imageFetchOnce\([\s\S]*?timeoutMs = 0/);
    assert.match(imageBackendsSrc, /async function imageFetch\([\s\S]*?timeoutMs = 0/);
    assert.match(imageBackendsSrc, /targetUrl: `\$\{rootBase\}\/sdcpp\/v1\/upscale`[\s\S]*?timeoutMs: 0/);
    assert.match(imageBackendsSrc, /let settled = false;/);
    assert.match(imageBackendsSrc, /externalSignal\.addEventListener\('abort', onAbort, \{ once: true \}\)/);
  });
});
