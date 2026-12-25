import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  ALL_IMAGE_SAMPLERS,
  ALL_IMAGE_SCHEDULERS,
  CURATED_ONDEVICE_PACKAGES,
  CUSTOM_IMAGE_API_TEMPLATES,
  DEFAULT_SD_API_BODY_TEMPLATES,
  HF_MIRROR_PRESETS,
  LATEST_NOVELAI_MODELS,
  LATEST_OPENROUTER_IMAGE_MODELS,
  RESPONSE_LANGUAGE_OPTIONS,
  SD_DIT_ARCH_OPTIONS,
  captureImageGenerationSnapshot,
  formatResponseLanguageLabel,
  getMissingRequiredSdComponents,
  getSdFamilyComponentSlots,
  isOriginalResponseLanguage,
} from '../dist/index.js';

describe('@rona/core-image-hub clean UI labels (v1.0.13)', () => {
  it('removes unnecessary parenthetical labels from samplers, schedulers, and presets', () => {
    for (const sampler of ALL_IMAGE_SAMPLERS) {
      assert.equal(/[()]/.test(sampler.label), false, `unexpected parens in sampler: ${sampler.label}`);
    }
    for (const scheduler of ALL_IMAGE_SCHEDULERS) {
      assert.equal(/[()]/.test(scheduler.label), false, `unexpected parens in scheduler: ${scheduler.label}`);
    }
    for (const model of LATEST_OPENROUTER_IMAGE_MODELS) {
      assert.equal(/[()]/.test(model.label), false, `unexpected parens in OpenRouter model: ${model.label}`);
    }
    for (const model of LATEST_NOVELAI_MODELS) {
      assert.equal(/[()]/.test(model.label), false, `unexpected parens in NovelAI model: ${model.label}`);
    }
    for (const tpl of CUSTOM_IMAGE_API_TEMPLATES) {
      assert.equal(/[()]/.test(tpl.label), false, `unexpected parens in custom API template: ${tpl.label}`);
    }

    assert.equal(ALL_IMAGE_SAMPLERS.find((s) => s.value === 'default')?.label, '모델 기본값');
    assert.equal(ALL_IMAGE_SCHEDULERS.find((s) => s.value === 'default')?.label, '모델 기본값');
    assert.equal(
      CUSTOM_IMAGE_API_TEMPLATES.find((t) => t.protocol === 'sdapi')?.label,
      '원격 SD WebUI'
    );
    assert.equal(
      CUSTOM_IMAGE_API_TEMPLATES.find((t) => t.url === '')?.label,
      '직접 입력'
    );
  });

  it('uses clean labels for SD component slots, missing labels, and hub presets', () => {
    for (const arch of SD_DIT_ARCH_OPTIONS) {
      assert.equal(/[()]/.test(arch.desc), false, `unexpected parens in arch desc: ${arch.desc}`);
    }
    for (const tpl of DEFAULT_SD_API_BODY_TEMPLATES) {
      assert.equal(/[()]/.test(tpl.name), false, `unexpected parens in API body template: ${tpl.name}`);
    }
    for (const family of ['moss', 'anima_qwen', 'z_image', 'flux', 'sd3', 'wan', 'other_dit', 'sdxl', 'sd15']) {
      for (const slot of getSdFamilyComponentSlots(family)) {
        assert.equal(/[()]/.test(slot.label), false, `unexpected parens in ${family} slot: ${slot.label}`);
      }
      const missing = getMissingRequiredSdComponents({ kind: 'dit', ditArch: family });
      for (const label of missing.missingLabels) {
        assert.equal(/[()]/.test(label), false, `unexpected parens in missing label: ${label}`);
      }
    }
    for (const mirror of HF_MIRROR_PRESETS) {
      assert.equal(/[()]/.test(mirror.label), false, `unexpected parens in HF mirror label: ${mirror.label}`);
    }
    for (const pkg of CURATED_ONDEVICE_PACKAGES) {
      assert.equal(/[()]/.test(pkg.subtitle), false, `unexpected parens in curated subtitle: ${pkg.subtitle}`);
    }

    const snap = captureImageGenerationSnapshot(
      {
        imageBackend: 'sd',
        sdModelName: '',
        imgSteps: 20,
        imgCfgScale: 7,
        imgSampler: 'default',
        imgScheduler: 'default',
        imgSeed: -1,
        imgWidth: 512,
        imgHeight: 512,
      },
      { prompt: 'landscape' }
    );
    assert.equal(snap.model, '온디바이스 이미지');
  });

  it('formats original-language response options cleanly while preserving legacy persisted value', () => {
    assert.equal(isOriginalResponseLanguage('자동 (원문 유지)'), true);
    assert.equal(isOriginalResponseLanguage('원문 유지'), true);
    assert.equal(isOriginalResponseLanguage('한국어'), false);
    assert.equal(formatResponseLanguageLabel('자동 (원문 유지)'), '원문 유지');
    assert.equal(formatResponseLanguageLabel('원문 유지'), '원문 유지');
    assert.equal(formatResponseLanguageLabel('한국어'), '한국어');
    for (const opt of RESPONSE_LANGUAGE_OPTIONS) {
      assert.equal(/[()]/.test(opt.label), false, `unexpected parens in response lang label: ${opt.label}`);
    }
  });
});
