import type {
  ActiveLoraItem,
  EngineSettings,
  GeneratedImageItem,
  LocalModel,
  LoraMetadataEntry,
  SdApiBodyTemplatePreset,
  SdCheckpointArch,
  SdDitArch,
  SdModelConfig,
  SdModelKind,
  SdModelRuntimeTag,
  SdModelVariantTag,
  SdModelWorkState,
  SdSharedStoragePaths,
  SdSlgConfig,
  SdStepCacheConfig,
  SdStudioSettings,
  SdTaeDecodeMode,
  SdTriState,
} from './types/studio';
import { resolveGalleryPosterUrl } from './imageGalleryIdb';
import { imageHubNativeBridge } from './adapters';
import type {
  PickedSdVaultFile,
  SdVaultCategory,
  SdVaultFileEntry,
} from './nativeBridge';
const { isNativeAndroidApp, KoraOnDevice } = imageHubNativeBridge;

export const SD_MODELS_REGISTRY_KEY = 'kora_sd_models_registry';

export const RESPONSE_LANGUAGE_OPTIONS: ReadonlyArray<{
  value: '한국어' | 'English' | '日本語' | '简体中文' | 'Français' | '자동 (원문 유지)';
  label: string;
}> = [
  { value: '한국어', label: '한국어' },
  { value: 'English', label: 'English' },
  { value: '日本語', label: '日本語' },
  { value: '简体中文', label: '简体中文' },
  { value: 'Français', label: 'Français' },
  { value: '자동 (원문 유지)', label: '원문 유지' },
];

export function isOriginalResponseLanguage(lang?: string | null): boolean {
  const clean = String(lang || '').trim();
  return !clean || clean === '자동 (원문 유지)' || clean === '원문 유지';
}

export function formatResponseLanguageLabel(lang?: string | null): string {
  const clean = String(lang || '').trim();
  if (!clean || clean === '자동 (원문 유지)' || clean === '원문 유지') {
    return '원문 유지';
  }
  return clean;
}

export function isSdVaultModelPath(filePath?: string): boolean {
  if (!filePath) return false;
  const norm = filePath.replace(/\\/g, '/').toLowerCase();
  return (
    norm.includes('/rona_vault/sd_models/') ||
    norm.endsWith('/rona_vault/sd_models') ||
    norm.startsWith('rona_vault/sd_models/') ||
    norm.includes('/kora_vault/sd_models/') ||
    norm.endsWith('/kora_vault/sd_models') ||
    norm.startsWith('kora_vault/sd_models/')
  );
}

export function isSdVaultLoraPath(filePath?: string): boolean {
  if (!filePath) return false;
  const norm = filePath.replace(/\\/g, '/').toLowerCase();
  return (
    norm.includes('/rona_vault/sd_models/loras/') ||
    norm.includes('/kora_vault/sd_models/loras/') ||
    norm.startsWith('rona_vault/sd_models/loras/') ||
    norm.startsWith('kora_vault/sd_models/loras/')
  );
}

export function getVaultIsolationStatus(
  filePath?: string
): 'rona_vault' | 'kora_vault' | 'external' {
  if (!filePath) return 'external';
  const norm = filePath.replace(/\\/g, '/').toLowerCase();
  if (
    norm.includes('/rona_vault/llm_models/') ||
    norm.includes('/rona_vault/sd_models/') ||
    norm.startsWith('rona_vault/llm_models/') ||
    norm.startsWith('rona_vault/sd_models/')
  ) {
    return 'rona_vault';
  }
  if (
    norm.includes('/kora_vault/llm_models/') ||
    norm.includes('/kora_vault/sd_models/') ||
    norm.startsWith('kora_vault/llm_models/') ||
    norm.startsWith('kora_vault/sd_models/')
  ) {
    return 'kora_vault';
  }
  return 'external';
}

export function isExcludedImageModelPath(filePath?: string): boolean {
  if (!filePath) return false;
  if (isSdVaultModelPath(filePath)) return true;
  const norm = filePath.replace(/\\/g, '/').toLowerCase();
  return (
    norm.includes('/android/data/com.korastudio.app/files/models/') ||
    norm.endsWith('/android/data/com.korastudio.app/files/models')
  );
}

export function stripModelFileExtension(nameOrPath: string): string {
  const base = nameOrPath.split(/[\\/]/).pop() || nameOrPath;
  return base.replace(/\.(safetensors|gguf|ckpt|pt|pth|bin|json|onnx|mnn)$/i, '').trim() || base;
}

export function syncSdModelsRegistry(
  models: SdModelConfig[],
  activeLoras: ActiveLoraItem[] = []
): void {
  try {
    if (typeof localStorage === 'undefined') return;
    localStorage.setItem(
      SD_MODELS_REGISTRY_KEY,
      JSON.stringify({
        version: 1,
        updatedAt: new Date().toISOString(),
        models,
        activeLoras,
      })
    );
  } catch {
    // Ignore storage quota / SSR errors
  }
}

async function extractSafetensorsMetaFromBrowserFile(
  file: File
): Promise<{ triggers: string[]; baseModel?: string }> {
  try {
    if (!file.name.toLowerCase().endsWith('.safetensors') || file.size < 12) {
      return { triggers: [] };
    }
    const lenBuf = await file.slice(0, 8).arrayBuffer();
    const view = new DataView(lenBuf);
    const low = view.getUint32(0, true);
    const high = view.getUint32(4, true);
    const headerLen = low + high * 0x100000000;
    if (!Number.isFinite(headerLen) || headerLen <= 2 || headerLen > 2 * 1024 * 1024) {
      return { triggers: [] };
    }
    const headerBuf = await file.slice(8, 8 + headerLen).arrayBuffer();
    const jsonText = new TextDecoder('utf-8', { fatal: false }).decode(headerBuf);
    const parsed = JSON.parse(jsonText) as { __metadata__?: Record<string, unknown> };
    return {
      triggers: extractLoraTriggersFromSafetensorsMetadata(parsed?.__metadata__),
      baseModel: extractLoraBaseModelFromSafetensorsMetadata(parsed?.__metadata__, file.name),
    };
  } catch {
    return { triggers: [] };
  }
}

function enrichPickedVaultFileTriggers(
  entry: PickedSdVaultFile,
  category: SdVaultCategory
): PickedSdVaultFile {
  if (category !== 'loras') {
    return entry;
  }
  const triggers =
    entry.extractedTriggers && entry.extractedTriggers.length > 0
      ? entry.extractedTriggers
      : entry.safetensorsMetadataJson
        ? extractLoraTriggersFromSafetensorsMetadata(entry.safetensorsMetadataJson)
        : [];
  const baseModel =
    entry.extractedBaseModel ||
    extractLoraBaseModelFromSafetensorsMetadata(entry.safetensorsMetadataJson, entry.name);
  return {
    ...entry,
    ...(triggers.length > 0 ? { extractedTriggers: triggers } : {}),
    ...(baseModel ? { extractedBaseModel: baseModel } : {}),
  };
}

export async function pickSdFilesWithVaultFallback(
  category: SdVaultCategory
): Promise<PickedSdVaultFile[]> {
  if (isNativeAndroidApp()) {
    try {
      const picked = await KoraOnDevice.pickSdModelFile({ category, multiple: true });
      if (Array.isArray(picked?.files) && picked.files.length > 0) {
        return picked.files
          .filter((f) => Boolean(f?.path))
          .map((f) => enrichPickedVaultFileTriggers(f, category));
      }
      if (picked?.path) return [enrichPickedVaultFileTriggers(picked, category)];
      return [];
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (/취소|cancel/i.test(msg)) return [];
      throw err;
    }
  }

  if (typeof document === 'undefined') return [];
  return new Promise<PickedSdVaultFile[]>((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.multiple = true;
    input.accept = '.safetensors,.gguf,.ckpt,.pt,.pth,.bin,.json,.onnx,*/*';
    let settled = false;
    const finish = (val: PickedSdVaultFile[]) => {
      if (settled) return;
      settled = true;
      input.remove();
      resolve(val);
    };
    input.onchange = async () => {
      const list = Array.from(input.files || []);
      if (list.length === 0) {
        finish([]);
        return;
      }
      const mapped = await Promise.all(
        list.map(async (file) => {
          const meta =
            category === 'loras' && file.name.toLowerCase().endsWith('.safetensors')
              ? await extractSafetensorsMetaFromBrowserFile(file)
              : { triggers: [] as string[], baseModel: undefined };
          return {
            path: file.name,
            name: file.name,
            sizeBytes: file.size,
            category,
            copied: false,
            inVault: false,
            ...(meta.triggers.length > 0 ? { extractedTriggers: meta.triggers } : {}),
            ...(meta.baseModel ? { extractedBaseModel: meta.baseModel } : {}),
          };
        })
      );
      finish(mapped);
    };
    input.oncancel = () => finish([]);
    input.style.display = 'none';
    document.body.appendChild(input);
    input.click();
  });
}

export async function pickSdFileWithVaultFallback(
  category: SdVaultCategory
): Promise<PickedSdVaultFile | null> {
  if (isNativeAndroidApp()) {
    try {
      const picked = await KoraOnDevice.pickSdModelFile({ category });
      if (!picked?.path) return null;
      return enrichPickedVaultFileTriggers(picked, category);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (/취소|cancel/i.test(msg)) return null;
      throw err;
    }
  }

  if (typeof document === 'undefined') return null;
  return new Promise<PickedSdVaultFile | null>((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.safetensors,.gguf,.ckpt,.pt,.pth,.bin,.json,.onnx,*/*';
    let settled = false;
    const finish = (val: PickedSdVaultFile | null) => {
      if (settled) return;
      settled = true;
      input.remove();
      resolve(val);
    };
    input.onchange = async () => {
      const file = input.files?.[0];
      if (!file) {
        finish(null);
        return;
      }
      const meta =
        category === 'loras' && file.name.toLowerCase().endsWith('.safetensors')
          ? await extractSafetensorsMetaFromBrowserFile(file)
          : { triggers: [] as string[], baseModel: undefined };
      finish({
        path: file.name,
        name: file.name,
        sizeBytes: file.size,
        category,
        copied: false,
        inVault: false,
        ...(meta.triggers.length > 0 ? { extractedTriggers: meta.triggers } : {}),
        ...(meta.baseModel ? { extractedBaseModel: meta.baseModel } : {}),
      });
    };
    input.oncancel = () => finish(null);
    input.style.display = 'none';
    document.body.appendChild(input);
    input.click();
  });
}

export function collectSdModelVaultPaths(model?: SdModelConfig | null): string[] {
  if (!model) return [];
  const raw = [
    model.checkpointPath,
    model.diffusionModelPath,
    model.highNoiseDiffusionModelPath,
    model.uncondDiffusionModelPath,
    model.vaePath,
    model.taePath,
    model.clipLPath,
    model.clipGPath,
    model.t5xxlPath,
    model.llmPath,
    model.llmVisionPath,
    model.clipVisionPath,
    model.tokenizerPath,
    model.controlNetPath,
    model.ipAdapterPath,
    model.photoMakerPath,
    model.pulidPath,
    model.motionModulePath,
    ...(model.embeddings || []).map((e) => e.path),
  ];
  return raw.filter((p): p is string => Boolean(p && p.trim()));
}

export async function cleanupUnusedSdVaultFiles(
  candidatePaths: Array<string | undefined>,
  remainingModels: SdModelConfig[],
  remainingLoras: ActiveLoraItem[] = []
): Promise<void> {
  if (!isNativeAndroidApp()) return;
  const stillReferenced = new Set<string>();
  for (const m of remainingModels) {
    for (const p of collectSdModelVaultPaths(m)) {
      stillReferenced.add(p.trim());
    }
  }
  for (const l of remainingLoras) {
    const p = (l.filePath || l.name || '').trim();
    if (p) stillReferenced.add(p);
  }
  const uniqueCandidates = Array.from(
    new Set(
      candidatePaths
        .map((p) => (p || '').trim())
        .filter((p) => p && isSdVaultModelPath(p) && !isSdVaultLoraPath(p) && !stillReferenced.has(p))
    )
  );
  for (const filePath of uniqueCandidates) {
    try {
      await KoraOnDevice.deleteSdVaultFile({ filePath });
    } catch {
      // Ignore cleanup errors
    }
  }
}

export type SdAspectRatioPresetId =
  | '1:1'
  | '1:2'
  | '2:1'
  | '2:3'
  | '3:2'
  | '3:4'
  | '4:3'
  | '9:16'
  | '16:9'
  | 'free';

export interface SdAspectRatioPreset {
  id: SdAspectRatioPresetId;
  label: string;
  rw: number;
  rh: number;
}

export const SD_ASPECT_RATIO_PRESETS: readonly SdAspectRatioPreset[] = [
  { id: '1:1', label: '1:1', rw: 1, rh: 1 },
  { id: '1:2', label: '1:2', rw: 1, rh: 2 },
  { id: '2:1', label: '2:1', rw: 2, rh: 1 },
  { id: '2:3', label: '2:3', rw: 2, rh: 3 },
  { id: '3:2', label: '3:2', rw: 3, rh: 2 },
  { id: '3:4', label: '3:4', rw: 3, rh: 4 },
  { id: '4:3', label: '4:3', rw: 4, rh: 3 },
  { id: '9:16', label: '9:16', rw: 9, rh: 16 },
  { id: '16:9', label: '16:9', rw: 16, rh: 9 },
  { id: 'free', label: '자유', rw: 0, rh: 0 },
] as const;

export const SD_DIM_STEP = 16;

export function clampSnapSdDimension(
  value: number,
  minDim: number,
  maxDim: number,
  step = SD_DIM_STEP
): number {
  const safe = Number.isFinite(value) ? value : minDim;
  const snapped = Math.round(safe / step) * step;
  return Math.min(maxDim, Math.max(minDim, snapped));
}

export function detectSdAspectRatioPreset(width: number, height: number): SdAspectRatioPresetId {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return 'free';
  }
  const actual = width / height;
  let bestId: SdAspectRatioPresetId = 'free';
  let bestRelErr = 0.02;
  for (const p of SD_ASPECT_RATIO_PRESETS) {
    if (p.id === 'free' || p.rw <= 0 || p.rh <= 0) continue;
    const target = p.rw / p.rh;
    const relErr = Math.abs(actual - target) / target;
    if (relErr <= bestRelErr) {
      bestRelErr = relErr;
      bestId = p.id;
    }
  }
  return bestId;
}

export function applySdAspectRatioPreset(
  presetId: SdAspectRatioPresetId,
  curWidth: number,
  curHeight: number,
  minDim = 64,
  maxDim = 4096,
  step = SD_DIM_STEP
): { width: number; height: number } {
  const preset = SD_ASPECT_RATIO_PRESETS.find((p) => p.id === presetId);
  if (!preset || preset.id === 'free' || preset.rw <= 0 || preset.rh <= 0) {
    return { width: curWidth, height: curHeight };
  }
  const baseLong = Math.max(curWidth || minDim, curHeight || minDim);
  const longRatio = Math.max(preset.rw, preset.rh);
  const shortRatio = Math.min(preset.rw, preset.rh);
  const minLongRequired = Math.ceil((minDim * longRatio) / shortRatio);
  const effectiveLong = clampSnapSdDimension(
    Math.max(baseLong, minLongRequired),
    minDim,
    maxDim,
    step
  );

  if (preset.rw >= preset.rh) {
    const nextW = effectiveLong;
    const nextH = clampSnapSdDimension((nextW * preset.rh) / preset.rw, minDim, maxDim, step);
    return { width: nextW, height: nextH };
  }
  const nextH = effectiveLong;
  const nextW = clampSnapSdDimension((nextH * preset.rw) / preset.rh, minDim, maxDim, step);
  return { width: nextW, height: nextH };
}

export function computeLinkedSdDimensions(
  changedAxis: 'width' | 'height',
  nextValue: number,
  presetId: SdAspectRatioPresetId,
  curWidth: number,
  curHeight: number,
  minDim = 64,
  maxDim = 4096,
  step = SD_DIM_STEP
): { width: number; height: number } {
  const preset = SD_ASPECT_RATIO_PRESETS.find((p) => p.id === presetId);
  if (changedAxis === 'width') {
    const w = clampSnapSdDimension(nextValue, minDim, maxDim, step);
    if (!preset || preset.id === 'free' || preset.rw <= 0 || preset.rh <= 0) {
      return { width: w, height: curHeight };
    }
    const rawH = (w * preset.rh) / preset.rw;
    const h = clampSnapSdDimension(rawH, minDim, maxDim, step);
    if (rawH < minDim || rawH > maxDim) {
      const adjustedW = clampSnapSdDimension((h * preset.rw) / preset.rh, minDim, maxDim, step);
      return { width: adjustedW, height: h };
    }
    return { width: w, height: h };
  }

  const h = clampSnapSdDimension(nextValue, minDim, maxDim, step);
  if (!preset || preset.id === 'free' || preset.rw <= 0 || preset.rh <= 0) {
    return { width: curWidth, height: h };
  }
  const rawW = (h * preset.rw) / preset.rh;
  const w = clampSnapSdDimension(rawW, minDim, maxDim, step);
  if (rawW < minDim || rawW > maxDim) {
    const adjustedH = clampSnapSdDimension((w * preset.rh) / preset.rw, minDim, maxDim, step);
    return { width: w, height: adjustedH };
  }
  return { width: w, height: h };
}

export const SD_RESOLUTION_PRESETS: Array<{ label: string; w: number; h: number }> = [
  { label: '512×512', w: 512, h: 512 },
  { label: '768×1024', w: 768, h: 1024 },
  { label: '1024×1024', w: 1024, h: 1024 },
  { label: '1024×1536', w: 1024, h: 1536 },
  { label: '1536×2048', w: 1536, h: 2048 },
  { label: '2048×2048', w: 2048, h: 2048 },
];

export const SD_SAMPLER_PILLS: string[] = [
  'default',
  'euler',
  'euler_a',
  'heun',
  'dpm2',
  'dpm++2s_a',
  'dpm++2m',
  'dpm++2mv2',
  'dpm++2m_sde',
  'ipndm',
  'ipndm_v',
  'lcm',
  'ddim_trailing',
  'tcd',
  'res_multistep',
  'res_2s',
  'er_sde',
  'uni_pc',
];

export const SD_SCHEDULER_PILLS: string[] = [
  'default',
  'discrete',
  'karras',
  'exponential',
  'ays',
  'gits',
  'sgm_uniform',
  'simple',
  'kl_optimal',
  'lcm',
  'flux2',
  'flux',
  'beta',
];

export const SD_WEIGHT_TYPE_PILLS: string[] = [
  'default',
  'f32',
  'f16',
  'bf16',
  'q8_0',
  'q6_K',
  'q5_K',
  'q5_0',
  'q4_K',
  'q4_0',
  'q3_K',
  'q2_K',
  'iq4_xs',
  'iq4_nl',
  'fp8_e4m3',
  'fp8_e5m2',
];

const SD_GGML_WEIGHT_TYPE_MAP: Record<string, string> = {
  default: 'default',
  f32: 'f32',
  fp32: 'f32',
  f16: 'f16',
  fp16: 'f16',
  bf16: 'bf16',
  q8_0: 'q8_0',
  q8: 'q8_0',
  q6_k: 'q6_K',
  q5_k: 'q5_K',
  q5_1: 'q5_1',
  q5_0: 'q5_0',
  q4_k: 'q4_K',
  q4_1: 'q4_1',
  q4_0: 'q4_0',
  q4: 'q4_0',
  q3_k: 'q3_K',
  q2_k: 'q2_K',
  iq4_xs: 'iq4_xs',
  iq4_nl: 'iq4_nl',
  fp8_e4m3: 'fp8_e4m3',
  fp8_e5m2: 'fp8_e5m2',
};

const SD_QUANTIZED_GGUF_TYPES = new Set<string>([
  'q4_0',
  'q4_1',
  'q5_0',
  'q5_1',
  'q8_0',
  'q2_K',
  'q3_K',
  'q4_K',
  'q5_K',
  'q6_K',
  'iq4_xs',
  'iq4_nl',
]);

export function normalizeSdWeightType(raw?: string): string {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return 'default';
  return SD_GGML_WEIGHT_TYPE_MAP[trimmed.toLowerCase()] || trimmed;
}

export function isQuantizedSdWeightType(weightType?: string): boolean {
  const norm = normalizeSdWeightType(weightType);
  return SD_QUANTIZED_GGUF_TYPES.has(norm);
}

export function isSdModelConvertibleToGguf(filePath?: string): boolean {
  const lower = String(filePath || '').trim().toLowerCase();
  if (!lower || lower.endsWith('.gguf')) return false;
  return /\.(safetensors|ckpt|pt|pth|bin)$/i.test(lower);
}

export const SD_PREDICTION_PILLS: string[] = [
  'default',
  'eps',
  'v',
  'edm_v',
  'sd3_flow',
  'flux_flow',
  'flux2_flow',
];

export const SD_VAE_FORMAT_PILLS: string[] = ['default', 'auto', 'f32', 'f16', 'bf16'];

export const SD_RUNTIME_BACKEND_PILLS: string[] = [
  'default',
  'sdcpp',
  'sdapi',
  'cuda',
  'vulkan',
  'hexagon',
  'opencl',
  'cpu',
  'npu',
];

export const SD_LORA_APPLY_MODES: Array<'default' | 'auto' | 'immediately' | 'at_runtime'> = [
  'default',
  'auto',
  'immediately',
  'at_runtime',
];

export const QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS: readonly number[] = Object.freeze([
  1.0,
  0.978453,
  0.95418,
  0.926626,
  0.89508,
  0.845148,
  0.704534,
  0.414568,
  0.0,
]);

export const MOSS_RECOMMENDED_SLG: Readonly<Required<SdSlgConfig>> = Object.freeze({
  scale: 2.5,
  skipLayers: '22, 24, 26',
  layerStart: 0.01,
  layerEnd: 0.2,
});

export function getMossRecommendedSlgConfig(): SdSlgConfig {
  return { ...MOSS_RECOMMENDED_SLG };
}

const FLOW_MATCHING_DIT_FAMILIES = new Set<string>([
  'moss',
  'anima_qwen',
  'flux',
  'sd3',
  'wan',
  'z_image',
  'other_dit',
]);

export function isFlowMatchingDitFamily(family?: string): boolean {
  const norm = String(family || '').trim().toLowerCase();
  if (!norm) return false;
  if (FLOW_MATCHING_DIT_FAMILIES.has(norm)) return true;
  return /\b(flux|moss|qwen|anima|z[_-]?image|sd3|wan|chroma|dit|lumina|hidream)\b/i.test(norm);
}

export function computeAdaptiveDitFlowShift(
  width: number,
  height: number,
  family?: string
): number {
  void family;
  const safeW = Number.isFinite(width) && width > 0 ? width : 1024;
  const safeH = Number.isFinite(height) && height > 0 ? height : 1024;
  const seqLen = Math.max(64, Math.round(safeW / 16) * Math.round(safeH / 16));
  const baseSeq = 256;
  const maxSeq = 4096;
  const baseShift = 0.5;
  const maxShift = 1.15;
  const slope = (maxShift - baseShift) / (maxSeq - baseSeq);
  const raw = baseShift + (seqLen - baseSeq) * slope;
  const clamped = Math.min(1.35, Math.max(0.5, raw));
  return Number(clamped.toFixed(4));
}

export function parseCustomSigmasList(raw?: string): number[] | undefined {
  const trimmed = (raw || '').trim();
  if (!trimmed) return undefined;
  const normalizedPreset = trimmed.toLowerCase().replace(/[\s_]+/g, '-');
  if (
    normalizedPreset === 'qwen-image-2.1-turbo' ||
    normalizedPreset === 'qwen-image-2-1-turbo'
  ) {
    return [...QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS];
  }
  const nums = trimmed
    .split(/[,\s]+/)
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isFinite(n) && n >= 0);
  return nums.length >= 2 ? nums : undefined;
}

export function isQwenImage21TurboModel(
  model?: Partial<SdModelConfig> | null,
  fallbackName?: string
): boolean {
  if (model?.kind === 'api') return false;
  const raw = [
    model?.name,
    model?.diffusionModelPath,
    model?.checkpointPath,
    ...(model?.tags || []),
    fallbackName,
  ]
    .filter(Boolean)
    .join(' ')
    .toLowerCase();
  if (!raw) return false;
  if (/qwen[-_.\s]?image[-_.\s]?2[._-]?1[-_.\s]?turbo/.test(raw)) return true;
  const norm = raw.replace(/[-_/\\]+/g, ' ');
  const hasQwen = /\bqwen/.test(norm);
  const has21 = /(?:^|[^0-9])2[.\s]1(?:[^0-9]|$)/.test(norm);
  const hasTurbo = /\bturbo\b/.test(norm);
  return hasQwen && has21 && hasTurbo;
}

function isBackslashEscaped(str: string, index: number): boolean {
  let count = 0;
  for (let i = index - 1; i >= 0 && str[i] === '\\'; i--) {
    count++;
  }
  return count % 2 === 1;
}

/**
 * Protects natural-language parenthetical expressions containing colons + numbers
 * (e.g. `(clock showing 10:30)`, `(aspect 16:9)`, `(age: 18)`, `(ISO: 400)`) from
 * being misparsed by stable-diffusion.cpp `parse_prompt_attention` as massive
 * attention weights, while preserving intentional A1111 weights `(tag:1.2)` (0..5),
 * plain emphasis `(smile)`, non-numeric colons `(camera: 50mm lens)`, and already
 * escaped `\(...\)` spans.
 */
export function sanitizeSdCppPromptAttention(prompt: string): string {
  const src = typeof prompt === 'string' ? prompt : String(prompt ?? '');
  if (!src || !src.includes('(') || !src.includes(':')) return src;

  const openStack: number[] = [];
  const escapePositions = new Set<number>();

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (ch === '\\') {
      i++;
      continue;
    }
    if (ch === '(') {
      openStack.push(i);
    } else if (ch === ')') {
      if (openStack.length === 0) continue;
      const openIdx = openStack.pop()!;
      const inner = src.slice(openIdx + 1, i);
      const tailMatch = /:(\s*)([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$/.exec(inner);
      if (!tailMatch) continue;
      const colonIdx = tailMatch.index;
      if (isBackslashEscaped(inner, colonIdx)) continue;

      const beforeColon = inner.slice(0, colonIdx);
      const wsAfterColon = tailMatch[1] || '';
      const weight = Number(tailMatch[2]);

      const isNumericRatioOrTime = /(?:^|[^A-Za-z0-9_])\d+(?:\.\d+)?\s*$/.test(beforeColon);
      const hasSpaceAfterColon = wsAfterColon.length > 0;
      const isOutOfSafeWeightRange = !Number.isFinite(weight) || weight < 0 || weight > 5;
      const hasEmptySubject = beforeColon.trim().length === 0;

      if (
        isNumericRatioOrTime ||
        hasSpaceAfterColon ||
        isOutOfSafeWeightRange ||
        hasEmptySubject
      ) {
        escapePositions.add(openIdx);
        escapePositions.add(i);
      }
    }
  }

  if (escapePositions.size === 0) return src;
  let out = '';
  for (let i = 0; i < src.length; i++) {
    out += escapePositions.has(i) ? `\\${src[i]}` : src[i];
  }
  return out;
}

export function formatHttpStatusErrorMessage(
  status: number,
  rawDetail?: string,
  contextLabel?: string
): string {
  const code = Number.isFinite(status) ? Math.trunc(status) : 0;
  let base: string;
  if (code <= 0) {
    base = '서버와 연결할 수 없습니다';
  } else if (code === 400) {
    base = '요청 형식이 올바르지 않습니다';
  } else if (code === 401) {
    base = '인증이 필요합니다. 토큰 또는 API 키를 확인해 주세요';
  } else if (code === 402) {
    base = '크레딧 또는 잔액이 부족합니다';
  } else if (code === 403) {
    base = '접근 권한이 없습니다. 토큰 또는 라이선스 동의를 확인해 주세요';
  } else if (code === 404) {
    base = '요청한 리소스를 찾을 수 없습니다';
  } else if (code === 405 || code === 501) {
    base = '서버가 해당 요청 방식을 지원하지 않습니다';
  } else if (code === 408 || code === 504) {
    base = '서버 응답 시간 초과가 발생했습니다';
  } else if (code === 409) {
    base = '서버가 다른 작업을 처리 중입니다. 잠시 후 다시 시도해 주세요';
  } else if (code === 429) {
    base = '요청이 너무 많습니다. 잠시 후 다시 시도해 주세요';
  } else if (code === 502 || code === 503) {
    base = '원격 서버가 일시적으로 응답하지 않습니다. 잠시 후 다시 시도해 주세요';
  } else if (code >= 500) {
    base = '서버 처리 중 오류가 발생했습니다';
  } else {
    base = '요청을 처리하지 못했습니다';
  }

  const prefix = contextLabel ? `${contextLabel}: ${base}` : base;
  const trimmed = String(rawDetail || '').trim();
  if (!trimmed || /^<!doctype|^<html|^HTTP\s+\d+\s*$/i.test(trimmed)) {
    return prefix;
  }
  const cleanDetail = trimmed
    .replace(/^HTTP\s+\d+\s*[:\-]?\s*/i, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 220);
  return cleanDetail ? `${prefix} (${cleanDetail})` : prefix;
}

export function createHttpStatusError(
  status: number,
  rawDetail?: string,
  contextLabel?: string
): Error & { httpStatus?: number } {
  const err = new Error(
    formatHttpStatusErrorMessage(status, rawDetail, contextLabel)
  ) as Error & { httpStatus?: number };
  if (Number.isFinite(status) && status > 0) {
    err.httpStatus = Math.trunc(status);
  }
  return err;
}

export function getErrorHttpStatus(err: unknown): number | undefined {
  const st = (err as { httpStatus?: unknown } | null)?.httpStatus;
  return typeof st === 'number' && Number.isFinite(st) ? st : undefined;
}

export const HTML_RESPONSE_ERROR_MESSAGE =
  '원격 서버가 올바른 응답 대신 웹 페이지를 반환했습니다. 서버 주소와 연결 상태를 확인해 주세요.';

export const INVALID_JSON_RESPONSE_ERROR_MESSAGE =
  '원격 서버 응답을 해석하지 못했습니다. 서버 주소와 연결 상태를 확인해 주세요.';

export function isLikelyHtmlResponse(
  contentType: string | null | undefined,
  bodyText: string
): boolean {
  const ct = String(contentType || '').toLowerCase();
  if (ct.includes('text/html') || ct.includes('application/xhtml+xml')) {
    return true;
  }
  return bodyText.trimStart().startsWith('<');
}

export async function parseSafeJsonResponse<T = unknown>(res: Response): Promise<T> {
  const contentType = res.headers.get('content-type') || '';
  const rawText = await res.text();
  if (isLikelyHtmlResponse(contentType, rawText)) {
    throw new Error(HTML_RESPONSE_ERROR_MESSAGE);
  }
  const trimmed = rawText.trim();
  if (!trimmed) {
    return {} as T;
  }
  try {
    return JSON.parse(rawText) as T;
  } catch {
    throw new Error(INVALID_JSON_RESPONSE_ERROR_MESSAGE);
  }
}

export function normalizeSdTaeDecodeMode(raw?: string): SdTaeDecodeMode {
  const clean = String(raw || '').trim().toLowerCase();
  return clean === 'fast_decode' ? 'fast_decode' : 'preview_only';
}

export const SD_HIRES_UPSCALERS: string[] = [
  'default',
  'latent',
  'esrgan',
  'realesrgan',
  'lanczos',
  'nearest',
  'bilinear',
];

export const SD_STEP_CACHE_MODES: string[] = [
  'default',
  'disabled',
  'easycache',
  'ucache',
  'dbcache',
  'taylorseer',
  'cache-dit',
  'spectrum',
];

export const SD_STEP_CACHE_SUPPORTED_MODES = new Set<string>([
  'disabled',
  'easycache',
  'ucache',
  'dbcache',
  'taylorseer',
  'cache-dit',
  'spectrum',
]);

export const SD_STEP_CACHE_LOW_STEP_LIMIT = 8;

export function normalizeSdStepCacheMode(raw?: string): string {
  const clean = String(raw || '').trim().toLowerCase();
  if (!clean || clean === 'default') return 'default';
  if (clean === 'cache_dit') return 'cache-dit';
  return SD_STEP_CACHE_SUPPORTED_MODES.has(clean) ? clean : 'default';
}

export function normalizeSdStepCacheConfig(
  raw?: Partial<SdStepCacheConfig> | null,
  fallback: SdStepCacheConfig = DEFAULT_SD_STUDIO_SETTINGS.stepCache
): SdStepCacheConfig {
  const merged: SdStepCacheConfig = {
    ...fallback,
    ...(raw || {}),
  };
  merged.mode = normalizeSdStepCacheMode(merged.mode);
  return merged;
}

function formatCacheOptionNumber(val: number): string {
  return String(Number(val.toFixed(6)));
}

function normalizeCachePercentRatio(raw: unknown): number | undefined {
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0) return undefined;
  if (raw <= 1) return raw;
  if (raw <= 100) return raw / 100;
  return undefined;
}

export function buildSdCppCacheOptionString(
  sc: SdStepCacheConfig,
  normalizedMode: string
): string | undefined {
  const mode = normalizeSdStepCacheMode(normalizedMode);
  if (mode === 'default' || mode === 'disabled') return undefined;
  const parts: string[] = [];

  if (mode === 'easycache' || mode === 'ucache') {
    if (typeof sc.reuseThreshold === 'number' && Number.isFinite(sc.reuseThreshold) && sc.reuseThreshold >= 0) {
      parts.push(`threshold=${formatCacheOptionNumber(sc.reuseThreshold)}`);
    }
    const rawStart = normalizeCachePercentRatio(sc.startPercent);
    const rawEnd = normalizeCachePercentRatio(sc.endPercent);
    const validStart = rawStart !== undefined && rawStart >= 0 && rawStart < 1 ? rawStart : undefined;
    const validEnd = rawEnd !== undefined && rawEnd > 0 && rawEnd <= 1 ? rawEnd : undefined;
    if (validStart !== undefined && validEnd !== undefined) {
      if (validStart < validEnd) {
        parts.push(`start=${formatCacheOptionNumber(validStart)}`);
        parts.push(`end=${formatCacheOptionNumber(validEnd)}`);
      }
    } else if (validStart !== undefined) {
      parts.push(`start=${formatCacheOptionNumber(validStart)}`);
    } else if (validEnd !== undefined) {
      parts.push(`end=${formatCacheOptionNumber(validEnd)}`);
    }
    if (typeof sc.errorDecayRate === 'number' && Number.isFinite(sc.errorDecayRate) && sc.errorDecayRate >= 0) {
      parts.push(`decay=${formatCacheOptionNumber(sc.errorDecayRate)}`);
    }
    if (
      typeof sc.relativeL1Threshold === 'number' &&
      Number.isFinite(sc.relativeL1Threshold) &&
      sc.relativeL1Threshold >= 0
    ) {
      parts.push(`relative=${formatCacheOptionNumber(sc.relativeL1Threshold)}`);
    }
  } else if (mode === 'dbcache' || mode === 'taylorseer' || mode === 'cache-dit') {
    if (typeof sc.fnComputeBlocks === 'number' && Number.isFinite(sc.fnComputeBlocks) && sc.fnComputeBlocks >= 0) {
      parts.push(`Fn=${Math.round(sc.fnComputeBlocks)}`);
    }
    if (typeof sc.bnComputeBlocks === 'number' && Number.isFinite(sc.bnComputeBlocks) && sc.bnComputeBlocks >= 0) {
      parts.push(`Bn=${Math.round(sc.bnComputeBlocks)}`);
    }
    if (
      typeof sc.residualDiffThreshold === 'number' &&
      Number.isFinite(sc.residualDiffThreshold) &&
      sc.residualDiffThreshold >= 0
    ) {
      parts.push(`threshold=${formatCacheOptionNumber(sc.residualDiffThreshold)}`);
    }
    if (typeof sc.maxWarmupSteps === 'number' && Number.isFinite(sc.maxWarmupSteps) && sc.maxWarmupSteps >= 0) {
      parts.push(`warmup=${Math.round(sc.maxWarmupSteps)}`);
    }
  } else if (mode === 'spectrum') {
    if (typeof sc.spectrumW === 'number' && Number.isFinite(sc.spectrumW)) {
      parts.push(`w=${formatCacheOptionNumber(sc.spectrumW)}`);
    }
    if (typeof sc.spectrumM === 'number' && Number.isFinite(sc.spectrumM) && sc.spectrumM >= 0) {
      parts.push(`m=${Math.round(sc.spectrumM)}`);
    }
    if (typeof sc.spectrumLam === 'number' && Number.isFinite(sc.spectrumLam)) {
      parts.push(`lam=${formatCacheOptionNumber(sc.spectrumLam)}`);
    }
    if (typeof sc.spectrumWindow === 'number' && Number.isFinite(sc.spectrumWindow) && sc.spectrumWindow >= 0) {
      parts.push(`window=${Math.round(sc.spectrumWindow)}`);
    }
    if (typeof sc.spectrumFlex === 'number' && Number.isFinite(sc.spectrumFlex)) {
      parts.push(`flex=${formatCacheOptionNumber(sc.spectrumFlex)}`);
    }
    if (typeof sc.maxWarmupSteps === 'number' && Number.isFinite(sc.maxWarmupSteps) && sc.maxWarmupSteps >= 0) {
      parts.push(`warmup=${Math.round(sc.maxWarmupSteps)}`);
    }
    const rawStop = normalizeCachePercentRatio(sc.spectrumStopPercent);
    if (rawStop !== undefined && rawStop > 0 && rawStop <= 1) {
      parts.push(`stop=${formatCacheOptionNumber(rawStop)}`);
    }
  }

  return parts.length > 0 ? parts.join(',') : undefined;
}

export interface ResolvedSdCppStepCache {
  cacheMode: string;
  cacheOption?: string;
  scmMask?: string;
  scmPolicyDynamic?: boolean;
}

export function resolveEffectiveSdStepCache(
  sc: SdStepCacheConfig | undefined,
  sampleSteps: number
): ResolvedSdCppStepCache | null {
  if (!sc) return null;
  const normalizedMode = normalizeSdStepCacheMode(sc.mode);
  if (normalizedMode === 'default' || !SD_STEP_CACHE_SUPPORTED_MODES.has(normalizedMode)) {
    return null;
  }
  const safeSteps = Number.isFinite(sampleSteps) ? Math.round(sampleSteps) : 20;
  if (
    normalizedMode !== 'disabled' &&
    safeSteps <= SD_STEP_CACHE_LOW_STEP_LIMIT &&
    sc.allowLowStepCache !== true
  ) {
    return null;
  }
  const result: ResolvedSdCppStepCache = { cacheMode: normalizedMode };
  if (normalizedMode !== 'disabled') {
    const cacheOption = buildSdCppCacheOptionString(sc, normalizedMode);
    if (cacheOption) result.cacheOption = cacheOption;
    if (sc.scmMask?.trim()) result.scmMask = sc.scmMask.trim();
    if (sc.scmPolicy === 'dynamic') result.scmPolicyDynamic = true;
    else if (sc.scmPolicy === 'static') result.scmPolicyDynamic = false;
  }
  return result;
}

export const SD_PULID_MODES: string[] = ['default', 'fidelity', 'extremely_style'];

export const DEFAULT_SD_STUDIO_SETTINGS: SdStudioSettings = {
  models: [],
  selectedModelId: '',
  autoUpscale: false,
  autoUpscaleScale: 2,
  showDiffusionProcess: true,
  previewStride: 2,
  sharedPaths: {
    modelsDir: '',
    vaeDir: '',
    lorasDir: '',
  },
  hiresFix: {
    enabled: 'default',
    upscaler: 'default',
    upscalerModel: '',
  },
  generationOptions: {
    seamlessH: 'default',
    seamlessV: 'default',
  },
  advancedSampling: {},
  slg: {},
  controlNet: {
    canny: 'default',
  },
  photoMaker: {
    normalizeInput: 'default',
  },
  pulid: {
    mode: 'default',
  },
  vaeTiling: {
    enabled: 'default',
  },
  stepCache: {
    mode: 'default',
  },
  sdPerModelSettings: {},
};

export interface SdArchOption<T extends string> {
  id: T;
  label: string;
  desc: string;
  canonicalTags: string[];
}

export const SD_DIT_ARCH_OPTIONS: SdArchOption<SdDitArch>[] = [
  { id: 'moss', label: 'MOSS Image', desc: 'MOSS-Image 계열', canonicalTags: ['moss-image'] },
  { id: 'anima_qwen', label: 'Anima / Qwen-Image', desc: 'Anima · Qwen-Image 계열', canonicalTags: ['anima-qwen'] },
  { id: 'flux', label: 'FLUX.1 / FLUX.2', desc: 'Black Forest Labs FLUX 계열', canonicalTags: ['flux'] },
  { id: 'sd3', label: 'SD3 / SD3.5', desc: 'Stability SD3 · SD3.5 계열', canonicalTags: ['sd3'] },
  { id: 'wan', label: 'Wan 2.1 / 2.2', desc: 'Alibaba Wan Diffusion 계열', canonicalTags: ['wan'] },
  { id: 'z_image', label: 'Z-Image', desc: 'Z-Image 경량 DiT 계열', canonicalTags: ['z-image'] },
  { id: 'other_dit', label: '기타 DiT', desc: '기타 Diffusion Transformer', canonicalTags: ['custom-dit'] },
];

export const SD_CHECKPOINT_ARCH_OPTIONS: SdArchOption<SdCheckpointArch>[] = [
  { id: 'sdxl', label: 'SDXL / Illustrious / Pony', desc: '1024px 기반 통합 체크포인트', canonicalTags: ['sdxl'] },
  { id: 'sd15', label: 'SD 1.5', desc: '512px 기반 경량 체크포인트', canonicalTags: ['sd15'] },
];

export const DEFAULT_SD_API_BODY_TEMPLATES: SdApiBodyTemplatePreset[] = [
  {
    id: 'sdapi-default',
    name: 'SDAPI 표준',
    templateJson: JSON.stringify(
      {
        prompt: '{{prompt}}',
        negative_prompt: '{{negative_prompt}}',
        width: '{{width}}',
        height: '{{height}}',
        steps: '{{steps}}',
        cfg_scale: '{{cfg_scale}}',
        seed: '{{seed}}',
        override_settings: {
          sd_model_checkpoint: '{{model}}',
        },
      },
      null,
      2
    ),
  },
  {
    id: 'openai-images',
    name: 'OpenAI Images 호환',
    templateJson: JSON.stringify(
      {
        model: '{{model}}',
        prompt: '{{prompt}}',
        size: '{{width}}x{{height}}',
        n: 1,
        response_format: 'b64_json',
      },
      null,
      2
    ),
  },
  {
    id: 'custom-json',
    name: '경량 커스텀 JSON',
    templateJson: JSON.stringify(
      {
        model: '{{model}}',
        prompt: '{{prompt}}',
        negative_prompt: '{{negative_prompt}}',
        width: '{{width}}',
        height: '{{height}}',
        steps: '{{steps}}',
        cfg_scale: '{{cfg_scale}}',
        seed: '{{seed}}',
      },
      null,
      2
    ),
  },
];

export function dedupeSdTags(tags: string[], excludeKeys: string[] = []): string[] {
  const excluded = new Set(
    excludeKeys.map((k) => k.trim().toLowerCase()).filter(Boolean)
  );
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of tags) {
    const trimmed = (raw || '').trim();
    if (!trimmed) continue;
    const key = trimmed.toLowerCase();
    if (excluded.has(key) || seen.has(key)) continue;
    seen.add(key);
    out.push(trimmed);
  }
  return out;
}

export type SdCandidateFile = {
  path: string;
  name: string;
  category?: string;
  displayName?: string;
};

export interface HubComponentAsset extends SdCandidateFile {
  displayName: string;
  sizeBytes: number;
  sourceCategory: 'vae' | 'encoder' | 'llm' | 'mmproj' | 'tokenizer';
  isolation: 'rona_vault' | 'kora_vault' | 'external';
}

export type SdEncoderVaeField =
  | 'vaePath'
  | 'taePath'
  | 'llmPath'
  | 'clipLPath'
  | 'clipGPath'
  | 't5xxlPath'
  | 'tokenizerPath'
  | 'llmVisionPath'
  | 'clipVisionPath';

export type SdComponentSlotField =
  | SdEncoderVaeField
  | 'controlNetPath'
  | 'ipAdapterPath'
  | 'photoMakerPath'
  | 'pulidPath'
  | 'motionModulePath';

function isMmprojLikeFileName(fileName: string): boolean {
  const lower = (fileName || '').toLowerCase();
  return (
    lower.endsWith('.gguf') &&
    (lower.includes('mmproj') ||
      lower.includes('vision-proj') ||
      lower.includes('vision_proj') ||
      lower.includes('visual-proj') ||
      lower.includes('visual_proj') ||
      lower.includes('projector'))
  );
}

function isImageDiffusionLikeGguf(fileName: string): boolean {
  const lower = (fileName || '').toLowerCase();
  if (!lower.endsWith('.gguf')) return false;
  return (
    lower.includes('moss-image') ||
    lower.includes('moss_image') ||
    lower.includes('flux') ||
    lower.includes('sdxl') ||
    lower.includes('sd3') ||
    lower.includes('illustrious') ||
    lower.includes('noobai') ||
    lower.includes('pony') ||
    lower.includes('animagine') ||
    lower.includes('chroma') ||
    lower.includes('z-image') ||
    lower.includes('z_image') ||
    lower.includes('qwen-image') ||
    lower.includes('qwen_image') ||
    lower.includes('anima') ||
    lower.includes('wan2') ||
    lower.includes('ltx') ||
    lower.includes('lumina') ||
    lower.includes('hidream')
  );
}

export function buildHubComponentCandidates(options: {
  vaultFiles?: SdVaultFileEntry[];
  localModels?: LocalModel[];
  llmVaultFiles?: Array<{ path: string; name: string; sizeBytes?: number }>;
  assetNameMap?: Record<string, string>;
  extraCandidates?: SdCandidateFile[];
}): HubComponentAsset[] {
  const out: HubComponentAsset[] = [];
  const seen = new Set<string>();
  const nameMap = options.assetNameMap || loadVaultAssetDisplayNames();
  const llmSizeByPath = new Map<string, number>();
  for (const lf of options.llmVaultFiles || []) {
    const clean = (lf.path || '').trim();
    if (clean) {
      llmSizeByPath.set(clean.replace(/\\/g, '/').toLowerCase(), lf.sizeBytes || 0);
    }
  }

  const pushAsset = (asset: HubComponentAsset) => {
    const cleanPath = (asset.path || '').trim();
    if (!cleanPath) return;
    const normKey = cleanPath.replace(/\\/g, '/').toLowerCase();
    if (seen.has(normKey)) return;
    seen.add(normKey);
    out.push({ ...asset, path: cleanPath });
  };

  for (const vf of options.vaultFiles || []) {
    if (!vf?.path || (vf.category !== 'vae' && vf.category !== 'encoders')) continue;
    const fileName = vf.name || vf.path.split(/[\\/]/).pop() || vf.path;
    const fallback = stripModelFileExtension(fileName);
    const displayName = getVaultAssetDisplayName(vf.path, fallback, nameMap);
    const lowerName = fileName.toLowerCase();
    const sourceCategory: HubComponentAsset['sourceCategory'] =
      vf.category === 'vae'
        ? 'vae'
        : lowerName.endsWith('.json')
          ? 'tokenizer'
          : isMmprojLikeFileName(fileName)
            ? 'mmproj'
            : 'encoder';
    pushAsset({
      path: vf.path,
      name: fileName,
      category: vf.category,
      displayName,
      sizeBytes: vf.sizeBytes || 0,
      sourceCategory,
      isolation: getVaultIsolationStatus(vf.path),
    });
  }

  for (const m of options.localModels || []) {
    const filePath = (m.filePath || '').trim();
    const fileName = (m.fileName || filePath.split(/[\\/]/).pop() || '').trim();
    if (!filePath || !fileName || isExcludedImageModelPath(filePath)) continue;
    if (!/\.(gguf|safetensors|sft|bin|pt|pth|ckpt)$/i.test(fileName)) continue;
    const isMmproj = m.category === 'encoder' || isMmprojLikeFileName(fileName);
    if (!isMmproj && isImageDiffusionLikeGguf(fileName)) continue;
    const normKey = filePath.replace(/\\/g, '/').toLowerCase();
    const displayName = (m.name || '').trim() || stripModelFileExtension(fileName);
    const sizeBytes =
      llmSizeByPath.get(normKey) ?? Math.max(0, Math.round((m.sizeMB || 0) * 1024 * 1024));
    pushAsset({
      path: filePath,
      name: fileName,
      category: isMmproj ? 'mmproj' : 'llm',
      displayName,
      sizeBytes,
      sourceCategory: isMmproj ? 'mmproj' : 'llm',
      isolation: getVaultIsolationStatus(filePath),
    });
  }

  for (const lf of options.llmVaultFiles || []) {
    const filePath = (lf.path || '').trim();
    const fileName = (lf.name || filePath.split(/[\\/]/).pop() || '').trim();
    if (!filePath || !fileName || isExcludedImageModelPath(filePath)) continue;
    if (!fileName.toLowerCase().endsWith('.gguf')) continue;
    const isMmproj = isMmprojLikeFileName(fileName);
    if (!isMmproj && isImageDiffusionLikeGguf(fileName)) continue;
    pushAsset({
      path: filePath,
      name: fileName,
      category: isMmproj ? 'mmproj' : 'llm',
      displayName: stripModelFileExtension(fileName),
      sizeBytes: lf.sizeBytes || 0,
      sourceCategory: isMmproj ? 'mmproj' : 'llm',
      isolation: getVaultIsolationStatus(filePath),
    });
  }

  for (const extra of options.extraCandidates || []) {
    const filePath = (extra.path || '').trim();
    const fileName = (extra.name || filePath.split(/[\\/]/).pop() || '').trim();
    if (!filePath || !fileName) continue;
    const cat = (extra.category || '').toLowerCase();
    if (cat === 'checkpoints' || cat === 'loras') continue;
    const lowerName = fileName.toLowerCase();
    const isMmproj = cat === 'mmproj' || isMmprojLikeFileName(fileName);
    const sourceCategory: HubComponentAsset['sourceCategory'] =
      cat === 'vae'
        ? 'vae'
        : lowerName.endsWith('.json')
          ? 'tokenizer'
          : isMmproj
            ? 'mmproj'
            : cat === 'llm'
              ? 'llm'
              : 'encoder';
    pushAsset({
      path: filePath,
      name: fileName,
      category: extra.category || (sourceCategory === 'vae' ? 'vae' : 'encoders'),
      displayName:
        extra.displayName ||
        getVaultAssetDisplayName(filePath, stripModelFileExtension(fileName), nameMap),
      sizeBytes: 0,
      sourceCategory,
      isolation: getVaultIsolationStatus(filePath),
    });
  }

  return out;
}

export function inferSdDitArchFromText(haystack: string): SdDitArch {
  const h = (haystack || '').toLowerCase();
  if (/\bmoss\b|moss[-_ ]?image/i.test(h)) return 'moss';
  if (/\banima\b|qwen[-_ ]?image/i.test(h)) return 'anima_qwen';
  if (/\bflux\b|\bchroma\b/i.test(h)) return 'flux';
  if (/\bsd\s*3(?:\.5)?\b/i.test(h)) return 'sd3';
  if (/\bwan(?:\s*2|\b)/i.test(h)) return 'wan';
  if (/\bz[-_ ]?image\b/i.test(h)) return 'z_image';
  return 'other_dit';
}

export function inferSdCheckpointArchFromText(haystack: string): SdCheckpointArch {
  const h = (haystack || '').toLowerCase();
  if (/\b(sd\s*1\.5|sd15|v1-5)\b/i.test(h)) return 'sd15';
  return 'sdxl';
}

export interface SdFamilyComponentSlot {
  field: SdEncoderVaeField;
  label: string;
  category: 'vae' | 'encoders';
  required: boolean;
  hint?: string;
}

export function getSdFamilyComponentSlots(
  family: SdDitArch | SdCheckpointArch | 'api'
): SdFamilyComponentSlot[] {
  switch (family) {
    case 'moss':
      return [
        { field: 'vaePath', label: 'VAE · FLUX.2', category: 'vae', required: true },
        { field: 'llmPath', label: 'LLM 텍스트 인코더 · Qwen3.5', category: 'encoders', required: true },
        { field: 'tokenizerPath', label: 'Tokenizer · tokenizer.json', category: 'encoders', required: true },
        { field: 'llmVisionPath', label: '비전 프로젝터', category: 'encoders', required: false },
      ];
    case 'anima_qwen':
      return [
        { field: 'vaePath', label: 'VAE · Qwen Image', category: 'vae', required: true },
        { field: 'llmPath', label: 'LLM 텍스트 인코더 · Qwen', category: 'encoders', required: true },
      ];
    case 'z_image':
      return [
        { field: 'vaePath', label: 'VAE · FLUX', category: 'vae', required: true },
        { field: 'llmPath', label: 'LLM 텍스트 인코더 · Qwen3 4B', category: 'encoders', required: true },
      ];
    case 'flux':
      return [
        { field: 'vaePath', label: 'VAE · ae / flux2_ae', category: 'vae', required: true },
        { field: 'llmPath', label: 'LLM · FLUX.2/3 Klein', category: 'encoders', required: false },
        { field: 'clipLPath', label: 'CLIP-L · FLUX.1', category: 'encoders', required: false },
        { field: 't5xxlPath', label: 'T5-XXL · FLUX.1', category: 'encoders', required: false },
      ];
    case 'sd3':
      return [
        { field: 'vaePath', label: '외부 VAE', category: 'vae', required: false },
        { field: 'clipLPath', label: 'CLIP-L', category: 'encoders', required: false },
        { field: 'clipGPath', label: 'CLIP-G', category: 'encoders', required: false },
        { field: 't5xxlPath', label: 'T5-XXL', category: 'encoders', required: false },
      ];
    case 'wan':
      return [
        { field: 'vaePath', label: 'VAE · Wan', category: 'vae', required: true },
        { field: 't5xxlPath', label: 'T5-XXL · UMT5', category: 'encoders', required: true },
        { field: 'clipVisionPath', label: 'CLIP Vision', category: 'encoders', required: false },
      ];
    case 'other_dit':
      return [
        { field: 'vaePath', label: 'VAE', category: 'vae', required: true },
        { field: 'llmPath', label: 'LLM 텍스트 인코더', category: 'encoders', required: false },
        { field: 'clipLPath', label: 'CLIP-L', category: 'encoders', required: false },
        { field: 't5xxlPath', label: 'T5-XXL', category: 'encoders', required: false },
      ];
    case 'sdxl':
    case 'sd15':
      return [
        { field: 'vaePath', label: '외부 VAE · 미지정 시 내장 사용', category: 'vae', required: false },
      ];
    case 'api':
    default:
      return [];
  }
}

export function getMissingRequiredSdComponents(model: Partial<SdModelConfig>): {
  missingVae: boolean;
  missingTextEncoder: boolean;
  missingTokenizer: boolean;
  missingLabels: string[];
} {
  const family = detectSdModelFamily(model);
  if (family === 'api' || family === 'sdxl' || family === 'sd15') {
    return { missingVae: false, missingTextEncoder: false, missingTokenizer: false, missingLabels: [] };
  }
  const hasCheckpointOnly =
    model.kind !== 'dit' &&
    Boolean(model.checkpointPath?.trim()) &&
    !model.diffusionModelPath?.trim();
  if (hasCheckpointOnly) {
    return { missingVae: false, missingTextEncoder: false, missingTokenizer: false, missingLabels: [] };
  }

  const extra = model.extraLoadArgs || '';
  const hasVae = Boolean(
    model.vaePath?.trim() ||
      model.taePath?.trim() ||
      /--(?:vae|tae|taesd)\b/i.test(extra)
  );
  const hasLlm = Boolean(model.llmPath?.trim() || /--llm\b/i.test(extra));
  const hasClipL = Boolean(model.clipLPath?.trim() || /--clip_l\b/i.test(extra));
  const hasT5 = Boolean(model.t5xxlPath?.trim() || /--t5xxl\b/i.test(extra));
  const hasTokenizer = Boolean(model.tokenizerPath?.trim() || /--tokenizer\b/i.test(extra));

  let missingVae = false;
  let missingTextEncoder = false;
  let missingTokenizer = false;
  const missingLabels: string[] = [];

  if (family === 'moss') {
    missingVae = !hasVae;
    missingTextEncoder = !hasLlm;
    missingTokenizer = !hasTokenizer;
    if (missingVae) missingLabels.push('VAE');
    if (missingTextEncoder) missingLabels.push('LLM 텍스트 인코더');
    if (missingTokenizer) missingLabels.push('Tokenizer');
  } else if (family === 'anima_qwen' || family === 'z_image') {
    missingVae = !hasVae;
    missingTextEncoder = !hasLlm;
    if (missingVae) missingLabels.push('VAE');
    if (missingTextEncoder) missingLabels.push('LLM 텍스트 인코더');
  } else if (family === 'flux') {
    missingVae = !hasVae;
    missingTextEncoder = !(hasLlm || (hasClipL && hasT5));
    if (missingVae) missingLabels.push('VAE');
    if (missingTextEncoder) missingLabels.push('CLIP-L + T5-XXL 또는 LLM 인코더');
  } else if (family === 'wan') {
    missingVae = !hasVae;
    missingTextEncoder = !hasT5;
    if (missingVae) missingLabels.push('VAE');
    if (missingTextEncoder) missingLabels.push('T5-XXL / UMT5 인코더');
  } else if (family === 'other_dit') {
    missingVae = !hasVae;
    if (missingVae) missingLabels.push('VAE');
  }

  return { missingVae, missingTextEncoder, missingTokenizer, missingLabels };
}

export function detectSdModelFamily(
  model: Partial<SdModelConfig>
): SdDitArch | SdCheckpointArch | 'api' {
  if (model.kind === 'api') return 'api';
  if (model.ditArch) return model.ditArch;
  if (model.checkpointArch) return model.checkpointArch;
  const hay = `${model.name || ''} ${model.diffusionModelPath || ''} ${model.checkpointPath || ''} ${(model.tags || []).join(' ')}`.toLowerCase();
  if (/\bmoss\b|moss-?image/i.test(hay)) return 'moss';
  if (/\banima\b|qwen-?image/i.test(hay)) return 'anima_qwen';
  if (/\bflux\b|\bchroma\b/i.test(hay)) return 'flux';
  if (/\bsd3(?:\.5)?\b/i.test(hay)) return 'sd3';
  if (/\bwan(?:\s*2|\b)/i.test(hay)) return 'wan';
  if (/\bz-?image\b/i.test(hay)) return 'z_image';
  if (
    model.kind === 'dit' ||
    (model.diffusionModelPath?.trim() && !model.checkpointPath?.trim())
  ) {
    return 'other_dit';
  }
  if (/\b(sdxl|illustrious|pony|noobai)\b/i.test(hay)) return 'sdxl';
  if (/\b(sd15|sd\s*1\.5|v1-5)\b/i.test(hay)) return 'sd15';
  return 'sdxl';
}

type SdModelFamilyHintWithVision = {
  vae: RegExp[];
  tae?: RegExp[];
  clipL?: RegExp[];
  clipG?: RegExp[];
  t5xxl?: RegExp[];
  llm?: RegExp[];
  llmVision?: RegExp[];
  clipVision?: RegExp[];
  tokenizer?: RegExp[];
  foreign: RegExp;
};

const TAE_FILENAME_RE = /(?:^|[\\/._-])(taesd|taef\d|taew\d|taeqi\d|tae(?:[._-]|$)|tiny[-_ .]?klein)/i;

const FAMILY_HINTS: Record<
  SdDitArch | SdCheckpointArch,
  SdModelFamilyHintWithVision
> = {
  moss: {
    vae: [/flux[-_ .]?2[-_ .]?(ae|vae)/i, /moss.*vae/i, /(^|[/_-])ae\.(safetensors|sft|gguf)$/i, /flux.*(ae|vae)/i],
    tae: [/tiny[-_ .]?klein[-_ .]?3/i, /taef[-_ .]?2/i, /taef[-_ .]?1/i],
    llm: [/qwen[-_ .]?3[._-]?5.*\.gguf$/i, /qwen[-_ .]?3[._-]?5/i, /moss.*llm/i, /qwen.*(9b|4b|7b|8b|3b|vl|instruct).*\.gguf$/i, /qwen.*\.gguf$/i],
    tokenizer: [/tokenizer.*qwen.*3[._-]?5.*\.json$/i, /qwen.*3[._-]?5.*tokenizer.*\.json$/i, /moss.*tokenizer.*\.json$/i, /tokenizer.*\.json$/i, /\.json$/i],
    llmVision: [/mmproj.*qwen.*3[._-]?5/i, /qwen.*3[._-]?5.*mmproj/i, /mmproj.*qwen/i, /qwen.*mmproj/i, /moss.*vision/i],
    foreign: /\b(t5xxl|sd3|wan|umt5|sd15|sdxl|clip_g|z-?image)\b/i,
  },
  anima_qwen: {
    vae: [/qwen[-_ .]?image[-_ .]?vae/i, /qwen.*vae/i, /anima.*vae/i, /wan.*vae/i],
    tae: [/taeqi[-_ .]?2[._-]?1/i, /taew[-_ .]?2[._-]?1/i],
    llm: [/qwen[-_ .]?3[-_ .]?0?\.?6b/i, /qwen[-_ .]?2\.?5[-_ .]?vl/i, /qwen[-_ .]?3(?![._-]?5)/i, /qwen.*(0\.?6b|2\.5|vl|base|instruct)/i, /qwen.*\.(gguf|safetensors)$/i],
    foreign: /\b(flux|sd3|sd15|sdxl|clip_g|t5xxl)\b/i,
  },
  flux: {
    vae: [/flux[-_ .]?2[-_ .]?(ae|vae)/i, /(^|[/_-])ae\.(safetensors|sft|gguf)$/i, /flux[-_ .]?1?[-_ .]?(ae|vae)/i],
    tae: [/tiny[-_ .]?klein[-_ .]?3/i, /taef[-_ .]?2/i, /taef[-_ .]?1/i],
    clipL: [/clip[-_]?l/i],
    t5xxl: [/t5xxl/i, /t5-v1_1-xxl/i, /t5.*\.gguf/i],
    llm: [/qwen[-_ .]?3(?![._-]?5)/i, /qwen.*(4b|8b|vl)/i, /mistral/i],
    foreign: /\b(sd3|sd15|sdxl|wan|umt5|moss)\b/i,
  },
  sd3: {
    vae: [/sd3.*vae/i, /diffusion_pytorch_model.*sd3/i],
    tae: [/taesd[-_ .]?3/i],
    clipL: [/clip[-_]?l/i],
    clipG: [/clip[-_]?g/i],
    t5xxl: [/t5xxl/i, /t5-v1_1-xxl/i],
    foreign: /\b(flux|wan|umt5|moss|qwen|sd15|sdxl)\b/i,
  },
  wan: {
    vae: [/wan.*vae/i, /wan_2\.1_vae/i, /wan2\.2.*vae/i],
    tae: [/taew[-_ .]?2[._-]?1/i, /taeqi[-_ .]?2[._-]?1/i],
    t5xxl: [/umt5/i, /t5xxl/i, /wan.*t5/i],
    clipVision: [/clip_vision/i, /wan.*clip/i],
    foreign: /\b(flux|sd3|sd15|sdxl|moss|qwen)\b/i,
  },
  z_image: {
    vae: [/z-?image.*vae/i, /(^|[/_-])ae\.(safetensors|sft|gguf)$/i, /flux.*(ae|vae)/i],
    llm: [/qwen.*3.*4b/i, /qwen.*\.(gguf|safetensors)$/i],
    foreign: /\b(sd3|wan|umt5|sd15|sdxl)\b/i,
  },
  other_dit: {
    vae: [/vae/i, /ae\.safetensors/i],
    clipL: [/clip[-_]?l/i],
    t5xxl: [/t5xxl/i, /umt5/i],
    llm: [/qwen/i, /gemma/i, /llm/i],
    foreign: /^$/,
  },
  sdxl: {
    vae: [/sdxl.*vae/i, /sdxl_vae/i, /vae-ft/i, /fix_fp16/i],
    tae: [/taesdxl/i],
    foreign: /\b(flux|wan|umt5|t5xxl|sd3|moss|qwen|sd15)\b/i,
  },
  sd15: {
    vae: [/vae-ft-mse/i, /sd15.*vae/i, /kl-f8-anime/i],
    tae: [/taesd(?!xl|3)/i],
    foreign: /\b(flux|wan|umt5|t5xxl|sd3|moss|qwen|sdxl)\b/i,
  },
};

function isCandidateEligibleForField(
  field: SdEncoderVaeField,
  f: SdCandidateFile
): boolean {
  const lowerName = (f.name || '').toLowerCase();
  const cat = (f.category || '').toLowerCase();
  if (cat === 'checkpoints' || cat === 'loras') return false;
  if (/\.(litertlm|task|tflite|onnx)$/i.test(lowerName)) return false;

  if (field === 'tokenizerPath') {
    return lowerName.endsWith('.json');
  }
  if (lowerName.endsWith('.json')) return false;

  if (field === 'vaePath') {
    if (cat === 'llm' || cat === 'mmproj' || isMmprojLikeFileName(lowerName)) return false;
    if (/(clip[-_]?[lg]|t5xxl|umt5|tokenizer)/i.test(lowerName)) return false;
    if (TAE_FILENAME_RE.test(lowerName)) return false;
    return true;
  }
  if (field === 'taePath') {
    if (cat === 'llm' || cat === 'mmproj' || isMmprojLikeFileName(lowerName)) return false;
    if (/(clip[-_]?[lg]|t5xxl|umt5|tokenizer)/i.test(lowerName)) return false;
    return TAE_FILENAME_RE.test(lowerName);
  }
  if (field === 'llmVisionPath') {
    if (cat === 'vae') return false;
    return cat === 'mmproj' || isMmprojLikeFileName(lowerName) || /vision|projector/i.test(lowerName);
  }
  if (field === 'llmPath') {
    if (cat === 'vae' || cat === 'mmproj' || isMmprojLikeFileName(lowerName)) return false;
    if (/\bvae\b/i.test(lowerName)) return false;
    return true;
  }
  if (field === 'clipVisionPath') {
    return cat !== 'vae';
  }
  if (cat === 'vae' || cat === 'mmproj' || isMmprojLikeFileName(lowerName)) return false;
  return true;
}

function findMatchingCandidate(
  field: SdEncoderVaeField,
  files: SdCandidateFile[],
  patterns: RegExp[] | undefined,
  preferredCategories: string[],
  foreign?: RegExp
): string {
  if (!patterns || patterns.length === 0 || files.length === 0) return '';
  const fieldEligible = files.filter((f) => isCandidateEligibleForField(field, f));
  if (fieldEligible.length === 0) return '';
  const eligible =
    foreign && foreign.source !== '^$'
      ? fieldEligible.filter(
          (f) => !foreign.test(f.name) && !(f.displayName && foreign.test(f.displayName))
        )
      : fieldEligible;
  const prioritized = [
    ...eligible.filter((f) => !f.category || preferredCategories.includes(f.category)),
    ...eligible.filter((f) => f.category && !preferredCategories.includes(f.category)),
  ];
  for (const re of patterns) {
    const hit = prioritized.find(
      (f) =>
        re.test(f.name) ||
        re.test(f.path) ||
        Boolean(f.displayName && re.test(f.displayName))
    );
    if (hit) return hit.path;
  }
  return '';
}

function findReusableFamilyFieldFromModels(
  field: SdEncoderVaeField,
  family: SdDitArch | SdCheckpointArch,
  currentId: string | undefined,
  existingModels: SdModelConfig[] | undefined,
  candidateFiles: SdCandidateFile[]
): string {
  if (!existingModels || existingModels.length === 0) return '';
  const candidateSet = new Set(
    candidateFiles.map((f) => f.path.replace(/\\/g, '/').toLowerCase())
  );
  for (const other of existingModels) {
    if (currentId && other.id === currentId) continue;
    if (detectSdModelFamily(other) !== family) continue;
    const rawVal = (other[field] || '').trim();
    if (!rawVal) continue;
    if (candidateFiles.length > 0 && getVaultIsolationStatus(rawVal) !== 'external') {
      const norm = rawVal.replace(/\\/g, '/').toLowerCase();
      if (!candidateSet.has(norm)) continue;
    }
    return rawVal;
  }
  return '';
}

export function autoPairFamilyEncodersAndVae(
  model: Partial<SdModelConfig>,
  candidateFiles: SdCandidateFile[],
  options?: { replaceExisting?: boolean; existingModels?: SdModelConfig[] }
): Partial<SdModelConfig> {
  if (model.kind === 'api') return model;
  const family = detectSdModelFamily(model);
  if (family === 'api') return model;
  const hints = FAMILY_HINTS[family];
  const replace = Boolean(options?.replaceExisting);
  const fluxHaystack = `${model.name || ''} ${model.diffusionModelPath || ''} ${(model.tags || []).join(' ')}`;
  const isFlux2OrKlein = family === 'flux' && /flux[-_ .]?2|klein/i.test(fluxHaystack);
  const isKleinModel = /klein/i.test(fluxHaystack);
  const isFlux1Model = family === 'flux' && !isFlux2OrKlein && /flux[-_ .]?1\b|schnell/i.test(fluxHaystack);
  const isQwenImage21 = /qwen[-_ .]?image[-_ .]?2[._-]?1|qwen[-_ .]?image/i.test(fluxHaystack);

  let effectiveTaePatterns = hints.tae;
  if (family === 'anima_qwen') {
    effectiveTaePatterns = [/taeqi[-_ .]?2[._-]?1/i, /taew[-_ .]?2[._-]?1/i];
  } else if (family === 'wan') {
    effectiveTaePatterns = isQwenImage21
      ? [/taeqi[-_ .]?2[._-]?1/i, /taew[-_ .]?2[._-]?1/i]
      : [/taew[-_ .]?2[._-]?1/i, /taeqi[-_ .]?2[._-]?1/i];
  } else if (family === 'flux' || family === 'moss') {
    if (isKleinModel) {
      effectiveTaePatterns = [/tiny[-_ .]?klein[-_ .]?3/i, /taef[-_ .]?2/i, /taef[-_ .]?1/i];
    } else if (isFlux1Model) {
      effectiveTaePatterns = [/taef[-_ .]?1/i, /taef[-_ .]?2/i];
    } else {
      effectiveTaePatterns = [/taef[-_ .]?2/i, /tiny[-_ .]?klein[-_ .]?3/i, /taef[-_ .]?1/i];
    }
  }

  const next: Partial<SdModelConfig> = { ...model };
  const assignField = (
    key: SdEncoderVaeField,
    patterns: RegExp[] | undefined,
    cats: string[]
  ) => {
    const current = (next[key] || '').trim();
    if (current && !replace) {
      return;
    }
    if (patterns && patterns.length > 0 && key !== 'taePath') {
      const reused = findReusableFamilyFieldFromModels(
        key,
        family,
        model.id,
        options?.existingModels,
        candidateFiles
      );
      if (reused) {
        next[key] = reused;
        return;
      }
    }
    const matched = findMatchingCandidate(key, candidateFiles, patterns, cats, hints.foreign);
    if (matched) {
      next[key] = matched;
    } else if (replace && !patterns) {
      next[key] = undefined;
    }
  };

  assignField('vaePath', hints.vae, ['vae', 'encoders']);
  assignField('taePath', effectiveTaePatterns, ['vae', 'encoders']);
  assignField(
    'clipLPath',
    family === 'flux' && isFlux2OrKlein ? undefined : hints.clipL,
    ['encoders']
  );
  assignField('clipGPath', hints.clipG, ['encoders']);
  assignField(
    't5xxlPath',
    family === 'flux' && isFlux2OrKlein ? undefined : hints.t5xxl,
    ['encoders']
  );
  assignField(
    'llmPath',
    family === 'flux' && !isFlux2OrKlein ? undefined : hints.llm,
    ['encoders', 'llm']
  );
  assignField('tokenizerPath', hints.tokenizer, ['encoders']);
  assignField('llmVisionPath', hints.llmVision, ['encoders', 'mmproj']);
  assignField('clipVisionPath', hints.clipVision, ['encoders', 'mmproj']);

  return next;
}

const SD_COMPONENT_AUTO_PAIR_FIELDS: SdEncoderVaeField[] = [
  'vaePath',
  'taePath',
  'llmPath',
  'clipLPath',
  'clipGPath',
  't5xxlPath',
  'tokenizerPath',
  'llmVisionPath',
  'clipVisionPath',
];

export function getAutoPairedComponentFields(
  before: Partial<SdModelConfig>,
  after: Partial<SdModelConfig>
): SdEncoderVaeField[] {
  return SD_COMPONENT_AUTO_PAIR_FIELDS.filter(
    (field) => !(before[field] || '').trim() && Boolean((after[field] || '').trim())
  );
}

export interface SortedHubSlotAsset extends HubComponentAsset {
  recommended: boolean;
}

export function getSortedHubAssetsForSlot(
  field: SdComponentSlotField,
  assets: HubComponentAsset[],
  family: SdDitArch | SdCheckpointArch | 'api'
): SortedHubSlotAsset[] {
  const familyHints = family !== 'api' ? FAMILY_HINTS[family] : undefined;

  const matchesPatterns = (asset: HubComponentAsset, patterns?: RegExp[]): boolean => {
    if (!patterns || patterns.length === 0) return false;
    return patterns.some(
      (re) => re.test(asset.name) || re.test(asset.displayName) || re.test(asset.path)
    );
  };

  const isForeign = (asset: HubComponentAsset): boolean => {
    if (!familyHints || familyHints.foreign.source === '^$') return false;
    return (
      familyHints.foreign.test(asset.name) ||
      familyHints.foreign.test(asset.displayName)
    );
  };

  const filtered = assets.filter((asset) => {
    const lowerName = asset.name.toLowerCase();
    if (field === 'tokenizerPath') {
      return lowerName.endsWith('.json') || asset.sourceCategory === 'tokenizer';
    }
    if (lowerName.endsWith('.json') || asset.sourceCategory === 'tokenizer') {
      return false;
    }
    if (field === 'vaePath' || field === 'taePath') {
      return asset.sourceCategory !== 'llm' && asset.sourceCategory !== 'mmproj';
    }
    if (field === 'llmPath') {
      return asset.sourceCategory !== 'vae' && asset.sourceCategory !== 'mmproj';
    }
    if (field === 'llmVisionPath') {
      return asset.sourceCategory !== 'vae';
    }
    return asset.sourceCategory !== 'vae';
  });

  const scoreAsset = (asset: HubComponentAsset): { tier: number; recommended: boolean } => {
    const lower = `${asset.name} ${asset.displayName}`.toLowerCase();
    const foreign = isForeign(asset);

    if (field === 'tokenizerPath') {
      const hit = !foreign && matchesPatterns(asset, familyHints?.tokenizer);
      if (hit) return { tier: 0, recommended: true };
      return { tier: /tokenizer/i.test(lower) ? 1 : 2, recommended: false };
    }
    if (field === 'vaePath') {
      const hit = !foreign && matchesPatterns(asset, familyHints?.vae);
      if (hit) return { tier: 0, recommended: true };
      if (asset.sourceCategory === 'vae') return { tier: 1, recommended: false };
      return { tier: 2, recommended: false };
    }
    if (field === 'taePath') {
      const hit = !foreign && matchesPatterns(asset, familyHints?.tae);
      if (hit) return { tier: 0, recommended: true };
      if (TAE_FILENAME_RE.test(lower)) return { tier: 1, recommended: true };
      if (asset.sourceCategory === 'vae') return { tier: 2, recommended: false };
      return { tier: 3, recommended: false };
    }
    if (field === 'llmPath') {
      const hit = !foreign && matchesPatterns(asset, familyHints?.llm);
      if (hit) return { tier: 0, recommended: true };
      const isClipOrT5 = /(clip[-_]?[lg]|t5xxl|umt5)/i.test(lower);
      if (asset.sourceCategory === 'encoder' && !isClipOrT5) {
        return { tier: 1, recommended: false };
      }
      if (asset.sourceCategory === 'llm') return { tier: 2, recommended: false };
      return { tier: 3, recommended: false };
    }
    if (field === 'llmVisionPath') {
      const hit = !foreign && matchesPatterns(asset, familyHints?.llmVision);
      if (hit) return { tier: 0, recommended: true };
      if (asset.sourceCategory === 'mmproj') return { tier: 1, recommended: false };
      if (/vision|projector|siglip/i.test(lower)) return { tier: 2, recommended: false };
      return { tier: 3, recommended: false };
    }
    if (field === 'clipLPath') {
      if (!foreign && matchesPatterns(asset, familyHints?.clipL)) {
        return { tier: 0, recommended: true };
      }
      if (/clip[-_]?l/i.test(lower)) return { tier: 1, recommended: true };
      return { tier: asset.sourceCategory === 'encoder' ? 2 : 3, recommended: false };
    }
    if (field === 'clipGPath') {
      if (!foreign && matchesPatterns(asset, familyHints?.clipG)) {
        return { tier: 0, recommended: true };
      }
      if (/clip[-_]?g/i.test(lower)) return { tier: 1, recommended: true };
      return { tier: asset.sourceCategory === 'encoder' ? 2 : 3, recommended: false };
    }
    if (field === 't5xxlPath') {
      if (!foreign && matchesPatterns(asset, familyHints?.t5xxl)) {
        return { tier: 0, recommended: true };
      }
      if (/umt5|t5xxl|t5-v1_1/i.test(lower)) return { tier: 1, recommended: true };
      return { tier: asset.sourceCategory === 'encoder' ? 2 : 3, recommended: false };
    }
    if (field === 'clipVisionPath') {
      if (!foreign && matchesPatterns(asset, familyHints?.clipVision)) {
        return { tier: 0, recommended: true };
      }
      if (/clip[-_]?vision|siglip/i.test(lower)) return { tier: 1, recommended: true };
      if (asset.sourceCategory === 'mmproj') return { tier: 2, recommended: false };
      return { tier: 3, recommended: false };
    }

    const adapterRe =
      field === 'controlNetPath'
        ? /control|canny|depth|pose|openpose/i
        : field === 'ipAdapterPath'
          ? /ip[-_]?adapter|ipadapter/i
          : field === 'photoMakerPath'
            ? /photomaker/i
            : field === 'pulidPath'
              ? /pulid/i
              : /motion|animatediff/i;
    if (adapterRe.test(lower)) return { tier: 0, recommended: true };
    return { tier: asset.sourceCategory === 'encoder' ? 1 : 2, recommended: false };
  };

  return filtered
    .map((asset) => {
      const scored = scoreAsset(asset);
      return { asset, ...scored };
    })
    .sort((a, b) => {
      if (a.tier !== b.tier) return a.tier - b.tier;
      return a.asset.displayName.localeCompare(b.asset.displayName, 'ko');
    })
    .map((entry) => ({
      ...entry.asset,
      recommended: entry.recommended,
    }));
}

const AUTO_MANAGED_TAG_KEYS = new Set<string>([
  'downloaded',
  'cloud',
  'cpu',
  'gpu',
  'npu',
  'dit',
  'checkpoint',
  'api',
  'moss-image',
  'anima-qwen',
  'qwen-image',
  'anima',
  'flux',
  'sd3',
  'wan',
  'z-image',
  'sdxl',
  'sd15',
  'custom-dit',
  'gguf',
  'safetensors',
  'safetensor',
  'ckpt',
  'base',
  'sft',
]);

function resolveSdModelFamilyDisplayTag(model: Partial<SdModelConfig>): string {
  const family = detectSdModelFamily(model);
  if (family === 'api') return '';
  if (family === 'moss') return 'moss-image';
  if (family === 'anima_qwen') {
    const hay = `${model.name || ''} ${model.diffusionModelPath || ''}`.toLowerCase();
    return /\banima\b/i.test(hay) ? 'anima' : 'qwen-image';
  }
  if (family === 'flux') return 'flux';
  if (family === 'sd3') return 'sd3';
  if (family === 'wan') return 'wan';
  if (family === 'z_image') return 'z-image';
  if (family === 'sdxl') return 'sdxl';
  if (family === 'sd15') return 'sd15';
  return '';
}

function resolveSdModelAcceleratorTag(
  model: Partial<SdModelConfig>,
  activeSdBackend?: string
): { runtimeTag: 'gpu' | 'cpu' | 'npu'; displayTag: 'GPU' | 'CPU' | 'NPU' } {
  const backendRaw = (model.backend || '').trim().toLowerCase();
  const devicesRaw = (model.devices || '').trim().toLowerCase();
  const combined = `${backendRaw} ${devicesRaw}`.trim();

  if (backendRaw === 'npu' || /\b(npu|qnn|hexagon|nnapi)\b/i.test(combined)) {
    return { runtimeTag: 'npu', displayTag: 'NPU' };
  }
  if (backendRaw === 'cpu' || /\bcpu\b/i.test(combined)) {
    return { runtimeTag: 'cpu', displayTag: 'CPU' };
  }
  if (
    backendRaw === 'vulkan' ||
    backendRaw === 'cuda' ||
    backendRaw === 'opencl' ||
    /\b(cuda|vulkan|gpu|opencl|metal|rocm)\b/i.test(combined)
  ) {
    return { runtimeTag: 'gpu', displayTag: 'GPU' };
  }

  const active = (activeSdBackend || '').trim().toLowerCase();
  if (active) {
    if (/\bnpu\b/i.test(active)) return { runtimeTag: 'npu', displayTag: 'NPU' };
    if (/\bcpu\b/i.test(active) && !/vulkan|gpu|cuda/i.test(active)) {
      return { runtimeTag: 'cpu', displayTag: 'CPU' };
    }
  }
  return { runtimeTag: 'gpu', displayTag: 'GPU' };
}

export function classifyAndTagSdModel(
  model: SdModelConfig,
  options?: { activeSdBackend?: string }
): SdModelConfig {
  const isApi = model.kind === 'api';
  const isDit =
    !isApi &&
    isDitModelCandidate({
      kind: model.kind,
      name: model.name,
      diffusionModelPath: model.diffusionModelPath,
      checkpointPath: model.checkpointPath,
      tags: model.tags,
    });
  const kind: SdModelKind = isApi ? 'api' : isDit ? 'dit' : 'checkpoint';
  const weightType = model.weightType?.trim()
    ? normalizeSdWeightType(model.weightType)
    : kind === 'dit'
      ? 'q4_0'
      : 'default';

  const familyTag = resolveSdModelFamilyDisplayTag({ ...model, kind });
  const variantTag = isApi ? '' : resolveSdModelVariantTag(model) || '';
  const kindTag = kind === 'dit' ? 'DiT' : kind === 'api' ? 'API' : 'Checkpoint';
  const storageTag = isApi ? 'Cloud' : 'downloaded';
  const accel = isApi
    ? null
    : resolveSdModelAcceleratorTag(model, options?.activeSdBackend);

  const primaryPath = (model.diffusionModelPath || model.checkpointPath || '').trim().toLowerCase();
  const formatTag = isApi
    ? ''
    : primaryPath.endsWith('.gguf')
      ? 'gguf'
      : /\.(safetensors|sft)$/i.test(primaryPath)
        ? 'safetensors'
        : primaryPath.endsWith('.ckpt')
          ? 'ckpt'
          : '';
  const weightTag = !isApi && weightType && weightType !== 'default' ? weightType : '';

  const preservedUserTags = (model.tags || []).filter((t) => {
    const key = t.trim().toLowerCase();
    return Boolean(key) && !AUTO_MANAGED_TAG_KEYS.has(key);
  });

  const autoTags = [
    familyTag,
    variantTag,
    kindTag,
    storageTag,
    accel?.displayTag || '',
    weightTag,
    formatTag,
    ...preservedUserTags,
  ];
  const tags = dedupeSdTags(autoTags);

  const runtimeTags: SdModelRuntimeTag[] = isApi
    ? ['cloud']
    : ['downloaded', ...(accel ? [accel.runtimeTag] : [])];

  return {
    ...model,
    kind,
    weightType,
    tags,
    runtimeTags,
    downloaded: !isApi,
  };
}

export function getSdModelDisplayBadges(
  model: SdModelConfig,
  options?: { activeSdBackend?: string }
): string[] {
  return classifyAndTagSdModel(model, options).tags;
}

export function applyModelSwitchCleanSet(
  targetModel: SdModelConfig,
  candidateFiles: SdCandidateFile[],
  existingModels?: SdModelConfig[]
): SdModelConfig {
  if (targetModel.kind === 'api') {
    return classifyAndTagSdModel(targetModel);
  }
  const paired = autoPairFamilyEncodersAndVae(targetModel, candidateFiles, {
    replaceExisting: false,
    existingModels,
  });
  return classifyAndTagSdModel({
    ...targetModel,
    ...paired,
  });
}

export function resolveSdStudioSettings(raw?: Partial<SdStudioSettings>): SdStudioSettings {
  const models: SdModelConfig[] = Array.isArray(raw?.models)
    ? raw!.models.map((m) => classifyAndTagSdModel(m))
    : [];
  const apiBodyTemplatePresets =
    Array.isArray(raw?.apiBodyTemplatePresets) && raw!.apiBodyTemplatePresets.length > 0
      ? raw!.apiBodyTemplatePresets
      : DEFAULT_SD_API_BODY_TEMPLATES;
  return {
    models,
    selectedModelId: typeof raw?.selectedModelId === 'string' ? raw.selectedModelId : '',
    apiBodyTemplatePresets,
    autoUpscale: Boolean(raw?.autoUpscale),
    autoUpscaleScale:
      typeof raw?.autoUpscaleScale === 'number' && raw.autoUpscaleScale > 1
        ? raw.autoUpscaleScale
        : 2,
    showDiffusionProcess: raw?.showDiffusionProcess ?? true,
    previewStride:
      typeof raw?.previewStride === 'number' && raw.previewStride >= 1
        ? Math.round(raw.previewStride)
        : 2,
    sharedPaths: {
      modelsDir: raw?.sharedPaths?.modelsDir || '',
      vaeDir: raw?.sharedPaths?.vaeDir || '',
      lorasDir: raw?.sharedPaths?.lorasDir || '',
    },
    hiresFix: {
      ...DEFAULT_SD_STUDIO_SETTINGS.hiresFix,
      ...(raw?.hiresFix || {}),
    },
    generationOptions: {
      ...DEFAULT_SD_STUDIO_SETTINGS.generationOptions,
      ...(raw?.generationOptions || {}),
    },
    advancedSampling: {
      ...(raw?.advancedSampling || {}),
    },
    slg: {
      ...(raw?.slg || {}),
    },
    controlNet: {
      ...DEFAULT_SD_STUDIO_SETTINGS.controlNet,
      ...(raw?.controlNet || {}),
    },
    photoMaker: {
      ...DEFAULT_SD_STUDIO_SETTINGS.photoMaker,
      ...(raw?.photoMaker || {}),
    },
    pulid: {
      ...DEFAULT_SD_STUDIO_SETTINGS.pulid,
      ...(raw?.pulid || {}),
    },
    vaeTiling: {
      ...DEFAULT_SD_STUDIO_SETTINGS.vaeTiling,
      ...(raw?.vaeTiling || {}),
    },
    stepCache: normalizeSdStepCacheConfig(raw?.stepCache, DEFAULT_SD_STUDIO_SETTINGS.stepCache),
    sdPerModelSettings:
      raw?.sdPerModelSettings && typeof raw.sdPerModelSettings === 'object'
        ? { ...raw.sdPerModelSettings }
        : {},
  };
}

const DIT_MODEL_NAME_RE =
  /(?:^|[^a-z0-9])(dit|flux|moss(?:\s*image)?|qwen(?:\s*image)?|z[\s_-]*image|chroma|wan|ltx|lumina|hidream|anima|sd\s*3(?:\s*\.?\s*5)?)(?:[^a-z]|$)/i;

export function normalizeModelIdentifierText(raw: string): string {
  return String(raw || '')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/[_\-./\\]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function matchesDitModelName(text: string): boolean {
  const norm = normalizeModelIdentifierText(text);
  if (!norm) return false;
  return DIT_MODEL_NAME_RE.test(norm);
}

export function isDitModelCandidate(input: {
  kind?: SdModelKind;
  name?: string;
  baseModel?: string;
  diffusionModelPath?: string;
  checkpointPath?: string;
  tags?: string[];
}): boolean {
  if (input.kind === 'dit') return true;
  if (input.diffusionModelPath?.trim() && !input.checkpointPath?.trim()) return true;
  if (Array.isArray(input.tags) && input.tags.some((t) => t.trim().toLowerCase() === 'dit')) {
    return true;
  }
  const haystack = `${input.baseModel || ''} ${input.name || ''} ${input.diffusionModelPath || ''} ${input.checkpointPath || ''}`;
  return matchesDitModelName(haystack);
}

export function createSdModelConfig(
  input: Partial<SdModelConfig> & { name: string }
): SdModelConfig {
  const cleanName = input.name.trim() || 'Untitled SD Model';
  const rawTags = [...(input.tags || [])];
  const isDit =
    input.kind !== 'api' &&
    isDitModelCandidate({
      kind: input.kind,
      name: cleanName,
      diffusionModelPath: input.diffusionModelPath,
      checkpointPath: input.checkpointPath,
      tags: rawTags,
    });
  const kind: SdModelKind = input.kind || (isDit ? 'dit' : 'checkpoint');

  let weightType = input.weightType?.trim() ? normalizeSdWeightType(input.weightType) : undefined;
  if (kind === 'dit' && (!weightType || weightType === 'default')) {
    weightType = 'q4_0';
  }
  if (kind === 'dit') {
    rawTags.push('dit');
    if (weightType === 'q4_0') {
      rawTags.push('q4_0');
    }
    const archMeta = SD_DIT_ARCH_OPTIONS.find((opt) => opt.id === input.ditArch);
    if (archMeta) {
      rawTags.push(...archMeta.canonicalTags);
    }
  } else if (kind === 'checkpoint') {
    const ckptMeta = SD_CHECKPOINT_ARCH_OPTIONS.find((opt) => opt.id === input.checkpointArch);
    if (ckptMeta) {
      rawTags.push(...ckptMeta.canonicalTags);
    }
  } else if (kind === 'api') {
    rawTags.push('api');
  }
  const tags = dedupeSdTags(rawTags);

  const runtimeTags = Array.isArray(input.runtimeTags) && input.runtimeTags.length > 0
    ? input.runtimeTags
    : input.downloaded || kind === 'dit' || kind === 'checkpoint'
      ? (['downloaded'] as SdModelConfig['runtimeTags'])
      : kind === 'api'
        ? (['cloud'] as SdModelConfig['runtimeTags'])
        : ([] as SdModelConfig['runtimeTags']);

  return classifyAndTagSdModel({
    ...input,
    id:
      input.id?.trim() ||
      `sd-model-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    name: cleanName,
    kind,
    tags,
    runtimeTags,
    downloaded: input.downloaded ?? runtimeTags.includes('downloaded'),
    weightType: weightType || 'default',
    prediction: input.prediction || 'default',
    vaeFormat: input.vaeFormat || 'default',
    backend: input.backend || 'default',
    autoFit: input.autoFit || 'default',
    loraApplyMode: input.loraApplyMode || 'default',
    flashAttn: input.flashAttn || 'default',
    mmap: input.mmap || 'default',
    offloadParamsToCpu: input.offloadParamsToCpu || 'default',
    keepClipOnCpu: input.keepClipOnCpu || 'default',
    keepControlNetOnCpu: input.keepControlNetOnCpu || 'default',
    keepVaeOnCpu: input.keepVaeOnCpu || 'default',
    diffusionFlashAttn: input.diffusionFlashAttn || 'default',
    vaeTilingDefault: input.vaeTilingDefault || 'default',
    taeDecodeMode: normalizeSdTaeDecodeMode(input.taeDecodeMode),
  });
}

export function resolveSharedSdFilePath(
  rawPath: string | undefined,
  kind: 'model' | 'vae' | 'lora',
  sharedPaths?: SdSharedStoragePaths
): string {
  const trimmed = (rawPath || '').trim();
  if (!trimmed) return '';
  // Leave absolute POSIX/Windows paths or URI-prefixed paths as-is
  if (/^(\/|[a-zA-Z]:[\\/]|file:\/\/|content:\/\/)/.test(trimmed)) {
    return trimmed;
  }
  const baseDir =
    kind === 'vae'
      ? sharedPaths?.vaeDir || sharedPaths?.modelsDir || ''
      : kind === 'lora'
        ? sharedPaths?.lorasDir || sharedPaths?.modelsDir || ''
        : sharedPaths?.modelsDir || '';
  if (!baseDir.trim()) return trimmed;
  const cleanBase = baseDir.trim().replace(/[\\/]+$/, '');
  const cleanRel = trimmed.replace(/^[\\/]+/, '');
  return `${cleanBase}/${cleanRel}`;
}

export function normalizeModelMatchKey(raw?: string): string {
  if (!raw) return '';
  let s = raw.trim();
  // Take filename if a path is given
  const slashIdx = Math.max(s.lastIndexOf('/'), s.lastIndexOf('\\'));
  if (slashIdx >= 0) s = s.slice(slashIdx + 1);
  // Strip A1111 checkpoint hash suffix like ` [a1b2c3d4]`
  s = s.replace(/\s*\[[0-9a-f]{6,16}\]\s*$/i, '');
  // Strip known weight file extensions
  s = s.replace(/\.(safetensors|gguf|ckpt|pt|pth|bin|mnn)$/i, '');
  return s.trim().toLowerCase();
}

export function buildModelLatestImageMap(
  galleryItems: GeneratedImageItem[]
): Map<string, string> {
  const map = new Map<string, string>();
  const sorted = [...galleryItems].sort((a, b) => {
    const ta = Date.parse(a.createdAt || '') || 0;
    const tb = Date.parse(b.createdAt || '') || 0;
    return tb - ta;
  });
  for (const item of sorted) {
    const poster = resolveGalleryPosterUrl(item);
    if (!poster) continue;
    const key = normalizeModelMatchKey(item.model);
    if (key && !map.has(key)) {
      map.set(key, poster);
    }
  }
  return map;
}

export function findLatestGalleryImageForModel(
  model: Pick<SdModelConfig, 'id' | 'name' | 'checkpointPath' | 'diffusionModelPath'>,
  latestMap: Map<string, string>,
  galleryItems?: GeneratedImageItem[]
): string | null {
  const candidates = [
    model.name,
    model.id,
    model.checkpointPath,
    model.diffusionModelPath,
  ]
    .map(normalizeModelMatchKey)
    .filter(Boolean);

  for (const key of candidates) {
    const hit = latestMap.get(key);
    if (hit) return hit;
  }

  if (galleryItems && galleryItems.length > 0 && candidates.length > 0) {
    for (const [galKey, poster] of latestMap.entries()) {
      if (
        candidates.some(
          (c) =>
            c.length >= 4 &&
            galKey.length >= 4 &&
            (galKey.includes(c) || c.includes(galKey))
        )
      ) {
        return poster;
      }
    }
  }
  return null;
}

export function getSelectedSdModelConfig(settings: EngineSettings): SdModelConfig | null {
  const studio = resolveSdStudioSettings(settings.sdStudio);
  if (studio.models.length === 0) return null;
  if (studio.selectedModelId) {
    const byId = studio.models.find((m) => m.id === studio.selectedModelId);
    if (byId) return byId;
  }
  const safeSdModelName = (settings.sdModelName || '').trim();
  if (safeSdModelName) {
    const targetKey = normalizeModelMatchKey(safeSdModelName);
    const byName = studio.models.find(
      (m) =>
        normalizeModelMatchKey(m.name) === targetKey ||
        normalizeModelMatchKey(m.apiModelName) === targetKey ||
        normalizeModelMatchKey(m.checkpointPath) === targetKey ||
        normalizeModelMatchKey(m.diffusionModelPath) === targetKey
    );
    if (byName) return byName;
  }
  return null;
}

function getLoraLookupKey(item: Pick<ActiveLoraItem, 'name' | 'filePath'>): string {
  const raw = (item.name || item.filePath || '').trim();
  if (!raw) return '';
  return normalizeModelMatchKey(raw) || raw.toLowerCase();
}

export function getEffectiveActiveSdLoras(settings: EngineSettings): ActiveLoraItem[] {
  const selectedModel = getSelectedSdModelConfig(settings);
  const pinned = selectedModel?.pinnedLoras || [];
  const studioLoras = settings.activeLoras || [];

  const byKey = new Map<string, ActiveLoraItem>();
  for (const l of pinned) {
    if (l.enabled === false) continue;
    const k = getLoraLookupKey(l);
    if (k && Number.isFinite(l.weight) && l.weight !== 0) {
      byKey.set(k, l);
    }
  }
  // User-edited studio LoRAs strictly take precedence (including unchecking or weight=0 to disable a pinned LoRA)
  for (const l of studioLoras) {
    const k = getLoraLookupKey(l);
    if (!k) continue;
    if (l.enabled === false || !Number.isFinite(l.weight) || l.weight === 0) {
      byKey.delete(k);
    } else {
      byKey.set(k, l);
    }
  }
  return Array.from(byKey.values());
}

function triToBool(val?: SdTriState): boolean | undefined {
  if (val === 'on') return true;
  if (val === 'off') return false;
  return undefined;
}

function putIfDefined(obj: Record<string, unknown>, key: string, val: unknown): void {
  if (val === undefined || val === null) return;
  if (typeof val === 'string' && (!val.trim() || val.trim() === 'default')) return;
  if (typeof val === 'number' && !Number.isFinite(val)) return;
  obj[key] = val;
}

export function buildActiveSdPayloadExtensions(
  settings: EngineSettings,
  runtimeImages?: {
    controlNetImageDataUrl?: string;
    ipAdapterImageDataUrl?: string;
  }
): {
  topLevel: Record<string, unknown>;
  overrideSettings: Record<string, unknown>;
  sdcppExt?: Record<string, unknown>;
} {
  const studio = resolveSdStudioSettings(settings.sdStudio);
  const model = getSelectedSdModelConfig(settings);
  const topLevel: Record<string, unknown> = {};
  const overrideSettings: Record<string, unknown> = {};
  const loadExt: Record<string, unknown> = {};
  const genExt: Record<string, unknown> = {};

  // 1. Selected model load fields (non-default only)
  if (model) {
    putIfDefined(
      loadExt,
      'checkpointPath',
      resolveSharedSdFilePath(model.checkpointPath, 'model', studio.sharedPaths)
    );
    putIfDefined(
      loadExt,
      'diffusionModelPath',
      resolveSharedSdFilePath(model.diffusionModelPath, 'model', studio.sharedPaths)
    );
    putIfDefined(
      loadExt,
      'highNoiseDiffusionModelPath',
      resolveSharedSdFilePath(model.highNoiseDiffusionModelPath, 'model', studio.sharedPaths)
    );
    putIfDefined(
      loadExt,
      'uncondDiffusionModelPath',
      resolveSharedSdFilePath(model.uncondDiffusionModelPath, 'model', studio.sharedPaths)
    );
    const resolvedVae = resolveSharedSdFilePath(model.vaePath, 'vae', studio.sharedPaths);
    putIfDefined(loadExt, 'vaePath', resolvedVae);
    putIfDefined(overrideSettings, 'sd_vae', resolvedVae);
    const resolvedTae = resolveSharedSdFilePath(model.taePath, 'vae', studio.sharedPaths);
    putIfDefined(loadExt, 'taePath', resolvedTae);
    if (resolvedTae || model.taeDecodeMode) {
      loadExt.taeDecodeMode = normalizeSdTaeDecodeMode(model.taeDecodeMode);
    }
    putIfDefined(loadExt, 'clipLPath', model.clipLPath);
    putIfDefined(loadExt, 'clipGPath', model.clipGPath);
    putIfDefined(loadExt, 't5xxlPath', model.t5xxlPath);
    putIfDefined(loadExt, 'llmPath', model.llmPath);
    putIfDefined(loadExt, 'llmVisionPath', model.llmVisionPath);
    putIfDefined(loadExt, 'clipVisionPath', model.clipVisionPath);
    putIfDefined(loadExt, 'tokenizerPath', model.tokenizerPath);
    putIfDefined(loadExt, 'controlNetPath', model.controlNetPath);
    putIfDefined(loadExt, 'ipAdapterPath', model.ipAdapterPath);
    putIfDefined(loadExt, 'photoMakerPath', model.photoMakerPath);
    putIfDefined(loadExt, 'pulidPath', model.pulidPath);
    putIfDefined(loadExt, 'motionModulePath', model.motionModulePath);

    if (model.backend && model.backend !== 'default') loadExt.backend = model.backend;
    putIfDefined(loadExt, 'devices', model.devices);
    putIfDefined(loadExt, 'vramBudgetMb', model.vramBudgetMb);
    putIfDefined(loadExt, 'autoFit', triToBool(model.autoFit));
    putIfDefined(loadExt, 'cpuThreads', model.cpuThreads);
    if (model.weightType && model.weightType !== 'default') {
      const normalizedWt = normalizeSdWeightType(model.weightType);
      loadExt.weightType = normalizedWt;
      loadExt.weight_type = normalizedWt;
    }
    if (model.prediction && model.prediction !== 'default') loadExt.prediction = model.prediction;
    if (model.vaeFormat && model.vaeFormat !== 'default') loadExt.vaeFormat = model.vaeFormat;
    if (model.rngType && model.rngType !== 'default') loadExt.rngType = model.rngType;
    putIfDefined(loadExt, 'tensorTypeRules', model.tensorTypeRules);
    putIfDefined(loadExt, 'flashAttn', triToBool(model.flashAttn));
    putIfDefined(loadExt, 'mmap', triToBool(model.mmap));
    putIfDefined(loadExt, 'offloadParamsToCpu', triToBool(model.offloadParamsToCpu));
    putIfDefined(loadExt, 'keepClipOnCpu', triToBool(model.keepClipOnCpu));
    putIfDefined(loadExt, 'keepControlNetOnCpu', triToBool(model.keepControlNetOnCpu));
    putIfDefined(loadExt, 'keepVaeOnCpu', triToBool(model.keepVaeOnCpu));
    putIfDefined(loadExt, 'diffusionFlashAttn', triToBool(model.diffusionFlashAttn));
    putIfDefined(loadExt, 'vaeTiling', triToBool(model.vaeTilingDefault));
    putIfDefined(loadExt, 'extraArgs', model.extraLoadArgs);
    if (model.loraApplyMode && model.loraApplyMode !== 'default') {
      genExt.loraApplyMode = model.loraApplyMode;
    }
    if (Array.isArray(model.embeddings) && model.embeddings.length > 0) {
      loadExt.embeddings = model.embeddings;
    }
  }

  // 2. Shared storage paths hint for local SD servers
  if (
    studio.sharedPaths.modelsDir ||
    studio.sharedPaths.vaeDir ||
    studio.sharedPaths.lorasDir
  ) {
    loadExt.sharedPaths = {
      ...(studio.sharedPaths.modelsDir ? { modelsDir: studio.sharedPaths.modelsDir } : {}),
      ...(studio.sharedPaths.vaeDir ? { vaeDir: studio.sharedPaths.vaeDir } : {}),
      ...(studio.sharedPaths.lorasDir ? { lorasDir: studio.sharedPaths.lorasDir } : {}),
    };
  }

  // 3. Active LoRAs (model-pinned + studio) with unrestricted weights
  const activeLoras = getEffectiveActiveSdLoras(settings);
  if (activeLoras.length > 0) {
    genExt.loras = activeLoras.map((l) => ({
      name: l.name,
      path: resolveSharedSdFilePath(l.filePath || l.name, 'lora', studio.sharedPaths),
      strength: l.weight,
    }));
  }

  // 4. Generation Options
  const go = studio.generationOptions;
  if (typeof go.clipSkip === 'number' && go.clipSkip >= 1) {
    overrideSettings.CLIP_stop_at_last_layers = Math.round(go.clipSkip);
    genExt.clipSkip = Math.round(go.clipSkip);
  }
  const seamlessH = triToBool(go.seamlessH);
  const seamlessV = triToBool(go.seamlessV);
  if (seamlessH !== undefined) {
    topLevel.tiling = seamlessH;
    genExt.seamlessH = seamlessH;
  }
  if (seamlessV !== undefined) {
    genExt.seamlessV = seamlessV;
  }
  if (typeof go.batchCount === 'number' && go.batchCount > 1) {
    topLevel.n_iter = Math.round(go.batchCount);
  }

  // 5. Hires Fix
  const hr = studio.hiresFix;
  const hrEnabled = triToBool(hr.enabled);
  if (hrEnabled !== undefined) {
    topLevel.enable_hr = hrEnabled;
    if (hrEnabled) {
      if (hr.upscaler && hr.upscaler !== 'default') topLevel.hr_upscaler = hr.upscaler;
      if (hr.upscalerModel?.trim()) topLevel.hr_upscaler = hr.upscalerModel.trim();
      if (typeof hr.scale === 'number' && hr.scale > 0) topLevel.hr_scale = hr.scale;
      if (typeof hr.width === 'number' && hr.width > 0) topLevel.hr_resize_x = Math.round(hr.width);
      if (typeof hr.height === 'number' && hr.height > 0) topLevel.hr_resize_y = Math.round(hr.height);
      if (typeof hr.steps === 'number' && hr.steps > 0) topLevel.hr_second_pass_steps = Math.round(hr.steps);
      if (typeof hr.denoisingStrength === 'number') topLevel.denoising_strength = hr.denoisingStrength;
      const hiresObj: Record<string, unknown> = { enabled: true };
      if (hr.upscaler && hr.upscaler !== 'default') hiresObj.upscaler = hr.upscaler;
      putIfDefined(hiresObj, 'upscalerModel', hr.upscalerModel);
      putIfDefined(hiresObj, 'scale', hr.scale);
      putIfDefined(hiresObj, 'width', hr.width);
      putIfDefined(hiresObj, 'height', hr.height);
      putIfDefined(hiresObj, 'steps', hr.steps);
      putIfDefined(hiresObj, 'denoisingStrength', hr.denoisingStrength);
      putIfDefined(hiresObj, 'tileSize', hr.tileSize);
      putIfDefined(hiresObj, 'customSigmas', hr.customSigmas);
      genExt.hiresFix = hiresObj;
    }
  }

  // 6. Advanced Sampling
  const adv = studio.advancedSampling;
  const effStepsForAdv = Math.max(1, Math.round(settings.imgSteps || 20));
  const effWidthForAdv = Math.max(64, Math.round(Number(settings.imgWidth) || 1024));
  const effHeightForAdv = Math.max(64, Math.round(Number(settings.imgHeight) || 1024));
  const familyModelHint: Partial<SdModelConfig> | null = model
    ? model
    : settings.sdModelName || settings.pcServerSdModelId
      ? { name: settings.sdModelName || settings.pcServerSdModelId }
      : null;
  const detectedFamilyForAdv = familyModelHint ? detectSdModelFamily(familyModelHint) : undefined;
  const effectiveFlowShift =
    typeof adv.flowShift === 'number' && Number.isFinite(adv.flowShift)
      ? adv.flowShift
      : adv.autoFlowShift === true && isFlowMatchingDitFamily(detectedFamilyForAdv)
        ? computeAdaptiveDitFlowShift(effWidthForAdv, effHeightForAdv, detectedFamilyForAdv)
        : undefined;
  const rawCustomSigmasStr = adv.customSigmas?.trim() || '';
  const parsedCustomSigmas = rawCustomSigmasStr
    ? parseCustomSigmasList(rawCustomSigmasStr)
    : effStepsForAdv === 8 &&
        isQwenImage21TurboModel(model, settings.sdModelName || settings.pcServerSdModelId)
      ? [...QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS]
      : undefined;

  putIfDefined(topLevel, 'eta', adv.eta);
  putIfDefined(topLevel, 'image_cfg_scale', adv.imageCfgScale);
  if (adv.autoFlowShift === true) {
    genExt.autoFlowShift = true;
  }
  putIfDefined(genExt, 'flowShift', effectiveFlowShift);
  putIfDefined(genExt, 'timestepShift', adv.timestepShift);
  if (parsedCustomSigmas) {
    genExt.customSigmas = parsedCustomSigmas;
    topLevel.custom_sigmas = parsedCustomSigmas;
  } else if (rawCustomSigmasStr) {
    genExt.customSigmas = rawCustomSigmasStr;
    topLevel.custom_sigmas = rawCustomSigmasStr;
  }
  putIfDefined(genExt, 'extraArgs', adv.extraArgs);
  if (effectiveFlowShift !== undefined) topLevel.flow_shift = effectiveFlowShift;
  if (adv.timestepShift !== undefined) topLevel.timestep_shift = adv.timestepShift;
  if (adv.extraArgs?.trim()) {
    try {
      const parsed = JSON.parse(adv.extraArgs);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        Object.assign(topLevel, parsed);
      }
    } catch {
      // Non-JSON CLI args stay in genExt.extraArgs
    }
  }

  // 7. Skip Layer Guidance
  const slgObj: Record<string, unknown> = {};
  putIfDefined(slgObj, 'scale', studio.slg.scale);
  putIfDefined(slgObj, 'skipLayers', studio.slg.skipLayers);
  putIfDefined(slgObj, 'layerStart', studio.slg.layerStart);
  putIfDefined(slgObj, 'layerEnd', studio.slg.layerEnd);
  if (Object.keys(slgObj).length > 0) genExt.slg = slgObj;

  // 8. ControlNet & IP-Adapter
  const cnObj: Record<string, unknown> = {};
  putIfDefined(cnObj, 'strength', studio.controlNet.strength);
  putIfDefined(cnObj, 'canny', triToBool(studio.controlNet.canny));
  putIfDefined(cnObj, 'ipAdapterScale', studio.controlNet.ipAdapterScale);
  if (runtimeImages?.controlNetImageDataUrl) {
    cnObj.image = runtimeImages.controlNetImageDataUrl;
  }
  if (runtimeImages?.ipAdapterImageDataUrl) {
    cnObj.ipAdapterImage = runtimeImages.ipAdapterImageDataUrl;
  }
  if (Object.keys(cnObj).length > 0) genExt.controlNet = cnObj;

  // 9. PhotoMaker
  const pmObj: Record<string, unknown> = {};
  putIfDefined(pmObj, 'idImagesPath', studio.photoMaker.idImagesPath);
  putIfDefined(pmObj, 'styleStrength', studio.photoMaker.styleStrength);
  putIfDefined(pmObj, 'styleRatio', studio.photoMaker.styleRatio);
  putIfDefined(pmObj, 'normalizeInput', triToBool(studio.photoMaker.normalizeInput));
  if (Object.keys(pmObj).length > 0) genExt.photoMaker = pmObj;

  // 10. PuLID
  const puObj: Record<string, unknown> = {};
  putIfDefined(puObj, 'weight', studio.pulid.weight);
  putIfDefined(puObj, 'startAt', studio.pulid.startAt);
  putIfDefined(puObj, 'endAt', studio.pulid.endAt);
  if (studio.pulid.mode && studio.pulid.mode !== 'default') puObj.mode = studio.pulid.mode;
  if (Object.keys(puObj).length > 0) genExt.pulid = puObj;

  // 11. VAE Tiling
  const vtEnabled = triToBool(studio.vaeTiling.enabled);
  const vtObj: Record<string, unknown> = {};
  if (vtEnabled !== undefined) vtObj.enabled = vtEnabled;
  putIfDefined(vtObj, 'tileSizeX', studio.vaeTiling.tileSizeX);
  putIfDefined(vtObj, 'tileSizeY', studio.vaeTiling.tileSizeY);
  putIfDefined(vtObj, 'targetOverlap', studio.vaeTiling.targetOverlap);
  putIfDefined(vtObj, 'relSizeX', studio.vaeTiling.relSizeX);
  putIfDefined(vtObj, 'relSizeY', studio.vaeTiling.relSizeY);
  if (Object.keys(vtObj).length > 0) genExt.vaeTiling = vtObj;

  // 12. Step Cache (normalized mode, cache_option, and low-step protection)
  const sc = normalizeSdStepCacheConfig(studio.stepCache);
  const effSteps = Math.max(1, Math.round(settings.imgSteps || 20));
  const resolvedCache = resolveEffectiveSdStepCache(sc, effSteps);
  if (resolvedCache) {
    const scObj: Record<string, unknown> = {
      mode: resolvedCache.cacheMode,
    };
    if (resolvedCache.cacheOption) {
      scObj.cacheOption = resolvedCache.cacheOption;
      scObj.cache_option = resolvedCache.cacheOption;
    }
    putIfDefined(scObj, 'reuseThreshold', sc.reuseThreshold);
    putIfDefined(scObj, 'startPercent', sc.startPercent);
    putIfDefined(scObj, 'endPercent', sc.endPercent);
    putIfDefined(scObj, 'errorDecayRate', sc.errorDecayRate);
    putIfDefined(scObj, 'relativeL1Threshold', sc.relativeL1Threshold);
    putIfDefined(scObj, 'maxCachedSteps', sc.maxCachedSteps);
    putIfDefined(scObj, 'fnComputeBlocks', sc.fnComputeBlocks);
    putIfDefined(scObj, 'bnComputeBlocks', sc.bnComputeBlocks);
    putIfDefined(scObj, 'residualDiffThreshold', sc.residualDiffThreshold);
    putIfDefined(scObj, 'maxWarmupSteps', sc.maxWarmupSteps);
    putIfDefined(scObj, 'maxContinuousCachedSteps', sc.maxContinuousCachedSteps);
    putIfDefined(scObj, 'spectrumW', sc.spectrumW);
    putIfDefined(scObj, 'spectrumM', sc.spectrumM);
    putIfDefined(scObj, 'spectrumLam', sc.spectrumLam);
    putIfDefined(scObj, 'spectrumWindow', sc.spectrumWindow);
    putIfDefined(scObj, 'spectrumFlex', sc.spectrumFlex);
    putIfDefined(scObj, 'spectrumStopPercent', sc.spectrumStopPercent);
    if (sc.allowLowStepCache === true) scObj.allowLowStepCache = true;
    if (resolvedCache.scmMask) scObj.scmMask = resolvedCache.scmMask;
    putIfDefined(scObj, 'scmPolicy', sc.scmPolicy);
    if (typeof resolvedCache.scmPolicyDynamic === 'boolean') {
      scObj.scmPolicyDynamic = resolvedCache.scmPolicyDynamic;
    }
    genExt.stepCache = scObj;
  }

  const hasLoad = Object.keys(loadExt).length > 0;
  const hasGen = Object.keys(genExt).length > 0;
  const sdcppExt =
    hasLoad || hasGen
      ? {
          ...(hasLoad ? { load: loadExt } : {}),
          ...(hasGen ? { generate: genExt } : {}),
        }
      : undefined;

  return { topLevel, overrideSettings, sdcppExt };
}

// ============================================================================
// Per-Model Generation Settings Profile (Lana / SD Studio isolation)
// ============================================================================

export const DEFAULT_SD_NEGATIVE_PROMPT =
  'lowres, worst quality, low quality, bad anatomy, deformed hands, extra digits, blurry, watermark';

export function createDefaultSdModelWorkState(
  model?: Partial<SdModelConfig> | null
): SdModelWorkState {
  const family = model ? detectSdModelFamily(model) : 'sdxl';
  let width = 1024;
  let height = 1024;
  let steps = 28;
  let cfgScale = 6.5;
  let distilledCfg = 3.5;
  let sampler = 'euler_a';
  let scheduler = 'karras';
  let negativePrompt = DEFAULT_SD_NEGATIVE_PROMPT;
  let clipSkip: number | undefined;

  const rawHaystack = [
    model?.name,
    model?.diffusionModelPath,
    model?.checkpointPath,
    ...(model?.tags || []),
  ]
    .filter(Boolean)
    .join(' ')
    .toLowerCase();
  const normHaystack = normalizeModelIdentifierText(rawHaystack).toLowerCase();
  const isApiModel = model?.kind === 'api' || family === 'api';
  const hasKlein = !isApiModel && /\bklein\b/.test(normHaystack);
  const hasQwen = !isApiModel && /(?:^|[^a-z0-9])qwen(?:\s*image)?(?:[^a-z]|$)/.test(normHaystack);
  const hasMoss = !isApiModel && (family === 'moss' || /(?:^|[^a-z0-9])moss(?:\s*image)?(?:[^a-z]|$)/.test(normHaystack));
  const hasAnima = !isApiModel && /\banima\b/.test(normHaystack);
  const hasTurbo = !isApiModel && /\bturbo\b/.test(normHaystack);
  const hasMossFast =
    !isApiModel &&
    (/\b(?:fast|4step|turbo)\b/.test(normHaystack) || /\b4\s+step\b/.test(normHaystack));

  if (hasKlein) {
    steps = 4;
    cfgScale = 1;
    distilledCfg = 1;
    sampler = 'euler';
    scheduler = 'simple';
    negativePrompt = '';
  } else if (hasQwen && hasTurbo) {
    steps = 8;
    cfgScale = 1;
    distilledCfg = 1;
    sampler = 'euler';
    scheduler = 'simple';
    negativePrompt = '';
  } else if (hasMoss && hasMossFast) {
    steps = 4;
    cfgScale = 1;
    distilledCfg = 1;
    sampler = 'euler';
    scheduler = 'simple';
    negativePrompt = '';
  } else if (hasAnima && hasTurbo) {
    steps = 10;
    cfgScale = 1.5;
    distilledCfg = 1;
    sampler = 'euler';
    scheduler = 'simple';
    negativePrompt = '';
  } else if (hasMoss) {
    steps = 25;
    cfgScale = 3.5;
    distilledCfg = 3.5;
    sampler = 'euler';
    scheduler = 'simple';
    negativePrompt = '';
  } else if (family === 'sd15') {
    width = 512;
    height = 512;
    steps = 25;
    cfgScale = 7;
    clipSkip = 2;
  } else if (family === 'sdxl') {
    clipSkip = 2;
  } else if (family === 'flux') {
    steps = 20;
    cfgScale = 1;
    distilledCfg = 3.5;
    sampler = 'euler';
    scheduler = 'simple';
    negativePrompt = '';
  } else if (family === 'z_image') {
    steps = 8;
    cfgScale = 1;
    distilledCfg = 1;
    sampler = 'euler';
    scheduler = 'simple';
    negativePrompt = '';
  } else if (
    family === 'anima_qwen' ||
    family === 'sd3' ||
    family === 'wan' ||
    family === 'other_dit'
  ) {
    steps = 20;
    cfgScale = 4.5;
    distilledCfg = 3.5;
    sampler = 'euler';
    scheduler = 'default';
    negativePrompt = '';
  }

  return {
    prompt: '',
    negativePrompt,
    promptPrefixId: '',
    promptPrefixText: '',
    width,
    height,
    steps,
    cfgScale,
    distilledCfg,
    denoisingStrength: 0.65,
    sampler,
    scheduler,
    seed: -1,
    clipSkip,
    vaeTileSize: undefined,
    autoUpscale: false,
    autoUpscaleScale: 2,
    hiresFix: { ...DEFAULT_SD_STUDIO_SETTINGS.hiresFix },
    generationOptions: {
      ...DEFAULT_SD_STUDIO_SETTINGS.generationOptions,
      ...(clipSkip !== undefined ? { clipSkip } : {}),
    },
    advancedSampling: {},
    slg: {},
    controlNet: { ...DEFAULT_SD_STUDIO_SETTINGS.controlNet },
    photoMaker: { ...DEFAULT_SD_STUDIO_SETTINGS.photoMaker },
    pulid: { ...DEFAULT_SD_STUDIO_SETTINGS.pulid },
    vaeTiling: { ...DEFAULT_SD_STUDIO_SETTINGS.vaeTiling },
    stepCache: { ...DEFAULT_SD_STUDIO_SETTINGS.stepCache },
    loras: [],
    updatedAt: new Date().toISOString(),
  };
}

export function extractSdModelWorkStateFromSettings(
  settings: EngineSettings
): SdModelWorkState {
  const studio = resolveSdStudioSettings(settings.sdStudio);
  const prefixText = settings.imgPromptPrefix || '';
  const matchedPrefix = (settings.imgPromptPrefixPresets || []).find(
    (p) => p.prefix.trim() === prefixText.trim()
  );
  const safeIdImagesPath =
    studio.photoMaker.idImagesPath && !studio.photoMaker.idImagesPath.startsWith('data:')
      ? studio.photoMaker.idImagesPath
      : undefined;

  return {
    prompt: settings.imgPositivePrompt || '',
    negativePrompt: settings.imgNegativePrompt ?? '',
    promptPrefixId: matchedPrefix?.id || '',
    promptPrefixText: prefixText,
    width:
      typeof settings.imgWidth === 'number' && Number.isFinite(settings.imgWidth)
        ? settings.imgWidth
        : 1024,
    height:
      typeof settings.imgHeight === 'number' && Number.isFinite(settings.imgHeight)
        ? settings.imgHeight
        : 1024,
    steps:
      typeof settings.imgSteps === 'number' && Number.isFinite(settings.imgSteps)
        ? settings.imgSteps
        : 28,
    cfgScale:
      typeof settings.imgCfgScale === 'number' && Number.isFinite(settings.imgCfgScale)
        ? settings.imgCfgScale
        : 6.5,
    distilledCfg:
      typeof settings.imgDistilledCfg === 'number' && Number.isFinite(settings.imgDistilledCfg)
        ? settings.imgDistilledCfg
        : 3.5,
    denoisingStrength:
      typeof settings.imgDenoisingStrength === 'number' &&
      Number.isFinite(settings.imgDenoisingStrength)
        ? settings.imgDenoisingStrength
        : 0.65,
    sampler: settings.imgSampler || 'euler_a',
    scheduler: settings.imgScheduler || 'karras',
    seed:
      typeof settings.imgSeed === 'number' && Number.isFinite(settings.imgSeed)
        ? settings.imgSeed
        : -1,
    clipSkip: studio.generationOptions.clipSkip,
    vaeTileSize: studio.vaeTiling.tileSizeX,
    autoUpscale: Boolean(studio.autoUpscale),
    autoUpscaleScale: studio.autoUpscaleScale || 2,
    hiresFix: { ...studio.hiresFix },
    generationOptions: { ...studio.generationOptions },
    advancedSampling: { ...studio.advancedSampling },
    slg: { ...studio.slg },
    controlNet: { ...studio.controlNet },
    photoMaker: { ...studio.photoMaker, idImagesPath: safeIdImagesPath },
    pulid: { ...studio.pulid },
    vaeTiling: { ...studio.vaeTiling },
    stepCache: { ...studio.stepCache },
    loras: (settings.activeLoras || []).map((l) => ({ ...l })),
    updatedAt: new Date().toISOString(),
  };
}

export function normalizeSdModelWorkState(
  raw: Partial<SdModelWorkState> | undefined,
  model?: Partial<SdModelConfig> | null
): SdModelWorkState {
  const base = createDefaultSdModelWorkState(model);
  if (!raw || typeof raw !== 'object') return base;
  const clipSkip = raw.generationOptions?.clipSkip ?? raw.clipSkip ?? base.clipSkip;
  const tileSizeX = raw.vaeTiling?.tileSizeX ?? raw.vaeTileSize ?? base.vaeTileSize;
  return {
    ...base,
    ...raw,
    prompt: typeof raw.prompt === 'string' ? raw.prompt : base.prompt,
    negativePrompt: typeof raw.negativePrompt === 'string' ? raw.negativePrompt : base.negativePrompt,
    promptPrefixId: typeof raw.promptPrefixId === 'string' ? raw.promptPrefixId : base.promptPrefixId,
    promptPrefixText:
      typeof raw.promptPrefixText === 'string' ? raw.promptPrefixText : base.promptPrefixText,
    width: typeof raw.width === 'number' && Number.isFinite(raw.width) ? raw.width : base.width,
    height: typeof raw.height === 'number' && Number.isFinite(raw.height) ? raw.height : base.height,
    steps: typeof raw.steps === 'number' && Number.isFinite(raw.steps) ? raw.steps : base.steps,
    cfgScale:
      typeof raw.cfgScale === 'number' && Number.isFinite(raw.cfgScale)
        ? raw.cfgScale
        : base.cfgScale,
    distilledCfg:
      typeof raw.distilledCfg === 'number' && Number.isFinite(raw.distilledCfg)
        ? raw.distilledCfg
        : base.distilledCfg,
    denoisingStrength:
      typeof raw.denoisingStrength === 'number' && Number.isFinite(raw.denoisingStrength)
        ? raw.denoisingStrength
        : base.denoisingStrength,
    sampler: typeof raw.sampler === 'string' && raw.sampler ? raw.sampler : base.sampler,
    scheduler: typeof raw.scheduler === 'string' && raw.scheduler ? raw.scheduler : base.scheduler,
    seed: typeof raw.seed === 'number' && Number.isFinite(raw.seed) ? raw.seed : base.seed,
    clipSkip,
    vaeTileSize: tileSizeX,
    autoUpscale: typeof raw.autoUpscale === 'boolean' ? raw.autoUpscale : base.autoUpscale,
    autoUpscaleScale:
      typeof raw.autoUpscaleScale === 'number' && raw.autoUpscaleScale > 1
        ? raw.autoUpscaleScale
        : base.autoUpscaleScale,
    hiresFix: { ...base.hiresFix, ...(raw.hiresFix || {}) },
    generationOptions: {
      ...base.generationOptions,
      ...(raw.generationOptions || {}),
      ...(clipSkip !== undefined ? { clipSkip } : {}),
    },
    advancedSampling: { ...base.advancedSampling, ...(raw.advancedSampling || {}) },
    slg: { ...base.slg, ...(raw.slg || {}) },
    controlNet: { ...base.controlNet, ...(raw.controlNet || {}) },
    photoMaker: { ...base.photoMaker, ...(raw.photoMaker || {}) },
    pulid: { ...base.pulid, ...(raw.pulid || {}) },
    vaeTiling: {
      ...base.vaeTiling,
      ...(raw.vaeTiling || {}),
      ...(tileSizeX !== undefined ? { tileSizeX } : {}),
    },
    stepCache: normalizeSdStepCacheConfig(raw.stepCache, base.stepCache),
    loras: Array.isArray(raw.loras) ? raw.loras.map((l) => ({ ...l })) : [],
  };
}

export function buildSettingsPatchForSdModelSwitch(
  settings: EngineSettings,
  targetModel: SdModelConfig,
  options?: { nextModels?: SdModelConfig[] }
): Partial<EngineSettings> {
  const studio = resolveSdStudioSettings(settings.sdStudio);
  const nextModels = options?.nextModels || studio.models;
  const prevModelId = studio.selectedModelId || getSelectedSdModelConfig(settings)?.id || '';
  const nextPerModel: Record<string, SdModelWorkState> = {
    ...(studio.sdPerModelSettings || {}),
  };

  if (prevModelId && prevModelId !== targetModel.id) {
    nextPerModel[prevModelId] = extractSdModelWorkStateFromSettings(settings);
  }

  const targetState = normalizeSdModelWorkState(nextPerModel[targetModel.id], targetModel);
  nextPerModel[targetModel.id] = targetState;

  const checkpointOrName =
    targetModel.apiModelName ||
    targetModel.checkpointPath ||
    targetModel.diffusionModelPath ||
    targetModel.name;

  return {
    sdModelName: checkpointOrName,
    imgPositivePrompt: targetState.prompt,
    imgNegativePrompt: targetState.negativePrompt,
    imgPromptPrefix: targetState.promptPrefixText,
    imgWidth: targetState.width,
    imgHeight: targetState.height,
    imgSteps: targetState.steps,
    imgCfgScale: targetState.cfgScale,
    imgDistilledCfg: targetState.distilledCfg,
    imgSampler: targetState.sampler,
    imgScheduler: targetState.scheduler,
    imgSeed: targetState.seed,
    imgDenoisingStrength: targetState.denoisingStrength,
    activeLoras: targetState.loras.map((l) => ({ ...l })),
    sdStudio: {
      ...studio,
      models: nextModels,
      selectedModelId: targetModel.id,
      autoUpscale: targetState.autoUpscale,
      autoUpscaleScale: targetState.autoUpscaleScale,
      hiresFix: { ...targetState.hiresFix },
      generationOptions: { ...targetState.generationOptions },
      advancedSampling: { ...targetState.advancedSampling },
      slg: { ...targetState.slg },
      controlNet: { ...targetState.controlNet },
      photoMaker: { ...targetState.photoMaker },
      pulid: { ...targetState.pulid },
      vaeTiling: { ...targetState.vaeTiling },
      stepCache: { ...targetState.stepCache },
      sdPerModelSettings: nextPerModel,
    },
  };
}

export function resolveEffectiveSdSettingsForModel(
  settings: EngineSettings
): EngineSettings {
  const studio = resolveSdStudioSettings(settings.sdStudio);
  const selectedModel = getSelectedSdModelConfig(settings);
  if (!selectedModel) return settings;
  const saved = studio.sdPerModelSettings?.[selectedModel.id];
  if (!saved) return settings;
  const bound = normalizeSdModelWorkState(saved, selectedModel);
  return {
    ...settings,
    imgPositivePrompt: bound.prompt,
    imgNegativePrompt: bound.negativePrompt,
    imgPromptPrefix: bound.promptPrefixText,
    imgWidth: bound.width,
    imgHeight: bound.height,
    imgSteps: bound.steps,
    imgCfgScale: bound.cfgScale,
    imgDistilledCfg: bound.distilledCfg,
    imgSampler: bound.sampler,
    imgScheduler: bound.scheduler,
    imgSeed: bound.seed,
    imgDenoisingStrength: bound.denoisingStrength,
    activeLoras: bound.loras.map((l) => ({ ...l })),
    sdStudio: {
      ...studio,
      autoUpscale: bound.autoUpscale,
      autoUpscaleScale: bound.autoUpscaleScale,
      hiresFix: { ...bound.hiresFix },
      generationOptions: { ...bound.generationOptions },
      advancedSampling: { ...bound.advancedSampling },
      slg: { ...bound.slg },
      controlNet: { ...bound.controlNet },
      photoMaker: { ...bound.photoMaker },
      pulid: { ...bound.pulid },
      vaeTiling: { ...bound.vaeTiling },
      stepCache: { ...bound.stepCache },
    },
  };
}

// ============================================================================
// LoRA Trigger Words & Recommended Strength Metadata Store
// ============================================================================

export const LORA_METADATA_STORAGE_KEY = 'kora_lora_metadata_map_v1';

export function normalizeLoraTriggerWords(input: string[] | string | undefined): string[] {
  if (!input) return [];
  const rawParts = Array.isArray(input)
    ? input.flatMap((entry) => String(entry || '').split(/[,\n]/))
    : String(input).split(/[,\n]/);
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of rawParts) {
    const clean = part.replace(/\s+/g, ' ').trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out;
}

export function buildLoraMetadataKeys(ref: {
  id?: string;
  name?: string;
  filePath?: string;
  fileName?: string;
}): string[] {
  const keys: string[] = [];
  const fileKey = normalizeModelMatchKey(ref.filePath || ref.fileName);
  if (fileKey) keys.push(`file:${fileKey}`);
  const nameKey = normalizeModelMatchKey(ref.name);
  if (nameKey && `name:${nameKey}` !== `file:${fileKey}`) {
    keys.push(`name:${nameKey}`);
  } else if (nameKey) {
    keys.push(`name:${nameKey}`);
  }
  const idClean = (ref.id || '').trim();
  if (idClean) keys.push(`id:${idClean}`);
  return Array.from(new Set(keys));
}

export function loadLoraMetadataMap(): Record<string, LoraMetadataEntry> {
  try {
    if (typeof localStorage === 'undefined') return {};
    const raw = localStorage.getItem(LORA_METADATA_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    return parsed as Record<string, LoraMetadataEntry>;
  } catch {
    return {};
  }
}

export function getLoraMetadata(
  ref: { id?: string; name?: string; filePath?: string; fileName?: string },
  mapOverride?: Record<string, LoraMetadataEntry>
): LoraMetadataEntry | null {
  const map = mapOverride || loadLoraMetadataMap();
  const idClean = (ref.id || '').trim();
  const fileKey = normalizeModelMatchKey(ref.filePath || ref.fileName);
  const nameKey = normalizeModelMatchKey(ref.name);
  const lookupOrder = [
    fileKey ? `file:${fileKey}` : '',
    nameKey ? `name:${nameKey}` : '',
    idClean ? `id:${idClean}` : '',
    fileKey,
    nameKey,
  ].filter(Boolean);

  for (const key of lookupOrder) {
    const hit = map[key];
    if (hit && typeof hit === 'object') {
      return {
        triggerWords: normalizeLoraTriggerWords(hit.triggerWords),
        recommendedStrength:
          typeof hit.recommendedStrength === 'number' && Number.isFinite(hit.recommendedStrength)
            ? hit.recommendedStrength
            : undefined,
        baseModel:
          typeof hit.baseModel === 'string' && hit.baseModel.trim()
            ? hit.baseModel.trim()
            : undefined,
        modelVariant: normalizeModelVariantTag(hit.modelVariant),
        displayName:
          typeof hit.displayName === 'string' && hit.displayName.trim()
            ? hit.displayName.trim()
            : undefined,
        notes: typeof hit.notes === 'string' ? hit.notes : undefined,
        sourceUrl: typeof hit.sourceUrl === 'string' ? hit.sourceUrl : undefined,
        updatedAt: typeof hit.updatedAt === 'string' ? hit.updatedAt : undefined,
      };
    }
  }
  return null;
}

export function saveLoraMetadata(
  ref: { id?: string; name?: string; filePath?: string; fileName?: string },
  patch: Partial<LoraMetadataEntry>,
  options?: { overwriteExisting?: boolean }
): LoraMetadataEntry {
  const overwrite = options?.overwriteExisting ?? true;
  const map = loadLoraMetadataMap();
  const existing = getLoraMetadata(ref, map);

  const incomingTriggers = normalizeLoraTriggerWords(patch.triggerWords);
  const existingTriggers = normalizeLoraTriggerWords(existing?.triggerWords);
  const triggerWords = overwrite
    ? incomingTriggers
    : existingTriggers.length > 0
      ? existingTriggers
      : incomingTriggers;

  const incomingStrength =
    typeof patch.recommendedStrength === 'number' && Number.isFinite(patch.recommendedStrength)
      ? patch.recommendedStrength
      : undefined;
  const recommendedStrength = overwrite
    ? incomingStrength
    : existing?.recommendedStrength ?? incomingStrength;

  const incomingNotes = typeof patch.notes === 'string' ? patch.notes.trim() : undefined;
  const notes = overwrite
    ? incomingNotes || undefined
    : existing?.notes || incomingNotes || undefined;

  const incomingUrl = typeof patch.sourceUrl === 'string' ? patch.sourceUrl.trim() : undefined;
  const sourceUrl = overwrite
    ? incomingUrl || existing?.sourceUrl
    : existing?.sourceUrl || incomingUrl || undefined;

  const hasBaseModelPatch = 'baseModel' in patch;
  const incomingBaseModel =
    typeof patch.baseModel === 'string' ? patch.baseModel.trim() : undefined;
  const baseModel = hasBaseModelPatch
    ? overwrite
      ? incomingBaseModel || undefined
      : existing?.baseModel || incomingBaseModel || undefined
    : existing?.baseModel;

  const hasModelVariantPatch = 'modelVariant' in patch;
  const incomingModelVariant = normalizeModelVariantTag(patch.modelVariant);
  const modelVariant = hasModelVariantPatch
    ? overwrite
      ? incomingModelVariant
      : existing?.modelVariant || incomingModelVariant
    : existing?.modelVariant;

  const hasDisplayNamePatch = 'displayName' in patch;
  const incomingDisplayName =
    typeof patch.displayName === 'string' ? patch.displayName.trim() : undefined;
  const displayName = hasDisplayNamePatch
    ? overwrite
      ? incomingDisplayName || undefined
      : existing?.displayName || incomingDisplayName || undefined
    : existing?.displayName;

  const entry: LoraMetadataEntry = {
    triggerWords,
    ...(recommendedStrength !== undefined ? { recommendedStrength } : {}),
    ...(baseModel ? { baseModel } : {}),
    ...(modelVariant ? { modelVariant } : {}),
    ...(displayName ? { displayName } : {}),
    ...(notes ? { notes } : {}),
    ...(sourceUrl ? { sourceUrl } : {}),
    updatedAt: new Date().toISOString(),
  };

  const keys = buildLoraMetadataKeys(ref);
  const fileKeys = keys.filter((k) => k.startsWith('file:'));
  const stableKeys = keys.filter((k) => k.startsWith('file:') || k.startsWith('name:'));
  const targetKeys = fileKeys.length > 0 ? Array.from(new Set([...fileKeys, ...stableKeys])) : stableKeys.length > 0 ? stableKeys : keys;

  if (targetKeys.length > 0) {
    for (const k of targetKeys) {
      map[k] = entry;
    }
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(LORA_METADATA_STORAGE_KEY, JSON.stringify(map));
      }
      if (typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent('kora:lora-metadata-updated'));
      }
    } catch {
      // Ignore storage quota errors
    }
  }

  return entry;
}

export function isPromptTriggerIncluded(prompt: string, trigger: string): boolean {
  const cleanTrigger = trigger.trim().toLowerCase();
  if (!cleanTrigger) return false;
  return prompt
    .split(',')
    .map((part) => part.trim().toLowerCase())
    .some((part) => part === cleanTrigger);
}

export function togglePromptTrigger(prompt: string, trigger: string): string {
  const cleanTrigger = trigger.trim();
  if (!cleanTrigger) return prompt;
  const parts = prompt
    .split(',')
    .map((part) => part.trim())
    .filter(Boolean);
  const lowerTarget = cleanTrigger.toLowerCase();
  const has = parts.some((p) => p.toLowerCase() === lowerTarget);
  if (has) {
    return parts.filter((p) => p.toLowerCase() !== lowerTarget).join(', ');
  }
  return [...parts, cleanTrigger].join(', ');
}

export function insertAllPromptTriggers(prompt: string, triggers: string[]): string {
  const normalized = normalizeLoraTriggerWords(triggers);
  if (normalized.length === 0) return prompt;
  const parts = prompt
    .split(',')
    .map((part) => part.trim())
    .filter(Boolean);
  const seen = new Set(parts.map((p) => p.toLowerCase()));
  for (const t of normalized) {
    const key = t.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      parts.push(t);
    }
  }
  return parts.join(', ');
}

export function extractRecommendedLoraStrengthFromText(text?: string): number | undefined {
  if (!text) return undefined;
  const patterns = [
    /(?:recommended\s*(?:lora\s*)?(?:weight|strength)|lora\s*(?:weight|strength)|권장\s*(?:로라\s*)?(?:강도|가중치)|추천\s*(?:강도|가중치))\s*[:=~-]?\s*(-?\d+(?:\.\d+)?)(?:\s*(?:[-~to]+\s*(-?\d+(?:\.\d+)?)))?/i,
    /(?:weight|strength|강도)\s*[:=]\s*(-?\d+(?:\.\d+)?)(?:\s*(?:[-~]\s*(-?\d+(?:\.\d+)?)))?/i,
  ];
  for (const re of patterns) {
    const match = re.exec(text);
    if (!match) continue;
    const n1 = Number(match[1]);
    const n2 = match[2] ? Number(match[2]) : NaN;
    const picked =
      Number.isFinite(n1) && Number.isFinite(n2)
        ? Number(((n1 + n2) / 2).toFixed(2))
        : n1;
    if (Number.isFinite(picked) && picked >= 0.05 && picked <= 2.0) {
      return picked;
    }
  }
  return undefined;
}

export function extractLoraTriggersFromSafetensorsMetadata(
  metaInput: string | Record<string, unknown> | null | undefined
): string[] {
  if (!metaInput) return [];
  let meta: Record<string, unknown> | null = null;
  if (typeof metaInput === 'string') {
    try {
      const parsed = JSON.parse(metaInput);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        meta = parsed as Record<string, unknown>;
      }
    } catch {
      return [];
    }
  } else if (typeof metaInput === 'object' && !Array.isArray(metaInput)) {
    meta = metaInput;
  }
  if (!meta) return [];

  const directCandidates: string[] = [];
  for (const key of ['modelspec.trigger_phrase', 'trigger_words', 'ss_trigger_words']) {
    const val = meta[key];
    if (typeof val === 'string' && val.trim()) {
      directCandidates.push(val);
    } else if (Array.isArray(val)) {
      directCandidates.push(...val.filter((x): x is string => typeof x === 'string'));
    }
  }
  const direct = normalizeLoraTriggerWords(directCandidates);
  if (direct.length > 0) return direct.slice(0, 16);

  const rawFreq = meta.ss_tag_frequency;
  let freqObj: Record<string, unknown> | null = null;
  if (typeof rawFreq === 'string') {
    try {
      const parsed = JSON.parse(rawFreq);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        freqObj = parsed as Record<string, unknown>;
      }
    } catch {
      freqObj = null;
    }
  } else if (rawFreq && typeof rawFreq === 'object' && !Array.isArray(rawFreq)) {
    freqObj = rawFreq as Record<string, unknown>;
  }

  if (freqObj) {
    const counts = new Map<string, number>();
    for (const bucket of Object.values(freqObj)) {
      if (!bucket || typeof bucket !== 'object' || Array.isArray(bucket)) continue;
      for (const [tag, cnt] of Object.entries(bucket as Record<string, unknown>)) {
        const cleanTag = tag.replace(/\s+/g, ' ').trim();
        if (!cleanTag || cleanTag.length < 2 || /^\d+$/.test(cleanTag)) continue;
        const num = typeof cnt === 'number' && Number.isFinite(cnt) ? cnt : 1;
        counts.set(cleanTag, (counts.get(cleanTag) || 0) + num);
      }
    }
    if (counts.size > 0) {
      return Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 10)
        .map(([tag]) => tag);
    }
  }
  return [];
}

export function deleteLoraMetadata(ref: {
  id?: string;
  name?: string;
  filePath?: string;
  fileName?: string;
}): void {
  try {
    if (typeof localStorage === 'undefined') return;
    const map = loadLoraMetadataMap();
    const keys = buildLoraMetadataKeys(ref);
    const fileKey = normalizeModelMatchKey(ref.filePath || ref.fileName);
    const nameKey = normalizeModelMatchKey(ref.name);
    const allTargets = new Set<string>([
      ...keys,
      ...(fileKey ? [fileKey] : []),
      ...(nameKey ? [nameKey] : []),
    ]);
    let changed = false;
    for (const k of allTargets) {
      if (k && k in map) {
        delete map[k];
        changed = true;
      }
    }
    if (changed) {
      localStorage.setItem(LORA_METADATA_STORAGE_KEY, JSON.stringify(map));
      if (typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent('kora:lora-metadata-updated'));
      }
    }
  } catch {
    // Ignore storage errors
  }
}

export function normalizeLoraBaseModelLabel(raw?: string): string {
  const clean = String(raw || '').replace(/^base_model:/i, '').trim();
  if (!clean) return '';
  const lower = clean.toLowerCase();
  if (/illustrious/i.test(lower)) return 'Illustrious';
  if (/noobai|\bnoob\b/i.test(lower)) return 'NoobAI';
  if (/pony/i.test(lower)) return 'Pony';
  if (/flux\.?2|flux2/i.test(lower)) return 'Flux.2';
  if (/flux\.?1[\s._-]*s|flux1[\s._-]*schnell|flux[\s._-]*schnell/i.test(lower)) return 'Flux.1 S';
  if (/flux\.?1[\s._-]*d|flux1[\s._-]*dev|flux[\s._-]*dev|\bflux\b/i.test(lower)) return 'Flux.1 D';
  if (/anima/i.test(lower)) return 'Anima';
  if (/qwen[\s._-]*image/i.test(lower)) return 'Qwen-Image';
  if (/moss/i.test(lower)) return 'MOSS';
  if (/z[\s._-]*image/i.test(lower)) return 'Z-Image';
  if (/wan[\s._-]*2\.?2/i.test(lower)) return 'Wan 2.2';
  if (/wan[\s._-]*2\.?1|\bwan\b/i.test(lower)) return 'Wan 2.1';
  if (/sd[\s._-]*3\.?5/i.test(lower)) return 'SD 3.5';
  if (/sd[\s._-]*3(\.0)?\b/i.test(lower)) return 'SD 3';
  if (/chroma/i.test(lower)) return 'Chroma';
  if (/sdxl|stable[-_ ]?diffusion[-_ ]?xl|xl_base/i.test(lower)) return 'SDXL 1.0';
  if (/sd[\s._-]*1\.?5|sd15|v1[-_.]?5|sd_v1/i.test(lower)) return 'SD 1.5';
  return clean;
}

export function extractLoraBaseModelFromSafetensorsMetadata(
  metaInput: string | Record<string, unknown> | null | undefined,
  fileNameHint?: string
): string | undefined {
  let meta: Record<string, unknown> | null = null;
  if (typeof metaInput === 'string') {
    try {
      const parsed = JSON.parse(metaInput);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        meta = parsed as Record<string, unknown>;
      }
    } catch {
      meta = null;
    }
  } else if (metaInput && typeof metaInput === 'object' && !Array.isArray(metaInput)) {
    meta = metaInput;
  }

  if (meta) {
    const candidateFields = [
      'ss_base_model_version',
      'modelspec.architecture',
      'modelspec.base_model',
      'ss_sd_model_name',
      'modelspec.title',
    ];
    for (const key of candidateFields) {
      const val = meta[key];
      if (typeof val === 'string' && val.trim()) {
        const norm = normalizeLoraBaseModelLabel(val);
        if (norm) return norm;
      }
    }
    const netMod = typeof meta.ss_network_module === 'string' ? meta.ss_network_module : '';
    if (/flux/i.test(netMod)) return 'Flux.1 D';
    if (/sdxl/i.test(netMod)) return 'SDXL 1.0';
    if (String(meta.ss_v2 || '').toLowerCase() === 'true') return 'SD 2.1';
  }

  if (fileNameHint) {
    const inferred = normalizeLoraBaseModelLabel(
      fileNameHint.match(
        /(illustrious|noobai|pony|flux\.?2|flux\.?1[\s._-]*[ds]|flux|anima|qwen[-_ ]?image|moss|z[-_ ]?image|wan[\s._-]*2\.?[12]|sd[\s._-]*3\.?5|chroma|sdxl|sd15|sd1\.5)/i
      )?.[0]
    );
    if (inferred) return inferred;
  }
  return undefined;
}

export function inferLoraBaseModelFromHints(hints: {
  explicitBaseModel?: string;
  baseModels?: string[];
  tags?: string[];
  repoId?: string;
  fileName?: string;
}): string | undefined {
  if (hints.explicitBaseModel?.trim()) {
    return normalizeLoraBaseModelLabel(hints.explicitBaseModel);
  }
  for (const bm of hints.baseModels || []) {
    const norm = normalizeLoraBaseModelLabel(bm);
    if (norm) return norm;
  }
  for (const tg of hints.tags || []) {
    if (/^base_model:/i.test(tg)) {
      const raw = tg.replace(/^base_model:(?:adapter:|quantized:|finetune:)?/i, '');
      const norm = normalizeLoraBaseModelLabel(raw);
      if (norm) return norm;
    }
  }
  const combined = `${(hints.tags || []).join(' ')} ${hints.repoId || ''} ${hints.fileName || ''}`;
  const match = combined.match(
    /(illustrious|noobai|pony|flux\.?2|flux\.?1[\s._-]*[ds]|flux|anima|qwen[-_ ]?image|moss|z[-_ ]?image|wan[\s._-]*2\.?[12]|sd[\s._-]*3\.?5|chroma|sdxl|sd15|sd1\.5)/i
  );
  if (match?.[0]) {
    const norm = normalizeLoraBaseModelLabel(match[0]);
    if (norm) return norm;
  }
  return undefined;
}

export const VAULT_ASSET_DISPLAY_NAMES_KEY = 'kora_vault_asset_display_names_v1';

function buildVaultAssetNameKey(filePath: string): string {
  const clean = (filePath || '').trim();
  if (!clean) return '';
  return normalizeModelMatchKey(clean) || clean.toLowerCase();
}

export function loadVaultAssetDisplayNames(): Record<string, string> {
  try {
    if (typeof localStorage === 'undefined') return {};
    const raw = localStorage.getItem(VAULT_ASSET_DISPLAY_NAMES_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    return parsed as Record<string, string>;
  } catch {
    return {};
  }
}

export function getVaultAssetDisplayName(
  filePath: string,
  fallbackName: string,
  mapOverride?: Record<string, string>
): string {
  const map = mapOverride || loadVaultAssetDisplayNames();
  const key = buildVaultAssetNameKey(filePath);
  const rawKey = (filePath || '').trim().toLowerCase();
  const hit = (key && map[key]) || (rawKey && map[rawKey]);
  return typeof hit === 'string' && hit.trim() ? hit.trim() : fallbackName;
}

export function setVaultAssetDisplayName(filePath: string, displayName: string): void {
  try {
    if (typeof localStorage === 'undefined') return;
    const map = loadVaultAssetDisplayNames();
    const key = buildVaultAssetNameKey(filePath);
    const trimmed = (displayName || '').trim();
    if (!key) return;
    if (!trimmed) {
      delete map[key];
    } else {
      map[key] = trimmed;
    }
    localStorage.setItem(VAULT_ASSET_DISPLAY_NAMES_KEY, JSON.stringify(map));
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('kora:vault-asset-names-updated'));
    }
  } catch {
    // Ignore storage errors
  }
}

export function deleteVaultAssetDisplayName(filePath: string): void {
  setVaultAssetDisplayName(filePath, '');
}

/** Single source of truth for a main SD model's user-facing name (Model Hub rename wins). */
export function resolveSdModelDisplayName(
  model?: Pick<SdModelConfig, 'name' | 'checkpointPath' | 'diffusionModelPath' | 'kind'> | null,
  assetNameMap?: Record<string, string>
): string {
  if (!model) return '';
  if (model.kind !== 'api') {
    const primaryPath = (model.diffusionModelPath || model.checkpointPath || '').trim();
    if (primaryPath) {
      const custom = getVaultAssetDisplayName(primaryPath, '', assetNameMap);
      if (custom) return custom;
    }
  }
  return (
    (model.name || '').trim() ||
    stripModelFileExtension(model.diffusionModelPath || model.checkpointPath || '') ||
    'Model'
  );
}

export function resolveSdModelOriginalFileName(
  model?: Pick<SdModelConfig, 'checkpointPath' | 'diffusionModelPath'> | null
): string {
  const raw = (model?.diffusionModelPath || model?.checkpointPath || '').trim();
  return raw ? raw.split(/[\\/]/).pop() || '' : '';
}

/** LoRA display name: Model Hub metadata rename > vault asset rename > stored name > file name. */
export function resolveLoraDisplayName(
  ref: { id?: string; name?: string; filePath?: string; fileName?: string },
  loraMetaMap?: Record<string, LoraMetadataEntry>,
  assetNameMap?: Record<string, string>
): string {
  const metaName = getLoraMetadata(ref, loraMetaMap)?.displayName;
  if (metaName) return metaName;
  const pathKey = (ref.filePath || ref.fileName || '').trim();
  if (pathKey) {
    const custom = getVaultAssetDisplayName(pathKey, '', assetNameMap);
    if (custom) return custom;
  }
  return (
    (ref.name || '').trim() ||
    stripModelFileExtension(ref.filePath || ref.fileName || '') ||
    'LoRA'
  );
}

export function normalizeModelVariantTag(raw?: string | null): SdModelVariantTag | undefined {
  const clean = String(raw || '').trim().toLowerCase();
  if (clean === 'base' || clean === 'sft') return clean;
  return undefined;
}

/**
 * Resolve 'base' vs 'sft' conservatively:
 * 1) Explicit manual value always wins.
 * 2) Exact standalone tag in `tags` (unless both appear).
 * 3) Standalone token match after stripping file extensions (e.g. `.sft`) & `base_model:` prefix.
 *    If both `base` and `sft` match or neither matches, returns undefined (never mislabels).
 */
export function inferModelVariantTag(hints: {
  explicitVariant?: string | null;
  baseModel?: string;
  name?: string;
  filePath?: string;
  fileName?: string;
  tags?: string[];
  metadataText?: string;
}): SdModelVariantTag | undefined {
  const explicit = normalizeModelVariantTag(hints.explicitVariant);
  if (explicit) return explicit;

  if (Array.isArray(hints.tags) && hints.tags.length > 0) {
    const tagSet = new Set(hints.tags.map((t) => String(t || '').trim().toLowerCase()));
    const tagHasBase = tagSet.has('base');
    const tagHasSft = tagSet.has('sft');
    if (tagHasBase !== tagHasSft) return tagHasSft ? 'sft' : 'base';
  }

  const stripExt = (raw?: string): string => {
    const base = String(raw || '').trim().split(/[\\/]/).pop() || '';
    return base.replace(/\.(safetensors|sft|gguf|ckpt|pt|pth|bin|mnn|json|onnx)$/i, '');
  };

  const parts = [
    stripExt(hints.filePath),
    stripExt(hints.fileName),
    String(hints.name || '').replace(/\.(safetensors|sft|gguf|ckpt|pt|pth|bin)$/i, ''),
    String(hints.baseModel || '').replace(/\bbase_model\s*:/gi, ' '),
    String(hints.metadataText || '').replace(/\bbase_model\s*:/gi, ' '),
  ]
    .filter(Boolean)
    .join(' ');

  if (!parts.trim()) return undefined;
  const hasSft = /(?:^|[\s._\-/(\[])sft(?:$|[\s._\-/)\]]|v?\d)/i.test(parts);
  const hasBase = /(?:^|[\s._\-/(\[])base(?:$|[\s._\-/)\]]|v?\d)/i.test(parts);
  if (hasSft && hasBase) return undefined;
  if (hasSft) return 'sft';
  if (hasBase) return 'base';
  return undefined;
}

export function resolveSdModelVariantTag(
  model?: Pick<SdModelConfig, 'modelVariant' | 'name' | 'checkpointPath' | 'diffusionModelPath' | 'tags' | 'kind'> | null
): SdModelVariantTag | undefined {
  if (!model || model.kind === 'api') return undefined;
  return inferModelVariantTag({
    explicitVariant: model.modelVariant,
    name: model.name,
    filePath: model.diffusionModelPath || model.checkpointPath,
    tags: model.tags,
  });
}

export function resolveLoraVariantTag(
  ref: { id?: string; name?: string; filePath?: string; fileName?: string },
  loraMeta?: Pick<LoraMetadataEntry, 'modelVariant' | 'baseModel'> | null
): SdModelVariantTag | undefined {
  return inferModelVariantTag({
    explicitVariant: loraMeta?.modelVariant,
    baseModel: loraMeta?.baseModel,
    name: ref.name,
    filePath: ref.filePath,
    fileName: ref.fileName,
  });
}
