import { useSyncExternalStore } from 'react';
import { Capacitor, CapacitorHttp } from '@capacitor/core';
import { boundedUnzipBytes } from './fileParsers';
import type {
  ActiveLoraItem,
  ComfyWorkflowOverrides,
  CustomImageApiProtocol,
  EngineSettings,
  GeneratedImageItem,
  ImageBackendMode,
  LocalModel,
  PromptRefineEngineMode,
  SdStudioSettings,
} from './types/studio';
import {
  autoPairFamilyEncodersAndVae,
  buildHubComponentCandidates,
  computeAdaptiveDitFlowShift,
  createHttpStatusError,
  detectSdModelFamily,
  getEffectiveActiveSdLoras,
  getErrorHttpStatus,
  getMissingRequiredSdComponents,
  getSelectedSdModelConfig,
  HTML_RESPONSE_ERROR_MESSAGE,
  isFlowMatchingDitFamily,
  isLikelyHtmlResponse,
  isQuantizedSdWeightType,
  isQwenImage21TurboModel,
  isSdModelConvertibleToGguf,
  isSdVaultModelPath,
  normalizeModelMatchKey,
  normalizeSdStepCacheMode,
  normalizeSdTaeDecodeMode,
  normalizeSdWeightType,
  parseCustomSigmasList,
  parseSafeJsonResponse,
  QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS,
  resolveEffectiveSdSettingsForModel,
  resolveEffectiveSdStepCache,
  resolveSdStudioSettings,
  resolveSharedSdFilePath,
  sanitizeSdCppPromptAttention,
  syncSdModelsRegistry,
} from './sdStudioHelpers';
import {
  applyComfyWorkflowOverridesToGraph,
  buildComfyOverridesFromExtractedSpec,
  loadCachedComfyWorkflowSchema,
  type ComfyApiGraphLike,
  type ComfyDynamicOverrideSpec,
} from './comfyWorkflowControls';
import {
  buildHttpFallbackUrl,
  buildHttpsUpgradeUrl,
  deriveChatCompletionsUrl,
  deriveModelsUrl,
  getNativeWebViewFetch,
  getWebProxyAuthHeaders,
  isLocalOrLanUrl,
  isLoopbackHttpUrl,
  isPlainHttpNetworkFailure,
  isPlainHttpToHttpsPortResponse,
  isPrivateOrLocalCleartextAllowed,
  isTlsProtocolMismatchError,
  normalizeUrl,
  parseExtraHeadersJson,
  recordHttpFallbackForOrigin,
  recordHttpsUpgradeForOrigin,
  resolveEffectiveHttpUrl,
  sanitizeBearerToken,
  sendLocalLlmChat,
} from './localBackends';
import { getImageHubAdapters, imageHubNativeBridge } from './adapters';
import type { SdServerRuntimeStatus } from './nativeBridge';
const {
  getLocalSdAuthToken,
  isNativeAndroidApp,
  KoraOnDevice,
  setLocalSdAuthToken,
} = imageHubNativeBridge;
import {
  dedicateResourcesForLocalImageGeneration,
  hasActiveLocalImageSlot,
  runWithImageBackendLifecycle,
  runWithLocalLlmLifecycle,
} from './onDeviceLifecycle';
import { probeImageDimensions, saveGalleryImageToIdb } from './imageGalleryIdb';

export interface ImageGenerationProgress {
  step?: number;
  totalSteps?: number;
  percent?: number;
  etaSeconds?: number;
  secPerStep?: number;
  phase?: string;
  accelerator?: string;
  fallbackReason?: string;
  diagSummary?: string;
  timingSummary?: string;
  previewDataUrl?: string;
  lastLog?: string;
  logTail?: string;
  alive?: boolean;
  exitCode?: number;
  backendKind?: string;
  cliArgsSummary?: string;
  stage?: string;
  stageElapsedMs?: number;
  lastLogAgeMs?: number;
  httpStatus?: number;
}

export interface GenerateImageParams {
  prompt: string;
  negativePrompt?: string;
  initImageDataUrl?: string;
  /** When true (e.g. Chat scene generation), pass ONLY prompt (+ negative if non-empty + seed) and preserve external tool's model/LoRA/parameter settings */
  promptOnly?: boolean;
  /** Per-character ComfyUI API workflow JSON override (highest priority when set) */
  overrideComfyWorkflowJson?: string;
  overrideComfyWorkflowName?: string;
  comfyPromptMode?: 'append' | 'replace';
  /** Non-destructive node overrides (Model/CLIP/VAE & LoRA nodes) for per-character ComfyUI workflow */
  overrideComfyWorkflowOverrides?: ComfyWorkflowOverrides;
  /** Dynamic Model/CLIP/VAE & LoRA override extracted from image metadata or user modal */
  comfyDynamicModelLoraOverride?: ComfyDynamicOverrideSpec;
  /** When true, also injects resolution/steps/CFG/sampler/scheduler into ComfyUI workflow nodes */
  comfyApplyGenerationParams?: boolean;
  /** Optional runtime ControlNet reference image (data URL) for Lana / sd backend */
  sdControlNetImageDataUrl?: string;
  /** Optional runtime IP-Adapter reference image (data URL) for Lana / sd backend */
  sdIpAdapterImageDataUrl?: string;
  /** Optional explicit batch count for a single native generation request (defaults to 1) */
  batchCount?: number;
  signal?: AbortSignal;
  onProgress?: (progress: ImageGenerationProgress) => void;
  onSdModelConverted?: (info: {
    modelId: string;
    field: 'ditModelPath' | 'checkpointPath';
    convertedPath: string;
    weightType: string;
  }) => void;
}

export interface ImmutableImageGenerationSnapshot {
  readonly prompt: string;
  readonly negativePrompt: string;
  readonly seed: number;
  readonly steps: number;
  readonly cfgScale: number;
  readonly sampler: string;
  readonly scheduler: string;
  readonly effectiveCacheMode: string;
  readonly backend: ImageBackendMode;
  readonly model: string;
  readonly width: number;
  readonly height: number;
  readonly capturedAt: string;
}

export interface GenerateImageResult {
  dataUrl: string;
  seed: number;
  model: string;
  backend: ImageBackendMode;
  timingSummary?: string;
  nativePath?: string;
  thumbnailDataUrl?: string;
  width?: number;
  height?: number;
  fileSize?: number;
  mimeType?: string;
  flatDecodeDetected?: boolean;
  readonly generationSnapshot?: ImmutableImageGenerationSnapshot;
}

export function captureImageGenerationSnapshot(
  settings: EngineSettings,
  params: Pick<GenerateImageParams, 'prompt' | 'negativePrompt' | 'promptOnly'>,
  resolvedSeed?: number
): ImmutableImageGenerationSnapshot {
  const effectiveSettings =
    settings.imageBackend === 'sd' ? resolveEffectiveSdSettingsForModel(settings) : settings;
  const sdStudio = resolveSdStudioSettings(effectiveSettings.sdStudio);
  const selectedModel =
    effectiveSettings.imageBackend === 'sd'
      ? getSelectedSdModelConfig(effectiveSettings)
      : null;
  const rawPrompt = String(params.prompt || '').trim();
  const effectivePrompt =
    !params.promptOnly && effectiveSettings.imgPromptPrefix?.trim()
      ? combineImagePrompt(effectiveSettings.imgPromptPrefix.trim(), rawPrompt)
      : rawPrompt;
  const negativePrompt = String(
    params.negativePrompt ?? effectiveSettings.imgNegativePrompt ?? ''
  ).trim();
  const steps = Math.max(1, Math.min(1000, Math.round(Number(effectiveSettings.imgSteps) || 20)));
  const cfgScale = Number.isFinite(effectiveSettings.imgCfgScale)
    ? effectiveSettings.imgCfgScale
    : 7;
  const sampler = String(effectiveSettings.imgSampler || 'default').trim() || 'default';
  const scheduler = String(effectiveSettings.imgScheduler || 'default').trim() || 'default';
  const seed =
    typeof resolvedSeed === 'number' && Number.isFinite(resolvedSeed)
      ? Math.trunc(resolvedSeed)
      : Number.isFinite(effectiveSettings.imgSeed)
        ? Math.trunc(effectiveSettings.imgSeed)
        : -1;
  const resolvedCache =
    effectiveSettings.imageBackend === 'sd'
      ? resolveEffectiveSdStepCache(sdStudio.stepCache, steps)
      : null;
  const effectiveCacheMode = resolvedCache ? resolvedCache.cacheMode : 'none';
  const model =
    effectiveSettings.imageBackend === 'sd'
      ? selectedModel?.name || effectiveSettings.sdModelName?.trim() || '온디바이스 이미지'
      : effectiveSettings.imageBackend === 'openrouter'
        ? effectiveSettings.openRouterImageModel || 'openrouter'
        : effectiveSettings.imageBackend === 'novelai'
          ? effectiveSettings.novelAiModel || 'novelai'
          : effectiveSettings.imageBackend === 'forge'
            ? effectiveSettings.forgeModelName || 'forge'
            : effectiveSettings.imageBackend === 'comfyui'
              ? effectiveSettings.comfyModelName || 'comfyui'
              : effectiveSettings.customImageApiModel || 'custom_api';
  return Object.freeze({
    prompt: effectivePrompt,
    negativePrompt,
    seed,
    steps,
    cfgScale,
    sampler,
    scheduler,
    effectiveCacheMode,
    backend: effectiveSettings.imageBackend,
    model,
    width: Math.max(64, Math.round(Number(effectiveSettings.imgWidth) || 512)),
    height: Math.max(64, Math.round(Number(effectiveSettings.imgHeight) || 512)),
    capturedAt: new Date().toISOString(),
  });
}

export interface ImageBackendProbeResult {
  ok: boolean;
  latencyMs: number;
  message: string;
  models?: string[];
  samplers?: string[];
  schedulers?: string[];
  hasLastUsedWorkflow?: boolean;
  comfyCatalog?: {
    checkpoints: string[];
    unets: string[];
    clips: string[];
    clipTypes: string[];
    vaes: string[];
    loras: string[];
  };
}

export interface SamplerOption {
  value: string;
  label: string;
  forge?: string;
  comfy?: string;
  nai?: string;
}

export interface SchedulerOption {
  value: string;
  label: string;
  forge?: string;
  comfy?: string;
  nai?: string;
}

/**
 * Full 2026 verified sampler suite (SD + Forge + ComfyUI + NovelAI V5)
 */
export const ALL_IMAGE_SAMPLERS: SamplerOption[] = [
  { value: 'default', label: '모델 기본값', forge: 'Euler a', comfy: 'euler', nai: 'k_euler_ancestral' },
  { value: 'euler_a', label: 'Euler a · 범용·애니메이션', forge: 'Euler a', comfy: 'euler_ancestral', nai: 'k_euler_ancestral' },
  { value: 'euler', label: 'Euler · Flow·DiT 권장', forge: 'Euler', comfy: 'euler', nai: 'k_euler' },
  { value: 'heun', label: 'Heun', forge: 'Heun', comfy: 'heun', nai: 'k_euler' },
  { value: 'dpm2', label: 'DPM2', forge: 'DPM2', comfy: 'dpm_2', nai: 'k_dpm_2' },
  { value: 'dpm++2s_a', label: 'DPM++ 2S Ancestral', forge: 'DPM++ 2S a', comfy: 'dpmpp_2s_ancestral', nai: 'k_dpmpp_2s_ancestral' },
  { value: 'dpm++2m', label: 'DPM++ 2M', forge: 'DPM++ 2M', comfy: 'dpmpp_2m', nai: 'k_dpmpp_2m' },
  { value: 'dpm++2mv2', label: 'DPM++ 2M v2', forge: 'DPM++ 2M', comfy: 'dpmpp_2m', nai: 'k_dpmpp_2m' },
  { value: 'dpm++2m_sde', label: 'DPM++ 2M SDE', forge: 'DPM++ 2M SDE', comfy: 'dpmpp_2m_sde', nai: 'k_dpmpp_2m_sde' },
  { value: 'dpm++3m_sde', label: 'DPM++ 3M SDE', forge: 'DPM++ 3M SDE', comfy: 'dpmpp_3m_sde', nai: 'k_dpmpp_2m_sde' },
  { value: 'dpm++_sde', label: 'DPM++ SDE', forge: 'DPM++ SDE', comfy: 'dpmpp_sde', nai: 'k_dpmpp_sde' },
  { value: 'res_multistep', label: 'RES Multistep · DiT·Flux 2·MOSS', forge: 'Restart', comfy: 'res_multistep', nai: 'k_euler' },
  { value: 'res_2s', label: 'RES 2S · 고정밀 DiT', forge: 'Restart', comfy: 'res_2s', nai: 'k_euler' },
  { value: 'er_sde', label: 'ER-SDE · Anima·Flow', forge: 'DPM++ 2M SDE', comfy: 'er_sde', nai: 'k_dpmpp_2m_sde' },
  { value: 'euler_cfg_pp', label: 'Euler CFG++', forge: 'Euler', comfy: 'euler_cfg_pp', nai: 'k_euler' },
  { value: 'euler_a_cfg_pp', label: 'Euler a CFG++', forge: 'Euler a', comfy: 'euler_ancestral_cfg_pp', nai: 'k_euler_ancestral' },
  { value: 'ipndm', label: 'iPNDM', forge: 'PLMS', comfy: 'ipndm', nai: 'k_euler' },
  { value: 'ipndm_v', label: 'iPNDM-v', forge: 'PLMS', comfy: 'ipndm_v', nai: 'k_euler' },
  { value: 'lcm', label: 'LCM · 저스텝 고속', forge: 'LCM', comfy: 'lcm', nai: 'k_euler' },
  { value: 'tcd', label: 'TCD · 증류 고속', forge: 'TCD', comfy: 'tcd', nai: 'k_euler' },
  { value: 'ddim_trailing', label: 'DDIM Trailing', forge: 'DDIM', comfy: 'ddim', nai: 'ddim_v3' },
  { value: 'ddim', label: 'DDIM', forge: 'DDIM', comfy: 'ddim', nai: 'ddim_v3' },
  { value: 'lms', label: 'LMS', forge: 'LMS', comfy: 'lms', nai: 'k_euler' },
  { value: 'uni_pc', label: 'UniPC', forge: 'UniPC', comfy: 'uni_pc', nai: 'k_euler' },
  { value: 'uni_pc_bh2', label: 'UniPC BH2', forge: 'UniPC', comfy: 'uni_pc_bh2', nai: 'k_euler' },
];

/**
 * Full 2026 verified scheduler suite (SD + Forge + ComfyUI + NovelAI V5)
 */
export const ALL_IMAGE_SCHEDULERS: SchedulerOption[] = [
  { value: 'default', label: '모델 기본값', forge: 'Automatic', comfy: 'normal', nai: 'karras' },
  { value: 'karras', label: 'Karras · SDXL·Illustrious', forge: 'Karras', comfy: 'karras', nai: 'karras' },
  { value: 'simple', label: 'Simple · FLUX·Z-Image·MOSS', forge: 'Simple', comfy: 'simple', nai: 'native' },
  { value: 'beta', label: 'Beta · DiT 세부 묘사', forge: 'Beta', comfy: 'beta', nai: 'karras' },
  { value: 'sgm_uniform', label: 'SGM Uniform · Turbo·Lightning', forge: 'SGM Uniform', comfy: 'sgm_uniform', nai: 'native' },
  { value: 'discrete', label: 'Discrete / Normal', forge: 'Normal', comfy: 'normal', nai: 'native' },
  { value: 'exponential', label: 'Exponential', forge: 'Exponential', comfy: 'exponential', nai: 'exponential' },
  { value: 'polyexponential', label: 'Polyexponential · NovelAI·Forge', forge: 'Polyexponential', comfy: 'exponential', nai: 'polyexponential' },
  { value: 'ays', label: 'AYS · 저스텝 보정', forge: 'Align Your Steps', comfy: 'ays', nai: 'karras' },
  { value: 'gits', label: 'GITS', forge: 'GITS', comfy: 'gits', nai: 'karras' },
  { value: 'lcm', label: 'LCM', forge: 'LCM', comfy: 'normal', nai: 'native' },
  { value: 'flux2', label: 'FLUX 2', forge: 'Simple', comfy: 'simple', nai: 'native' },
  { value: 'flux', label: 'FLUX', forge: 'Simple', comfy: 'simple', nai: 'native' },
  { value: 'kl_optimal', label: 'KL Optimal', forge: 'KL Optimal', comfy: 'kl_optimal', nai: 'karras' },
  { value: 'bong_tangent', label: 'Bong Tangent · Anima·DiT', forge: 'Beta', comfy: 'bong_tangent', nai: 'karras' },
  { value: 'ddim_uniform', label: 'DDIM Uniform', forge: 'DDIM', comfy: 'ddim_uniform', nai: 'native' },
  { value: 'native', label: 'Native · NovelAI V5', forge: 'Automatic', comfy: 'normal', nai: 'native' },
];

export function mapSamplerForBackend(rawSampler: string, backend: ImageBackendMode): string {
  const clean = (rawSampler || 'euler_a').trim();
  const normalizedAlias = clean.toLowerCase() === 'dpm' ? 'dpm++2m' : clean;
  const found = ALL_IMAGE_SAMPLERS.find(
    (s) =>
      s.value.toLowerCase() === normalizedAlias.toLowerCase() ||
      s.forge?.toLowerCase() === normalizedAlias.toLowerCase() ||
      s.comfy?.toLowerCase() === normalizedAlias.toLowerCase() ||
      s.nai?.toLowerCase() === normalizedAlias.toLowerCase()
  );
  if (!found) return clean;
  if (backend === 'forge') {
    return found.forge || clean;
  }
  if (backend === 'sd') {
    return found.value || clean;
  }
  if (backend === 'comfyui') return found.comfy || clean;
  if (backend === 'novelai') return found.nai || 'k_euler_ancestral';
  return clean;
}

export function mapSchedulerForBackend(rawScheduler: string, backend: ImageBackendMode): string {
  const clean = (rawScheduler || 'default').trim();
  const found = ALL_IMAGE_SCHEDULERS.find(
    (s) =>
      s.value.toLowerCase() === clean.toLowerCase() ||
      s.forge?.toLowerCase() === clean.toLowerCase() ||
      s.comfy?.toLowerCase() === clean.toLowerCase() ||
      s.nai?.toLowerCase() === clean.toLowerCase()
  );
  if (!found) return clean;
  if (backend === 'forge') {
    return found.forge || 'Automatic';
  }
  if (backend === 'sd') {
    return found.value || clean;
  }
  if (backend === 'comfyui') return found.comfy || 'normal';
  if (backend === 'novelai') return found.nai || 'karras';
  return clean;
}

/**
 * Three-stage prompt assembler:
 *   1) Style Prefix (`prefix`)
 *   2) Character Card Fixed Appearance + Selected Outfit (`fixedAppearance`, `selectedOutfit`)
 *   3) LLM Scene Description (`scenePrompt`)
 * Empty stages/slots, duplicate commas (`, ,`), and exact duplicate tokens across stages are stripped cleanly.
 */
export function assembleThreeStageImagePrompt(stages: {
  prefix?: string;
  fixedAppearance?: string;
  selectedOutfit?: string;
  scenePrompt?: string;
}): string {
  const orderedStages = [
    stages.prefix,
    stages.fixedAppearance,
    stages.selectedOutfit,
    stages.scenePrompt,
  ];
  const seen = new Set<string>();
  const tokens: string[] = [];

  for (const stage of orderedStages) {
    if (!stage || !stage.trim()) continue;
    for (const rawPart of stage.split(',')) {
      const cleaned = rawPart.trim();
      if (!cleaned) continue;
      const key = cleaned.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      tokens.push(cleaned);
    }
  }

  return tokens.join(', ');
}

/**
 * Cleanly combines Prefix Prompt + Positive Prompt without duplicate commas
 */
export function combineImagePrompt(prefix: string, positive: string): string {
  return assembleThreeStageImagePrompt({ prefix, scenePrompt: positive });
}

/**
 * Centralized API token resolver — all API keys are edited ONLY in 설정 → 모델 · API
 */
export function getEffectiveImageToken(
  settings: EngineSettings,
  backend: ImageBackendMode = settings.imageBackend
): string {
  switch (backend) {
    case 'sd':
      return sanitizeBearerToken(settings.sdAccessToken);
    case 'openrouter':
      return (
        sanitizeBearerToken(settings.imageAccessToken) ||
        sanitizeBearerToken(settings.llmAccessToken)
      );
    case 'novelai':
      return sanitizeBearerToken(settings.novelAiAccessToken);
    case 'forge':
      return sanitizeBearerToken(settings.forgeAccessToken);
    case 'comfyui':
      return sanitizeBearerToken(settings.comfyAccessToken);
    case 'custom_api':
      return sanitizeBearerToken(settings.customImageAccessToken);
    default:
      return '';
  }
}

export function appendActiveLorasToPrompt(
  basePrompt: string,
  activeLoras: ActiveLoraItem[] = []
): string {
  let out = basePrompt.trim();
  for (const lora of activeLoras) {
    if (lora.enabled === false) continue;
    const cleanName = lora.name
      .replace(/\.(safetensors|ckpt|pt|gguf)$/i, '')
      .trim();
    if (!cleanName || !Number.isFinite(lora.weight) || lora.weight === 0) continue;
    const tagPattern = new RegExp(`<lora:${cleanName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}:`, 'i');
    if (!tagPattern.test(out)) {
      const weightStr = Number(lora.weight).toFixed(2).replace(/\.?0+$/, '');
      out = `${out}${out ? ', ' : ''}<lora:${cleanName}:${weightStr}>`;
    }
  }
  return out;
}

/**
 * Verified 2026-11 latest OpenRouter multimodal image generation models
 */
export const LATEST_OPENROUTER_IMAGE_MODELS = [
  {
    id: 'google/gemini-nano-banana-2.1',
    label: 'Google: Nano Banana 2.1 · 2026.10',
  },
  {
    id: 'google/gemini-3.1-flash-image',
    label: 'Google: Nano Banana 2 · Gemini 3.1 Flash Image',
  },
  {
    id: 'google/gemini-3.1-flash-lite-image',
    label: 'Google: Nano Banana 2 Lite · Gemini 3.1 Flash Lite Image',
  },
  {
    id: 'google/gemini-3-pro-image',
    label: 'Google: Nano Banana Pro · Gemini 3 Pro Image',
  },
  {
    id: 'openai/gpt-5.4-image-2',
    label: 'OpenAI: GPT-5.4 Image 2',
  },
  {
    id: 'openai/gpt-5-image',
    label: 'OpenAI: GPT-5 Image',
  },
  {
    id: 'openai/gpt-5-image-mini',
    label: 'OpenAI: GPT-5 Image Mini',
  },
];

/**
 * Verified 2026 NovelAI Diffusion V5 & V4.5 official API model IDs
 */
export const LATEST_NOVELAI_MODELS = [
  { id: 'nai-diffusion-5-full', label: 'NovelAI Diffusion V5 Full · 다국어·자연어' },
  {
    id: 'nai-diffusion-5-full-medium',
    label: 'NovelAI Diffusion V5 Medium · 14스텝 고속',
  },
  { id: 'nai-diffusion-5-curated', label: 'NovelAI Diffusion V5 Curated' },
  { id: 'nai-diffusion-4-5-full', label: 'NovelAI Diffusion V4.5 Full' },
  { id: 'nai-diffusion-4-5-curated', label: 'NovelAI Diffusion V4.5 Curated' },
];

/**
 * Verified 2026 Custom / OpenAI-Compatible / Gemini REST presets ("기타" quick templates)
 */
export const CUSTOM_IMAGE_API_TEMPLATES: Array<{
  label: string;
  url: string;
  protocol: CustomImageApiProtocol;
  sampleModel: string;
}> = [
  {
    label: 'OpenAI',
    url: 'https://api.openai.com/v1/images/generations',
    protocol: 'openai_images',
    sampleModel: 'gpt-image-2.6-sunburst',
  },
  {
    label: 'Together AI · Flux 2 · Qwen-Image 2.1 · Z-Image',
    url: 'https://api.together.xyz/v1/images/generations',
    protocol: 'openai_images',
    sampleModel: 'black-forest-labs/FLUX.2-pro',
  },
  {
    label: 'Google Gemini / Imagen REST',
    url: 'https://generativelanguage.googleapis.com/v1beta',
    protocol: 'gemini_rest',
    sampleModel: 'gemini-3.1-flash-image-preview',
  },
  {
    label: 'xAI Grok Image',
    url: 'https://api.x.ai/v1/images/generations',
    protocol: 'openai_images',
    sampleModel: 'grok-2-image',
  },
  {
    label: '원격 SD WebUI',
    url: 'https://your-tunnel-host.example/sdapi/v1/txt2img',
    protocol: 'sdapi',
    sampleModel: '',
  },
  {
    label: '직접 입력',
    url: '',
    protocol: 'openai_images',
    sampleModel: '',
  },
];

function createAbortError(): Error {
  const err = new Error('이미지 생성이 취소되었습니다.');
  err.name = 'AbortError';
  return err;
}

async function imageFetchOnce(
  url: string,
  init: RequestInit,
  timeoutMs = 0,
  externalSignal?: AbortSignal
): Promise<Response> {
  if (externalSignal?.aborted) {
    throw createAbortError();
  }
  const hasTimeout = typeof timeoutMs === 'number' && Number.isFinite(timeoutMs) && timeoutMs > 0;

  if (isNativeAndroidApp()) {
    if (url.toLowerCase().startsWith('http://') && !isPrivateOrLocalCleartextAllowed(url)) {
      throw new Error('공개 인터넷 주소는 HTTPS(https://)만 허용됩니다. 사설 LAN/Tailscale 주소만 HTTP 연결이 가능합니다.');
    }
    // Use real WebView fetch with AbortController for loopback local endpoints so cancel closes the socket
    const webViewFetch = isLoopbackHttpUrl(url) ? getNativeWebViewFetch() : null;
    if (webViewFetch) {
      const controller = new AbortController();
      const timer = hasTimeout ? setTimeout(() => controller.abort(), timeoutMs) : null;
      const onAbort = () => controller.abort();
      if (externalSignal) {
        externalSignal.addEventListener('abort', onAbort, { once: true });
      }
      try {
        return await webViewFetch(url, { ...init, signal: controller.signal });
      } catch (err) {
        if (externalSignal?.aborted) throw createAbortError();
        if (controller.signal.aborted) {
          throw new Error(`요청 시간 초과 (${Math.round(timeoutMs / 1000)}초)`);
        }
        throw err;
      } finally {
        if (timer !== null) clearTimeout(timer);
        if (externalSignal) externalSignal.removeEventListener('abort', onAbort);
      }
    }

    const { signal: _ignored, ...cleanInit } = init;
    void _ignored;
    return new Promise<Response>((resolve, reject) => {
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | null = null;
      const cleanup = () => {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        if (externalSignal) externalSignal.removeEventListener('abort', onAbort);
      };
      const finishResolve = (res: Response) => {
        if (settled) {
          try {
            void res.body?.cancel?.();
          } catch {
            // ignore late response body cancel failure
          }
          return;
        }
        settled = true;
        cleanup();
        resolve(res);
      };
      const finishReject = (err: unknown) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      };
      const onAbort = () => {
        finishReject(createAbortError());
      };
      if (hasTimeout) {
        timer = setTimeout(
          () => finishReject(new Error(`요청 시간 초과 (${Math.round(timeoutMs / 1000)}초)`)),
          timeoutMs
        );
      }
      if (externalSignal) {
        if (externalSignal.aborted) {
          finishReject(createAbortError());
          return;
        }
        externalSignal.addEventListener('abort', onAbort, { once: true });
      }
      fetch(url, cleanInit).then(finishResolve, finishReject);
    });
  }

  const controller = new AbortController();
  const timer = hasTimeout ? setTimeout(() => controller.abort(), timeoutMs) : null;
  const onAbort = () => controller.abort();
  if (externalSignal) {
    externalSignal.addEventListener('abort', onAbort, { once: true });
  }
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (externalSignal?.aborted) throw createAbortError();
    if (controller.signal.aborted) {
      throw new Error(`요청 시간 초과 (${Math.round(timeoutMs / 1000)}초)`);
    }
    throw err;
  } finally {
    if (timer !== null) clearTimeout(timer);
    if (externalSignal) externalSignal.removeEventListener('abort', onAbort);
  }
}

async function imageFetch(
  url: string,
  init: RequestInit,
  timeoutMs = 0,
  externalSignal?: AbortSignal
): Promise<Response> {
  const effectiveUrl = resolveEffectiveHttpUrl(url);
  try {
    const res = await imageFetchOnce(effectiveUrl, init, timeoutMs, externalSignal);
    if (effectiveUrl.startsWith('http://') && (await isPlainHttpToHttpsPortResponse(res))) {
      const upgraded = buildHttpsUpgradeUrl(effectiveUrl);
      if (upgraded) {
        const retryRes = await imageFetchOnce(upgraded, init, timeoutMs, externalSignal);
        recordHttpsUpgradeForOrigin(effectiveUrl);
        return retryRes;
      }
    }
    return res;
  } catch (err) {
    if (!externalSignal?.aborted) {
      if (effectiveUrl.startsWith('https://') && isTlsProtocolMismatchError(err)) {
        const fallbackUrl = buildHttpFallbackUrl(effectiveUrl);
        if (fallbackUrl) {
          const retryRes = await imageFetchOnce(fallbackUrl, init, timeoutMs, externalSignal);
          recordHttpFallbackForOrigin(effectiveUrl);
          return retryRes;
        }
      } else if (effectiveUrl.startsWith('http://') && isPlainHttpNetworkFailure(err)) {
        const upgradedUrl = buildHttpsUpgradeUrl(effectiveUrl);
        if (upgradedUrl) {
          const retryRes = await imageFetchOnce(upgradedUrl, init, timeoutMs, externalSignal);
          recordHttpsUpgradeForOrigin(effectiveUrl);
          return retryRes;
        }
      }
    }
    throw err;
  }
}

export function uint8ToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...sub);
  }
  return btoa(binary);
}

function base64ToUint8(b64: string): Uint8Array {
  const clean = b64.replace(/^data:[^;]+;base64,/, '').replace(/\s+/g, '');
  const bin = atob(clean);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

export function detectImageMime(bytes: Uint8Array): string {
  if (bytes.length >= 4 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e) {
    return 'image/png';
  }
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8) {
    return 'image/jpeg';
  }
  if (
    bytes.length >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45
  ) {
    return 'image/webp';
  }
  return 'image/png';
}

function detectImageMimeFromBase64(b64: string): string {
  try {
    const head = b64.slice(0, 96).replace(/^data:[^;]+;base64,/, '').replace(/\s+/g, '');
    if (head.length < 16) return 'image/png';
    const bin = atob(head.slice(0, 16));
    const header = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      header[i] = bin.charCodeAt(i);
    }
    return detectImageMime(header);
  } catch {
    return 'image/png';
  }
}

async function resolveImageSourceToBase64(src: string): Promise<string> {
  if (!src) return '';
  if (src.startsWith('data:')) {
    return stripDataUrlPrefix(src);
  }
  if (/^(https?:|blob:|capacitor:)/i.test(src)) {
    const fetcher = getNativeWebViewFetch() || fetch;
    const res = await fetcher(src);
    if (!res.ok) {
      throw createHttpStatusError(res.status, undefined, '이미지 소스를 불러오지 못했습니다');
    }
    const buf = new Uint8Array(await res.arrayBuffer());
    return uint8ToBase64(buf);
  }
  return stripDataUrlPrefix(src);
}

function stripDataUrlPrefix(dataUrl: string): string {
  return dataUrl.replace(/^data:[^;]+;base64,/, '');
}

function ensureDataUrl(rawBase64OrUrl: string, fallbackMime = 'image/png'): string {
  const trimmed = rawBase64OrUrl.trim();
  if (trimmed.startsWith('data:image/')) return trimmed;
  return `data:${fallbackMime};base64,${trimmed}`;
}

export async function resolveRemoteOrJsonCall(options: {
  targetUrl: string;
  method?: 'GET' | 'POST';
  token?: string;
  extraHeaders?: Record<string, string>;
  payload?: Record<string, unknown>;
  expectBinary?: boolean;
  noCache?: boolean;
  timeoutMs?: number;
  signal?: AbortSignal;
}): Promise<{
  isBinary: boolean;
  contentType: string;
  data?: unknown;
  bytes?: Uint8Array;
  linkHeader?: string;
}> {
  const {
    targetUrl,
    method = 'POST',
    token,
    extraHeaders = {},
    payload,
    expectBinary = false,
    noCache = false,
    timeoutMs = 0,
    signal,
  } = options;

  const isLocal = isLocalOrLanUrl(targetUrl);
  const direct = isLocal || isNativeAndroidApp();

  if (direct) {
    const headers: Record<string, string> = {
      Accept: expectBinary ? '*/*' : 'application/json',
      ...(method === 'POST' ? { 'Content-Type': 'application/json' } : {}),
    };
    const cleanToken = sanitizeBearerToken(token);
    if (cleanToken) {
      if (
        isLocal &&
        cleanToken.includes(':') &&
        !/^(sk-|pst-|hf_|eyJ)/i.test(cleanToken)
      ) {
        headers.Authorization = `Basic ${btoa(cleanToken)}`;
      } else {
        headers.Authorization = `Bearer ${cleanToken}`;
      }
    }
    if (targetUrl.toLowerCase().includes('openrouter.ai')) {
      headers['HTTP-Referer'] = 'https://kora-studio.local';
      headers['X-Title'] = 'Kora Studio';
    }
    Object.assign(headers, extraHeaders);

    if (isNativeAndroidApp() && expectBinary && method === 'POST' && !isLoopbackHttpUrl(targetUrl)) {
      if (signal?.aborted) throw createAbortError();
      const effectiveUrl = resolveEffectiveHttpUrl(targetUrl);
      if (effectiveUrl.toLowerCase().startsWith('http://') && !isPrivateOrLocalCleartextAllowed(effectiveUrl)) {
        throw new Error('공개 인터넷 주소는 HTTPS(https://)만 허용됩니다. 사설 LAN/Tailscale 주소만 HTTP 연결이 가능합니다.');
      }
      const nativeRes = await new Promise<Awaited<ReturnType<typeof CapacitorHttp.request>>>(
        (resolve, reject) => {
          let settled = false;
          const onAbort = () => {
            if (settled) return;
            settled = true;
            reject(createAbortError());
          };
          if (signal) {
            if (signal.aborted) {
              settled = true;
              reject(createAbortError());
              return;
            }
            signal.addEventListener('abort', onAbort, { once: true });
          }
          const nativeConnectTimeout =
            timeoutMs > 0 ? Math.min(timeoutMs, 60000) : 60000;
          const nativeReadTimeout = timeoutMs > 0 ? timeoutMs : 600000;
          CapacitorHttp.request({
            url: effectiveUrl,
            method: 'POST',
            headers,
            data: payload,
            responseType: 'arraybuffer',
            connectTimeout: nativeConnectTimeout,
            readTimeout: nativeReadTimeout,
          }).then(
            (res) => {
              if (signal) signal.removeEventListener('abort', onAbort);
              if (settled) return;
              settled = true;
              resolve(res);
            },
            (err) => {
              if (signal) signal.removeEventListener('abort', onAbort);
              if (settled) return;
              settled = true;
              reject(err);
            }
          );
        }
      );
      if (signal?.aborted) throw createAbortError();
      const ct =
        (nativeRes.headers &&
          (nativeRes.headers['content-type'] || nativeRes.headers['Content-Type'])) ||
        '';
      if (nativeRes.status < 200 || nativeRes.status >= 300) {
        let errText = '';
        if (typeof nativeRes.data === 'string') {
          try {
            errText = new TextDecoder().decode(base64ToUint8(nativeRes.data));
          } catch {
            errText = nativeRes.data;
          }
        } else if (nativeRes.data && typeof nativeRes.data === 'object') {
          try {
            errText = JSON.stringify(nativeRes.data);
          } catch {
            errText = '';
          }
        }
        throw createHttpStatusError(nativeRes.status, errText);
      }
      let bytes: Uint8Array;
      if (typeof nativeRes.data === 'string') {
        bytes = base64ToUint8(nativeRes.data);
      } else if (nativeRes.data instanceof ArrayBuffer) {
        bytes = new Uint8Array(nativeRes.data);
      } else if (ArrayBuffer.isView(nativeRes.data)) {
        bytes = new Uint8Array(
          nativeRes.data.buffer,
          nativeRes.data.byteOffset,
          nativeRes.data.byteLength
        );
      } else {
        throw new Error('네이티브 바이너리 응답 형식을 해석할 수 없습니다.');
      }
      return { isBinary: true, contentType: ct, bytes };
    }

    const res = await imageFetch(
      targetUrl,
      {
        method,
        headers,
        body: method === 'POST' && payload ? JSON.stringify(payload) : undefined,
        ...(noCache ? { cache: 'no-store' as RequestCache } : {}),
      },
      timeoutMs,
      signal
    );

    if (!res.ok) {
      const errText = await res.text().catch(() => '');
      throw createHttpStatusError(res.status, errText);
    }

    const ct = res.headers.get('content-type') || '';
    if (
      expectBinary ||
      ct.includes('zip') ||
      ct.includes('octet-stream') ||
      ct.startsWith('image/')
    ) {
      const buf = new Uint8Array(await res.arrayBuffer());
      return { isBinary: true, contentType: ct, bytes: buf };
    }

    const linkHeader = res.headers.get('link') || undefined;
    const text = await res.text();
    if (isLikelyHtmlResponse(ct, text)) {
      throw new Error(HTML_RESPONSE_ERROR_MESSAGE);
    }
    try {
      return {
        isBinary: false,
        contentType: ct,
        data: text ? JSON.parse(text) : {},
        ...(linkHeader ? { linkHeader } : {}),
      };
    } catch {
      return {
        isBinary: false,
        contentType: ct,
        data: text,
        ...(linkHeader ? { linkHeader } : {}),
      };
    }
  }

  // Web preview remote HTTPS via /api/image/proxy
  const proxyRes = await imageFetch(
    '/api/image/proxy',
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getWebProxyAuthHeaders(),
      },
      body: JSON.stringify({
        targetUrl,
        method,
        token: sanitizeBearerToken(token),
        extraHeaders,
        payload,
        expectBinary,
      }),
    },
    timeoutMs,
    signal
  );

  const proxyJson = await parseSafeJsonResponse<{
    isBinary?: boolean;
    contentType?: string;
    base64?: string;
    data?: unknown;
    linkHeader?: string;
    error?: string;
  }>(proxyRes);
  if (!proxyRes.ok) {
    throw createHttpStatusError(proxyRes.status, proxyJson.error);
  }
  if (proxyJson.isBinary && proxyJson.base64) {
    return {
      isBinary: true,
      contentType: proxyJson.contentType || 'application/octet-stream',
      bytes: base64ToUint8(proxyJson.base64),
    };
  }
  return {
    isBinary: false,
    contentType: proxyJson.contentType || 'application/json',
    data: proxyJson.data,
    ...(typeof proxyJson.linkHeader === 'string' && proxyJson.linkHeader
      ? { linkHeader: proxyJson.linkHeader }
      : {}),
  };
}

function resolveAspectRatioString(width: number, height: number): string {
  const ratio = width / Math.max(1, height);
  if (Math.abs(ratio - 1) < 0.08) return '1:1';
  if (Math.abs(ratio - 3 / 4) < 0.08) return '3:4';
  if (Math.abs(ratio - 4 / 3) < 0.08) return '4:3';
  if (Math.abs(ratio - 9 / 16) < 0.08) return '9:16';
  if (Math.abs(ratio - 16 / 9) < 0.08) return '16:9';
  if (Math.abs(ratio - 2 / 3) < 0.08) return '2:3';
  if (Math.abs(ratio - 3 / 2) < 0.08) return '3:2';
  return '1:1';
}

function resolveSeed(seed: number): number {
  if (seed >= 0 && Number.isFinite(seed)) return Math.floor(seed);
  return Math.floor(Math.random() * 2147483647);
}

async function extractImageFromChatMultimodalResponse(
  rawData: unknown,
  signal?: AbortSignal
): Promise<string | null> {
  const data = rawData as {
    choices?: Array<{
      message?: {
        images?: Array<{
          type?: string;
          image_url?: { url?: string };
          url?: string;
          b64_json?: string;
        }>;
        content?:
          | string
          | Array<{
              type?: string;
              image_url?: { url?: string };
              text?: string;
              url?: string;
            }>;
      };
    }>;
  };

  const msg = data?.choices?.[0]?.message;
  if (!msg) return null;

  if (Array.isArray(msg.images) && msg.images.length > 0) {
    const first = msg.images[0];
    const url = first.image_url?.url || first.url || '';
    if (url.startsWith('data:image/')) return url;
    if (first.b64_json) return ensureDataUrl(first.b64_json);
    if (url.startsWith('http://') || url.startsWith('https://')) {
      return await fetchRemoteImageAsDataUrl(url, signal);
    }
  }

  if (Array.isArray(msg.content)) {
    for (const part of msg.content) {
      const pUrl = part.image_url?.url || part.url || '';
      if (pUrl.startsWith('data:image/')) return pUrl;
      if (pUrl.startsWith('http://') || pUrl.startsWith('https://')) {
        return await fetchRemoteImageAsDataUrl(pUrl, signal);
      }
    }
  }

  if (typeof msg.content === 'string') {
    const dataMatch = msg.content.match(/data:image\/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+/);
    if (dataMatch) return dataMatch[0];
    const mdUrlMatch = msg.content.match(/!\[[^\]]*\]\((https?:\/\/[^)\s]+)\)/);
    if (mdUrlMatch?.[1]) {
      return await fetchRemoteImageAsDataUrl(mdUrlMatch[1], signal);
    }
  }

  return null;
}

async function fetchRemoteImageAsDataUrl(
  imageUrl: string,
  signal?: AbortSignal
): Promise<string> {
  if (imageUrl.startsWith('data:image/')) return imageUrl;
  const res = await resolveRemoteOrJsonCall({
    targetUrl: imageUrl,
    method: 'GET',
    expectBinary: true,
    timeoutMs: 60000,
    signal,
  });
  if (res.bytes && res.bytes.length > 0) {
    const mime = detectImageMime(res.bytes);
    return `data:${mime};base64,${uint8ToBase64(res.bytes)}`;
  }
  return imageUrl;
}

/**
 * 1. SD WebUI / Forge Neo (`/sdapi/v1/txt2img` & `/sdapi/v1/img2img`)
 * In promptOnly mode (Chat scene generation) or when no override model is set,
 * Forge keeps its currently loaded checkpoint, VAE, and LoRAs untouched.
 */
async function generateViaSdApi(
  baseOrFullUrl: string,
  settings: EngineSettings,
  params: GenerateImageParams,
  backendTag: ImageBackendMode,
  token?: string,
  extraHeaders?: Record<string, string>
): Promise<GenerateImageResult> {
  const clean = normalizeUrl(baseOrFullUrl) || 'http://127.0.0.1:7860';
  const isImg2Img = Boolean(params.initImageDataUrl);
  let targetUrl = clean;
  if (!/\/sdapi\/v1\/(txt2img|img2img)$/i.test(clean)) {
    const root = clean.replace(/\/sdapi\/v1.*$/i, '');
    targetUrl = `${root}/sdapi/v1/${isImg2Img ? 'img2img' : 'txt2img'}`;
  } else if (isImg2Img && /\/txt2img$/i.test(clean)) {
    targetUrl = clean.replace(/\/txt2img$/i, '/img2img');
  }

  const usedSeed = resolveSeed(settings.imgSeed);
  const rootUrl = clean.replace(/\/sdapi\/v1.*$/i, '');
  const sdStudio = backendTag === 'sd' ? resolveSdStudioSettings(settings.sdStudio) : null;
  const showPreview = backendTag === 'sd' ? (sdStudio?.showDiffusionProcess ?? true) : true;

  const basePrompt =
    backendTag === 'sd' && settings.imgPromptPrefix?.trim()
      ? combineImagePrompt(settings.imgPromptPrefix.trim(), params.prompt)
      : params.prompt.trim();
  const effectiveLoras =
    backendTag === 'sd' ? getEffectiveActiveSdLoras(settings) : settings.activeLoras;
  const rawPromptWithLoras =
    params.promptOnly && backendTag !== 'sd'
      ? basePrompt
      : appendActiveLorasToPrompt(basePrompt, effectiveLoras);
  const promptWithLoras =
    backendTag === 'sd' || backendTag === 'custom_api'
      ? sanitizeSdCppPromptAttention(rawPromptWithLoras)
      : rawPromptWithLoras;
  const rawNegativePrompt = (params.negativePrompt ?? settings.imgNegativePrompt).trim();
  const safeNegativePrompt =
    backendTag === 'sd' || backendTag === 'custom_api'
      ? sanitizeSdCppPromptAttention(rawNegativePrompt)
      : rawNegativePrompt;
  const samplerName = mapSamplerForBackend(settings.imgSampler, backendTag);
  const schedulerName = mapSchedulerForBackend(settings.imgScheduler, backendTag);

  params.onProgress?.({
    phase:
      backendTag === 'forge'
        ? 'Forge Neo에 프롬프트 전송 중...'
        : backendTag === 'sd'
          ? '원격 SD API에 프롬프트 전송 중...'
          : 'SD API 요청 전송 중...',
  });

  const payload: Record<string, unknown> =
    params.promptOnly && backendTag !== 'sd'
      ? {
          prompt: promptWithLoras,
          ...((backendTag === 'forge' || settings.comfyPreserveWorkflowNegative === false) &&
          safeNegativePrompt
            ? { negative_prompt: safeNegativePrompt }
            : {}),
          seed: usedSeed,
          batch_size: 1,
          ...(backendTag === 'forge'
            ? { send_images: true, save_images: false }
            : {}),
        }
      : {
          prompt: promptWithLoras,
          negative_prompt: safeNegativePrompt,
          width: Math.max(256, Math.round(settings.imgWidth / 8) * 8),
          height: Math.max(256, Math.round(settings.imgHeight / 8) * 8),
          steps: Math.max(1, settings.imgSteps),
          cfg_scale: settings.imgCfgScale,
          ...(typeof settings.imgDistilledCfg === 'number' &&
          Number.isFinite(settings.imgDistilledCfg)
            ? { distilled_cfg_scale: settings.imgDistilledCfg }
            : {}),
          ...(settings.imgSampler !== 'default' && samplerName && samplerName !== 'default'
            ? { sampler_name: samplerName }
            : {}),
          ...(schedulerName && schedulerName !== 'default' ? { scheduler: schedulerName } : {}),
          seed: usedSeed,
          batch_size: 1,
          ...(backendTag === 'forge' || backendTag === 'sd'
            ? { send_images: true, save_images: false }
            : {}),
        };

  if (backendTag === 'sd' && (settings.sdModelName || '').trim()) {
    payload.override_settings = {
      sd_model_checkpoint: (settings.sdModelName || '').trim(),
    };
    payload.override_settings_restore_afterwards = false;
  } else if (!params.promptOnly && backendTag === 'forge' && settings.forgeModelName.trim()) {
    payload.override_settings = {
      sd_model_checkpoint: settings.forgeModelName.trim(),
    };
    payload.override_settings_restore_afterwards = false;
  }

  if (isImg2Img && params.initImageDataUrl) {
    payload.init_images = [stripDataUrlPrefix(params.initImageDataUrl)];
    payload.denoising_strength = settings.imgDenoisingStrength;
    if (backendTag === 'forge' || backendTag === 'sd') {
      payload.resize_mode = 0;
    }
  }

  const onAbortSdApi = () => {
    void resolveRemoteOrJsonCall({
      targetUrl: `${rootUrl}/sdapi/v1/interrupt`,
      method: 'POST',
      token,
      extraHeaders,
      payload: {},
      timeoutMs: 5000,
    }).catch(() => {});
  };
  if (params.signal) {
    params.signal.addEventListener('abort', onAbortSdApi, { once: true });
  }

  let pollStopped = false;
  let pollInFlight = false;
  let lastPreviewDataUrl: string | undefined;

  let progressInterval: number | null = null;
  progressInterval = params.onProgress
    ? window.setInterval(() => {
          if (pollStopped || pollInFlight || params.signal?.aborted) return;
          pollInFlight = true;
          const progressUrl = `${rootUrl}/sdapi/v1/progress?skip_current_image=${showPreview ? 'false' : 'true'}`;

          void resolveRemoteOrJsonCall({
            targetUrl: progressUrl,
            method: 'GET',
            token,
            extraHeaders,
            timeoutMs: 4000,
          })
            .then((httpProg) => {
              if (pollStopped || params.signal?.aborted) return;
              const pData = httpProg?.data as
                | {
                    progress?: number;
                    eta_relative?: number;
                    current_image?: string | null;
                    state?: {
                      sampling_step?: number;
                      sampling_steps?: number;
                      job?: string;
                    };
                  }
                | undefined;

              let previewDataUrl = showPreview ? lastPreviewDataUrl : undefined;
              if (
                showPreview &&
                typeof pData?.current_image === 'string' &&
                pData.current_image.trim().length > 64
              ) {
                const rawImg = pData.current_image.trim();
                if (rawImg.startsWith('data:image/')) {
                  previewDataUrl = rawImg;
                } else {
                  const mime = rawImg.startsWith('iVBOR')
                    ? 'image/png'
                    : rawImg.startsWith('UklGR')
                      ? 'image/webp'
                      : 'image/jpeg';
                  previewDataUrl = `data:${mime};base64,${rawImg}`;
                }
                lastPreviewDataUrl = previewDataUrl;
              }

              const step =
                typeof pData?.state?.sampling_step === 'number'
                  ? pData.state.sampling_step
                  : undefined;
              const totalSteps =
                typeof pData?.state?.sampling_steps === 'number' && pData.state.sampling_steps > 0
                  ? pData.state.sampling_steps
                  : Math.max(1, settings.imgSteps);

              let percent: number | undefined;
              if (typeof pData?.progress === 'number' && pData.progress > 0) {
                percent = Math.min(100, Math.max(0, Math.round(pData.progress * 100)));
              } else if (step !== undefined && totalSteps > 0) {
                percent = Math.min(100, Math.max(0, Math.round((step / totalSteps) * 100)));
              }

              const etaSeconds =
                typeof pData?.eta_relative === 'number' && pData.eta_relative > 0
                  ? Math.round(pData.eta_relative)
                  : undefined;

              const phase =
                step !== undefined && totalSteps > 0
                  ? backendTag === 'sd'
                    ? `SD 샘플링 중 (${step}/${totalSteps})`
                    : `Forge 샘플링 중 (${step}/${totalSteps})`
                  : pData?.state?.job || '이미지 생성 중...';

              params.onProgress?.({
                step,
                totalSteps,
                percent,
                etaSeconds,
                phase,
                previewDataUrl,
              });
            })
            .catch((pollErr) => {
              const errStatus = getErrorHttpStatus(pollErr);
              const errMsg = pollErr instanceof Error ? pollErr.message : String(pollErr);
              if (
                errStatus === 400 ||
                errStatus === 404 ||
                errStatus === 405 ||
                errStatus === 501 ||
                /HTTP (400|404|405|501)\b|찾을 수 없습니다|지원하지 않습니다/i.test(errMsg)
              ) {
                pollStopped = true;
                if (progressInterval !== null) {
                  window.clearInterval(progressInterval);
                  progressInterval = null;
                }
              }
            })
            .finally(() => {
              pollInFlight = false;
            });
        }, backendTag === 'sd' ? 450 : 1000)
      : null;

  let res: { isBinary: boolean; contentType: string; data?: unknown; bytes?: Uint8Array };
  try {
    res = await resolveRemoteOrJsonCall({
      targetUrl,
      method: 'POST',
      token,
      extraHeaders,
      payload,
      timeoutMs: 0,
      signal: params.signal,
    });
  } finally {
    pollStopped = true;
    if (progressInterval !== null) {
      window.clearInterval(progressInterval);
    }
    if (params.signal) {
      params.signal.removeEventListener('abort', onAbortSdApi);
    }
  }

  const data = res.data as {
    images?: string[];
    info?: string;
    parameters?: { seed?: number };
  };
  const firstImg = data?.images?.[0];
  if (!firstImg) {
    throw new Error('SD API 응답에 생성된 이미지(images[0])가 없습니다.');
  }

  let actualSeed = usedSeed;
  if (typeof data?.info === 'string') {
    try {
      const parsedInfo = JSON.parse(data.info) as { seed?: number };
      if (typeof parsedInfo.seed === 'number') actualSeed = parsedInfo.seed;
    } catch {
      // Ignore info parse failure
    }
  }

  const bytes = base64ToUint8(firstImg);
  const mime = detectImageMime(bytes);
  const selectedSdConfig = backendTag === 'sd' ? getSelectedSdModelConfig(settings) : null;
  const resolvedSdModel =
    backendTag === 'custom_api'
      ? settings.customImageApiModel.trim() || settings.forgeModelName.trim() || 'Custom SD API'
      : backendTag === 'sd'
        ? selectedSdConfig?.name || settings.sdModelName.trim() || '원격 SD API'
        : settings.forgeModelName.trim() || 'SD WebUI / Forge (현재 모델)';
  const baseResult: GenerateImageResult = {
    dataUrl: ensureDataUrl(firstImg, mime),
    seed: actualSeed,
    model: resolvedSdModel,
    backend: backendTag,
  };
  const remoteStudio = resolveSdStudioSettings(settings.sdStudio);
  if (backendTag !== 'sd' && remoteStudio.autoUpscale && !params.signal?.aborted) {
    return applyRemoteSdApiAutoUpscale({
      result: baseResult,
      rootBase: rootUrl,
      token,
      extraHeaders,
      sdStudio: remoteStudio,
      params,
    });
  }
  return baseResult;
}

/**
 * 2. OpenRouter / Chat Multimodal (`/v1/chat/completions` with `modalities: ['image', 'text']`)
 */
async function generateViaChatMultimodal(
  baseUrl: string,
  modelName: string,
  token: string,
  extraHeaders: Record<string, string>,
  settings: EngineSettings,
  params: GenerateImageParams,
  backendTag: ImageBackendMode
): Promise<GenerateImageResult> {
  const completionsUrl = deriveChatCompletionsUrl(
    baseUrl || 'https://openrouter.ai/api/v1'
  );
  const cleanToken = sanitizeBearerToken(token);
  if (!cleanToken && completionsUrl.toLowerCase().includes('openrouter.ai')) {
    throw new Error(
      'OpenRouter API 키가 비어 있습니다. [설정 → 모델 · API]에서 OpenRouter API 키를 저장해 주세요.'
    );
  }

  params.onProgress?.({
    phase:
      backendTag === 'openrouter'
        ? 'OpenRouter 이미지 모델에 요청 중...'
        : '멀티모달 이미지 API 요청 중...',
  });

  const usedSeed = resolveSeed(settings.imgSeed);
  const aspectRatio = resolveAspectRatioString(settings.imgWidth, settings.imgHeight);
  const neg = (params.negativePrompt ?? '').trim();
  const fullPrompt = neg
    ? `${params.prompt.trim()}\n\n[Avoid / Negative]: ${neg}`
    : params.prompt.trim();

  const userContent = params.initImageDataUrl
    ? [
        { type: 'text', text: fullPrompt },
        { type: 'image_url', image_url: { url: params.initImageDataUrl } },
      ]
    : fullPrompt;

  const basePayload: Record<string, unknown> = {
    model: modelName.trim() || 'google/gemini-nano-banana-2.1',
    messages: [{ role: 'user', content: userContent }],
    modalities: ['image', 'text'],
    image_config: {
      aspect_ratio: aspectRatio,
    },
    seed: usedSeed,
  };

  let res: { isBinary: boolean; contentType: string; data?: unknown };
  try {
    res = await resolveRemoteOrJsonCall({
      targetUrl: completionsUrl,
      method: 'POST',
      token: cleanToken,
      extraHeaders,
      payload: basePayload,
      timeoutMs: isLocalOrLanUrl(completionsUrl) ? 0 : 300000,
      signal: params.signal,
    });
  } catch (err) {
    const errStatus = getErrorHttpStatus(err);
    const msg = err instanceof Error ? err.message : String(err);
    if ((errStatus === 400 || /400/.test(msg)) && /modalit/i.test(msg)) {
      res = await resolveRemoteOrJsonCall({
        targetUrl: completionsUrl,
        method: 'POST',
        token: cleanToken,
        extraHeaders,
        payload: { ...basePayload, modalities: ['image'] },
        timeoutMs: isLocalOrLanUrl(completionsUrl) ? 0 : 300000,
        signal: params.signal,
      });
    } else if (errStatus === 401 || errStatus === 403 || /401|403|인증이 필요|접근 권한이 없/.test(msg)) {
      throw new Error('OpenRouter API 키 인증에 실패했습니다. [설정 → 모델 · API]에서 키를 확인해 주세요.');
    } else if (errStatus === 402 || /402|잔액이 부족/.test(msg)) {
      throw new Error('OpenRouter 크레딧이 부족합니다. 잔액을 확인하거나 다른 이미지 툴을 선택해 주세요.');
    } else if (errStatus === 429 || /429|요청이 너무 많/.test(msg)) {
      throw new Error('OpenRouter 요청 한도를 초과했습니다. 잠시 후 다시 시도해 주세요.');
    } else {
      throw err;
    }
  }

  const dataUrl = await extractImageFromChatMultimodalResponse(res.data, params.signal);
  if (!dataUrl) {
    const fallbackText =
      (
        res.data as {
          choices?: Array<{ message?: { content?: string } }>;
        }
      )?.choices?.[0]?.message?.content || '';
    throw new Error(
      `선택한 모델(${modelName})이 이미지를 반환하지 않았습니다.${
        fallbackText ? ` 응답: ${String(fallbackText).slice(0, 140)}` : ''
      }`
    );
  }

  return {
    dataUrl,
    seed: usedSeed,
    model: modelName || 'google/gemini-nano-banana-2.1',
    backend: backendTag,
  };
}

/**
 * 3. NovelAI Diffusion V5 & V4.5 (`https://image.novelai.net/ai/generate-image`, returns ZIP)
 */
async function generateViaNovelAi(
  settings: EngineSettings,
  params: GenerateImageParams
): Promise<GenerateImageResult> {
  const token = getEffectiveImageToken(settings, 'novelai');
  if (!token) {
    throw new Error(
      'NovelAI API 토큰(pst-...)이 비어 있습니다. [설정 → 모델 · API → 이미지 생성 API · 키 관리]에서 저장해 주세요.'
    );
  }

  params.onProgress?.({
    phase: 'NovelAI 이미지 생성 중...',
  });

  const rawBase = normalizeUrl(settings.novelAiBaseUrl || 'https://image.novelai.net');
  const targetUrl = /\/ai\/generate-image$/i.test(rawBase)
    ? rawBase
    : `${rawBase}/ai/generate-image`;

  const model = settings.novelAiModel.trim() || 'nai-diffusion-5-full';
  const isV5 = model.includes('-5-') || model.endsWith('-5');
  const isMedium = model.includes('-medium');
  const usedSeed = Math.floor(Math.random() * 4294967295);
  const effectiveSeed = settings.imgSeed >= 0 ? Math.floor(settings.imgSeed) : usedSeed;

  const width = Math.max(512, Math.min(2048, Math.round(settings.imgWidth / 64) * 64));
  const height = Math.max(512, Math.min(2048, Math.round(settings.imgHeight / 64) * 64));
  const steps = isMedium ? 14 : Math.max(1, Math.min(50, settings.imgSteps));
  const sampler = mapSamplerForBackend(settings.imgSampler, 'novelai');
  const noiseSchedule = mapSchedulerForBackend(settings.imgScheduler, 'novelai');

  const negText = (params.negativePrompt ?? settings.imgNegativePrompt).trim();
  const promptText = params.prompt.trim();

  const parameters: Record<string, unknown> = {
    params_version: isV5 ? 4 : 3,
    width,
    height,
    scale: settings.imgCfgScale,
    sampler,
    steps,
    n_samples: 1,
    ucPreset: 0,
    qualityToggle: true,
    seed: effectiveSeed,
    noise_schedule: noiseSchedule,
    negative_prompt: negText,
    v4_prompt: {
      caption: {
        base_caption: promptText,
        char_captions: [],
      },
      use_coords: false,
      use_order: true,
    },
    v4_negative_prompt: {
      caption: {
        base_caption: negText,
        char_captions: [],
      },
    },
  };

  let action = 'generate';
  if (params.initImageDataUrl) {
    action = 'img2img';
    parameters.image = stripDataUrlPrefix(params.initImageDataUrl);
    parameters.strength = settings.imgDenoisingStrength;
    parameters.noise = 0.0;
    parameters.extra_noise_seed = effectiveSeed;
  }

  let res: { isBinary: boolean; contentType: string; data?: unknown; bytes?: Uint8Array };
  try {
    res = await resolveRemoteOrJsonCall({
      targetUrl,
      method: 'POST',
      token,
      extraHeaders: {},
      payload: {
        input: promptText,
        model,
        action,
        parameters,
      },
      expectBinary: true,
      timeoutMs: isLocalOrLanUrl(targetUrl) ? 0 : 300000,
      signal: params.signal,
    });
  } catch (err) {
    const errStatus = getErrorHttpStatus(err);
    const msg = err instanceof Error ? err.message : String(err);
    if (errStatus === 401 || errStatus === 403 || /401|403|인증이 필요|접근 권한이 없/.test(msg)) {
      throw new Error('NovelAI API 토큰 인증에 실패했습니다. [설정 → 모델 · API]에서 pst- 토큰을 확인해 주세요.');
    }
    if (errStatus === 402 || /402|잔액이 부족/.test(msg)) {
      throw new Error('NovelAI Anlas 잔액이 부족하거나 구독 상태를 확인해 주세요.');
    }
    if (errStatus === 429 || /429|요청이 너무 많/.test(msg)) {
      throw new Error('NovelAI 동시 생성 제한에 걸렸습니다. 잠시 후 다시 시도해 주세요.');
    }
    throw err;
  }

  if (!res.bytes || res.bytes.length === 0) {
    throw new Error('NovelAI 응답 데이터가 비어 있습니다.');
  }

  if (res.bytes[0] === 0x50 && res.bytes[1] === 0x4b) {
    const archive = boundedUnzipBytes(res.bytes, 16, 50 * 1024 * 1024);
    const firstKey = Object.keys(archive)[0];
    if (!firstKey || !archive[firstKey]) {
      throw new Error('NovelAI ZIP 응답에서 이미지를 찾을 수 없습니다.');
    }
    const imgBytes = archive[firstKey];
    const mime = detectImageMime(imgBytes);
    return {
      dataUrl: `data:${mime};base64,${uint8ToBase64(imgBytes)}`,
      seed: effectiveSeed,
      model,
      backend: 'novelai',
    };
  }

  const mime = detectImageMime(res.bytes);
  return {
    dataUrl: `data:${mime};base64,${uint8ToBase64(res.bytes)}`,
    seed: effectiveSeed,
    model,
    backend: 'novelai',
  };
}

/**
 * 4. OpenAI Images Compatible (`/v1/images/generations`)
 */
async function generateViaOpenAiImages(
  rawUrl: string,
  modelName: string,
  token: string,
  extraHeaders: Record<string, string>,
  settings: EngineSettings,
  params: GenerateImageParams,
  backendTag: ImageBackendMode
): Promise<GenerateImageResult> {
  const clean = normalizeUrl(rawUrl);
  if (!clean) {
    throw new Error('[설정 → 모델 · API]에서 커스텀 이미지 생성 엔드포인트 URL을 입력해 주세요.');
  }
  const targetUrl = /\/images\/(generations|edits)$/i.test(clean)
    ? clean
    : /\/v\d+$/i.test(clean)
      ? `${clean}/images/generations`
      : `${clean}/v1/images/generations`;

  params.onProgress?.({
    phase: '커스텀 이미지 API 요청 중...',
  });

  const usedSeed = resolveSeed(settings.imgSeed);
  const width = Math.max(256, Math.round(settings.imgWidth / 8) * 8);
  const height = Math.max(256, Math.round(settings.imgHeight / 8) * 8);
  const isOfficialOpenAi = targetUrl.toLowerCase().includes('api.openai.com');

  const openAiValidSize =
    width > height * 1.12
      ? '1536x1024'
      : height > width * 1.12
        ? '1024x1536'
        : '1024x1024';

  const payload: Record<string, unknown> = {
    prompt: params.prompt.trim(),
    n: 1,
    size: isOfficialOpenAi ? openAiValidSize : `${width}x${height}`,
    ...(modelName.trim() ? { model: modelName.trim() } : {}),
  };

  if (!isOfficialOpenAi) {
    payload.width = width;
    payload.height = height;
    payload.steps = settings.imgSteps;
    payload.seed = usedSeed;
    payload.response_format = 'b64_json';
    const negText = (params.negativePrompt ?? settings.imgNegativePrompt).trim();
    if (negText) {
      payload.negative_prompt = negText;
    }
    if (params.initImageDataUrl) {
      payload.image_url = params.initImageDataUrl;
    }
  }

  const res = await resolveRemoteOrJsonCall({
    targetUrl,
    method: 'POST',
    token,
    extraHeaders,
    payload,
    timeoutMs: isLocalOrLanUrl(targetUrl) ? 0 : 300000,
    signal: params.signal,
  });

  const data = res.data as {
    data?: Array<{ b64_json?: string; url?: string }>;
  };
  const item = data?.data?.[0];
  if (!item) {
    throw new Error('이미지 API 응답에 data[0] 결과가 없습니다.');
  }

  let dataUrl = '';
  if (item.b64_json) {
    const bytes = base64ToUint8(item.b64_json);
    dataUrl = ensureDataUrl(item.b64_json, detectImageMime(bytes));
  } else if (item.url) {
    dataUrl = await fetchRemoteImageAsDataUrl(item.url, params.signal);
  } else {
    throw new Error('이미지 응답에서 b64_json 또는 url을 찾을 수 없습니다.');
  }

  return {
    dataUrl,
    seed: usedSeed,
    model: modelName || 'images/generations',
    backend: backendTag,
  };
}

/**
 * 5. Google Gemini / Imagen Native REST
 */
async function generateViaGeminiRest(
  rawBaseUrl: string,
  modelName: string,
  token: string,
  extraHeaders: Record<string, string>,
  settings: EngineSettings,
  params: GenerateImageParams
): Promise<GenerateImageResult> {
  const cleanKey = sanitizeBearerToken(token);
  if (!cleanKey) {
    throw new Error('[설정 → 모델 · API]에서 Google Gemini / Imagen API 키를 저장해 주세요.');
  }
  const base = normalizeUrl(
    rawBaseUrl || 'https://generativelanguage.googleapis.com/v1beta'
  );
  const model = (modelName.trim() || 'gemini-3.1-flash-image-preview').replace(
    /^models\//,
    ''
  );
  const usedSeed = resolveSeed(settings.imgSeed);
  const aspectRatio = resolveAspectRatioString(settings.imgWidth, settings.imgHeight);
  const neg = (params.negativePrompt ?? '').trim();
  const promptText = neg
    ? `${params.prompt.trim()}\n\n[Avoid]: ${neg}`
    : params.prompt.trim();

  params.onProgress?.({
    phase: `Gemini / Imagen (${model}) 생성 중...`,
  });

  if (model.toLowerCase().startsWith('imagen-')) {
    const targetUrl = `${base}/models/${model}:predict`;
    const res = await resolveRemoteOrJsonCall({
      targetUrl,
      method: 'POST',
      extraHeaders: {
        'x-goog-api-key': cleanKey,
        ...extraHeaders,
      },
      payload: {
        instances: [{ prompt: promptText }],
        parameters: {
          sampleCount: 1,
          aspectRatio,
        },
      },
      timeoutMs: isLocalOrLanUrl(targetUrl) ? 0 : 300000,
      signal: params.signal,
    });
    const pred = (
      res.data as {
        predictions?: Array<{ bytesBase64Encoded?: string; mimeType?: string }>;
      }
    )?.predictions?.[0];
    if (!pred?.bytesBase64Encoded) {
      throw new Error('Imagen API가 이미지를 반환하지 않았습니다.');
    }
    return {
      dataUrl: ensureDataUrl(pred.bytesBase64Encoded, pred.mimeType || 'image/png'),
      seed: usedSeed,
      model,
      backend: 'custom_api',
    };
  }

  const targetUrl = `${base}/models/${model}:generateContent`;
  const parts: Array<Record<string, unknown>> = [{ text: promptText }];
  if (params.initImageDataUrl) {
    const mimeMatch = params.initImageDataUrl.match(/^data:([^;]+);base64,/);
    parts.push({
      inlineData: {
        mimeType: mimeMatch?.[1] || 'image/png',
        data: stripDataUrlPrefix(params.initImageDataUrl),
      },
    });
  }

  const res = await resolveRemoteOrJsonCall({
    targetUrl,
    method: 'POST',
    extraHeaders: {
      'x-goog-api-key': cleanKey,
      ...extraHeaders,
    },
    payload: {
      contents: [{ role: 'user', parts }],
      generationConfig: {
        responseModalities: ['TEXT', 'IMAGE'],
        imageConfig: { aspectRatio },
      },
    },
    timeoutMs: isLocalOrLanUrl(targetUrl) ? 0 : 300000,
    signal: params.signal,
  });

  const cands = (
    res.data as {
      candidates?: Array<{
        content?: {
          parts?: Array<{
            inlineData?: { mimeType?: string; data?: string };
          }>;
        };
      }>;
    }
  )?.candidates;
  const imgPart = cands?.[0]?.content?.parts?.find((p) => p.inlineData?.data);
  if (!imgPart?.inlineData?.data) {
    throw new Error(`Gemini REST(${model}) 응답에서 이미지 데이터를 찾지 못했습니다.`);
  }
  return {
    dataUrl: ensureDataUrl(
      imgPart.inlineData.data,
      imgPart.inlineData.mimeType || 'image/png'
    ),
    seed: usedSeed,
    model,
    backend: 'custom_api',
  };
}

/**
 * 6. ComfyUI (`/prompt` + `/history/{id}` + `/view`)
 */
async function uploadImageToComfyUi(
  base: string,
  dataUrl: string,
  token?: string,
  extraHeaders: Record<string, string> = {},
  signal?: AbortSignal
): Promise<string | null> {
  try {
    const bytes = base64ToUint8(dataUrl);
    const mime = detectImageMime(bytes);
    const ext = mime === 'image/jpeg' ? 'jpg' : mime === 'image/webp' ? 'webp' : 'png';
    const formData = new FormData();
    const copy = new Uint8Array(bytes.length);
    copy.set(bytes);
    formData.append(
      'image',
      new Blob([copy], { type: mime }),
      `kora_init_${Date.now()}.${ext}`
    );
    formData.append('overwrite', 'true');

    const headers: Record<string, string> = { ...extraHeaders };
    const cleanToken = sanitizeBearerToken(token);
    if (cleanToken) {
      headers.Authorization = `Bearer ${cleanToken}`;
    }

    const res = await imageFetch(
      `${base}/upload/image`,
      { method: 'POST', headers, body: formData },
      30000,
      signal
    );
    if (!res.ok) return null;
    const json = (await res.json()) as { name?: string };
    return json?.name || null;
  } catch {
    return null;
  }
}

export interface LastComfyWorkflowResult {
  promptId: string;
  workflowJson: string;
  summary: string;
}

/**
 * Fetches the exact API workflow graph of the most recently executed prompt from ComfyUI `/history`.
 * Lets Kora seamlessly connect to whichever workflow (model, LoRAs, steps, CFG, resolution)
 * the user last ran in ComfyUI without re-configuring anything.
 */
export async function fetchLastUsedComfyWorkflow(
  settings: EngineSettings,
  signal?: AbortSignal
): Promise<LastComfyWorkflowResult | null> {
  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const extraHeaders: Record<string, string> = {};
  const token = getEffectiveImageToken(settings, 'comfyui');

  const res = await resolveRemoteOrJsonCall({
    targetUrl: `${base}/history?_t=${Date.now()}`,
    method: 'GET',
    token,
    extraHeaders,
    noCache: true,
    timeoutMs: 15000,
    signal,
  });

  type ComfyNodeMap = Record<string, { class_type?: string; inputs?: Record<string, unknown> }>;
  const rawHistory = res?.data as Record<
    string,
    {
      prompt?: unknown;
      status?: {
        status_str?: string;
        completed?: boolean;
        messages?: Array<[string, Record<string, unknown>]>;
      };
    }
  > | null;

  if (!rawHistory || typeof rawHistory !== 'object' || Array.isArray(rawHistory)) return null;

  const candidates = Object.entries(rawHistory)
    .map(([promptId, entry], orderIndex) => {
      const rawPrompt = entry?.prompt;
      const tuple = Array.isArray(rawPrompt)
        ? Array.isArray(rawPrompt[0]) && rawPrompt.length === 1
          ? rawPrompt[0]
          : rawPrompt
        : null;
      const graphCandidate = tuple
        ? tuple[2]
        : rawPrompt && typeof rawPrompt === 'object' && !Array.isArray(rawPrompt)
          ? rawPrompt
          : null;
      const graph = graphCandidate as ComfyNodeMap | null;
      const hasNodes =
        graph &&
        typeof graph === 'object' &&
        !Array.isArray(graph) &&
        Object.values(graph).some(
          (n) => n && typeof n === 'object' && typeof n.class_type === 'string'
        );
      if (!hasNodes || !graph) return null;

      let timestamp = 0;
      const messages = entry?.status?.messages;
      if (Array.isArray(messages)) {
        for (const msgEntry of messages) {
          if (!Array.isArray(msgEntry)) continue;
          const payload = msgEntry[1] as { timestamp?: unknown } | undefined;
          if (typeof payload?.timestamp === 'number' && Number.isFinite(payload.timestamp)) {
            if (payload.timestamp > timestamp) timestamp = payload.timestamp;
          }
        }
      }
      const queueSeq =
        typeof tuple?.[0] === 'number' && Number.isFinite(tuple[0]) ? Math.abs(tuple[0]) : -1;
      const isError = entry?.status?.status_str === 'error';

      return { promptId, orderIndex, timestamp, queueSeq, isError, graph };
    })
    .filter(
      (
        item
      ): item is {
        promptId: string;
        orderIndex: number;
        timestamp: number;
        queueSeq: number;
        isError: boolean;
        graph: ComfyNodeMap;
      } => Boolean(item)
    );

  if (candidates.length === 0) return null;

  const nonError = candidates.filter((c) => !c.isError);
  const pool = nonError.length > 0 ? nonError : candidates;
  pool.sort((a, b) => {
    if (a.timestamp !== b.timestamp) return b.timestamp - a.timestamp;
    if (a.queueSeq !== b.queueSeq) return b.queueSeq - a.queueSeq;
    return b.orderIndex - a.orderIndex;
  });

  const latest = pool[0];
  if (!latest) return null;

  // Summarize primary checkpoint / UNET model for clear UI feedback
  let modelLabel = '';
  for (const node of Object.values(latest.graph)) {
    const inp = node?.inputs;
    if (!inp) continue;
    const candidate =
      (typeof inp.ckpt_name === 'string' && inp.ckpt_name) ||
      (typeof inp.unet_name === 'string' && inp.unet_name) ||
      (typeof inp.model_name === 'string' && inp.model_name);
    if (candidate) {
      modelLabel = candidate.split(/[\\/]/).pop() || candidate;
      break;
    }
  }

  return {
    promptId: latest.promptId,
    workflowJson: JSON.stringify(latest.graph, null, 2),
    summary: modelLabel || `노드 ${Object.keys(latest.graph).length}개 워크플로우`,
  };
}

/**
 * Injects ONLY prompt, negative prompt (when non-empty), and a fresh seed cleanly into ANY ComfyUI API JSON graph.
 * Preserves ALL workflow settings (model, LoRAs, steps, CFG, sampler, scheduler, resolution).
 */
function injectParamsIntoComfyApiGraph(
  rawWorkflowJson: string,
  options: {
    prompt: string;
    negativePrompt: string;
    seed: number;
    width: number;
    height: number;
    steps: number;
    cfg: number;
    sampler?: string;
    scheduler?: string;
    applyGenerationParams?: boolean;
    manualPositiveNodeId?: string;
    preserveWorkflowNegative?: boolean;
    positivePromptMode?: 'append' | 'replace';
  }
): Record<string, unknown> {
  const hasPositivePlaceholder = /\{\{(positive|prompt)\}\}/.test(rawWorkflowJson);
  const hasNegativePlaceholder = /\{\{(negative_prompt|negative)\}\}/.test(rawWorkflowJson);
  const hasSeedPlaceholder = /\{\{seed\}\}/.test(rawWorkflowJson);
  const hasAnyPlaceholder =
    /\{\{(positive|prompt|negative_prompt|negative|seed|width|height|steps|cfg)\}\}/.test(
      rawWorkflowJson
    );

  const preserveNeg = options.preserveWorkflowNegative !== false;
  const trimmedNeg = options.negativePrompt.trim();

  let textToParse = rawWorkflowJson;
  if (hasAnyPlaceholder) {
    const escapedPrompt = JSON.stringify(options.prompt).slice(1, -1);
    const escapedNeg = trimmedNeg ? JSON.stringify(trimmedNeg).slice(1, -1) : '';
    textToParse = rawWorkflowJson.replace(
      /"\{\{(positive|prompt|negative_prompt|negative|seed|width|height|steps|cfg)\}\}"|\{\{(positive|prompt|negative_prompt|negative|seed|width|height|steps|cfg)\}\}/g,
      (full, quotedKey?: string, bareKey?: string) => {
        const key = quotedKey || bareKey || '';
        const quoted = Boolean(quotedKey);
        switch (key) {
          case 'positive':
          case 'prompt':
            return quoted ? JSON.stringify(options.prompt) : escapedPrompt;
          case 'negative_prompt':
          case 'negative':
            return quoted ? JSON.stringify(trimmedNeg) : escapedNeg;
          case 'seed':
            return String(options.seed);
          case 'width':
            return String(options.width);
          case 'height':
            return String(options.height);
          case 'steps':
            return String(options.steps);
          case 'cfg':
            return String(options.cfg);
          default:
            return full;
        }
      }
    );
  }

  const parsed = JSON.parse(textToParse) as Record<string, unknown>;
  const rootGraph = (
    parsed.prompt && typeof parsed.prompt === 'object' && !Array.isArray(parsed.prompt)
      ? parsed.prompt
      : parsed
  ) as Record<
    string,
    {
      class_type?: string;
      inputs?: Record<string, unknown>;
      _meta?: { title?: string };
    }
  >;

  const entries = Object.entries(rootGraph).filter(
    ([, node]) => node && typeof node === 'object' && typeof node.class_type === 'string'
  );
  if (entries.length === 0) {
    throw new Error(
      '저장된 ComfyUI 워크플로우가 API 형식이 아닙니다. PC ComfyUI에서 [Export (API)]한 JSON을 불러와 주세요.'
    );
  }

  const nodeMap = new Map(entries);
  const positiveNodeIds = new Set<string>();
  const negativeNodeIds = new Set<string>();

  const collectUpstreamConditioning = (
    startId: string,
    targetSet: Set<string>,
    polarity: 'positive' | 'negative',
    depth = 0
  ) => {
    if (depth > 8 || !startId || targetSet.has(startId)) return;
    targetSet.add(startId);
    const node = nodeMap.get(startId);
    if (!node?.inputs) return;
    const edgeKeys = [
      'conditioning',
      'conditioning_1',
      'conditioning_2',
      'conditioning_to',
      'conditioning_from',
      polarity,
      'guider',
      'basic_guider',
      'cfg_guider',
    ] as const;
    for (const edgeKey of edgeKeys) {
      const ref = node.inputs[edgeKey];
      if (Array.isArray(ref) && typeof ref[0] === 'string') {
        collectUpstreamConditioning(ref[0], targetSet, polarity, depth + 1);
      }
    }
  };

  for (const [, node] of entries) {
    const inputs = node.inputs;
    if (!inputs) continue;
    const cls = (node.class_type || '').toLowerCase();
    const isSamplerOrGuider =
      cls.includes('sampler') ||
      cls.includes('guider') ||
      cls.includes('detailer') ||
      'positive' in inputs;
    if (isSamplerOrGuider) {
      for (const posKey of ['positive', 'conditioning'] as const) {
        if (posKey === 'conditioning' && !cls.includes('guider')) continue;
        const posRef = inputs[posKey];
        if (Array.isArray(posRef) && typeof posRef[0] === 'string') {
          collectUpstreamConditioning(posRef[0], positiveNodeIds, 'positive');
        }
      }
      const negRef = inputs.negative;
      if (Array.isArray(negRef) && typeof negRef[0] === 'string') {
        collectUpstreamConditioning(negRef[0], negativeNodeIds, 'negative');
      }
    }

    // Randomize seed / noise_seed on numeric seed fields unless overridden via {{seed}} placeholder
    if (!hasSeedPlaceholder) {
      if (typeof inputs.seed === 'number') {
        inputs.seed = options.seed;
      }
      if (typeof inputs.noise_seed === 'number') {
        inputs.noise_seed = options.seed;
      }
    }

    // Optional explicit generation parameter injection (used when generating from image metadata / vision analysis)
    if (options.applyGenerationParams) {
      if (typeof inputs.steps === 'number' && options.steps > 0) {
        inputs.steps = options.steps;
      }
      if (typeof inputs.cfg === 'number' && Number.isFinite(options.cfg) && options.cfg >= 0) {
        inputs.cfg = options.cfg;
      }
      if (cls.includes('fluxguidance') && typeof inputs.guidance === 'number' && Number.isFinite(options.cfg) && options.cfg >= 0) {
        inputs.guidance = options.cfg;
      }
      if (typeof inputs.sampler_name === 'string' && options.sampler && options.sampler !== 'default') {
        inputs.sampler_name = options.sampler;
      }
      if (typeof inputs.scheduler === 'string' && options.scheduler && options.scheduler !== 'default') {
        inputs.scheduler = options.scheduler;
      }
      if (
        cls.includes('emptylatent') ||
        cls.includes('emptysd3') ||
        cls.includes('emptyflux')
      ) {
        if (typeof inputs.width === 'number' && options.width >= 64) {
          inputs.width = options.width;
        }
        if (typeof inputs.height === 'number' && options.height >= 64) {
          inputs.height = options.height;
        }
      }
    }
  }

  const isClipTextEncoderNode = (cls: string): boolean =>
    cls.includes('textencode') ||
    cls.includes('cliptext') ||
    cls.includes('promptencode');

  const POSITIVE_TEXT_KEYS = [
    'text',
    'clip_l',
    't5xxl',
    'text_g',
    'text_l',
    'prompt',
  ] as const;

  const directOverwriteNodeText = (
    nodeId: string,
    value: string,
    allowGenericStringKeys = false,
    promptMode: 'append' | 'replace' = 'replace'
  ): boolean => {
    const node = nodeMap.get(nodeId);
    if (!node?.inputs) return false;
    const cls = (node.class_type || '').toLowerCase();
    let updated = false;
    const keys = allowGenericStringKeys
      ? ([...POSITIVE_TEXT_KEYS, 'string', 'value'] as const)
      : POSITIVE_TEXT_KEYS;
    for (const key of keys) {
      if (!(key in node.inputs)) continue;
      if (
        key === 'value' &&
        !cls.includes('string') &&
        !cls.includes('primitive') &&
        !cls.includes('text')
      ) {
        continue;
      }
      const cur = node.inputs[key];
      // Directly overwrite string values AND upstream link arrays so wildcard/merge nodes cannot override
      if (typeof cur === 'string' || Array.isArray(cur)) {
        node.inputs[key] =
          promptMode === 'append' && typeof cur === 'string' && cur.trim().length > 0
            ? assembleThreeStageImagePrompt({ prefix: cur.trim(), scenePrompt: value })
            : value;
        updated = true;
      }
    }
    if (!updated && isClipTextEncoderNode(cls)) {
      node.inputs.text = value;
      updated = true;
    }
    return updated;
  };

  const posMode: 'append' | 'replace' = options.positivePromptMode || 'replace';

  // Priority 1: {{positive}} / {{prompt}} placeholder already injected directly into rawWorkflowJson
  let injectedPositive = hasPositivePlaceholder;

  // Priority 2: User-specified manual Positive node ID
  const manualPosId = options.manualPositiveNodeId?.trim() || '';
  if (!injectedPositive && manualPosId && nodeMap.has(manualPosId)) {
    if (directOverwriteNodeText(manualPosId, options.prompt, true, posMode)) {
      injectedPositive = true;
    }
  }

  // Priority 3: Automatic graph backtracking from samplers/guiders to Positive CLIPTextEncode nodes
  if (!injectedPositive) {
    for (const posId of positiveNodeIds) {
      const node = nodeMap.get(posId);
      if (!node) continue;
      const cls = (node.class_type || '').toLowerCase();
      const title = (node._meta?.title || node.class_type || '').toLowerCase();
      if (negativeNodeIds.has(posId) && !title.includes('pos') && !title.includes('긍정')) {
        continue;
      }
      if (isClipTextEncoderNode(cls) && directOverwriteNodeText(posId, options.prompt, false, posMode)) {
        injectedPositive = true;
      }
    }
    // Secondary pass along positive chain if encoder class name differs from standard CLIPTextEncode
    if (!injectedPositive) {
      for (const posId of positiveNodeIds) {
        const node = nodeMap.get(posId);
        if (!node) continue;
        const title = (node._meta?.title || node.class_type || '').toLowerCase();
        if (negativeNodeIds.has(posId) && !title.includes('pos') && !title.includes('긍정')) {
          continue;
        }
        if (directOverwriteNodeText(posId, options.prompt, false, posMode)) {
          injectedPositive = true;
          break;
        }
      }
    }
  }

  // Priority 4: Safe fallback -> first non-negative CLIPTextEncode node (preferring explicit Positive title)
  if (!injectedPositive) {
    const fallbackCandidates = entries.filter(([nodeId, node]) => {
      const cls = (node.class_type || '').toLowerCase();
      const title = (node._meta?.title || node.class_type || '').toLowerCase();
      if (!isClipTextEncoderNode(cls)) return false;
      if (negativeNodeIds.has(nodeId) || title.includes('neg') || title.includes('부정')) {
        return false;
      }
      return true;
    });
    const preferred =
      fallbackCandidates.find(([, node]) => {
        const title = (node._meta?.title || node.class_type || '').toLowerCase();
        return title.includes('pos') || title.includes('긍정');
      }) || fallbackCandidates[0];
    if (preferred) {
      directOverwriteNodeText(preferred[0], options.prompt, false, posMode);
    }
  }

  // Negative protection: never overwrite workflow negative nodes when preserveWorkflowNegative is ON (default) or KORA negative is empty
  if (!preserveNeg && !hasNegativePlaceholder && trimmedNeg) {
    for (const [nodeId, node] of entries) {
      const cls = (node.class_type || '').toLowerCase();
      const title = (node._meta?.title || node.class_type || '').toLowerCase();
      const isNeg =
        negativeNodeIds.has(nodeId) ||
        title.includes('neg') ||
        title.includes('부정');
      if (isNeg && !positiveNodeIds.has(nodeId) && isClipTextEncoderNode(cls)) {
        directOverwriteNodeText(nodeId, trimmedNeg);
      }
    }
  }

  return rootGraph;
}

/**
 * 6. ComfyUI (`/prompt` + `/history/{id}` + `/view`)
 * Workflow priority:
 *  1) Selected saved workflow (`settings.comfySelectedWorkflowId`)
 *  2) Explicit `'__custom__'` -> custom workflow JSON in ComfyChair (`settings.comfyCustomWorkflowJson`)
 *  3) `'__last__'` or `''` -> last executed workflow from ComfyUI `/history` (no dummy default fallback)
 */
async function generateViaComfyUi(
  settings: EngineSettings,
  params: GenerateImageParams
): Promise<GenerateImageResult> {
  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const extraHeaders: Record<string, string> = {};
  const token = getEffectiveImageToken(settings, 'comfyui');
  const usedSeed = resolveSeed(settings.imgSeed);
  const negText = (params.negativePrompt ?? settings.imgNegativePrompt).trim();

  params.onProgress?.({
    phase: 'ComfyUI 워크플로우 준비 중...',
  });

  const savedWorkflows = settings.comfySavedWorkflows || [];
  const selectedId = (settings.comfySelectedWorkflowId || '').trim();
  const matchedSaved =
    selectedId && selectedId !== '__last__' && selectedId !== '__custom__'
      ? savedWorkflows.find((w) => w.id === selectedId)
      : undefined;

  let chosenWorkflowJson = '';
  let resolvedWorkflowLabel = '';
  const isCharacterOverride = Boolean(params.overrideComfyWorkflowJson?.trim());

  if (isCharacterOverride) {
    chosenWorkflowJson = params.overrideComfyWorkflowJson!.trim();
    resolvedWorkflowLabel = `ComfyUI (캐릭터 전용 · ${params.overrideComfyWorkflowName?.trim() || '커스텀'})`;
  } else if (matchedSaved?.workflowJson?.trim()) {
    chosenWorkflowJson = matchedSaved.workflowJson.trim();
    resolvedWorkflowLabel = `ComfyUI (${matchedSaved.name})`;
  } else if (selectedId === '__custom__' && settings.comfyCustomWorkflowJson.trim()) {
    chosenWorkflowJson = settings.comfyCustomWorkflowJson.trim();
    resolvedWorkflowLabel = 'ComfyUI (ComfyChair 워크플로우)';
  } else {
    let lastRun: LastComfyWorkflowResult | null = null;
    try {
      lastRun = await fetchLastUsedComfyWorkflow(settings, params.signal);
    } catch (histErr) {
      if (params.signal?.aborted || (histErr instanceof Error && histErr.name === 'AbortError')) {
        throw histErr;
      }
      const detail = histErr instanceof Error ? histErr.message : '응답 오류';
      throw new Error(
        `ComfyUI 최근 실행 워크플로우(/history)를 불러오지 못했습니다 (${detail}). ComfyUI에서 먼저 워크플로우를 1회 실행해 주세요.`
      );
    }
    if (!lastRun?.workflowJson) {
      throw new Error(
        'ComfyUI에서 최근 실행된 워크플로우를 찾을 수 없습니다. ComfyUI에서 먼저 워크플로우를 1회 실행해 주세요.'
      );
    }
    chosenWorkflowJson = lastRun.workflowJson;
    resolvedWorkflowLabel = `ComfyUI (최근 워크플로우 · ${lastRun.summary})`;
  }

  const width = Math.max(256, Math.round(settings.imgWidth / 8) * 8);
  const height = Math.max(256, Math.round(settings.imgHeight / 8) * 8);

  const applyGenParams = Boolean(params.comfyApplyGenerationParams);
  const mappedSampler =
    applyGenParams && settings.imgSampler && settings.imgSampler !== 'default'
      ? mapSamplerForBackend(settings.imgSampler, 'comfyui')
      : undefined;
  const mappedScheduler =
    applyGenParams && settings.imgScheduler && settings.imgScheduler !== 'default'
      ? mapSchedulerForBackend(settings.imgScheduler, 'comfyui')
      : undefined;

  const promptGraph = injectParamsIntoComfyApiGraph(chosenWorkflowJson, {
    prompt: params.prompt.trim(),
    negativePrompt: negText,
    seed: usedSeed,
    width,
    height,
    steps: Math.max(1, settings.imgSteps),
    cfg: settings.imgCfgScale,
    sampler: mappedSampler,
    scheduler: mappedScheduler,
    applyGenerationParams: applyGenParams,
    manualPositiveNodeId: isCharacterOverride
      ? ''
      : settings.comfyPositiveNodeId?.trim() || '',
    preserveWorkflowNegative: applyGenParams
      ? !negText
      : isCharacterOverride
        ? true
        : settings.comfyPreserveWorkflowNegative !== false,
    positivePromptMode: applyGenParams
      ? 'replace'
      : isCharacterOverride
        ? params.comfyPromptMode || 'append'
        : 'replace',
  });

  const cachedSchema = loadCachedComfyWorkflowSchema(base);
  let finalPromptGraph =
    isCharacterOverride && params.overrideComfyWorkflowOverrides
      ? applyComfyWorkflowOverridesToGraph(
          promptGraph as ComfyApiGraphLike,
          params.overrideComfyWorkflowOverrides,
          cachedSchema
        )
      : promptGraph;

  if (params.comfyDynamicModelLoraOverride) {
    const dynOverrides = buildComfyOverridesFromExtractedSpec(
      finalPromptGraph as ComfyApiGraphLike,
      cachedSchema,
      params.comfyDynamicModelLoraOverride
    );
    if (dynOverrides) {
      finalPromptGraph = applyComfyWorkflowOverridesToGraph(
        finalPromptGraph as ComfyApiGraphLike,
        dynOverrides,
        cachedSchema
      );
    }
  }

  const clientId = `kora-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;

  // Live ComfyUI WebSocket for step progress & real-time binary preview JPEG frames
  let ws: WebSocket | null = null;
  let lastComfyPreview: string | undefined;
  let lastComfyStep: number | undefined;
  let lastComfyTotal: number | undefined;
  if (params.onProgress && typeof WebSocket !== 'undefined') {
    try {
      const wsBase = resolveEffectiveHttpUrl(base).replace(/^http/i, 'ws');
      ws = new WebSocket(`${wsBase}/ws?clientId=${encodeURIComponent(clientId)}`);
      ws.onerror = () => {
        // Non-fatal: HTTP polling still retrieves final output cleanly
      };
      ws.binaryType = 'arraybuffer';
      ws.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data) as {
              type?: string;
              data?: { value?: number; max?: number; node?: string };
            };
            if (msg.type === 'progress' && typeof msg.data?.value === 'number' && typeof msg.data?.max === 'number') {
              lastComfyStep = msg.data.value;
              lastComfyTotal = msg.data.max;
              const pct = msg.data.max > 0 ? Math.round((msg.data.value / msg.data.max) * 100) : 0;
              params.onProgress?.({
                step: msg.data.value,
                totalSteps: msg.data.max,
                percent: Math.min(100, Math.max(0, pct)),
                phase: `ComfyUI 샘플링 중 (${msg.data.value}/${msg.data.max})`,
                previewDataUrl: lastComfyPreview,
              });
            } else if (msg.type === 'executing' && msg.data?.node) {
              params.onProgress?.({
                step: lastComfyStep,
                totalSteps: lastComfyTotal,
                phase: `ComfyUI 노드 실행 중 (#${msg.data.node})`,
                previewDataUrl: lastComfyPreview,
              });
            }
          } catch {
            // Ignore malformed WS message
          }
        } else if (ev.data instanceof ArrayBuffer && ev.data.byteLength > 8) {
          const view = new DataView(ev.data);
          const eventType = view.getUint32(0, false);
          if (eventType === 1) {
            const imgType = view.getUint32(4, false);
            const imgBytes = new Uint8Array(ev.data, 8);
            const mime = imgType === 2 ? 'image/png' : detectImageMime(imgBytes);
            lastComfyPreview = `data:${mime};base64,${uint8ToBase64(imgBytes)}`;
            params.onProgress?.({
              step: lastComfyStep,
              totalSteps: lastComfyTotal,
              percent:
                lastComfyStep !== undefined && lastComfyTotal
                  ? Math.min(100, Math.round((lastComfyStep / lastComfyTotal) * 100))
                  : undefined,
              phase:
                lastComfyStep !== undefined && lastComfyTotal
                  ? `ComfyUI 샘플링 중 (${lastComfyStep}/${lastComfyTotal})`
                  : 'ComfyUI 실시간 프리뷰 수신 중...',
              previewDataUrl: lastComfyPreview,
            });
          }
        }
      };
    } catch {
      ws = null;
    }
  }

  try {
    params.onProgress?.({
      phase: `${resolvedWorkflowLabel || 'ComfyUI'}에 프롬프트 전송 중...`,
    });

    const submitRes = await resolveRemoteOrJsonCall({
      targetUrl: `${base}/prompt`,
      method: 'POST',
      token,
      extraHeaders,
      payload: { prompt: finalPromptGraph, client_id: clientId },
      timeoutMs: 30000,
      signal: params.signal,
    });

    const submitData = submitRes.data as {
      prompt_id?: string;
      error?: { message?: string; details?: string };
      node_errors?: Record<string, { errors?: Array<{ message?: string; details?: string }> }>;
    };

    if (submitData?.error?.message) {
      throw new Error(`ComfyUI 오류: ${submitData.error.message} ${submitData.error.details || ''}`.trim());
    }
    const promptId = submitData?.prompt_id;
    if (!promptId) {
      const firstNodeErr = Object.values(submitData?.node_errors || {})[0]?.errors?.[0];
      throw new Error(
        firstNodeErr?.message
          ? `ComfyUI 노드 오류: ${firstNodeErr.message} ${firstNodeErr.details || ''}`.trim()
          : 'ComfyUI가 prompt_id를 반환하지 않았습니다. 워크플로우와 모델 이름을 확인해 주세요.'
      );
    }

    const interruptComfy = () => {
      void resolveRemoteOrJsonCall({
        targetUrl: `${base}/interrupt`,
        method: 'POST',
        token,
        extraHeaders,
        payload: {},
        timeoutMs: 5000,
      }).catch(() => {});
    };

    const pollStartedAt = Date.now();
    const maxPollMs = 20 * 60 * 1000;
    let consecutivePollErrors = 0;
    let missingFromQueueCount = 0;
    let lastQueueCheckAt = pollStartedAt;

    while (true) {
      if (params.signal?.aborted) {
        interruptComfy();
        throw createAbortError();
      }
      if (Date.now() - pollStartedAt > maxPollMs) {
        interruptComfy();
        throw new Error('ComfyUI 생성 대기 시간이 초과되었습니다 (20분). PC ComfyUI 상태를 확인해 주세요.');
      }
      await new Promise((r) => setTimeout(r, 1200));
      if (params.signal?.aborted) {
        interruptComfy();
        throw createAbortError();
      }

      let histRes: Awaited<ReturnType<typeof resolveRemoteOrJsonCall>>;
      try {
        histRes = await resolveRemoteOrJsonCall({
          targetUrl: `${base}/history/${promptId}`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 20000,
          signal: params.signal,
        });
        consecutivePollErrors = 0;
      } catch (pollErr) {
        if (params.signal?.aborted || (pollErr instanceof Error && pollErr.name === 'AbortError')) {
          interruptComfy();
          throw createAbortError();
        }
        consecutivePollErrors += 1;
        if (consecutivePollErrors >= 6) {
          throw pollErr;
        }
        await new Promise((r) => setTimeout(r, 600));
        continue;
      }

      const histObj =
        histRes?.data && typeof histRes.data === 'object' && !Array.isArray(histRes.data)
          ? (histRes.data as Record<
              string,
              {
                status?: {
                  status_str?: string;
                  completed?: boolean;
                  messages?: Array<[string, Record<string, unknown>]>;
                };
                outputs?: Record<
                  string,
                  {
                    images?: Array<{
                      filename?: string;
                      subfolder?: string;
                      type?: string;
                    }>;
                  }
                >;
              }
            >)
          : null;
      const record = histObj?.[promptId];

      if (!record && Date.now() - lastQueueCheckAt >= 15000) {
        lastQueueCheckAt = Date.now();
        try {
          const queueRes = await resolveRemoteOrJsonCall({
            targetUrl: `${base}/queue`,
            method: 'GET',
            token,
            extraHeaders,
            timeoutMs: 8000,
            signal: params.signal,
          });
          const qData = queueRes.data as {
            queue_running?: Array<unknown[]>;
            queue_pending?: Array<unknown[]>;
          };
          const inQueue = [
            ...(Array.isArray(qData?.queue_running) ? qData.queue_running : []),
            ...(Array.isArray(qData?.queue_pending) ? qData.queue_pending : []),
          ].some((entry) => Array.isArray(entry) && entry[1] === promptId);
          if (inQueue) {
            missingFromQueueCount = 0;
          } else {
            missingFromQueueCount += 1;
            if (missingFromQueueCount >= 3) {
              throw new Error('ComfyUI 작업이 큐에서 사라졌습니다 (서버 재시작 또는 취소됨). 다시 시도해 주세요.');
            }
          }
        } catch (qErr) {
          if (qErr instanceof Error && qErr.message.includes('큐에서 사라졌습니다')) {
            throw qErr;
          }
          // Ignore transient /queue probe errors
        }
      }

      if (record?.status?.status_str === 'error') {
        const errMsgEntry = record.status.messages?.find(([tag]) => tag === 'execution_error');
        const errDetail = errMsgEntry?.[1]?.exception_message;
        throw new Error(
          `ComfyUI 실행 오류: ${
            typeof errDetail === 'string' && errDetail ? errDetail.slice(0, 260) : 'PC ComfyUI 콘솔 로그를 확인해 주세요.'
          }`
        );
      }

      if (record?.outputs && typeof record.outputs === 'object') {
        const hasValidImageMagicBytes = (bytes: Uint8Array): boolean => {
          if (bytes.length < 12) return false;
          const isPng =
            bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47;
          const isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
          const isWebp =
            bytes[0] === 0x52 &&
            bytes[1] === 0x49 &&
            bytes[2] === 0x46 &&
            bytes[3] === 0x46 &&
            bytes[8] === 0x57 &&
            bytes[9] === 0x45 &&
            bytes[10] === 0x42 &&
            bytes[11] === 0x50;
          const isGif =
            bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x38;
          return isPng || isJpeg || isWebp || isGif;
        };

        const rawImages: Array<{ filename: string; subfolder: string; type: string }> = [];
        for (const nodeOut of Object.values(record.outputs)) {
          const imgs = Array.isArray(nodeOut?.images) ? nodeOut.images : [];
          for (const imgMeta of imgs) {
            if (!imgMeta?.filename) continue;
            rawImages.push({
              filename: imgMeta.filename,
              subfolder: imgMeta.subfolder || '',
              type: imgMeta.type || 'output',
            });
          }
        }
        const orderedImages = [
          ...rawImages.filter((im) => im.type.toLowerCase() === 'output'),
          ...rawImages.filter((im) => im.type.toLowerCase() !== 'output'),
        ];

        let sawCandidateOutput = orderedImages.length > 0;
        let lastViewErr: unknown = null;
        for (const imgMeta of orderedImages) {
          const qs = new URLSearchParams({
            filename: imgMeta.filename,
            subfolder: imgMeta.subfolder,
            type: imgMeta.type,
          });
          try {
            const viewRes = await resolveRemoteOrJsonCall({
              targetUrl: `${base}/view?${qs.toString()}`,
              method: 'GET',
              token,
              extraHeaders,
              expectBinary: true,
              noCache: true,
              timeoutMs: 60000,
              signal: params.signal,
            });
            if (viewRes.bytes && viewRes.bytes.length > 0 && hasValidImageMagicBytes(viewRes.bytes)) {
              const mime = detectImageMime(viewRes.bytes);
              return {
                dataUrl: `data:${mime};base64,${uint8ToBase64(viewRes.bytes)}`,
                seed: usedSeed,
                model: resolvedWorkflowLabel || settings.comfyModelName || 'ComfyUI',
                backend: 'comfyui',
              };
            }
          } catch (viewErr) {
            if (
              params.signal?.aborted ||
              (viewErr instanceof Error && viewErr.name === 'AbortError')
            ) {
              throw viewErr;
            }
            lastViewErr = viewErr;
          }
        }
        if (sawCandidateOutput && lastViewErr) {
          throw new Error(
            'ComfyUI output 폴더에서 결과 이미지를 불러올 수 없습니다 (파일이 삭제되었거나 404 응답).'
          );
        }
      }
      if (record?.status?.completed) {
        throw new Error('ComfyUI 실행이 완료되었지만 SaveImage/PreviewImage 출력이 없습니다.');
      }
    }
  } finally {
    if (ws) {
      try {
        ws.close();
      } catch {
        // Ignore WS close error
      }
    }
  }
}

const NUMERIC_TEMPLATE_VAR_RE = /^\{\{\s*(width|height|steps|cfg_scale|seed)\s*\}\}$/;

export function validateSdApiBodyTemplate(templateJson: string): {
  ok: boolean;
  error?: string;
} {
  const trimmed = templateJson.trim();
  if (!trimmed) return { ok: true };
  try {
    const prepped = trimmed
      .replace(/"\{\{\s*(width|height|steps|cfg_scale|seed)\s*\}\}"/g, '0')
      .replace(/\{\{\s*(width|height|steps|cfg_scale|seed)\s*\}\}/g, '0')
      .replace(/\{\{\s*(prompt|negative_prompt|model)\s*\}\}/g, 'x');
    const parsed = JSON.parse(prepped);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return { ok: false, error: '최상위 JSON 객체({...}) 형태여야 합니다.' };
    }
    return { ok: true };
  } catch {
    return { ok: false, error: '유효한 JSON 형식의 본문 템플릿을 입력해 주세요.' };
  }
}

export function buildTemplatedApiPayload(
  templateJson: string,
  vars: {
    prompt: string;
    negativePrompt: string;
    width: number;
    height: number;
    steps: number;
    cfgScale: number;
    seed: number;
    model: string;
  }
): Record<string, unknown> {
  const numericByKey: Record<string, number> = {
    width: vars.width,
    height: vars.height,
    steps: vars.steps,
    cfg_scale: vars.cfgScale,
    seed: vars.seed,
  };
  // Allow unquoted numeric placeholders like `"width": {{width}}` alongside quoted `"width": "{{width}}"`
  const preppedJson = templateJson.replace(
    /(:\s*)\{\{\s*(width|height|steps|cfg_scale|seed)\s*\}\}/g,
    (_m, prefix: string, key: string) => `${prefix}${numericByKey[key] ?? 0}`
  );
  const replaceDeep = (node: unknown): unknown => {
    if (typeof node === 'string') {
      const exactNum = NUMERIC_TEMPLATE_VAR_RE.exec(node.trim());
      if (exactNum) {
        return numericByKey[exactNum[1]] ?? 0;
      }
      return node
        .replace(/\{\{\s*prompt\s*\}\}/g, vars.prompt)
        .replace(/\{\{\s*negative_prompt\s*\}\}/g, vars.negativePrompt)
        .replace(/\{\{\s*width\s*\}\}/g, String(vars.width))
        .replace(/\{\{\s*height\s*\}\}/g, String(vars.height))
        .replace(/\{\{\s*steps\s*\}\}/g, String(vars.steps))
        .replace(/\{\{\s*cfg_scale\s*\}\}/g, String(vars.cfgScale))
        .replace(/\{\{\s*seed\s*\}\}/g, String(vars.seed))
        .replace(/\{\{\s*model\s*\}\}/g, vars.model);
    }
    if (Array.isArray(node)) {
      return node.map(replaceDeep);
    }
    if (node && typeof node === 'object') {
      const out: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(node as Record<string, unknown>)) {
        out[k] = replaceDeep(v);
      }
      return out;
    }
    return node;
  };
  const parsed = JSON.parse(preppedJson) as Record<string, unknown>;
  return replaceDeep(parsed) as Record<string, unknown>;
}

const NON_PROMPT_CODE_LANGS = new Set([
  'json',
  'html',
  'htm',
  'xml',
  'css',
  'scss',
  'less',
  'js',
  'javascript',
  'ts',
  'typescript',
  'tsx',
  'jsx',
  'py',
  'python',
  'java',
  'kotlin',
  'swift',
  'c',
  'cpp',
  'csharp',
  'cs',
  'go',
  'rust',
  'bash',
  'sh',
  'zsh',
  'powershell',
  'ps1',
  'sql',
  'yaml',
  'yml',
  'toml',
  'diff',
]);

/**
 * Extracts a usable image generation prompt from fenced code blocks (```...```) in a message.
 */
export function extractPromptFromMessageCodeBlock(content: string): string | null {
  if (!content || !content.includes('```')) return null;
  const fenceRe = /```([a-zA-Z0-9_+-]*)[ \t]*\r?\n([\s\S]*?)```/g;
  const candidates: Array<{ lang: string; body: string }> = [];
  let match: RegExpExecArray | null;
  while ((match = fenceRe.exec(content)) !== null) {
    const lang = (match[1] || '').trim().toLowerCase();
    const body = (match[2] || '').trim();
    if (body) candidates.push({ lang, body });
  }
  if (candidates.length === 0) return null;

  const preferred = candidates.find(
    (c) => !c.lang || /^(prompt|prompts|text|txt|tags|sd|en|english|markdown|md)$/i.test(c.lang)
  );
  if (preferred) return preferred.body;

  const nonCode = candidates.find((c) => !NON_PROMPT_CODE_LANGS.has(c.lang));
  if (nonCode) return nonCode.body;

  return null;
}

const DIRECT_GEN_CMD_EXACT_RE =
  /^(?:이걸로\s*)?(?:그대로\s*|바로\s*)?(?:이미지\s*)?(?:생성|그려|그리기|뽑아|뽑기|렌더링|만들어)(?:\s*해\s*줘|\s*해주세요|\s*해|\s*줘)?[.!?~]*$/i;
const DIRECT_GEN_CMD_ALT_RE =
  /^(?:그대로\s*(?:뽑아|그려|만들어|진행해)(?:\s*줘|\s*주세요)?|(?:이\s*프롬프트로|이걸로)\s*(?:바로\s*)?(?:생성|뽑아|그려|만들어)(?:\s*줘|\s*주세요)?|(?:generate|draw|render)(?:\s+this|\s+image|\s+now)?)[.!?~]*$/i;

/**
 * Matches only short imperative triggers like "그대로 생성해줘", "이미지 생성", "바로 생성", "이걸로 뽑아줘"
 * so ordinary conversational prose containing words like "생성" never misfires.
 */
export function isDirectImageGenTriggerCommand(input: string): boolean {
  const trimmed = input.trim();
  if (!trimmed || trimmed.length > 36 || trimmed.includes('\n')) return false;
  return DIRECT_GEN_CMD_EXACT_RE.test(trimmed) || DIRECT_GEN_CMD_ALT_RE.test(trimmed);
}

const SDCPP_SUPPORTED_SAMPLERS = new Set<string>([
  'euler',
  'euler_a',
  'heun',
  'dpm2',
  'dpm++2s_a',
  'dpm++2m',
  'dpm++2mv2',
  'ipndm',
  'ipndm_v',
  'lcm',
  'ddim_trailing',
  'tcd',
  'res_multistep',
  'res_2s',
  'er_sde',
  'euler_cfg_pp',
  'euler_a_cfg_pp',
  'euler_ge',
  'dpm++2m_sde',
  'dpm++2m_sde_bt',
  'lms',
]);

const SDCPP_SUPPORTED_SCHEDULERS = new Set<string>([
  'discrete',
  'normal',
  'karras',
  'exponential',
  'ays',
  'gits',
  'sgm_uniform',
  'simple',
  'smoothstep',
  'kl_optimal',
  'lcm',
  'bong_tangent',
  'ltx2',
  'logit_normal',
  'flux2',
  'flux',
  'beta',
  'llada_image',
]);

const SDCPP_SUPPORTED_CACHE_MODES = new Set<string>([
  'disabled',
  'easycache',
  'ucache',
  'dbcache',
  'taylorseer',
  'cache-dit',
  'spectrum',
]);

const INLINE_LORA_TAG_RE = /<lora:([^:>]+)(?::([+-]?\d+(?:\.\d+)?))?>/gi;

export interface InlinePromptLoraRef {
  name: string;
  weight: number;
}

export interface SdCppAvailableLoraEntry {
  path: string;
  displayPath?: string;
  name?: string;
}

export function extractInlineLoraTagsFromPrompt(prompt: string): {
  cleanedPrompt: string;
  inlineLoras: InlinePromptLoraRef[];
} {
  const raw = String(prompt || '');
  if (!raw || !/<lora:/i.test(raw)) {
    return { cleanedPrompt: raw.trim(), inlineLoras: [] };
  }
  const inlineLoras: InlinePromptLoraRef[] = [];
  const regex = new RegExp(INLINE_LORA_TAG_RE.source, 'gi');
  let match: RegExpExecArray | null;
  while ((match = regex.exec(raw)) !== null) {
    const name = String(match[1] || '').trim();
    const weight = match[2] !== undefined ? Number(match[2]) : 1;
    if (name && Number.isFinite(weight) && weight !== 0) {
      inlineLoras.push({ name, weight });
    }
  }
  const cleanedPrompt = raw
    .replace(new RegExp(INLINE_LORA_TAG_RE.source, 'gi'), '')
    .replace(/(?:\s*,\s*){2,}/g, ', ')
    .replace(/\s{2,}/g, ' ')
    .replace(/^[,\s]+|[,\s]+$/g, '')
    .trim();
  return { cleanedPrompt, inlineLoras };
}

function collectSdCppAvailableLoras(
  capData?: Record<string, unknown> | null
): SdCppAvailableLoraEntry[] {
  const serverEntries: SdCppAvailableLoraEntry[] = [];
  const seenEntryPaths = new Set<string>();
  const addEntry = (pathVal?: unknown, displayVal?: unknown, nameVal?: unknown) => {
    const p = typeof pathVal === 'string' ? pathVal.trim() : '';
    const d = typeof displayVal === 'string' ? displayVal.trim() : '';
    const n = typeof nameVal === 'string' ? nameVal.trim() : '';
    if (!p && !d && !n) return;
    const key = p || d || n;
    if (seenEntryPaths.has(key)) return;
    seenEntryPaths.add(key);
    serverEntries.push({
      path: p || d || n,
      displayPath: d || undefined,
      name: n || undefined,
    });
  };
  if (capData && typeof capData === 'object') {
    const rawAvailable = Array.isArray(capData.loras)
      ? capData.loras
      : Array.isArray(capData.available_loras)
        ? capData.available_loras
        : [];
    for (const item of rawAvailable) {
      if (typeof item === 'string') {
        addEntry(item, item, item);
      } else if (item && typeof item === 'object') {
        const obj = item as Record<string, unknown>;
        addEntry(obj.path, obj.display_path ?? obj.displayPath, obj.name);
      }
    }
  }
  return serverEntries;
}

function matchSdCppAvailableLoraEntry(
  serverEntries: SdCppAvailableLoraEntry[],
  rawSource: string,
  extraName?: string
): SdCppAvailableLoraEntry | undefined {
  const cleanSource = rawSource.trim();
  const baseName = cleanSource.split(/[\\/]/).pop() || cleanSource;
  const cleanSourceLow = cleanSource.toLowerCase();
  const baseNameLow = baseName.toLowerCase();
  const wantedKey = normalizeModelMatchKey(cleanSource);
  const wantedLoose = normalizeLooseLoraKey(cleanSource);
  const wantedNameKey = extraName ? normalizeModelMatchKey(extraName) : '';
  const wantedNameLoose = extraName ? normalizeLooseLoraKey(extraName) : '';

  return serverEntries.find((entry) => {
    const candidates = [entry.path, entry.displayPath, entry.name].filter(
      (v): v is string => Boolean(v && v.trim())
    );
    for (const c of candidates) {
      const cTrim = c.trim();
      const cBase = cTrim.split(/[\\/]/).pop() || cTrim;
      const cTrimLow = cTrim.toLowerCase();
      const cBaseLow = cBase.toLowerCase();
      if (
        cTrimLow === cleanSourceLow ||
        cTrimLow === baseNameLow ||
        cBaseLow === baseNameLow
      ) {
        return true;
      }
      const cKey = normalizeModelMatchKey(cTrim);
      if (cKey && (cKey === wantedKey || (wantedNameKey && cKey === wantedNameKey))) {
        return true;
      }
      const cLoose = normalizeLooseLoraKey(cTrim);
      if (cLoose && (cLoose === wantedLoose || (wantedNameLoose && cLoose === wantedNameLoose))) {
        return true;
      }
    }
    return false;
  });
}

export function mergeInlinePromptLorasIntoResolved(options: {
  prompt: string;
  resolvedLoras: Array<{ path: string; multiplier: number }>;
  availableLoras: Array<SdCppAvailableLoraEntry | string>;
  onMissingInlineLora?: (name: string) => void;
}): {
  cleanedPrompt: string;
  mergedLoras: Array<{ path: string; multiplier: number }>;
  unmatchedInlineLoras: string[];
} {
  const { cleanedPrompt, inlineLoras } = extractInlineLoraTagsFromPrompt(options.prompt);
  if (inlineLoras.length === 0) {
    return {
      cleanedPrompt,
      mergedLoras: [...options.resolvedLoras],
      unmatchedInlineLoras: [],
    };
  }
  const normalizedAvailable: SdCppAvailableLoraEntry[] = options.availableLoras
    .map((item) =>
      typeof item === 'string'
        ? { path: item.trim(), displayPath: item.trim(), name: item.trim() }
        : {
            path: item.path.trim(),
            displayPath: item.displayPath?.trim(),
            name: item.name?.trim(),
          }
    )
    .filter((entry) => Boolean(entry.path));

  const merged = [...options.resolvedLoras];
  const existingKeys = new Set<string>();
  for (const item of merged) {
    const p = item.path.trim().toLowerCase();
    if (p) existingKeys.add(p);
    const mk = normalizeModelMatchKey(item.path);
    if (mk) existingKeys.add(mk);
  }
  const unmatchedInlineLoras: string[] = [];

  for (const inline of inlineLoras) {
    const matched = matchSdCppAvailableLoraEntry(normalizedAvailable, inline.name, inline.name);
    if (!matched?.path) {
      unmatchedInlineLoras.push(inline.name);
      if (options.onMissingInlineLora) {
        options.onMissingInlineLora(inline.name);
      } else {
        console.warn(`[SD] 프롬프트 인라인 LoRA를 가용 목록에서 찾을 수 없어 건너뜁니다: "${inline.name}"`);
      }
      continue;
    }
    const pathKey = matched.path.trim().toLowerCase();
    const matchKey = normalizeModelMatchKey(matched.path);
    if (existingKeys.has(pathKey) || (matchKey && existingKeys.has(matchKey))) {
      continue;
    }
    existingKeys.add(pathKey);
    if (matchKey) existingKeys.add(matchKey);
    merged.push({ path: matched.path, multiplier: inline.weight });
  }

  return { cleanedPrompt, mergedLoras: merged, unmatchedInlineLoras };
}

function normalizeSdCppSampler(rawSampler?: string): string | undefined {
  const clean = (rawSampler || '').trim().toLowerCase();
  if (!clean || clean === 'default') return undefined;
  const mapped = mapSamplerForBackend(clean, 'sd').trim().toLowerCase();
  if (SDCPP_SUPPORTED_SAMPLERS.has(mapped)) return mapped;
  if (mapped === 'ddim') return 'ddim_trailing';
  if (mapped === 'dpm++3m_sde' || mapped === 'dpm++_sde') return 'dpm++2m_sde';
  return undefined;
}

function normalizeSdCppScheduler(rawScheduler?: string): string | undefined {
  const clean = (rawScheduler || '').trim().toLowerCase();
  if (!clean || clean === 'default' || clean === 'native') return undefined;
  const mapped = mapSchedulerForBackend(clean, 'sd').trim().toLowerCase();
  if (SDCPP_SUPPORTED_SCHEDULERS.has(mapped)) return mapped;
  if (mapped === 'polyexponential') return 'exponential';
  if (mapped === 'ddim_uniform') return 'discrete';
  return undefined;
}

function alignSdDimensions(
  rawWidth: number,
  rawHeight: number,
  selectedModel?: ReturnType<typeof getSelectedSdModelConfig>
): { width: number; height: number } {
  const family = selectedModel ? detectSdModelFamily(selectedModel) : 'sdxl';
  const step =
    family === 'sdxl' || family === 'sd15'
      ? 8
      : 16;
  const clampAlign = (v: number) => {
    const safe = Number.isFinite(v) && v > 0 ? v : 1024;
    const aligned = Math.round(safe / step) * step;
    return Math.max(64, Math.min(4096, aligned));
  };
  return {
    width: clampAlign(rawWidth),
    height: clampAlign(rawHeight),
  };
}

function parseSkipLayersList(raw?: string): number[] | undefined {
  const trimmed = (raw || '').trim();
  if (!trimmed) return undefined;
  const nums = trimmed
    .split(/[,\s]+/)
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isInteger(n) && n >= 0);
  return nums.length > 0 ? nums : undefined;
}

function resolveSdToken(settings: EngineSettings, targetUrl: string): string {
  const configured = getEffectiveImageToken(settings, 'sd');
  if (configured) return configured;
  if (isNativeAndroidApp() && isLoopbackHttpUrl(targetUrl)) {
    return getLocalSdAuthToken();
  }
  return '';
}

async function fetchSdCppCapabilities(
  rootUrl: string,
  token?: string,
  extraHeaders: Record<string, string> = {}
): Promise<Record<string, unknown> | null> {
  const cleanRoot = normalizeUrl(rootUrl).replace(/\/(sdapi|sdcpp)\/v1.*$/i, '');
  if (!cleanRoot) return null;
  try {
    const res = await resolveRemoteOrJsonCall({
      targetUrl: `${cleanRoot}/sdcpp/v1/capabilities`,
      method: 'GET',
      token,
      extraHeaders,
      noCache: true,
      timeoutMs: 3500,
    });
    if (res.data && typeof res.data === 'object' && !Array.isArray(res.data)) {
      return res.data as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

function normalizeLooseLoraKey(raw?: string): string {
  const base = String(raw || '')
    .trim()
    .split(/[\\/]/)
    .pop() || '';
  return base
    .replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/i, '')
    .toLowerCase()
    .replace(/[^a-z0-9가-힣]+/g, '');
}

async function buildSdCppLoraPayloadList(
  rootUrl: string,
  activeLoras: ActiveLoraItem[],
  token?: string,
  extraHeaders: Record<string, string> = {},
  preFetchedCaps?: Record<string, unknown> | null
): Promise<Array<{ path: string; multiplier: number }>> {
  // GET /sdcpp/v1/capabilities refreshes runtime.lora_cache on disk and lists exact relative `path` IDs
  const capData = preFetchedCaps ?? (await fetchSdCppCapabilities(rootUrl, token, extraHeaders));
  const capsResponded = Boolean(capData && typeof capData === 'object');
  const serverEntries = collectSdCppAvailableLoras(capData);

  return activeLoras.map((l) => {
    const rawSource = (l.filePath || l.name || '').trim();
    const baseName = rawSource.split(/[\\/]/).pop() || rawSource;
    const matched = matchSdCppAvailableLoraEntry(serverEntries, rawSource, l.name);

    if (matched?.path) {
      return {
        path: matched.path,
        multiplier: Number(l.weight),
      };
    }

    if (capsResponded || serverEntries.length > 0) {
      const preview = serverEntries
        .slice(0, 6)
        .map((e) => e.path)
        .join(', ');
      throw new Error(
        `로컬 SD 서버(--lora-model-dir)에서 LoRA를 찾을 수 없습니다: "${l.name || baseName}" ` +
          `(요청 파일명: "${baseName}", 서버 LoRA 캐시 ${serverEntries.length}개` +
          `${preview ? `: ${preview}` : ''}). ` +
          `LoRA 파일이 Vault loras 디렉터리에 있는지 확인하거나 다시 선택해 주세요.`
      );
    }

    const fallbackPath = /\.(safetensors|ckpt|pt|gguf)$/i.test(baseName)
      ? baseName
      : l.name.trim();
    return {
      path: fallbackPath.trim(),
      multiplier: Number(l.weight),
    };
  });
}

async function resolveSelectedSdModelWithVaultPairing(settings: EngineSettings) {
  const rawSelectedModel = getSelectedSdModelConfig(settings);
  const sdStudio = resolveSdStudioSettings(settings.sdStudio);
  if (!rawSelectedModel) {
    return { selectedModel: null, sdStudio };
  }

  let paired = autoPairFamilyEncodersAndVae(rawSelectedModel, [], {
    replaceExisting: false,
    existingModels: sdStudio.models,
  });

  if (isNativeAndroidApp() && (paired.diffusionModelPath || paired.kind === 'dit')) {
    const missing = getMissingRequiredSdComponents(paired);
    if (missing.missingVae || missing.missingTextEncoder || missing.missingTokenizer) {
      const [vaultRes, storageRes] = await Promise.all([
        KoraOnDevice.listSdVaultFiles().catch(() => null),
        KoraOnDevice.inspectVaultStorage().catch(() => null),
      ]);
      const candidates = buildHubComponentCandidates({
        vaultFiles: Array.isArray(vaultRes?.files) ? vaultRes.files : [],
        llmVaultFiles: Array.isArray(storageRes?.llmFiles) ? storageRes.llmFiles : [],
      });
      if (candidates.length > 0) {
        paired = autoPairFamilyEncodersAndVae(paired, candidates, {
          replaceExisting: false,
          existingModels: sdStudio.models,
        });
      }
    }
  }

  return { selectedModel: paired, sdStudio };
}

async function ensureEmbeddedLocalSdServer(
  settings: EngineSettings,
  targetBase: string,
  onProgress?: (progress: ImageGenerationProgress) => void,
  onSdModelConverted?: GenerateImageParams['onSdModelConverted'],
  runtimeOverrides?: {
    vulkanSafeMode?: boolean;
    vulkanCompatLevel?: 0 | 1 | 2;
    forceCpu?: boolean;
    forceBackend?: 'hexagon' | 'opencl' | 'vulkan' | 'cpu';
    forceVaeOnCpu?: boolean;
    cfgScale?: number;
  }
): Promise<{
  token: string;
  backendLabel?: string;
  fallbackReason?: string;
  diagSummary?: string;
  availRamMb?: number;
  totalRamMb?: number;
  reused?: boolean;
  prepMs: number;
  selectedModel: Awaited<ReturnType<typeof resolveSelectedSdModelWithVaultPairing>>['selectedModel'];
}> {
  const prepStartMs = Date.now();
  const rootBase = normalizeUrl(targetBase).replace(/\/(sdapi|sdcpp)\/v1.*$/i, '');
  let port = 8081;
  try {
    const u = new URL(rootBase);
    const parsedPort = Number(u.port);
    if (Number.isFinite(parsedPort) && parsedPort > 0) port = Math.trunc(parsedPort);
  } catch {
    port = 8081;
  }

  let token = resolveSdToken(settings, rootBase);
  const { selectedModel, sdStudio } = await resolveSelectedSdModelWithVaultPairing(settings);

  const rawCkpt =
    selectedModel?.checkpointPath ||
    (selectedModel?.kind !== 'dit' && !selectedModel?.diffusionModelPath
      ? settings.sdModelName
      : '');
  const rawDiff =
    selectedModel?.diffusionModelPath ||
    (selectedModel?.kind === 'dit' && !selectedModel?.checkpointPath
      ? settings.sdModelName
      : '');

  const checkpointPath = resolveSharedSdFilePath(rawCkpt, 'model', sdStudio.sharedPaths);
  const diffusionModelPath = resolveSharedSdFilePath(rawDiff, 'model', sdStudio.sharedPaths);
  const highNoiseDiffusionModelPath = resolveSharedSdFilePath(
    selectedModel?.highNoiseDiffusionModelPath,
    'model',
    sdStudio.sharedPaths
  );
  const uncondDiffusionModelPath = resolveSharedSdFilePath(
    selectedModel?.uncondDiffusionModelPath,
    'model',
    sdStudio.sharedPaths
  );
  const vaePath = resolveSharedSdFilePath(selectedModel?.vaePath, 'vae', sdStudio.sharedPaths);
  const taePath = resolveSharedSdFilePath(selectedModel?.taePath, 'vae', sdStudio.sharedPaths);
  const clipLPath = resolveSharedSdFilePath(selectedModel?.clipLPath, 'model', sdStudio.sharedPaths);
  const clipGPath = resolveSharedSdFilePath(selectedModel?.clipGPath, 'model', sdStudio.sharedPaths);
  const t5xxlPath = resolveSharedSdFilePath(selectedModel?.t5xxlPath, 'model', sdStudio.sharedPaths);
  const llmPath = resolveSharedSdFilePath(selectedModel?.llmPath, 'model', sdStudio.sharedPaths);
  const llmVisionPath = resolveSharedSdFilePath(selectedModel?.llmVisionPath, 'model', sdStudio.sharedPaths);
  const clipVisionPath = resolveSharedSdFilePath(selectedModel?.clipVisionPath, 'model', sdStudio.sharedPaths);
  const tokenizerPath = resolveSharedSdFilePath(selectedModel?.tokenizerPath, 'model', sdStudio.sharedPaths);
  const controlNetPath = resolveSharedSdFilePath(selectedModel?.controlNetPath, 'model', sdStudio.sharedPaths);

  if (diffusionModelPath && !checkpointPath && selectedModel) {
    const missing = getMissingRequiredSdComponents({
      ...selectedModel,
      diffusionModelPath,
      checkpointPath,
      vaePath,
      taePath,
      clipLPath,
      clipGPath,
      t5xxlPath,
      llmPath,
      tokenizerPath,
    });
    if (missing.missingVae || missing.missingTextEncoder || missing.missingTokenizer) {
      throw new Error(
        `DiT 모델(${selectedModel.name || diffusionModelPath}) 실행에 필요한 컴포넌트가 미등록 상태입니다: ${missing.missingLabels.join(', ')}. [모델 설정 → 모델 파일 / 텍스트 · 비전 인코더]에서 파일을 지정해 주세요.`
      );
    }
  }

  const normalizedWeightType = selectedModel?.weightType
    ? normalizeSdWeightType(selectedModel.weightType)
    : undefined;
  const activeLoraPaths = getEffectiveActiveSdLoras(settings)
    .filter((l) => l.enabled !== false && Number.isFinite(l.weight) && l.weight !== 0)
    .map((l) => resolveSharedSdFilePath(l.filePath || l.name, 'lora', sdStudio.sharedPaths))
    .filter(Boolean);

  const needsAutoQuant =
    Boolean(normalizedWeightType && isQuantizedSdWeightType(normalizedWeightType)) &&
    (isSdModelConvertibleToGguf(diffusionModelPath) || isSdModelConvertibleToGguf(checkpointPath));

  onProgress?.({
    phase: needsAutoQuant
      ? `로컬 SD 모델 GGUF (${normalizedWeightType}) 변환 및 엔진 준비 중...`
      : `로컬 SD 엔진 (${selectedModel?.name || settings.sdModelName || `포트 ${port}`}) 준비 중...`,
  });

  const resolvedCfgScale =
    typeof runtimeOverrides?.cfgScale === 'number' &&
    Number.isFinite(runtimeOverrides.cfgScale) &&
    runtimeOverrides.cfgScale > 0
      ? runtimeOverrides.cfgScale
      : typeof settings.imgCfgScale === 'number' &&
          Number.isFinite(settings.imgCfgScale) &&
          settings.imgCfgScale > 0
        ? settings.imgCfgScale
        : undefined;

  const startRes = await KoraOnDevice.startSdServer({
    port,
    modelName: selectedModel?.name || settings.sdModelName || '',
    checkpointPath: checkpointPath || undefined,
    diffusionModelPath: diffusionModelPath || undefined,
    highNoiseDiffusionModelPath: highNoiseDiffusionModelPath || undefined,
    uncondDiffusionModelPath: uncondDiffusionModelPath || undefined,
    vaePath: vaePath || undefined,
    taePath: taePath || undefined,
    taeDecodeMode: taePath ? normalizeSdTaeDecodeMode(selectedModel?.taeDecodeMode) : undefined,
    clipLPath: clipLPath || undefined,
    clipGPath: clipGPath || undefined,
    t5xxlPath: t5xxlPath || undefined,
    llmPath: llmPath || undefined,
    llmVisionPath: llmVisionPath || undefined,
    clipVisionPath: clipVisionPath || undefined,
    tokenizerPath: tokenizerPath || undefined,
    controlNetPath: controlNetPath || undefined,
    weightType: normalizedWeightType && normalizedWeightType !== 'default' ? normalizedWeightType : undefined,
    prediction: selectedModel?.prediction || undefined,
    vaeFormat: selectedModel?.vaeFormat || undefined,
    rngType: selectedModel?.rngType || undefined,
    tensorTypeRules: selectedModel?.tensorTypeRules || undefined,
    loraApplyMode: selectedModel?.loraApplyMode || undefined,
    backend:
      runtimeOverrides?.forceBackend ||
      (runtimeOverrides?.forceCpu ? 'cpu' : selectedModel?.backend || undefined),
    hexagonDevices:
      selectedModel?.devices && /htp/i.test(selectedModel.devices)
        ? selectedModel.devices
        : undefined,
    vramBudgetMb: selectedModel?.vramBudgetMb,
    autoFit: selectedModel?.autoFit || undefined,
    modelDir: sdStudio.sharedPaths.modelsDir || undefined,
    loraModelDir: sdStudio.sharedPaths.lorasDir || undefined,
    loraPaths: activeLoraPaths.length > 0 ? activeLoraPaths : undefined,
    extraArgs: selectedModel?.extraLoadArgs || undefined,
    cpuThreads: selectedModel?.cpuThreads,
    flashAttn: selectedModel?.flashAttn || undefined,
    mmap: selectedModel?.mmap || undefined,
    offloadParamsToCpu: selectedModel?.offloadParamsToCpu || undefined,
    keepClipOnCpu: selectedModel?.keepClipOnCpu || undefined,
    keepControlNetOnCpu: selectedModel?.keepControlNetOnCpu || undefined,
    keepVaeOnCpu: selectedModel?.keepVaeOnCpu || undefined,
    diffusionFlashAttn: selectedModel?.diffusionFlashAttn || undefined,
    vaeTiling: selectedModel?.vaeTilingDefault || undefined,
    forceVaeOnCpu: Boolean(runtimeOverrides?.forceVaeOnCpu),
    vulkanSafeMode: Boolean(runtimeOverrides?.vulkanSafeMode),
    vulkanCompatLevel: runtimeOverrides?.vulkanCompatLevel,
    cfgScale: resolvedCfgScale,
  });

  if (startRes?.localApiToken) {
    setLocalSdAuthToken(startRes.localApiToken, startRes.port || port);
    if (!getEffectiveImageToken(settings, 'sd')) {
      token = startRes.localApiToken;
    }
  }
  if (startRes?.backend) {
    onProgress?.({
      accelerator: startRes.backend,
      fallbackReason: startRes.fallbackReason || undefined,
      diagSummary: startRes.diagSummary || undefined,
      phase: startRes.reused
        ? `${startRes.backend} 엔진 재사용 준비 완료 — 요청 전송 중...`
        : `${startRes.backend} 엔진 준비 완료 — 요청 전송 중...`,
    });
  }
  if (startRes?.convertedModelPath && selectedModel?.id && normalizedWeightType) {
    onSdModelConverted?.({
      modelId: selectedModel.id,
      field: startRes.convertedModelField === 'checkpointPath' ? 'checkpointPath' : 'ditModelPath',
      convertedPath: startRes.convertedModelPath,
      weightType: normalizedWeightType,
    });
  }

  // MS-15: Cache verified ready state immediately after startSdServer so job submission skips redundant pre-submit status waits
  const startTimingCycleId =
    typeof (startRes as { timingCycleId?: number } | undefined)?.timingCycleId === 'number'
      ? (startRes as { timingCycleId?: number }).timingCycleId!
      : undefined;
  const currentAdapterRef = getImageHubAdapters().native.KoraOnDevice;
  const prevCached =
    cachedNativeSdReadyState &&
    cachedNativeSdReadyState.adapterRef === currentAdapterRef &&
    cachedNativeSdReadyState.rootBase === rootBase
      ? cachedNativeSdReadyState
      : null;
  const seedCycleId =
    startTimingCycleId !== undefined
      ? startTimingCycleId
      : startRes?.reused
        ? prevCached?.timingCycleId ?? -1
        : 0;
  if (seedCycleId >= 0) {
    cachedNativeSdReadyState = {
      adapterRef: currentAdapterRef,
      rootBase,
      updatedAt: Date.now(),
      timingCycleId: seedCycleId,
      status: {
        ...(prevCached?.status || ({} as SdServerRuntimeStatus)),
        running: true,
        exitCode: -1,
        crashReason: '',
        port: startRes?.port || port,
        baseUrl: startRes?.baseUrl || rootBase,
        backend: startRes?.backend || prevCached?.status.backend || '',
        fallbackReason: startRes?.fallbackReason || undefined,
        diagSummary: startRes?.diagSummary || prevCached?.status.diagSummary,
        modelName: startRes?.modelName || selectedModel?.name || settings.sdModelName || '',
        loadedComponents: prevCached?.status.loadedComponents || '',
        stage: 'ready',
        timingCycleId: seedCycleId,
        availRamMb: startRes?.availRamMb ?? prevCached?.status.availRamMb,
        totalRamMb: startRes?.totalRamMb ?? prevCached?.status.totalRamMb,
        lastLog: prevCached?.status.lastLog || '',
        logTail: prevCached?.status.logTail || '',
      },
    };
  }

  return {
    token,
    backendLabel: startRes?.backend,
    fallbackReason: startRes?.fallbackReason || undefined,
    diagSummary: startRes?.diagSummary || undefined,
    availRamMb: startRes?.availRamMb,
    totalRamMb: startRes?.totalRamMb,
    reused: Boolean(startRes?.reused),
    prepMs: Math.max(0, Date.now() - prepStartMs),
    selectedModel,
  };
}

function isHexagonRuntimeError(msg: string, sdLogTail?: string): boolean {
  const combined = `${msg || ''}\n${sdLogTail || ''}`;
  return /HTP_STATUS_|htp_iface_stop failed|ggml-hex:\s*failed|failed to open session|htp_alloc|backend 'htp|failed to initialize backend 'htp|physical CDSP core|remote_handle_control is not supported|Hexagon NPU\(HTP\)/i.test(
    combined
  );
}

function isVulkanDeviceLostOrOomError(msg: string, sdLogTail?: string): boolean {
  const combined = `${msg || ''}\n${sdLogTail || ''}`;
  return /ErrorDeviceLost|VK_ERROR_DEVICE_LOST|DeviceLostError|device lost on vulkan|vkQueueSubmit|failed to submit|out of device memory|vk::OutOfDeviceMemoryError/i.test(
    combined
  );
}

function isOpenClRuntimeError(msg: string, sdLogTail?: string): boolean {
  const combined = `${msg || ''}\n${sdLogTail || ''}`;
  return /CL_OUT_OF_RESOURCES|CL_MEM_OBJECT_ALLOCATION_FAILURE|CL_INVALID_WORK_GROUP_SIZE|CL_BUILD_PROGRAM_FAILURE|clBuildProgram|kernel compile error|KORA-OCL-ERR|OpenCL 커널|loading OpenCL kernels|ggml_opencl:.*error|OpenCL GPU 실행 오류|OpenCL GPU 백엔드를 사용할 수 없음|backend 'gpuopencl' was not found|GPUOpenCL.*failed/i.test(
    combined
  );
}

export function resolveLocalSdCppUpscaleTileSize(
  configuredTileSize: number | undefined,
  availRamMb?: number
): number {
  const hasExplicitNonDefault =
    typeof configuredTileSize === 'number' &&
    Number.isFinite(configuredTileSize) &&
    configuredTileSize >= 32 &&
    Math.round(configuredTileSize) !== 128;
  if (hasExplicitNonDefault) {
    return Math.round(configuredTileSize);
  }
  const knownRam =
    typeof availRamMb === 'number' && Number.isFinite(availRamMb) && availRamMb > 0
      ? availRamMb
      : 0;
  if (knownRam >= 5120) return 384;
  if (knownRam >= 3072) return 256;
  return 128;
}

export function resolveSdCppPreviewInterval(
  rawPreviewStride: number | undefined,
  steps: number,
  isNativeLoopback?: boolean
): number {
  const defaultInterval = isNativeLoopback ? (steps >= 16 ? 4 : 2) : 2;
  if (
    typeof rawPreviewStride === 'number' &&
    Number.isFinite(rawPreviewStride) &&
    rawPreviewStride >= 1
  ) {
    const rounded = Math.round(rawPreviewStride);
    if (isNativeLoopback && rounded === 2) {
      return defaultInterval;
    }
    return rounded;
  }
  return defaultInterval;
}

export function resolveSdCppOutputOptions(
  formatRaw?: string,
  quality?: number
): { output_format: 'png' | 'jpeg' | 'webp'; output_compression?: number } {
  const norm = String(formatRaw || 'png').trim().toLowerCase();
  const format: 'png' | 'jpeg' | 'webp' =
    norm === 'jpg' || norm === 'jpeg'
      ? 'jpeg'
      : norm === 'webp'
        ? 'webp'
        : 'png';
  if (format === 'png') {
    // PNG is always lossless in stable-diffusion.cpp sd-server (server default output_compression=100);
    // do not transmit a lossy quality value such as 25 for PNG outputs.
    return { output_format: 'png' };
  }
  const fallbackQuality = format === 'webp' ? 95 : 92;
  const clamped =
    typeof quality === 'number' && Number.isFinite(quality)
      ? Math.max(1, Math.min(100, Math.round(quality)))
      : fallbackQuality;
  return { output_format: format, output_compression: clamped };
}

export function buildSdCppImgGenPayload(options: {
  settings: EngineSettings;
  params: GenerateImageParams;
  usedSeed: number;
  selectedModel: ReturnType<typeof getSelectedSdModelConfig>;
  resolvedLoras: Array<{ path: string; multiplier: number }>;
  availableLoras?: Array<SdCppAvailableLoraEntry | string>;
  availableUpscalers?: SdCppUpscalerEntry[];
  availRamMb?: number;
  totalRamMb?: number;
  serverReused?: boolean;
  activeBackendLabel?: string;
  isNativeLoopback?: boolean;
  outputFormat?: 'png' | 'jpeg' | 'webp';
  outputCompression?: number;
}): Record<string, unknown> {
  const {
    settings,
    params,
    usedSeed,
    selectedModel,
    resolvedLoras,
    availableLoras,
    availableUpscalers,
    availRamMb,
    totalRamMb,
    serverReused,
    activeBackendLabel,
    isNativeLoopback,
    outputFormat,
    outputCompression,
  } = options;
  const sdStudio = resolveSdStudioSettings(settings.sdStudio);
  const showPreview = sdStudio.showDiffusionProcess ?? true;

  const rawPrompt = settings.imgPromptPrefix?.trim()
    ? combineImagePrompt(settings.imgPromptPrefix.trim(), params.prompt)
    : params.prompt.trim();
  const inlineMerge = mergeInlinePromptLorasIntoResolved({
    prompt: rawPrompt,
    resolvedLoras,
    availableLoras: availableLoras || [],
  });
  const basePrompt = sanitizeSdCppPromptAttention(inlineMerge.cleanedPrompt);
  const effectiveResolvedLoras = inlineMerge.mergedLoras;
  const negPrompt = sanitizeSdCppPromptAttention(
    (params.negativePrompt ?? settings.imgNegativePrompt).trim()
  );
  const { width, height } = alignSdDimensions(settings.imgWidth, settings.imgHeight, selectedModel);
  const steps = Math.max(1, Math.min(1000, Math.round(settings.imgSteps || 20)));

  const sampleMethod = normalizeSdCppSampler(settings.imgSampler);
  const scheduler = normalizeSdCppScheduler(settings.imgScheduler);
  const adv = sdStudio.advancedSampling;
  const slg = sdStudio.slg;

  const guidance: Record<string, unknown> = {
    txt_cfg: Number.isFinite(settings.imgCfgScale) ? settings.imgCfgScale : 7.0,
  };
  if (typeof adv.imageCfgScale === 'number' && Number.isFinite(adv.imageCfgScale)) {
    guidance.img_cfg = adv.imageCfgScale;
  }
  if (typeof settings.imgDistilledCfg === 'number' && Number.isFinite(settings.imgDistilledCfg)) {
    guidance.distilled_guidance = settings.imgDistilledCfg;
  }
  if (typeof slg.scale === 'number' && Number.isFinite(slg.scale) && slg.scale > 0) {
    const slgObj: Record<string, unknown> = { scale: slg.scale };
    const skipLayers = parseSkipLayersList(slg.skipLayers);
    if (skipLayers) slgObj.layers = skipLayers;
    if (typeof slg.layerStart === 'number' && Number.isFinite(slg.layerStart)) {
      slgObj.layer_start = slg.layerStart;
    }
    if (typeof slg.layerEnd === 'number' && Number.isFinite(slg.layerEnd)) {
      slgObj.layer_end = slg.layerEnd;
    }
    guidance.slg = slgObj;
  }

  const sampleParams: Record<string, unknown> = {
    sample_steps: steps,
    guidance,
  };
  if (sampleMethod) sampleParams.sample_method = sampleMethod;
  if (scheduler) sampleParams.scheduler = scheduler;
  if (typeof adv.eta === 'number' && Number.isFinite(adv.eta)) {
    sampleParams.eta = adv.eta;
  }
  if (typeof adv.timestepShift === 'number' && Number.isFinite(adv.timestepShift)) {
    sampleParams.shifted_timestep = Math.round(adv.timestepShift);
  }
  const familyModelHint = selectedModel
    ? selectedModel
    : settings.sdModelName
      ? { name: settings.sdModelName }
      : null;
  const detectedFamily = familyModelHint ? detectSdModelFamily(familyModelHint) : undefined;
  if (typeof adv.flowShift === 'number' && Number.isFinite(adv.flowShift)) {
    sampleParams.flow_shift = adv.flowShift;
  } else if (adv.autoFlowShift === true && isFlowMatchingDitFamily(detectedFamily)) {
    sampleParams.flow_shift = computeAdaptiveDitFlowShift(width, height, detectedFamily);
  }
  const explicitCustomSigmas = parseCustomSigmasList(adv.customSigmas);
  const effectiveCustomSigmas =
    explicitCustomSigmas ||
    (!adv.customSigmas?.trim() &&
    steps === 8 &&
    isQwenImage21TurboModel(selectedModel, settings.sdModelName)
      ? [...QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS]
      : undefined);
  if (effectiveCustomSigmas) {
    sampleParams.custom_sigmas = effectiveCustomSigmas;
  }

  const hr = sdStudio.hiresFix;
  const hiresActive = hr?.enabled === 'on';
  const hasTae = Boolean(selectedModel?.taePath?.trim());
  const effectivePreview = !showPreview
    ? 'none'
    : isNativeLoopback && hiresActive
      ? hasTae
        ? 'tae'
        : 'none'
      : hasTae
        ? 'tae'
        : 'proj';
  const effectivePreviewInterval =
    isNativeLoopback && hiresActive && hasTae
      ? Math.max(4, steps)
      : resolveSdCppPreviewInterval(settings.sdStudio?.previewStride, steps, isNativeLoopback);

  const outputOptions = resolveSdCppOutputOptions(outputFormat, outputCompression);
  const payload: Record<string, unknown> = {
    prompt: basePrompt,
    negative_prompt: negPrompt,
    width,
    height,
    seed: usedSeed,
    batch_count: Math.max(1, Math.min(8, Math.round(params.batchCount ?? 1))),
    embed_image_metadata: true,
    ...outputOptions,
    preview: effectivePreview,
    preview_interval: effectivePreviewInterval,
    sample_params: sampleParams,
  };

  if (
    typeof sdStudio.generationOptions.clipSkip === 'number' &&
    Number.isFinite(sdStudio.generationOptions.clipSkip) &&
    sdStudio.generationOptions.clipSkip >= 1
  ) {
    payload.clip_skip = Math.round(sdStudio.generationOptions.clipSkip);
  }

  if (effectiveResolvedLoras.length > 0) {
    payload.lora = [...effectiveResolvedLoras].sort((a, b) => a.path.localeCompare(b.path));
  }

  // Adaptive RAM-aware VAE tiling:
  // - In default/auto mode, decode <= 1024x1024 (1,048,576 px) in a single fast untiled pass whenever
  //   free RAM is >= 4.0 GiB (or >= 2.5 GiB while the resident server is already loaded).
  // - For > 1024x1024 or explicit "on", scale tile size by free RAM (>= 5.0 GiB -> 1024, >= 3.8 GiB -> 768,
  //   overlap 0.125) and keep compact 544/512 tiles only on low-memory tiers.
  const vt = sdStudio.vaeTiling;
  const modelVaePref = selectedModel?.vaeTilingDefault;
  const effectiveVaeMode =
    vt.enabled !== 'default'
      ? vt.enabled
      : modelVaePref === 'on' || modelVaePref === 'off'
        ? modelVaePref
        : 'default';
  const hrScale =
    typeof hr?.scale === 'number' && Number.isFinite(hr.scale) && hr.scale > 0 ? hr.scale : 1.5;
  const effOutW = hiresActive
    ? typeof hr.width === 'number' && Number.isFinite(hr.width) && hr.width > 0
      ? Math.round(hr.width)
      : Math.round(width * hrScale)
    : width;
  const effOutH = hiresActive
    ? typeof hr.height === 'number' && Number.isFinite(hr.height) && hr.height > 0
      ? Math.round(hr.height)
      : Math.round(height * hrScale)
    : height;
  const pixels = Math.max(width * height, effOutW * effOutH);
  const isImg2Img = Boolean(params.initImageDataUrl);
  const isHexagonVae = Boolean(
    activeBackendLabel && /hexagon|htp/i.test(activeBackendLabel) && !/vae:cpu/i.test(activeBackendLabel)
  );
  const knownAvailRamMb = typeof availRamMb === 'number' && availRamMb > 0 ? availRamMb : 0;
  const hasHighRam = knownAvailRamMb >= 5120 || (Boolean(serverReused) && knownAvailRamMb >= 3584);
  const hasFourGiBRam = knownAvailRamMb >= 4096 || (Boolean(serverReused) && knownAvailRamMb >= 2560);
  const hasMidRam = knownAvailRamMb >= 3891 || (Boolean(serverReused) && knownAvailRamMb >= 2048);
  const hasBasicRoomyRam =
    knownAvailRamMb === 0 || knownAvailRamMb >= 3072 || (Boolean(serverReused) && knownAvailRamMb >= 1536);
  const autoTileAbovePixels = hasFourGiBRam
    ? 1024 * 1024
    : !hasBasicRoomyRam
      ? 512 * 512
      : !isHexagonVae && isImg2Img
        ? 640 * 640
        : 768 * 768;
  const isDitModel = selectedModel?.kind === 'dit';
  const longEdge = Math.max(width, height, effOutW, effOutH);
  const autoLongEdgeThreshold = !isDitModel && hasFourGiBRam ? 1536 : 1152;
  const vaeTilingEnabled =
    effectiveVaeMode === 'on'
      ? true
      : effectiveVaeMode === 'off'
        ? false
        : pixels > autoTileAbovePixels || longEdge >= autoLongEdgeThreshold;
  const vaeTilingParams: Record<string, unknown> = {
    enabled: vaeTilingEnabled,
  };
  const hasCustomTileX =
    typeof vt.tileSizeX === 'number' && Number.isFinite(vt.tileSizeX) && vt.tileSizeX > 0;
  const hasCustomTileY =
    typeof vt.tileSizeY === 'number' && Number.isFinite(vt.tileSizeY) && vt.tileSizeY > 0;
  const hasCustomRelX =
    typeof vt.relSizeX === 'number' && Number.isFinite(vt.relSizeX) && vt.relSizeX > 0;
  const hasCustomRelY =
    typeof vt.relSizeY === 'number' && Number.isFinite(vt.relSizeY) && vt.relSizeY > 0;
  const pickAxisTileSize = (axisPx: number): number => {
    if (hasHighRam) return Math.max(256, Math.min(1024, axisPx));
    if (hasMidRam) return Math.max(256, Math.min(768, axisPx));
    if (hasBasicRoomyRam) return Math.max(256, Math.min(544, axisPx));
    return 512;
  };
  if (vaeTilingEnabled) {
    if (hasCustomTileX) {
      vaeTilingParams.tile_size_w = Math.round(vt.tileSizeX!);
    } else if (!hasCustomRelX) {
      vaeTilingParams.tile_size_w = pickAxisTileSize(Math.max(width, effOutW));
    }
    if (hasCustomTileY) {
      vaeTilingParams.tile_size_h = Math.round(vt.tileSizeY!);
    } else if (!hasCustomRelY) {
      vaeTilingParams.tile_size_h = pickAxisTileSize(Math.max(height, effOutH));
    }
    if (typeof vt.targetOverlap === 'number' && Number.isFinite(vt.targetOverlap) && vt.targetOverlap > 0) {
      vaeTilingParams.target_overlap = vt.targetOverlap;
    } else if (hasMidRam) {
      vaeTilingParams.target_overlap = 0.125;
    } else {
      vaeTilingParams.target_overlap = isHexagonVae ? 0.25 : 0.125;
    }
    if (hasCustomRelX) {
      vaeTilingParams.rel_size_w = vt.relSizeX;
    }
    if (hasCustomRelY) {
      vaeTilingParams.rel_size_h = vt.relSizeY;
    }
  }
  payload.vae_tiling_params = vaeTilingParams;

  // Hires fix (strict upstream keys: sd-server common.cpp requires pure model stem without path or extension)
  if (hiresActive) {
    const hiresObj: Record<string, unknown> = { enabled: true };
    const rawMode = (hr.upscaler || '').trim();
    const rawModel = (hr.upscalerModel || '').trim();
    const explicitRawUpscaler = settings.sdStudio?.hiresFix?.upscaler;
    const upscalerOmitted =
      explicitRawUpscaler === undefined ||
      explicitRawUpscaler === null ||
      (typeof explicitRawUpscaler === 'string' && explicitRawUpscaler.trim() === '');
    hiresObj.upscaler = resolveSafeSdCppHiresUpscaler({
      rawMode,
      rawModel,
      upscalerOmitted,
      availableUpscalers,
    });
    if (typeof hr.scale === 'number' && Number.isFinite(hr.scale) && hr.scale > 0) {
      hiresObj.scale = hr.scale;
    }
    if (typeof hr.width === 'number' && Number.isFinite(hr.width) && hr.width > 0) {
      hiresObj.target_width = Math.round(hr.width);
    }
    if (typeof hr.height === 'number' && Number.isFinite(hr.height) && hr.height > 0) {
      hiresObj.target_height = Math.round(hr.height);
    }
    if (typeof hr.steps === 'number' && Number.isFinite(hr.steps) && hr.steps > 0) {
      hiresObj.steps = Math.round(hr.steps);
    }
    if (typeof hr.denoisingStrength === 'number' && Number.isFinite(hr.denoisingStrength)) {
      hiresObj.denoising_strength = hr.denoisingStrength;
    }
    if (typeof hr.tileSize === 'number' && Number.isFinite(hr.tileSize) && hr.tileSize > 0) {
      hiresObj.upscale_tile_size = Math.round(hr.tileSize);
    }
    const hrSigmas = parseCustomSigmasList(hr.customSigmas);
    if (hrSigmas) hiresObj.custom_sigmas = hrSigmas;
    payload.hires = hiresObj;
  }

  // Step cache (strict upstream keys, normalized mode, cache_option, and low-step guard)
  const sc = sdStudio.stepCache;
  const resolvedCache = resolveEffectiveSdStepCache(sc, steps);
  if (
    resolvedCache &&
    SDCPP_SUPPORTED_CACHE_MODES.has(normalizeSdStepCacheMode(resolvedCache.cacheMode))
  ) {
    payload.cache_mode = resolvedCache.cacheMode;
    if (resolvedCache.cacheOption) payload.cache_option = resolvedCache.cacheOption;
    if (resolvedCache.scmMask) payload.scm_mask = resolvedCache.scmMask;
    if (typeof resolvedCache.scmPolicyDynamic === 'boolean') {
      payload.scm_policy_dynamic = resolvedCache.scmPolicyDynamic;
    }
  }

  // Image inputs (img2img / ControlNet / IP-Adapter)
  if (params.initImageDataUrl) {
    payload.init_image = stripDataUrlPrefix(params.initImageDataUrl);
    payload.strength = Math.max(0, Math.min(1, settings.imgDenoisingStrength ?? 0.75));
  }
  if (params.sdControlNetImageDataUrl) {
    payload.control_image = stripDataUrlPrefix(params.sdControlNetImageDataUrl);
    if (typeof sdStudio.controlNet.strength === 'number' && Number.isFinite(sdStudio.controlNet.strength)) {
      payload.control_strength = sdStudio.controlNet.strength;
    }
  }
  if (params.sdIpAdapterImageDataUrl) {
    payload.ip_adapter_image = stripDataUrlPrefix(params.sdIpAdapterImageDataUrl);
    if (
      typeof sdStudio.controlNet.ipAdapterScale === 'number' &&
      Number.isFinite(sdStudio.controlNet.ipAdapterScale)
    ) {
      payload.ip_adapter_strength = sdStudio.controlNet.ipAdapterScale;
    }
  }

  return payload;
}

function formatSdCppStagePhase(
  stage: string,
  detail: string,
  completed: number | null | undefined,
  total: number | null | undefined
): string {
  const hasCount = typeof completed === 'number' && typeof total === 'number' && total > 0;
  const countSuffix = hasCount ? ` (${completed}/${total})` : '';
  switch (stage) {
    case 'queued':
      return 'SD 작업 대기열 대기 중...';
    case 'waiting':
      return 'SD 실행 잠금 대기 중...';
    case 'loading':
      return hasCount
        ? `SD 모델 텐서 로딩 중${countSuffix}...`
        : 'SD 모델 가중치 로딩 중...';
    case 'preparing':
      return hasCount
        ? `SD 모델 가중치 준비 중${countSuffix}...`
        : 'SD 모델 가중치 준비 중...';
    case 'executing':
      return 'SD 연산 그래프 실행 준비 중...';
    case 'conditioning':
      return detail === 'negative_prompt'
        ? `TE 인코딩 중 · 부정 프롬프트${countSuffix}...`
        : detail === 'image_condition'
          ? `TE 인코딩 중 · 참조 이미지 조건${countSuffix}...`
          : `TE 인코딩 중 · 텍스트 인코더${countSuffix}...`;
    case 'sampling': {
      const stagePrefix = detail === 'high_noise' ? 'DiT High-Noise 샘플링' : 'DiT 샘플링';
      if (hasCount) {
        return `${stagePrefix} 중 (${completed}/${total})`;
      }
      return `${stagePrefix} 중...`;
    }
    case 'tiling':
      return hasCount
        ? `VAE 디코딩 중 · 타일 ${completed}/${total}...`
        : 'VAE 디코딩 중 · 타일 처리...';
    case 'vae_encode':
      return `VAE 이미지 인코딩 중${countSuffix}...`;
    case 'vae_decode':
      return hasCount
        ? `VAE 디코딩 중${countSuffix}...`
        : 'VAE 디코딩 중 · 이미지 복원...';
    case 'upscaling':
      return `업스케일링 처리 중${countSuffix}...`;
    case 'encoding':
      return 'VAE 디코딩 완료 · PNG 인코딩 중...';
    default:
      return 'SD 이미지 생성 중...';
  }
}

let activeNativeSdCppJob: {
  rootBase: string;
  jobId: string;
  token: string;
} | null = null;

async function cancelNativeSdCppJobWithRetry(
  rootBase: string,
  jobId: string,
  token: string,
  extraHeaders: Record<string, string> = {}
): Promise<void> {
  const sendCancel = () =>
    resolveRemoteOrJsonCall({
      targetUrl: `${rootBase}/sdcpp/v1/jobs/${jobId}/cancel`,
      method: 'POST',
      token,
      extraHeaders,
      payload: {},
      timeoutMs: 4000,
    });
  try {
    await sendCancel();
  } catch (err) {
    const errStatus = getErrorHttpStatus(err);
    const msg = err instanceof Error ? err.message : String(err);
    // routes_sdcpp.cpp returns 409 if a queued job transitioned to generating right before cancel; retry once to set cancel_requested
    if (errStatus === 409 || /409|다른 작업을 처리 중/.test(msg)) {
      await new Promise((r) => setTimeout(r, 140));
      await sendCancel().catch(() => {});
    }
  }
}

export const NATIVE_SD_BASE_POLL_INTERVAL_MS = 260;
export const NATIVE_SD_FINAL_POLL_INTERVAL_MS = 150;

export function resolveNativeSdPollIntervalMs(options: {
  percent: number;
  hasEnteredSampling: boolean;
  isPostSamplingStage: boolean;
  idleForwardMs: number;
  stage?: string;
}): number {
  const stageLower = (options.stage || '').toLowerCase();
  const isFinalPhase =
    options.isPostSamplingStage ||
    options.percent >= 85 ||
    stageLower === 'vae_decode' ||
    stageLower === 'tiling' ||
    stageLower === 'upscaling' ||
    stageLower === 'encoding' ||
    stageLower === 'postprocess' ||
    stageLower === 'decode';
  if (isFinalPhase) {
    return NATIVE_SD_FINAL_POLL_INTERVAL_MS;
  }
  if (options.hasEnteredSampling) {
    return NATIVE_SD_BASE_POLL_INTERVAL_MS;
  }
  if (options.idleForwardMs >= 2500) {
    return 600;
  }
  return NATIVE_SD_BASE_POLL_INTERVAL_MS;
}

export function resolveResidualDrainDelayMs(attempt: number): number {
  if (attempt <= 0) return 100;
  if (attempt === 1) return 150;
  return 250;
}

interface CachedNativeSdReadyState {
  adapterRef: unknown;
  rootBase: string;
  updatedAt: number;
  timingCycleId: number;
  status: SdServerRuntimeStatus;
}

const NATIVE_SD_READY_CACHE_TTL_MS = 60_000;
let cachedNativeSdReadyState: CachedNativeSdReadyState | null = null;

export function invalidateNativeSdReadyCache(): void {
  cachedNativeSdReadyState = null;
}

function updateCachedNativeSdReadyState(
  rootBase: string,
  status: SdServerRuntimeStatus | null | undefined
): void {
  if (!status) return;
  if (!status.running) {
    invalidateNativeSdReadyCache();
    return;
  }
  const adapterRef = getImageHubAdapters().native.KoraOnDevice;
  const prevCycleId =
    cachedNativeSdReadyState &&
    cachedNativeSdReadyState.adapterRef === adapterRef &&
    cachedNativeSdReadyState.rootBase === rootBase
      ? cachedNativeSdReadyState.timingCycleId
      : -1;
  const nextCycleId =
    typeof status.timingCycleId === 'number' ? status.timingCycleId : prevCycleId;
  if (nextCycleId < 0) return;
  cachedNativeSdReadyState = {
    adapterRef,
    rootBase,
    updatedAt: Date.now(),
    timingCycleId: nextCycleId,
    status: {
      ...status,
      timingCycleId: nextCycleId,
    },
  };
}

async function drainResidualNativeSdCppJob(
  rootBase: string,
  token: string,
  extraHeaders: Record<string, string>,
  signal?: AbortSignal
): Promise<boolean> {
  const residual = activeNativeSdCppJob;
  if (!residual || residual.rootBase !== rootBase || !residual.jobId) return false;
  const effToken = token || residual.token;
  await cancelNativeSdCppJobWithRetry(rootBase, residual.jobId, effToken, extraHeaders);
  const MAX_DRAIN_ATTEMPTS = 7;
  for (let i = 0; i < MAX_DRAIN_ATTEMPTS; i += 1) {
    if (signal?.aborted) break;
    try {
      const check = await resolveRemoteOrJsonCall({
        targetUrl: `${rootBase}/sdcpp/v1/jobs/${residual.jobId}`,
        method: 'GET',
        token: effToken,
        extraHeaders,
        noCache: true,
        timeoutMs: 2500,
        signal,
      });
      const st = ((check.data as { status?: string } | undefined)?.status || '').toLowerCase();
      if (st === 'completed' || st === 'cancelled' || st === 'failed') {
        break;
      }
    } catch {
      break;
    }
    if (i < MAX_DRAIN_ATTEMPTS - 1) {
      await new Promise((r) => setTimeout(r, resolveResidualDrainDelayMs(i)));
    }
  }
  if (activeNativeSdCppJob?.jobId === residual.jobId) {
    activeNativeSdCppJob = null;
  }
  return true;
}

function formatSdStageTimingSummary(options: {
  prepMs: number;
  serverReused?: boolean;
  teMs: number;
  ditMs: number;
  steps: number;
  vaeMs: number;
}): string {
  const prepSec = Math.max(0, options.prepMs) / 1000;
  const teSec = Math.max(0, options.teMs) / 1000;
  const ditSec = Math.max(0, options.ditMs) / 1000;
  const vaeSec = Math.max(0, options.vaeMs) / 1000;
  return `준비/로드 ${prepSec.toFixed(1)}s · TE 인코딩 ${teSec.toFixed(1)}s · DiT 샘플링 ${ditSec.toFixed(1)}s · VAE 디코딩 ${vaeSec.toFixed(1)}s`;
}

async function generateViaNativeSdCpp(options: {
  rootBase: string;
  settings: EngineSettings;
  params: GenerateImageParams;
  token: string;
  extraHeaders?: Record<string, string>;
  capabilities: Record<string, unknown>;
  isNativeLoopback: boolean;
  initialBackendLabel?: string;
  initialFallbackReason?: string;
  initialDiagSummary?: string;
  availRamMb?: number;
  totalRamMb?: number;
  prepMs?: number;
  serverReused?: boolean;
}): Promise<GenerateImageResult> {
  const {
    rootBase,
    settings,
    params,
    token,
    extraHeaders = {},
    capabilities,
    isNativeLoopback,
    initialBackendLabel,
    initialFallbackReason,
    initialDiagSummary,
    availRamMb,
    totalRamMb,
    prepMs = 0,
    serverReused = false,
  } = options;

  const fnEnterWallMs = Date.now();
  const selectedModel = getSelectedSdModelConfig(settings);
  const sdStudio = resolveSdStudioSettings(settings.sdStudio);
  const showPreview = sdStudio.showDiffusionProcess ?? true;
  const previewModeLabel = showPreview ? (selectedModel?.taePath?.trim() ? 'tae' : 'proj') : 'none';
  const stepsForPreview = Math.max(1, Math.min(1000, Math.round(settings.imgSteps || 20)));
  const previewIntervalVal = resolveSdCppPreviewInterval(
    settings.sdStudio?.previewStride,
    stepsForPreview,
    isNativeLoopback
  );
  const previewDiagTag = showPreview ? `${previewModeLabel}(${previewIntervalVal}s)` : 'none';
  const formatDiagWithPreview = (raw?: string): string | undefined => {
    const clean = (raw || '').trim();
    if (!clean) return undefined;
    if (clean.includes('preview=')) return clean;
    return `${clean} | preview=${previewDiagTag}`;
  };
  const usedSeed = resolveSeed(settings.imgSeed);

  const activeLoras = getEffectiveActiveSdLoras(settings).filter(
    (l) => l.enabled !== false && Number.isFinite(l.weight) && l.weight !== 0
  );
  const availableLoras = collectSdCppAvailableLoras(capabilities);
  const availableUpscalers = extractSdCppUpscalers(capabilities);
  const resolvedLoras =
    activeLoras.length > 0
      ? await buildSdCppLoraPayloadList(rootBase, activeLoras, token, extraHeaders, capabilities)
      : [];

  const [resolvedInitImg, resolvedControlImg, resolvedIpImg] = await Promise.all([
    params.initImageDataUrl
      ? resolveImageSourceToBase64(params.initImageDataUrl)
      : Promise.resolve(undefined),
    params.sdControlNetImageDataUrl
      ? resolveImageSourceToBase64(params.sdControlNetImageDataUrl)
      : Promise.resolve(undefined),
    params.sdIpAdapterImageDataUrl
      ? resolveImageSourceToBase64(params.sdIpAdapterImageDataUrl)
      : Promise.resolve(undefined),
  ]);

  const payload = buildSdCppImgGenPayload({
    settings,
    params: {
      ...params,
      ...(resolvedInitImg ? { initImageDataUrl: resolvedInitImg } : {}),
      ...(resolvedControlImg ? { sdControlNetImageDataUrl: resolvedControlImg } : {}),
      ...(resolvedIpImg ? { sdIpAdapterImageDataUrl: resolvedIpImg } : {}),
    },
    usedSeed,
    selectedModel,
    resolvedLoras,
    availableLoras,
    availableUpscalers,
    availRamMb,
    totalRamMb,
    serverReused,
    activeBackendLabel: initialBackendLabel,
    isNativeLoopback,
  });

  const hadResidualJob = await drainResidualNativeSdCppJob(
    rootBase,
    token,
    extraHeaders,
    params.signal
  );

  const currentAdapterRef = getImageHubAdapters().native.KoraOnDevice;
  const canReusePreSubmitStatus =
    isNativeLoopback &&
    !hadResidualJob &&
    cachedNativeSdReadyState !== null &&
    cachedNativeSdReadyState.adapterRef === currentAdapterRef &&
    cachedNativeSdReadyState.rootBase === rootBase &&
    cachedNativeSdReadyState.status.running &&
    cachedNativeSdReadyState.timingCycleId >= 0 &&
    Date.now() - cachedNativeSdReadyState.updatedAt < NATIVE_SD_READY_CACHE_TTL_MS;
  const preSubmitStatus = !isNativeLoopback
    ? null
    : canReusePreSubmitStatus
      ? cachedNativeSdReadyState!.status
      : await KoraOnDevice.getSdServerStatus({ light: true }).catch(() => null);
  if (isNativeLoopback && !canReusePreSubmitStatus && preSubmitStatus) {
    updateCachedNativeSdReadyState(rootBase, preSubmitStatus);
  }
  const preSubmitCycleId =
    typeof preSubmitStatus?.timingCycleId === 'number' ? preSubmitStatus.timingCycleId : -1;

  params.onProgress?.({
    phase: '내장 SD 서버에 생성 작업 등록 중...',
    accelerator: initialBackendLabel,
    fallbackReason: initialFallbackReason,
    diagSummary: formatDiagWithPreview(initialDiagSummary),
  });

  let submitRes: Awaited<ReturnType<typeof resolveRemoteOrJsonCall>>;
  try {
    submitRes = await resolveRemoteOrJsonCall({
      targetUrl: `${rootBase}/sdcpp/v1/img_gen`,
      method: 'POST',
      token,
      extraHeaders,
      payload,
      timeoutMs: 60000,
      signal: params.signal,
    });
  } catch (submitErr) {
    const submitStatus = getErrorHttpStatus(submitErr);
    const submitMsg = submitErr instanceof Error ? submitErr.message : String(submitErr);
    if (
      !params.signal?.aborted &&
      (submitStatus === 409 ||
        submitStatus === 429 ||
        /(?:409|429|busy|queue is full|다른 작업을 처리 중|요청이 너무 많)/i.test(submitMsg))
    ) {
      await drainResidualNativeSdCppJob(rootBase, token, extraHeaders, params.signal);
      await new Promise((r) => setTimeout(r, NATIVE_SD_BASE_POLL_INTERVAL_MS));
      submitRes = await resolveRemoteOrJsonCall({
        targetUrl: `${rootBase}/sdcpp/v1/img_gen`,
        method: 'POST',
        token,
        extraHeaders,
        payload,
        timeoutMs: 60000,
        signal: params.signal,
      });
    } else {
      throw submitErr;
    }
  }

  const submitData = submitRes.data as { id?: string; poll_url?: string } | undefined;
  const jobId = typeof submitData?.id === 'string' ? submitData.id.trim() : '';
  if (!jobId) {
    throw new Error('내장 SD 서버(/sdcpp/v1/img_gen)에서 작업 ID를 반환하지 않았습니다.');
  }
  activeNativeSdCppJob = { rootBase, jobId, token };

  let cancelSent = false;
  let abortListenerAttached = false;
  const onAbortJob = () => {
    if (cancelSent) return;
    cancelSent = true;
    void cancelNativeSdCppJobWithRetry(rootBase, jobId, token, extraHeaders);
  };

  try {
    const pollUrl = submitData?.poll_url?.startsWith('http')
      ? submitData.poll_url
      : `${rootBase}${submitData?.poll_url || `/sdcpp/v1/jobs/${jobId}`}`;

    if (params.signal) {
      if (params.signal.aborted) {
        onAbortJob();
        throw createAbortError();
      }
      params.signal.addEventListener('abort', onAbortJob, { once: true });
      abortListenerAttached = true;
    }

    let lastPreviewDataUrl: string | undefined;
    let lastPreviewStepKey = '';
    let lastProgressSignature = '';
    let cachedNativeStatus: Awaited<ReturnType<typeof KoraOnDevice.getSdServerStatus>> | null = preSubmitStatus;
    let lastPollHttpStatus: number | undefined;
    let pollTick = 0;
    let consecutiveHttpErrors = 0;
    const POLL_INTERVAL_MS = NATIVE_SD_BASE_POLL_INTERVAL_MS;
    const expectedSamplingSteps = Math.max(1, Math.round(settings.imgSteps || 20));
    let lastSamplingStep = 0;
    let lastSamplingTotal = expectedSamplingSteps;
    let hasEnteredSampling = false;
    const jobWallStartMs = Date.now();
    const basePrepMs = prepMs + Math.max(0, jobWallStartMs - fnEnterWallMs);
    let lastForwardProgressMs = jobWallStartMs;
    let lastProgressKey = '';
    let consecutiveNativeErrorTicks = 0;
    let prepDoneWallMs = 0;
    let teStartWallMs = 0;
    const OPENCL_KERNEL_LOAD_TIMEOUT_MS = 75_000;
    const PREPARE_STALL_TIMEOUT_MS = 180_000;
    const isHexagonBackend = /hexagon|htp/i.test(initialBackendLabel || '');
    const activeLoraCount = activeLoras.length;
    const baseW = Math.round(settings.imgWidth || 1024);
    const baseH = Math.round(settings.imgHeight || 1024);
    const hrCfg = sdStudio.hiresFix;
    const hrEnabled = hrCfg?.enabled === 'on';
    const hrScaleForArea =
      typeof hrCfg?.scale === 'number' && Number.isFinite(hrCfg.scale) && hrCfg.scale > 0
        ? hrCfg.scale
        : 1.5;
    const effAreaW = hrEnabled
      ? typeof hrCfg.width === 'number' && Number.isFinite(hrCfg.width) && hrCfg.width > 0
        ? Math.round(hrCfg.width)
        : Math.round(baseW * hrScaleForArea)
      : baseW;
    const effAreaH = hrEnabled
      ? typeof hrCfg.height === 'number' && Number.isFinite(hrCfg.height) && hrCfg.height > 0
        ? Math.round(hrCfg.height)
        : Math.round(baseH * hrScaleForArea)
      : baseH;
    const pixelArea = Math.max(1, baseW * baseH, effAreaW * effAreaH);
    const isHeavySdWorkload = activeLoraCount >= 2 || pixelArea > 1_048_576;
    const effectivePrepStallMs = isHexagonBackend
      ? (isHeavySdWorkload ? 360_000 : 240_000)
      : (isHeavySdWorkload ? 240_000 : PREPARE_STALL_TIMEOUT_MS);
    let samplingStartWallMs = 0;
    let lastSamplingStepWallMs = 0;
    let postSamplingStartWallMs = 0;
    let polledTeMs = 0;
    let polledDitMs = 0;
    let polledVaeMs = 0;
    let maxReportedPercent = 0;

    while (true) {
      if (params.signal?.aborted) {
        onAbortJob();
        throw createAbortError();
      }

      const useNativeBackgroundPoll =
        isNativeLoopback && typeof KoraOnDevice.pollSdJob === 'function';
      const shouldQueryNativeStatus =
        isNativeLoopback &&
        !useNativeBackgroundPoll &&
        (!hasEnteredSampling ||
          lastSamplingStep >= lastSamplingTotal ||
          pollTick === 0 ||
          pollTick % 2 === 0);
      pollTick += 1;

      const [jobOutcome, freshNativeStatus] = await Promise.all([
        (useNativeBackgroundPoll
          ? KoraOnDevice.pollSdJob({
              url: pollUrl,
              token,
              timeoutMs: 25000,
              saveCompletedToDisk: true,
              lastPreviewKey: lastPreviewStepKey || undefined,
            }).then((r) => ({ ok: true as const, data: r }))
          : resolveRemoteOrJsonCall({
              targetUrl: pollUrl,
              method: 'GET',
              token,
              extraHeaders,
              noCache: true,
              timeoutMs: 20000,
              signal: params.signal,
            }).then((r) => ({ ok: true as const, data: r.data }))
        ).catch((e) => ({ ok: false as const, err: e })),
        shouldQueryNativeStatus
          ? KoraOnDevice.getSdServerStatus().catch(() => null)
          : Promise.resolve(null),
      ]);
      if (freshNativeStatus) {
        cachedNativeStatus = freshNativeStatus;
      } else if (useNativeBackgroundPoll && jobOutcome.ok) {
        const piggyDiag = (jobOutcome.data as { nativeDiag?: Record<string, unknown> } | undefined)
          ?.nativeDiag;
        if (piggyDiag && typeof piggyDiag === 'object') {
          cachedNativeStatus = {
            ...(cachedNativeStatus || ({} as Record<string, unknown>)),
            recentLogs: '',
            logTail: '',
            ...piggyDiag,
          } as unknown as Awaited<ReturnType<typeof KoraOnDevice.getSdServerStatus>>;
        }
      }
      lastPollHttpStatus = (jobOutcome.ok
        ? (jobOutcome.data as { httpStatus?: number } | undefined)?.httpStatus
        : undefined) ?? lastPollHttpStatus;
      let nativeStatus: Awaited<ReturnType<typeof KoraOnDevice.getSdServerStatus>> | null = cachedNativeStatus;

      if (params.signal?.aborted) {
        onAbortJob();
        throw createAbortError();
      }

      if (!jobOutcome.ok && isNativeLoopback) {
        await new Promise((r) => setTimeout(r, 120));
        const postErrStatus = await KoraOnDevice.getSdServerStatus({ includeLogs: true }).catch(() => cachedNativeStatus);
        if (postErrStatus) {
          nativeStatus = postErrStatus;
          cachedNativeStatus = postErrStatus;
        }
      }

      const liveLogText = (nativeStatus?.recentLogs || nativeStatus?.lastLog || '').trim();

      if (nativeStatus && !nativeStatus.running) {
        invalidateNativeSdReadyCache();
        const baseReason =
          nativeStatus.crashReason ||
          `내장 sd-server 프로세스가 종료되었습니다 (exit ${nativeStatus.exitCode}).`;
        const reason =
          nativeStatus.exitCode !== undefined &&
          nativeStatus.exitCode >= 0 &&
          !baseReason.includes(`exit ${nativeStatus.exitCode}`) &&
          !baseReason.includes(`exit=${nativeStatus.exitCode}`)
            ? `${baseReason} (exit ${nativeStatus.exitCode})`
            : baseReason;
        const diag = formatDiagWithPreview(nativeStatus.diagSummary || initialDiagSummary);
        const rawLogs = (nativeStatus.logTail || nativeStatus.recentLogs || '').trim();
        const diagPrefix = diag && !rawLogs.includes('[KORA-SD]') ? `${diag}\n` : '';
        const tail = rawLogs ? `\n[네이티브 로그]\n${diagPrefix}${rawLogs}` : (diagPrefix ? `\n${diagPrefix}` : '');
        throw new Error(`${reason}${tail}`);
      }

      if (nativeStatus && nativeStatus.running && nativeStatus.stage === 'error' && nativeStatus.crashReason) {
        consecutiveNativeErrorTicks += 1;
        if (consecutiveNativeErrorTicks >= 2) {
          await cancelNativeSdCppJobWithRetry(rootBase, jobId, token, extraHeaders);
          const finalErrSt = await KoraOnDevice.getSdServerStatus().catch(() => nativeStatus);
          invalidateNativeSdReadyCache();
          await KoraOnDevice.stopSdServer().catch(() => {});
          const errReason = finalErrSt?.crashReason || nativeStatus.crashReason;
          const exitSuffix =
            finalErrSt && finalErrSt.exitCode >= 0 ? ` (exit ${finalErrSt.exitCode})` : '';
          const rawLogs = (finalErrSt?.logTail || finalErrSt?.recentLogs || liveLogText).trim();
          const diag = formatDiagWithPreview(
            finalErrSt?.diagSummary || nativeStatus.diagSummary || initialDiagSummary
          );
          const diagPrefix = diag && !rawLogs.includes('[KORA-SD]') ? `${diag}\n` : '';
          const tail = rawLogs ? `\n[네이티브 로그]\n${diagPrefix}${rawLogs}` : (diagPrefix ? `\n${diagPrefix}` : '');
          throw new Error(`${errReason}${exitSuffix}${tail}`);
        }
      } else {
        consecutiveNativeErrorTicks = 0;
      }

      if (!jobOutcome.ok) {
        const err = jobOutcome.err;
        if (err instanceof Error && err.name === 'AbortError') throw err;
        consecutiveHttpErrors += 1;
        const isPageHidden =
          typeof document !== 'undefined' && document.visibilityState === 'hidden';
        const nativeServerAlive = isNativeLoopback && Boolean(nativeStatus?.running);
        const maxConsecutiveHttpErrors = isNativeLoopback
          ? (isPageHidden ? 40 : nativeServerAlive ? 20 : 12)
          : 8;
        if (consecutiveHttpErrors >= maxConsecutiveHttpErrors) {
          const baseErrMsg = err instanceof Error ? err.message : String(err);
          if (isNativeLoopback) {
            const exitSuffix =
              nativeStatus?.exitCode !== undefined && nativeStatus.exitCode >= 0
                ? ` (exit ${nativeStatus.exitCode})`
                : '';
            const rawLogs = (nativeStatus?.logTail || nativeStatus?.recentLogs || liveLogText).trim();
            const tail = rawLogs ? `\n[네이티브 로그]\n${rawLogs}` : '';
            throw new Error(`${baseErrMsg}${exitSuffix}${tail}`);
          }
          throw err instanceof Error ? err : new Error(String(err));
        }
        const retryDelayMs = isPageHidden
          ? Math.min(2000, POLL_INTERVAL_MS * Math.min(4, consecutiveHttpErrors))
          : Math.min(1200, POLL_INTERVAL_MS * Math.min(3, consecutiveHttpErrors));
        await new Promise((r) => setTimeout(r, retryDelayMs));
        continue;
      }
      consecutiveHttpErrors = 0;

      const job = jobOutcome.data as {
        status?: string;
        savedToDisk?: boolean;
        filePath?: string;
        mimeType?: string;
        width?: number;
        height?: number;
        fileSize?: number;
        thumbnailDataUrl?: string;
        generationInfo?: string;
        flatDecodeDetected?: boolean;
        progress?: {
          stage?: string;
          detail?: string;
          unit?: string | null;
          completed?: number | null;
          total?: number | null;
          stage_elapsed_ms?: number;
          elapsed_ms?: number;
        };
        preview?: {
          pass?: number;
          step?: number;
          total_steps?: number;
          b64_json?: string;
        } | null;
        result?: {
          output_format?: string;
          images?: Array<{
            index?: number;
            b64_json?: string;
            generation_info?: string;
          }>;
        } | null;
        error?: {
          code?: string;
          message?: string;
        } | null;
      };

      const status = job?.status || '';
      if (status === 'completed') {
        if (activeNativeSdCppJob?.jobId === jobId) {
          activeNativeSdCppJob = null;
        }
        const savedOnDisk = Boolean(job?.savedToDisk && job?.filePath);
        const firstImgObj = job?.result?.images?.[0];
        const b64 = savedOnDisk ? '' : firstImgObj?.b64_json?.trim() || '';
        if (!savedOnDisk && !b64) {
          throw new Error('SD 생성이 완료되었지만 결과 이미지(b64_json)가 비어 있습니다.');
        }
        if (isNativeLoopback) {
          const hasCompletedTimingSummary = (
            st: Awaited<ReturnType<typeof KoraOnDevice.getSdServerStatus>> | null
          ): boolean =>
            typeof st?.timingCycleId === 'number' &&
            st.timingCycleId > preSubmitCycleId &&
            (st.timingCycleDone === true || Boolean(st.timingSummary?.trim()));

          if (!hasCompletedTimingSummary(nativeStatus)) {
            const immediateSt = await KoraOnDevice.getSdServerStatus({ light: true }).catch(
              () => cachedNativeStatus
            );
            if (immediateSt) {
              nativeStatus = immediateSt;
              cachedNativeStatus = immediateSt;
            }
            if (!hasCompletedTimingSummary(nativeStatus) && nativeStatus?.running !== false) {
              await new Promise((r) => setTimeout(r, 45));
              const retrySt = await KoraOnDevice.getSdServerStatus({ light: true }).catch(
                () => cachedNativeStatus
              );
              if (retrySt) {
                nativeStatus = retrySt;
                cachedNativeStatus = retrySt;
              }
            }
          }
          updateCachedNativeSdReadyState(rootBase, nativeStatus);
        }
        const nowWall = Date.now();
        const isFinalNativeCycle =
          isNativeLoopback &&
          typeof nativeStatus?.timingCycleId === 'number' &&
          nativeStatus.timingCycleId > preSubmitCycleId;
        const nativeThreeStage =
          (isFinalNativeCycle ? nativeStatus?.timingSummary?.trim() : '') || '';
        const finalNativeTeMs =
          isFinalNativeCycle && typeof nativeStatus?.stageTeMs === 'number'
            ? Math.max(0, nativeStatus.stageTeMs)
            : 0;
        const finalNativeDitMs =
          isFinalNativeCycle && typeof nativeStatus?.stageDitMs === 'number'
            ? Math.max(0, nativeStatus.stageDitMs)
            : 0;
        const finalNativeHiresMs =
          isFinalNativeCycle && typeof nativeStatus?.stageHiresMs === 'number'
            ? Math.max(0, nativeStatus.stageHiresMs)
            : 0;
        const finalNativeVaeMs =
          isFinalNativeCycle && typeof nativeStatus?.stageVaeMs === 'number'
            ? Math.max(0, nativeStatus.stageVaeMs)
            : 0;
        const finalNativeUpscaleMs =
          isFinalNativeCycle && typeof nativeStatus?.stageUpscaleMs === 'number'
            ? Math.max(0, nativeStatus.stageUpscaleMs)
            : 0;
        const nativeExecSumMs =
          finalNativeTeMs +
          finalNativeDitMs +
          finalNativeHiresMs +
          finalNativeVaeMs +
          finalNativeUpscaleMs;
        const totalJobWallMs = Math.max(0, nowWall - jobWallStartMs);
        const teAnchorWallMs =
          teStartWallMs > 0
            ? teStartWallMs
            : prepDoneWallMs > jobWallStartMs
              ? prepDoneWallMs
              : jobWallStartMs;
        const fallbackTeMs =
          finalNativeTeMs > 0
            ? finalNativeTeMs
            : polledTeMs > 0
              ? polledTeMs
              : samplingStartWallMs > teAnchorWallMs
                ? samplingStartWallMs - teAnchorWallMs
                : 0;
        const effectivePostSamplingWallMs =
          postSamplingStartWallMs > samplingStartWallMs
            ? postSamplingStartWallMs
            : lastSamplingStepWallMs > samplingStartWallMs
              ? lastSamplingStepWallMs
              : 0;
        const fallbackDitMs =
          finalNativeDitMs > 0
            ? finalNativeDitMs
            : polledDitMs > 0
              ? polledDitMs
              : samplingStartWallMs > 0
                ? (effectivePostSamplingWallMs > 0 ? effectivePostSamplingWallMs : nowWall) -
                  samplingStartWallMs
                : 0;
        const fallbackVaeMs =
          finalNativeVaeMs > 0
            ? finalNativeVaeMs
            : polledVaeMs > 0
              ? polledVaeMs
              : effectivePostSamplingWallMs > 0
                ? Math.max(100, nowWall - effectivePostSamplingWallMs)
                : 0;
        const jobPrepMs =
          nativeThreeStage && nativeExecSumMs > 0
            ? Math.max(0, totalJobWallMs - nativeExecSumMs)
            : prepDoneWallMs > jobWallStartMs
              ? prepDoneWallMs - jobWallStartMs
              : 0;
        const effectivePrepMs = basePrepMs + jobPrepMs;
        const prepLabel = `준비/로드 ${(Math.max(0, effectivePrepMs) / 1000).toFixed(1)}s`;
        const timingSummary = nativeThreeStage
          ? nativeThreeStage.startsWith('준비/로드')
            ? nativeThreeStage
            : `${prepLabel} · ${nativeThreeStage}`
          : formatSdStageTimingSummary({
              prepMs: effectivePrepMs,
              serverReused,
              teMs: fallbackTeMs,
              ditMs: fallbackDitMs,
              steps: lastSamplingTotal,
              vaeMs: fallbackVaeMs,
            });
        const baseDiag = formatDiagWithPreview(nativeStatus?.diagSummary || initialDiagSummary);
        const finalDiag =
          timingSummary && baseDiag && !baseDiag.includes('[KORA-SD-TIME]')
            ? `${baseDiag}\n[KORA-SD-TIME] ${timingSummary}`
            : baseDiag || (timingSummary ? `[KORA-SD-TIME] ${timingSummary}` : undefined);
        params.onProgress?.({
          step: lastSamplingTotal,
          totalSteps: lastSamplingTotal,
          percent: 100,
          phase: `생성 완료 · ${timingSummary}`,
          accelerator: nativeStatus?.backend || initialBackendLabel || undefined,
          fallbackReason: nativeStatus?.fallbackReason || initialFallbackReason || undefined,
          diagSummary: finalDiag,
          timingSummary,
          lastLog: nativeStatus?.lastLog,
          logTail: nativeStatus?.logTail,
        });
        let actualSeed = usedSeed;
        const rawGenInfo = job?.generationInfo || firstImgObj?.generation_info;
        if (typeof rawGenInfo === 'string' && rawGenInfo) {
          try {
            const parsedInfo = JSON.parse(rawGenInfo) as { seed?: number };
            if (typeof parsedInfo.seed === 'number') actualSeed = parsedInfo.seed;
          } catch {
            // Seed fallback
          }
        }
        if (savedOnDisk && job.filePath) {
          const fileUrl = Capacitor.convertFileSrc(job.filePath);
          return {
            dataUrl: fileUrl,
            nativePath: job.filePath,
            thumbnailDataUrl: job.thumbnailDataUrl || undefined,
            width: typeof job.width === 'number' && job.width > 0 ? job.width : undefined,
            height: typeof job.height === 'number' && job.height > 0 ? job.height : undefined,
            fileSize: typeof job.fileSize === 'number' && job.fileSize > 0 ? job.fileSize : undefined,
            mimeType: job.mimeType || 'image/png',
            seed: actualSeed,
            model: selectedModel?.name || settings.sdModelName.trim() || '온디바이스 이미지',
            backend: 'sd',
            timingSummary,
            ...(job.flatDecodeDetected ? { flatDecodeDetected: true } : {}),
          };
        }
        const mime = detectImageMimeFromBase64(b64);
        return {
          dataUrl: ensureDataUrl(b64, mime),
          seed: actualSeed,
          model: selectedModel?.name || settings.sdModelName.trim() || '온디바이스 이미지',
          backend: 'sd',
          timingSummary,
          ...(job.flatDecodeDetected ? { flatDecodeDetected: true } : {}),
        };
      }

      if (status === 'cancelled') {
        if (activeNativeSdCppJob?.jobId === jobId) {
          activeNativeSdCppJob = null;
        }
        invalidateNativeSdReadyCache();
        throw createAbortError();
      }

      if (status === 'failed') {
        if (activeNativeSdCppJob?.jobId === jobId) {
          activeNativeSdCppJob = null;
        }
        invalidateNativeSdReadyCache();
        if (isNativeLoopback) {
          const latestErrSt = await KoraOnDevice.getSdServerStatus().catch(() => cachedNativeStatus);
          if (latestErrSt) nativeStatus = latestErrSt;
        }
        const errMsg = job?.error?.message || 'SD 이미지 생성에 실패했습니다.';
        const exitSuffix =
          nativeStatus?.exitCode !== undefined &&
          nativeStatus.exitCode >= 0 &&
          !errMsg.includes(`exit ${nativeStatus.exitCode}`)
            ? ` (exit ${nativeStatus.exitCode})`
            : '';
        const rawLogs = (nativeStatus?.logTail || nativeStatus?.recentLogs || '').trim();
        const diag = formatDiagWithPreview(nativeStatus?.diagSummary || initialDiagSummary);
        const diagPrefix = diag && !rawLogs.includes('[KORA-SD]') ? `${diag}\n` : '';
        const logTail = rawLogs
          ? `\n[네이티브 로그]\n${diagPrefix}${rawLogs}`
          : (diagPrefix ? `\n${diagPrefix}` : '');
        throw new Error(`${errMsg}${exitSuffix}${logTail}`);
      }

      // Report live progress + preview + native telemetry.
      // IMPORTANT: Only treat completed/total as sampling steps when stage === 'sampling' and unit is steps (never tensors/tiles).
      const prog = job?.progress;
      const stage = prog?.stage || nativeStatus?.stage || 'queued';
      const detail = prog?.detail || '';
      const rawUnit = typeof prog?.unit === 'string' ? prog.unit.trim().toLowerCase() : '';
      const rawCompleted = typeof prog?.completed === 'number' ? prog.completed : undefined;
      const rawTotal =
        typeof prog?.total === 'number' && prog.total > 0 ? prog.total : undefined;

      const isCurrentNativeCycle =
        !isNativeLoopback ||
        (typeof nativeStatus?.timingCycleId === 'number' &&
          nativeStatus.timingCycleId > preSubmitCycleId);
      const nativeStageForJob = isCurrentNativeCycle
        ? (nativeStatus?.stage || '').toLowerCase()
        : '';
      const nativeTeMsForJob =
        isCurrentNativeCycle &&
        typeof nativeStatus?.stageTeMs === 'number' &&
        nativeStatus.stageTeMs > 0
          ? nativeStatus.stageTeMs
          : 0;
      const previewStep =
        typeof job?.preview?.step === 'number' && job.preview.step > 0
          ? Math.round(job.preview.step)
          : undefined;
      const previewTotal =
        typeof job?.preview?.total_steps === 'number' && job.preview.total_steps > 0
          ? Math.round(job.preview.total_steps)
          : undefined;
      const nativeLiveStep =
        isCurrentNativeCycle &&
        typeof nativeStatus?.liveStep === 'number' &&
        nativeStatus.liveStep > 0
          ? Math.round(nativeStatus.liveStep)
          : undefined;
      const nativeLiveTotal =
        isCurrentNativeCycle &&
        typeof nativeStatus?.liveTotalSteps === 'number' &&
        nativeStatus.liveTotalSteps > 0
          ? Math.round(nativeStatus.liveTotalSteps)
          : undefined;

      const progressKey = `${stage}|${rawCompleted ?? -1}|${rawTotal ?? -1}|${job?.preview?.pass ?? 0}:${job?.preview?.step ?? -1}|${nativeLiveStep ?? -1}|${nativeStatus?.lastLog || ''}`;
      if (progressKey !== lastProgressKey) {
        lastProgressKey = progressKey;
        lastForwardProgressMs = Date.now();
      }

      const isPreSamplingStage =
        !hasEnteredSampling &&
        (stage === 'queued' ||
          stage === 'waiting' ||
          stage === 'loading' ||
          stage === 'preparing' ||
          stage === 'executing' ||
          stage === 'conditioning');
      const hasJobEnteredConditioning =
        hasEnteredSampling ||
        stage === 'conditioning' ||
        stage === 'executing' ||
        nativeStageForJob === 'conditioning' ||
        nativeStageForJob === 'sampling' ||
        nativeStageForJob === 'vae_decode' ||
        nativeTeMsForJob > 0;
      const isPrepLoadingPhase =
        !hasJobEnteredConditioning &&
        (stage === 'queued' ||
          stage === 'waiting' ||
          stage === 'loading' ||
          stage === 'preparing');
      if (!isPrepLoadingPhase && prepDoneWallMs === 0) {
        prepDoneWallMs = Date.now();
      }
      if (hasJobEnteredConditioning && !hasEnteredSampling && teStartWallMs === 0) {
        teStartWallMs = prepDoneWallMs > 0 ? prepDoneWallMs : Date.now();
      }
      if (isPreSamplingStage) {
        const stalledMs = Date.now() - lastForwardProgressMs;
        const lowerTail = `${nativeStatus?.lastLog || ''}\n${nativeStatus?.logTail || ''}`.toLowerCase();
        const stuckLoadingOpenClKernels =
          (lowerTail.includes('loading opencl kernels') ||
            lowerTail.includes('[kora-ocl] loading opencl kernels')) &&
          !lowerTail.includes('kernels loaded successfully');
        const hitOpenClTimeout = stuckLoadingOpenClKernels && stalledMs >= OPENCL_KERNEL_LOAD_TIMEOUT_MS;
        const hitPrepTimeout = stalledMs >= effectivePrepStallMs;
        if (hitOpenClTimeout || hitPrepTimeout) {
          await cancelNativeSdCppJobWithRetry(rootBase, jobId, token, extraHeaders);
          const stalledSt = isNativeLoopback
            ? await KoraOnDevice.getSdServerStatus().catch(() => nativeStatus)
            : nativeStatus;
          if (isNativeLoopback) {
            invalidateNativeSdReadyCache();
            await KoraOnDevice.stopSdServer().catch(() => {});
          }
          const stalledSec = Math.round(stalledMs / 1000);
          const timeoutHeadline = hitOpenClTimeout
            ? `OpenCL 커널 컴파일/로딩 응답 없음 (${stalledSec}초 정지 · loading OpenCL kernels 단계 타임아웃)`
            : `SD 모델 가중치 준비 단계 무응답 타임아웃 (${stalledSec}초 정지)`;
          const exitSuffix =
            stalledSt && stalledSt.exitCode >= 0 ? ` (exit ${stalledSt.exitCode})` : '';
          const rawLogs = (stalledSt?.logTail || stalledSt?.recentLogs || liveLogText).trim();
          const diag = formatDiagWithPreview(stalledSt?.diagSummary || initialDiagSummary);
          const diagPrefix = diag && !rawLogs.includes('[KORA-SD]') ? `${diag}\n` : '';
          const tail = rawLogs ? `\n[네이티브 로그]\n${diagPrefix}${rawLogs}` : (diagPrefix ? `\n${diagPrefix}` : '');
          throw new Error(`${timeoutHeadline}${exitSuffix}${tail}`);
        }
      }

      const isExplicitSamplingProgress =
        stage === 'sampling' &&
        rawCompleted !== undefined &&
        (!rawUnit || rawUnit === 'steps' || rawUnit === 'step');
      const observedStepCandidates = [
        isExplicitSamplingProgress ? rawCompleted : undefined,
        previewStep,
        nativeLiveStep,
      ].filter((v): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0);
      const observedStep =
        observedStepCandidates.length > 0 ? Math.max(...observedStepCandidates) : undefined;
      const observedTotal =
        (isExplicitSamplingProgress ? rawTotal : undefined) ?? previewTotal ?? nativeLiveTotal;
      const stageElapsedMs =
        typeof prog?.stage_elapsed_ms === 'number' && prog.stage_elapsed_ms > 0
          ? prog.stage_elapsed_ms
          : 0;
      if (stage === 'conditioning' && stageElapsedMs > polledTeMs) {
        polledTeMs = stageElapsedMs;
      }

      if (stage === 'sampling' || observedStep !== undefined) {
        const stepNowMs = Date.now();
        if (!hasEnteredSampling) {
          samplingStartWallMs = stepNowMs - stageElapsedMs;
          lastSamplingStepWallMs = stepNowMs;
        }
        hasEnteredSampling = true;
        if (stageElapsedMs > polledDitMs) {
          polledDitMs = stageElapsedMs;
        }
        if (observedTotal !== undefined && observedTotal > 0) {
          lastSamplingTotal = observedTotal;
        }
        if (observedStep !== undefined) {
          const clampedObserved = Math.min(lastSamplingTotal, observedStep);
          if (clampedObserved > lastSamplingStep) {
            lastSamplingStep = clampedObserved;
            lastSamplingStepWallMs = stepNowMs;
          }
        } else if (isExplicitSamplingProgress && rawCompleted !== undefined && rawCompleted >= 0) {
          lastSamplingStep = Math.max(lastSamplingStep, Math.min(lastSamplingTotal, rawCompleted));
          lastSamplingStepWallMs = stepNowMs;
        }
      }

      const effectiveStage =
        hasEnteredSampling &&
        stage === 'sampling' &&
        lastSamplingStep >= lastSamplingTotal &&
        (nativeStageForJob === 'vae_decode' ||
          nativeStageForJob === 'tiling' ||
          nativeStageForJob === 'encoding')
          ? nativeStageForJob
          : stage;

      const isPostSamplingStage =
        hasEnteredSampling &&
        (effectiveStage === 'tiling' ||
          effectiveStage === 'vae_decode' ||
          effectiveStage === 'upscaling' ||
          effectiveStage === 'encoding');
      if (isPostSamplingStage) {
        if (postSamplingStartWallMs === 0) {
          postSamplingStartWallMs = Date.now() - stageElapsedMs;
        }
        if (
          (effectiveStage === 'tiling' || effectiveStage === 'vae_decode') &&
          stageElapsedMs > polledVaeMs
        ) {
          polledVaeMs = stageElapsedMs;
        }
        if (lastSamplingStep < lastSamplingTotal) {
          lastSamplingStep = lastSamplingTotal;
        }
      }

      let secPerStep: number | undefined;
      let etaSeconds: number | undefined;
      const samplingElapsedForEtaMs =
        stageElapsedMs > 0 && stage === 'sampling'
          ? stageElapsedMs
          : samplingStartWallMs > 0
            ? Math.max(0, Date.now() - samplingStartWallMs)
            : 0;
      if (
        hasEnteredSampling &&
        lastSamplingStep > 0 &&
        lastSamplingTotal >= lastSamplingStep &&
        samplingElapsedForEtaMs > 0
      ) {
        secPerStep = samplingElapsedForEtaMs / 1000 / lastSamplingStep;
        etaSeconds = Math.max(0, Math.round((lastSamplingTotal - lastSamplingStep) * secPerStep));
      }

      // Honest 3-stage pipeline progress (Prep 2-9% -> TE 10-24% -> DiT 25-85% -> VAE/PNG 86-99%; 100% only on completion)
      let rawStagePercent = 2;
      if (isPostSamplingStage) {
        if (effectiveStage === 'encoding') {
          rawStagePercent = 99;
        } else if (effectiveStage === 'upscaling') {
          rawStagePercent = 97;
        } else if (rawCompleted !== undefined && rawTotal !== undefined && rawTotal > 0) {
          rawStagePercent =
            86 + Math.min(12, Math.round((Math.min(rawCompleted, rawTotal) / rawTotal) * 12));
        } else {
          const vaeElapsedMs =
            polledVaeMs > 0
              ? polledVaeMs
              : postSamplingStartWallMs > 0
                ? Math.max(0, Date.now() - postSamplingStartWallMs)
                : 0;
          rawStagePercent =
            86 + Math.min(12, Math.round(12 * (1 - Math.exp(-(vaeElapsedMs / 1000) / 14))));
        }
      } else if (hasEnteredSampling && lastSamplingTotal > 0) {
        const clampedStep = Math.min(lastSamplingStep, lastSamplingTotal);
        const stepSlice = 60 / lastSamplingTotal;
        let intraStepFrac = 0;
        if (clampedStep < lastSamplingTotal && lastSamplingStepWallMs > 0) {
          const sinceLastStepSec = Math.max(0, (Date.now() - lastSamplingStepWallMs) / 1000);
          const estStepSec = secPerStep && secPerStep > 0.5 ? secPerStep : 10;
          intraStepFrac = Math.min(0.65, sinceLastStepSec / estStepSec);
        }
        rawStagePercent = Math.min(
          85,
          Math.max(25, Math.round(25 + (clampedStep + intraStepFrac) * stepSlice))
        );
      } else if (hasJobEnteredConditioning) {
        const teElapsedMs =
          nativeTeMsForJob > 0
            ? nativeTeMsForJob
            : polledTeMs > 0
              ? polledTeMs
              : teStartWallMs > 0
                ? Math.max(0, Date.now() - teStartWallMs)
                : 0;
        const teElapsedSec = teElapsedMs / 1000;
        if (rawCompleted !== undefined && rawTotal !== undefined && rawTotal > 0) {
          rawStagePercent =
            10 +
            Math.min(
              14,
              Math.round(
                (Math.min(rawCompleted, rawTotal) / rawTotal) * 10 +
                  4 * (1 - Math.exp(-teElapsedSec / 30))
              )
            );
        } else {
          rawStagePercent = 10 + Math.min(14, Math.round(14 * (1 - Math.exp(-teElapsedSec / 35))));
        }
      } else if (
        (effectiveStage === 'loading' || effectiveStage === 'preparing') &&
        rawCompleted !== undefined &&
        rawTotal !== undefined &&
        rawTotal > 0
      ) {
        rawStagePercent =
          2 + Math.min(7, Math.round((Math.min(rawCompleted, rawTotal) / rawTotal) * 7));
      } else {
        rawStagePercent =
          2 + Math.min(7, Math.floor(Math.max(0, Date.now() - jobWallStartMs) / 3000));
      }
      maxReportedPercent = Math.min(99, Math.max(maxReportedPercent, rawStagePercent));
      const percent = maxReportedPercent;

      // Deduplicate Base64 preview decoding: only construct dataUrl when preview pass/step actually advances
      if (showPreview && job?.preview?.b64_json && job.preview.b64_json.trim().length > 64) {
        const nextPreviewKey = `${job.preview.pass ?? 0}:${job.preview.step ?? -1}`;
        if (nextPreviewKey !== lastPreviewStepKey) {
          lastPreviewStepKey = nextPreviewKey;
          lastPreviewDataUrl = ensureDataUrl(job.preview.b64_json, 'image/png');
        }
      }

      const displayStage =
        hasEnteredSampling && !isPostSamplingStage
          ? 'sampling'
          : !hasEnteredSampling &&
              hasJobEnteredConditioning &&
              effectiveStage !== 'conditioning' &&
              effectiveStage !== 'sampling'
            ? 'conditioning'
            : effectiveStage;
      const displayCompleted =
        displayStage === 'sampling'
          ? (observedStep ?? (lastSamplingStep > 0 ? lastSamplingStep : rawCompleted))
          : rawCompleted;
      const displayTotal =
        displayStage === 'sampling' ? (observedTotal ?? lastSamplingTotal) : rawTotal;
      const phaseText = formatSdCppStagePhase(displayStage, detail, displayCompleted, displayTotal);
      const effAccel = nativeStatus?.backend || initialBackendLabel || '';
      const effFallback = nativeStatus?.fallbackReason || initialFallbackReason;
      const effDiag = formatDiagWithPreview(nativeStatus?.diagSummary || initialDiagSummary);
      const livePrepWaitMs = isPrepLoadingPhase
        ? Math.max(0, Date.now() - jobWallStartMs)
        : prepDoneWallMs > jobWallStartMs
          ? prepDoneWallMs - jobWallStartMs
          : 0;
      const prepSec = String(Math.floor(Math.max(0, basePrepMs + livePrepWaitMs) / 1000));
      const liveTimingParts: string[] = [`준비/로드 ${prepSec}s`];
      const liveTeMs =
        nativeTeMsForJob > 0
          ? nativeTeMsForJob
          : polledTeMs > 0
            ? polledTeMs
            : hasEnteredSampling && samplingStartWallMs > 0 && teStartWallMs > 0
              ? Math.max(0, samplingStartWallMs - teStartWallMs)
              : hasJobEnteredConditioning && teStartWallMs > 0
                ? Math.max(0, Date.now() - teStartWallMs)
                : 0;
      if (liveTeMs > 0) {
        liveTimingParts.push(`TE 인코딩 ${Math.floor(liveTeMs / 1000)}s`);
      }
      if (hasEnteredSampling) {
        const liveDitMs =
          polledDitMs > 0
            ? polledDitMs
            : samplingStartWallMs > 0
              ? (postSamplingStartWallMs > samplingStartWallMs
                  ? postSamplingStartWallMs
                  : Date.now()) - samplingStartWallMs
              : 0;
        if (liveDitMs > 0) {
          const liveDitSecFloor = Math.floor(liveDitMs / 1000);
          liveTimingParts.push(`DiT 샘플링 ${liveDitSecFloor}s`);
        }
      }
      if (isPostSamplingStage) {
        const liveVaeMs =
          polledVaeMs > 0
            ? polledVaeMs
            : postSamplingStartWallMs > 0
              ? Date.now() - postSamplingStartWallMs
              : 0;
        if (liveVaeMs > 0) {
          liveTimingParts.push(`VAE 디코딩 ${Math.floor(liveVaeMs / 1000)}s`);
        }
      }
      const liveTimingSummary = liveTimingParts.join(' · ');
      const nextProgressSig = `${phaseText}|${lastSamplingStep}/${lastSamplingTotal}|${percent}|${etaSeconds ?? -1}|${lastPreviewStepKey}|${effAccel}|${effFallback || ''}|${liveTimingSummary}|${liveLogText}`;

      if (nextProgressSig !== lastProgressSignature) {
        lastProgressSignature = nextProgressSig;
        params.onProgress?.({
          step: lastSamplingStep,
          totalSteps: lastSamplingTotal,
          percent,
          secPerStep,
          etaSeconds,
          phase: phaseText,
          accelerator: effAccel || undefined,
          fallbackReason: effFallback || undefined,
          diagSummary: effDiag,
          timingSummary: liveTimingSummary,
          previewDataUrl: showPreview ? lastPreviewDataUrl : undefined,
          lastLog: liveLogText || undefined,
          logTail: nativeStatus?.running === false || stage === 'error' ? nativeStatus?.logTail : undefined,
          alive: nativeStatus?.running,
          exitCode: nativeStatus?.exitCode,
          backendKind: nativeStatus?.backendKind,
          cliArgsSummary: nativeStatus?.cliArgsSummary,
          stage: displayStage,
          stageElapsedMs: nativeStatus?.stageElapsedMs,
          lastLogAgeMs: nativeStatus?.lastLogAgeMs,
          httpStatus: lastPollHttpStatus,
        });
      }

      const idleForwardMs = Date.now() - lastForwardProgressMs;
      const pollWaitMs = resolveNativeSdPollIntervalMs({
        percent,
        hasEnteredSampling,
        isPostSamplingStage,
        idleForwardMs,
        stage: effectiveStage,
      });
      await new Promise((r) => setTimeout(r, pollWaitMs));
    }
  } finally {
    if (abortListenerAttached && params.signal) {
      params.signal.removeEventListener('abort', onAbortJob);
    }
    if (activeNativeSdCppJob?.jobId === jobId) {
      activeNativeSdCppJob = null;
    }
  }
}

interface SdCppUpscalerEntry {
  name: string;
  path?: string;
  displayPath?: string;
  scale?: number;
}

function inferUpscalerNativeScale(nameOrPath: string): 2 | 4 {
  const clean = String(nameOrPath || '').toLowerCase();
  if (/(?:^|[^a-z0-9])(2x|x2)(?:$|[^a-z0-9])/.test(clean) && !/(4x|x4)/.test(clean)) {
    return 2;
  }
  return 4;
}

function stripUpscalerPathAndExt(raw: string): string {
  const base = String(raw || '')
    .trim()
    .split(/[\\/]/)
    .pop() || '';
  return base.replace(/\.(pth|safetensors|gguf|ckpt|pt|bin|sft)$/i, '').trim();
}

function normalizeUpscalerKey(raw: string): string {
  return stripUpscalerPathAndExt(raw).toLowerCase();
}

const BUILTIN_SDCPP_HIRES_UPSCALERS: Record<string, string> = {
  lanczos: 'Lanczos',
  nearest: 'Nearest',
  latent: 'Latent',
  'latent (nearest)': 'Latent (nearest)',
  'latent (nearest-exact)': 'Latent (nearest-exact)',
  'latent (antialiased)': 'Latent (antialiased)',
  'latent (bicubic)': 'Latent (bicubic)',
  'latent (bicubic antialiased)': 'Latent (bicubic antialiased)',
};

const NON_MODEL_UPSCALER_RE =
  /^(none|null|off|disabled|default|model|lanczos|nearest|bilinear|bicubic|latent(\s*\(.*\))?)$/i;

const INVALID_DIFFUSION_NON_UPSCALER_RE =
  /^(?:diffusion_pytorch_model|pytorch_model|model|unet|vae|ae|taesd|clip[_-]?[lg]?|t5[_-]?xxl|lora|adapter_model)(?:[._-].*)?$/i;

function isNonModelUpscalerName(rawName: string): boolean {
  const trimmed = String(rawName || '').trim();
  if (!trimmed) return true;
  if (NON_MODEL_UPSCALER_RE.test(trimmed)) return true;
  const stem = normalizeUpscalerKey(trimmed);
  if (!stem || NON_MODEL_UPSCALER_RE.test(stem)) return true;
  if (INVALID_DIFFUSION_NON_UPSCALER_RE.test(stem)) return true;
  return false;
}

/**
 * Guarantees sd-server `hires.upscaler` satisfies stable-diffusion.cpp `common.cpp:2144`:
 * either a built-in interpolator (Latent/Lanczos/Nearest) or a pure installed ESRGAN model stem
 * with NO path separators and NO file extension.
 */
export function resolveSafeSdCppHiresUpscaler(options: {
  rawMode?: string;
  rawModel?: string;
  upscalerOmitted?: boolean;
  availableUpscalers?: SdCppUpscalerEntry[];
}): string {
  const fallback = 'Latent (bicubic antialiased)';
  const isNoneLike = (v: string) => /^(none|null|off|disabled)$/i.test(v);
  const rawMode = (options.rawMode || '').trim();
  const rawModel = (options.rawModel || '').trim();
  const available = Array.isArray(options.availableUpscalers) ? options.availableUpscalers : undefined;

  let candidate = '';
  let wantsEsrganModel = false;
  if (rawMode && rawMode.toLowerCase() !== 'default' && !isNoneLike(rawMode)) {
    const builtin = BUILTIN_SDCPP_HIRES_UPSCALERS[rawMode.toLowerCase()];
    if (builtin) return builtin;
    if (/^(esrgan|model)$/i.test(rawMode)) {
      wantsEsrganModel = true;
      candidate = rawModel && rawModel.toLowerCase() !== 'default' && !isNoneLike(rawModel) ? rawModel : '';
    } else {
      wantsEsrganModel = true;
      candidate = rawMode;
    }
  } else if (
    options.upscalerOmitted &&
    rawModel &&
    rawModel.toLowerCase() !== 'default' &&
    !isNoneLike(rawModel)
  ) {
    const builtin = BUILTIN_SDCPP_HIRES_UPSCALERS[rawModel.toLowerCase()];
    if (builtin) return builtin;
    wantsEsrganModel = true;
    candidate = rawModel;
  }

  if (!wantsEsrganModel) return fallback;

  const pickPureStem = (raw: string): string => {
    if (!raw || isNonModelUpscalerName(raw)) return '';
    const stem = stripUpscalerPathAndExt(raw);
    // Reject any residual path separators or dot-extensions so sd-server common.cpp never returns 400
    if (!stem || /[\\/]/.test(stem) || /\.[a-z0-9]{2,12}$/i.test(stem)) return '';
    return stem;
  };

  if (available !== undefined) {
    const validAvailable = available
      .map((u) => ({ entry: u, stem: pickPureStem(u.name || u.displayPath || u.path || '') }))
      .filter((x) => Boolean(x.stem));
    if (validAvailable.length === 0) {
      return fallback;
    }
    if (candidate) {
      const wantKey = normalizeUpscalerKey(candidate);
      const matched = validAvailable.find(
        (x) =>
          x.stem.toLowerCase() === wantKey ||
          x.entry.name.toLowerCase() === candidate.toLowerCase()
      );
      if (matched) return matched.stem;
    }
    return validAvailable[0].stem;
  }

  return pickPureStem(candidate) || fallback;
}

export function extractSdCppUpscalers(caps: Record<string, unknown> | null): SdCppUpscalerEntry[] {
  if (!caps || !Array.isArray(caps.upscalers)) return [];
  const out: SdCppUpscalerEntry[] = [];
  for (const raw of caps.upscalers as unknown[]) {
    if (typeof raw === 'string' && raw.trim()) {
      const name = raw.trim();
      if (isNonModelUpscalerName(name)) continue;
      out.push({ name });
    } else if (raw && typeof raw === 'object') {
      const obj = raw as {
        name?: unknown;
        path?: unknown;
        display_path?: unknown;
        upscale_factor?: unknown;
        scale?: unknown;
        model?: unknown;
        image_upscale?: unknown;
      };
      if (obj.model === false || obj.image_upscale === false) continue;
      const name =
        (typeof obj.name === 'string' && obj.name.trim()) ||
        (typeof obj.display_path === 'string' && obj.display_path.trim()) ||
        (typeof obj.path === 'string' && obj.path.trim()) ||
        '';
      if (!name || isNonModelUpscalerName(name)) continue;
      const rawScale =
        typeof obj.upscale_factor === 'number'
          ? obj.upscale_factor
          : typeof obj.scale === 'number'
            ? obj.scale
            : undefined;
      out.push({
        name,
        path: typeof obj.path === 'string' ? obj.path.trim() : undefined,
        displayPath: typeof obj.display_path === 'string' ? obj.display_path.trim() : undefined,
        scale: rawScale && Number.isFinite(rawScale) && rawScale > 0 ? Math.round(rawScale) : undefined,
      });
    }
  }
  return out;
}

async function loadImageElementFromSource(src: string): Promise<HTMLImageElement | null> {
  if (typeof Image === 'undefined' || !src) return null;
  return new Promise<HTMLImageElement | null>((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

async function resizeImageSourceHighQuality(
  src: string,
  targetWidth: number,
  targetHeight: number
): Promise<{ dataUrl: string; width: number; height: number } | null> {
  if (typeof document === 'undefined') return null;
  const img = await loadImageElementFromSource(src);
  if (!img) return null;
  const outW = Math.max(1, Math.round(targetWidth));
  const outH = Math.max(1, Math.round(targetHeight));
  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, outW, outH);
  try {
    const dataUrl = canvas.toDataURL('image/png');
    if (dataUrl && dataUrl.startsWith('data:image/')) {
      return { dataUrl, width: outW, height: outH };
    }
    return null;
  } catch {
    return null;
  }
}

async function getImageDimensionsFromSource(
  src: string,
  fallbackW?: number,
  fallbackH?: number
): Promise<{ width: number; height: number } | null> {
  const img = await loadImageElementFromSource(src);
  if (img && img.naturalWidth > 0 && img.naturalHeight > 0) {
    return { width: img.naturalWidth, height: img.naturalHeight };
  }
  if (fallbackW && fallbackW > 0 && fallbackH && fallbackH > 0) {
    return { width: Math.round(fallbackW), height: Math.round(fallbackH) };
  }
  return null;
}

function appendUpscaleNoteToTiming(
  timingSummary: string | undefined,
  note: string
): string {
  return timingSummary ? `${timingSummary} · ${note}` : note;
}

async function applyRemoteSdApiAutoUpscale(options: {
  result: GenerateImageResult;
  rootBase: string;
  token?: string;
  extraHeaders?: Record<string, string>;
  sdStudio: SdStudioSettings;
  params: GenerateImageParams;
}): Promise<GenerateImageResult> {
  const { result, rootBase, token, extraHeaders, sdStudio, params } = options;
  const targetScale: 2 | 4 = sdStudio.autoUpscaleScale === 4 ? 4 : 2;
  const selectedUpscaler =
    sdStudio.hiresFix?.upscalerModel?.trim() ||
    (sdStudio.hiresFix?.upscaler && sdStudio.hiresFix.upscaler !== 'default'
      ? sdStudio.hiresFix.upscaler
      : 'R-ESRGAN 4x+');
  try {
    params.onProgress?.({
      phase: `자동 업스케일 ×${targetScale} 처리 중...`,
      percent: 96,
    });
    const upscaleImageB64 = await resolveImageSourceToBase64(result.dataUrl);
    const upscaleRes = await resolveRemoteOrJsonCall({
      targetUrl: `${rootBase}/sdapi/v1/extra-single-image`,
      method: 'POST',
      token,
      extraHeaders,
      payload: {
        image: upscaleImageB64,
        upscaling_resize: targetScale,
        upscaler_1: selectedUpscaler,
      },
      timeoutMs: isLocalOrLanUrl(rootBase) ? 0 : 300000,
      signal: params.signal,
    });
    const upData = upscaleRes.data as { image?: string } | undefined;
    if (typeof upData?.image === 'string' && upData.image.trim().length > 64) {
      const upMime = detectImageMimeFromBase64(upData.image);
      const upDataUrl = ensureDataUrl(upData.image, upMime);
      const dims = await getImageDimensionsFromSource(upDataUrl);
      return {
        ...result,
        dataUrl: upDataUrl,
        nativePath: undefined,
        thumbnailDataUrl: undefined,
        fileSize: undefined,
        mimeType: upMime,
        ...(dims ? { width: dims.width, height: dims.height } : {}),
        timingSummary: appendUpscaleNoteToTiming(
          result.timingSummary,
          `업스케일 ×${targetScale} · ${selectedUpscaler}`
        ),
      };
    }
  } catch {
    // Keep original generated image when remote endpoint does not support extra-single-image
  }
  return result;
}

export async function applyLocalSdCppAutoUpscale(options: {
  result: GenerateImageResult;
  rootBase: string;
  token?: string;
  caps: Record<string, unknown> | null;
  sdStudio: SdStudioSettings;
  settings: EngineSettings;
  params: GenerateImageParams;
  availRamMb?: number;
  isNativeLoopbackSd?: boolean;
}): Promise<GenerateImageResult> {
  const {
    result,
    rootBase,
    token,
    sdStudio,
    settings,
    params,
    availRamMb,
    isNativeLoopbackSd,
  } = options;
  const targetScale: 2 | 4 = sdStudio.autoUpscaleScale === 4 ? 4 : 2;
  params.onProgress?.({
    phase: `자동 업스케일 ×${targetScale} 처리 중...`,
    percent: 95,
  });

  const origDims = await getImageDimensionsFromSource(
    result.dataUrl,
    result.width || settings.imgWidth,
    result.height || settings.imgHeight
  );
  const origW = origDims?.width || Math.max(64, Math.round(settings.imgWidth || 512));
  const origH = origDims?.height || Math.max(64, Math.round(settings.imgHeight || 512));
  const targetW = origW * targetScale;
  const targetH = origH * targetScale;

  let availableUpscalers = extractSdCppUpscalers(options.caps);
  if (availableUpscalers.length === 0) {
    const freshCaps = await fetchSdCppCapabilities(rootBase, token).catch(() => null);
    availableUpscalers = extractSdCppUpscalers(freshCaps);
  }

  const configuredRaw = (sdStudio.hiresFix?.upscalerModel || '').trim();
  const configuredValid =
    configuredRaw &&
    configuredRaw.toLowerCase() !== 'default' &&
    !isNonModelUpscalerName(configuredRaw)
      ? configuredRaw
      : '';

  let matchedUpscaler: SdCppUpscalerEntry | null = null;
  if (availableUpscalers.length > 0) {
    if (configuredValid) {
      const wantKey = normalizeUpscalerKey(configuredValid);
      matchedUpscaler =
        availableUpscalers.find((u) => {
          const candidates = [u.name, u.displayPath || '', u.path || ''];
          return candidates.some(
            (c) =>
              c.toLowerCase() === configuredValid.toLowerCase() ||
              (wantKey && normalizeUpscalerKey(c) === wantKey)
          );
        }) || availableUpscalers[0];
    } else if (isNativeLoopbackSd && availableUpscalers.length >= 2) {
      const lightweight = availableUpscalers.find((u) => {
        const probe = `${u.name} ${u.displayPath || ''} ${u.path || ''}`;
        return (
          /(anime_6b|[_-]6b\b|fast|small|compact|tiny)/i.test(probe) &&
          !/x2plus/i.test(probe)
        );
      });
      matchedUpscaler = lightweight || availableUpscalers[0];
    } else {
      matchedUpscaler = availableUpscalers[0];
    }
  }

  // 경로 A: ESRGAN 모델 보유 시 POST /sdcpp/v1/upscale 호출
  if (matchedUpscaler && !params.signal?.aborted) {
    try {
      const upscaleImageB64 = await resolveImageSourceToBase64(result.dataUrl);
      const modelScale =
        matchedUpscaler.scale === 2 || matchedUpscaler.scale === 4
          ? matchedUpscaler.scale
          : inferUpscalerNativeScale(matchedUpscaler.name);
      const repeats = modelScale === 2 && targetScale === 4 ? 2 : 1;
      const tileSize = resolveLocalSdCppUpscaleTileSize(sdStudio.hiresFix?.tileSize, availRamMb);
      const preferIntermediateWebp = Boolean(isNativeLoopbackSd);

      const sendUpscaleRequest = (format: 'webp' | 'png') =>
        resolveRemoteOrJsonCall({
          targetUrl: `${rootBase}/sdcpp/v1/upscale`,
          method: 'POST',
          token,
          payload: {
            image: upscaleImageB64,
            upscaler: matchedUpscaler.name,
            repeats,
            tile_size: tileSize,
            output_format: format,
            output_compression: format === 'webp' ? 95 : 100,
          },
          timeoutMs: 0,
          signal: params.signal,
        });

      const upscaleStartedAt = Date.now();
      let upscaleRes: Awaited<ReturnType<typeof resolveRemoteOrJsonCall>>;
      if (preferIntermediateWebp) {
        try {
          upscaleRes = await sendUpscaleRequest('webp');
        } catch (webpErr) {
          if (webpErr instanceof Error && webpErr.name === 'AbortError') {
            throw webpErr;
          }
          upscaleRes = await sendUpscaleRequest('png');
        }
      } else {
        upscaleRes = await sendUpscaleRequest('png');
      }

      const upData = upscaleRes.data as {
        images?: Array<{ b64_json?: string }>;
        data?: Array<{ b64_json?: string }>;
        image?: string;
      };
      const outB64 =
        upData?.images?.[0]?.b64_json ||
        upData?.data?.[0]?.b64_json ||
        (typeof upData?.image === 'string' ? upData.image : '');

      if (typeof outB64 === 'string' && outB64.trim().length > 64) {
        const upMime = detectImageMimeFromBase64(outB64);
        let finalDataUrl = ensureDataUrl(outB64, upMime);
        let finalMime = upMime;
        let finalW = targetW;
        let finalH = targetH;
        const outDims = await getImageDimensionsFromSource(finalDataUrl);
        if (outDims) {
          finalW = outDims.width;
          finalH = outDims.height;
          if (outDims.width > targetW || outDims.height > targetH) {
            const downsampled = await resizeImageSourceHighQuality(
              finalDataUrl,
              targetW,
              targetH
            );
            if (downsampled) {
              finalDataUrl = downsampled.dataUrl;
              finalMime = 'image/png';
              finalW = downsampled.width;
              finalH = downsampled.height;
            }
          }
        }
        const upscaleSec = Math.max(0.1, (Date.now() - upscaleStartedAt) / 1000);
        const note = `업스케일 ${upscaleSec.toFixed(1)}s · ×${targetScale}`;
        params.onProgress?.({
          phase: `자동 업스케일 완료 · ×${targetScale}`,
          percent: 100,
        });
        return {
          ...result,
          dataUrl: finalDataUrl,
          nativePath: undefined,
          thumbnailDataUrl: undefined,
          fileSize: undefined,
          mimeType: finalMime,
          width: finalW,
          height: finalH,
          timingSummary: appendUpscaleNoteToTiming(result.timingSummary, note),
        };
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        throw err;
      }
      // ESRGAN runtime failure -> safely fall through to high-quality resampling fallback (경로 B)
    }
  }

  // 경로 B: 보관함에 ESRGAN 모델이 없을 때(또는 런타임 폴백) 고품질 리샘플링 업스케일
  if (!params.signal?.aborted) {
    try {
      const resampled = await resizeImageSourceHighQuality(
        result.dataUrl,
        targetW,
        targetH
      );
      if (resampled) {
        const fallbackMsg = `리사이즈 ×${targetScale}`;
        params.onProgress?.({
          phase: fallbackMsg,
          percent: 100,
        });
        return {
          ...result,
          dataUrl: resampled.dataUrl,
          nativePath: undefined,
          thumbnailDataUrl: undefined,
          fileSize: undefined,
          mimeType: 'image/png',
          width: resampled.width,
          height: resampled.height,
          timingSummary: appendUpscaleNoteToTiming(
            result.timingSummary,
            `리사이즈 ×${targetScale}`
          ),
        };
      }
    } catch {
      // Keep original generated image safely
    }
  }

  return result;
}

/**
 * 8. 로컬 이미지 (SD) (`http://127.0.0.1:8081` native `/sdcpp/v1/*` async API)
 * Supports custom API model configurations (`kind === 'api'`) with body template JSON overrides.
 */
async function generateViaLanaLocalSd(
  settings: EngineSettings,
  params: GenerateImageParams
): Promise<GenerateImageResult> {
  const fnEnterWallMs = Date.now();
  const selectedModel = getSelectedSdModelConfig(settings);
  if (selectedModel?.kind === 'api' && selectedModel.apiEndpoint?.trim()) {
    const endpoint = normalizeUrl(selectedModel.apiEndpoint.trim());
    const usedSeed = resolveSeed(settings.imgSeed);
    const width = Math.max(256, Math.round(settings.imgWidth / 8) * 8);
    const height = Math.max(256, Math.round(settings.imgHeight / 8) * 8);
    const combinedPrompt = settings.imgPromptPrefix?.trim()
      ? combineImagePrompt(settings.imgPromptPrefix.trim(), params.prompt)
      : params.prompt.trim();
    const negPrompt = (params.negativePrompt ?? settings.imgNegativePrompt).trim();
    const apiModel = selectedModel.apiModelName?.trim() || selectedModel.name;
    const token = selectedModel.apiKey?.trim() || getEffectiveImageToken(settings, 'sd');
    const payload = selectedModel.apiBodyTemplate?.trim()
      ? buildTemplatedApiPayload(selectedModel.apiBodyTemplate.trim(), {
          prompt: combinedPrompt,
          negativePrompt: negPrompt,
          width,
          height,
          steps: Math.max(1, settings.imgSteps),
          cfgScale: settings.imgCfgScale,
          seed: usedSeed,
          model: apiModel,
        })
      : {
          model: apiModel,
          prompt: combinedPrompt,
          negative_prompt: negPrompt,
          width,
          height,
          steps: Math.max(1, settings.imgSteps),
          cfg_scale: settings.imgCfgScale,
          seed: usedSeed,
        };
    params.onProgress?.({ phase: `${selectedModel.name} 원격 이미지 API 요청 중...` });
    const res = await resolveRemoteOrJsonCall({
      targetUrl: endpoint,
      method: 'POST',
      token,
      payload,
      timeoutMs: 0,
      signal: params.signal,
    });
    const d = res.data as {
      images?: string[];
      image?: string;
      data?: Array<{ b64_json?: string; url?: string }>;
    };
    const b64OrUrl =
      d?.images?.[0] ||
      d?.image ||
      d?.data?.[0]?.b64_json ||
      d?.data?.[0]?.url ||
      '';
    if (!b64OrUrl) {
      throw new Error('원격 SD API 응답에서 이미지 데이터를 찾지 못했습니다.');
    }
    const dataUrl = /^https?:\/\//i.test(b64OrUrl) || b64OrUrl.startsWith('data:')
      ? b64OrUrl
      : ensureDataUrl(b64OrUrl, detectImageMimeFromBase64(b64OrUrl));
    return {
      dataUrl,
      seed: usedSeed,
      model: selectedModel.name || apiModel,
      backend: 'sd',
    };
  }

  const targetBase = normalizeUrl(settings.sdBaseUrl || 'http://127.0.0.1:8081') || 'http://127.0.0.1:8081';
  const rootBase = targetBase.replace(/\/(sdapi|sdcpp)\/v1.*$/i, '');
  let token = resolveSdToken(settings, targetBase);
  const sdStudio = resolveSdStudioSettings(settings.sdStudio);
  const isNativeLoopbackSd = isNativeAndroidApp() && isLoopbackHttpUrl(targetBase);

  if (isNativeLoopbackSd && !hasActiveLocalImageSlot()) {
    await dedicateResourcesForLocalImageGeneration({
      onStatus: (phase) => params.onProgress?.({ phase }),
      signal: params.signal,
    });
  }

  let lastAttemptBackendLabel = '';
  const runSdGenerationOnce = async (runtimeOverrides?: {
    vulkanSafeMode?: boolean;
    vulkanCompatLevel?: 0 | 1 | 2;
    forceBackend?: 'hexagon' | 'opencl' | 'vulkan' | 'cpu';
    forceVaeOnCpu?: boolean;
    explicitFallbackReason?: string;
  }): Promise<GenerateImageResult> => {
    let backendLabel: string | undefined;
    let fallbackReason = runtimeOverrides?.explicitFallbackReason;
    let diagSummary: string | undefined;
    let availRamMb: number | undefined;
    let totalRamMb: number | undefined;
    let prepMs = 0;
    let serverReused = false;
    const capStartMs = Date.now();
    if (isNativeLoopbackSd) {
      const ensured = await ensureEmbeddedLocalSdServer(
        settings,
        targetBase,
        params.onProgress,
        params.onSdModelConverted,
        runtimeOverrides
      );
      token = ensured.token;
      backendLabel = ensured.backendLabel;
      if (backendLabel) lastAttemptBackendLabel = backendLabel;
      fallbackReason = ensured.fallbackReason || fallbackReason;
      diagSummary = ensured.diagSummary;
      availRamMb = ensured.availRamMb;
      totalRamMb = ensured.totalRamMb;
      prepMs = ensured.prepMs;
      serverReused = Boolean(ensured.reused);
    }

    const caps = await fetchSdCppCapabilities(rootBase, token);
    if (isNativeLoopbackSd) {
      prepMs = Math.max(prepMs, Date.now() - capStartMs);
    }
    let result: GenerateImageResult;
    if (caps) {
      result = await generateViaNativeSdCpp({
        rootBase,
        settings,
        params,
        token,
        capabilities: caps,
        isNativeLoopback: isNativeLoopbackSd,
        initialBackendLabel: backendLabel,
        initialFallbackReason: fallbackReason,
        initialDiagSummary: diagSummary,
        availRamMb,
        totalRamMb,
        prepMs,
        serverReused,
      });
    } else if (isNativeLoopbackSd) {
      throw new Error(
        `내장 SD 서버(${rootBase})의 /sdcpp/v1/capabilities 응답을 받지 못했습니다.`
      );
    } else {
      result = await generateViaSdApi(targetBase, settings, params, 'sd', token);
    }

    if (sdStudio.autoUpscale && sdStudio.hiresFix?.enabled !== 'on' && !params.signal?.aborted) {
      if (caps) {
        result = await applyLocalSdCppAutoUpscale({
          result,
          rootBase,
          token,
          caps,
          sdStudio,
          settings,
          params,
          availRamMb,
          isNativeLoopbackSd,
        });
      } else {
        result = await applyRemoteSdApiAutoUpscale({
          result,
          rootBase,
          token,
          sdStudio,
          params,
        });
      }
    }
    return result;
  };

  try {
    try {
      return await runSdGenerationOnce({ vulkanCompatLevel: 0 });
    } catch (firstErr) {
      if (firstErr instanceof Error && firstErr.name === 'AbortError') throw firstErr;
      const firstMsg = firstErr instanceof Error ? firstErr.message : String(firstErr);
      if (!isNativeLoopbackSd || params.signal?.aborted) {
        throw firstErr;
      }
      const st = await KoraOnDevice.getSdServerStatus().catch(() => null);
      const userBackend = (selectedModel?.backend || 'default').toLowerCase();
      if (
        userBackend !== 'cpu' &&
        userBackend !== 'vulkan' &&
        userBackend !== 'opencl' &&
        isHexagonRuntimeError(firstMsg, st?.logTail)
      ) {
        const hexErrBrief = firstMsg.split('\n')[0].slice(0, 120);
        params.onProgress?.({
          fallbackReason: `Hexagon NPU 전환 · ${hexErrBrief}`,
          phase: 'Hexagon NPU 오류 감지 — Adreno OpenCL GPU 백엔드로 전환 재시도 중...',
        });
        invalidateNativeSdReadyCache();
        await KoraOnDevice.stopSdServer().catch(() => {});
        try {
          return await runSdGenerationOnce({
            forceBackend: 'opencl',
            explicitFallbackReason: `Hexagon NPU 전환 · ${hexErrBrief}`,
          });
        } catch (oclFallbackErr) {
          if (oclFallbackErr instanceof Error && oclFallbackErr.name === 'AbortError') throw oclFallbackErr;
          const oclMsg = oclFallbackErr instanceof Error ? oclFallbackErr.message : String(oclFallbackErr);
          const stOcl = await KoraOnDevice.getSdServerStatus().catch(() => null);
          if (isOpenClRuntimeError(oclMsg, stOcl?.logTail) && !params.signal?.aborted) {
            const oclBrief = oclMsg.split('\n')[0].slice(0, 120);
            if ((stOcl?.backend || '').includes('VAE:OpenCL')) {
              params.onProgress?.({
                fallbackReason: oclBrief,
                phase: 'OpenCL VAE 오류 감지 — DiT는 OpenCL 유지하고 VAE만 CPU로 재시도 중...',
              });
              invalidateNativeSdReadyCache();
              await KoraOnDevice.stopSdServer().catch(() => {});
              try {
                return await runSdGenerationOnce({
                  forceBackend: 'opencl',
                  forceVaeOnCpu: true,
                  explicitFallbackReason: `VAE:CPU 전환 (${oclBrief})`,
                });
              } catch (vaeCpuRetryErr) {
                if (vaeCpuRetryErr instanceof Error && vaeCpuRetryErr.name === 'AbortError') throw vaeCpuRetryErr;
              }
            }
            params.onProgress?.({
              fallbackReason: oclBrief,
              phase: `OpenCL GPU 오류 감지(${oclBrief}) — Vulkan GPU 백엔드로 폴백 재시도 중...`,
            });
            invalidateNativeSdReadyCache();
            await KoraOnDevice.stopSdServer().catch(() => {});
            return await runSdGenerationOnce({
              forceBackend: 'vulkan',
              vulkanCompatLevel: 0,
              explicitFallbackReason: oclBrief,
            });
          }
          if (isVulkanDeviceLostOrOomError(oclMsg, stOcl?.logTail) && !params.signal?.aborted) {
            params.onProgress?.({
              phase: 'Vulkan 기본 모드 실패 — Vulkan 안전 모드(1단계)로 재시도 중...',
            });
            invalidateNativeSdReadyCache();
            await KoraOnDevice.stopSdServer().catch(() => {});
            return await runSdGenerationOnce({
              forceBackend: 'vulkan',
              vulkanSafeMode: true,
              vulkanCompatLevel: 1,
            });
          }
          throw oclFallbackErr;
        }
      }
      if (userBackend !== 'cpu' && isOpenClRuntimeError(firstMsg, st?.logTail)) {
        const oclErrBrief = firstMsg.split('\n')[0].slice(0, 120);
        const effActiveLabel = st?.backend || lastAttemptBackendLabel || '';
        const wasOpenClVae = effActiveLabel.includes('VAE:OpenCL');
        if (wasOpenClVae) {
          params.onProgress?.({
            fallbackReason: oclErrBrief,
            phase: `OpenCL VAE 오류 감지 — DiT는 OpenCL 유지하고 VAE만 CPU로 재시도 중...`,
          });
          invalidateNativeSdReadyCache();
          await KoraOnDevice.stopSdServer().catch(() => {});
          try {
            return await runSdGenerationOnce({
              forceBackend: 'opencl',
              forceVaeOnCpu: true,
              explicitFallbackReason: `VAE:CPU 전환 (${oclErrBrief})`,
            });
          } catch (vaeCpuRetryErr) {
            if (vaeCpuRetryErr instanceof Error && vaeCpuRetryErr.name === 'AbortError') throw vaeCpuRetryErr;
            const retryMsg =
              vaeCpuRetryErr instanceof Error ? vaeCpuRetryErr.message : String(vaeCpuRetryErr);
            const stRetry = await KoraOnDevice.getSdServerStatus().catch(() => null);
            if (!isOpenClRuntimeError(retryMsg, stRetry?.logTail) || params.signal?.aborted) {
              throw vaeCpuRetryErr;
            }
          }
        }
        params.onProgress?.({
          fallbackReason: oclErrBrief,
          phase: `OpenCL GPU 오류 감지(${oclErrBrief}) — Vulkan GPU 백엔드로 폴백 재시도 중...`,
        });
        invalidateNativeSdReadyCache();
        await KoraOnDevice.stopSdServer().catch(() => {});
        try {
          return await runSdGenerationOnce({
            forceBackend: 'vulkan',
            vulkanCompatLevel: 0,
            explicitFallbackReason: oclErrBrief,
          });
        } catch (vkFallbackErr) {
          if (vkFallbackErr instanceof Error && vkFallbackErr.name === 'AbortError') throw vkFallbackErr;
          const vkMsg = vkFallbackErr instanceof Error ? vkFallbackErr.message : String(vkFallbackErr);
          const stVk = await KoraOnDevice.getSdServerStatus().catch(() => null);
          if (!isVulkanDeviceLostOrOomError(vkMsg, stVk?.logTail) || params.signal?.aborted) {
            throw vkFallbackErr;
          }
          params.onProgress?.({
            phase: 'Vulkan 기본 모드 실패 — Vulkan 안전 모드(1단계)로 재시도 중...',
          });
          invalidateNativeSdReadyCache();
          await KoraOnDevice.stopSdServer().catch(() => {});
          return await runSdGenerationOnce({
            forceBackend: 'vulkan',
            vulkanSafeMode: true,
            vulkanCompatLevel: 1,
          });
        }
      }
      if (!isVulkanDeviceLostOrOomError(firstMsg, st?.logTail)) {
        throw firstErr;
      }
      if (userBackend !== 'cpu') {
        params.onProgress?.({
          phase: 'Vulkan GPU 오류(ErrorDeviceLost) 감지 — Vulkan 안전 모드(1단계: mmap 해제·F16/MMVQ 차단)로 재시도 중...',
        });
        invalidateNativeSdReadyCache();
        await KoraOnDevice.stopSdServer().catch(() => {});
        try {
          return await runSdGenerationOnce({
            forceBackend: 'vulkan',
            vulkanSafeMode: true,
            vulkanCompatLevel: 1,
          });
        } catch (lvl1Err) {
          if (lvl1Err instanceof Error && lvl1Err.name === 'AbortError') throw lvl1Err;
          const lvl1Msg = lvl1Err instanceof Error ? lvl1Err.message : String(lvl1Err);
          const st1 = await KoraOnDevice.getSdServerStatus().catch(() => null);
          if (!isVulkanDeviceLostOrOomError(lvl1Msg, st1?.logTail) || params.signal?.aborted) {
            throw lvl1Err;
          }
          params.onProgress?.({
            phase: 'Vulkan 1단계 안전 모드 실패 — Vulkan 호환 극대화 모드(2단계: 단일 노드·호스트 메모리)로 재시도 중...',
          });
          invalidateNativeSdReadyCache();
          await KoraOnDevice.stopSdServer().catch(() => {});
          return await runSdGenerationOnce({
            forceBackend: 'vulkan',
            vulkanSafeMode: true,
            vulkanCompatLevel: 2,
          });
        }
      }
      throw firstErr;
    }
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    const errStatus = getErrorHttpStatus(err);
    const msg = err instanceof Error ? err.message : String(err);
    if (errStatus === 409 || /409|다른 작업을 처리 중/.test(msg)) {
      throw new Error(`SD 엔진(${rootBase})이 현재 다른 이미지를 생성 중입니다. 잠시 후 다시 시도해 주세요.`);
    }
    if (/failed to fetch|network|econnrefused|load failed|connection refused/i.test(msg)) {
      throw new Error(
        `로컬 SD 서버(${rootBase})에 연결할 수 없습니다.\n원인: ${msg}`
      );
    }

    if (isNativeLoopbackSd) {
      const sdSt = await KoraOnDevice.getSdServerStatus().catch(() => null);
      const diagParts: string[] = [];
      if (sdSt?.loadedComponents) {
        diagParts.push(`로드된 컴포넌트: ${sdSt.loadedComponents}`);
      }
      if (sdSt?.backend) {
        diagParts.push(`활성 장치: ${sdSt.backend}`);
      }
      if (sdSt?.crashReason && !msg.includes(sdSt.crashReason)) {
        diagParts.push(`종료 원인: ${sdSt.crashReason}`);
      }
      if (sdSt?.logTail && !msg.includes(sdSt.logTail.slice(-120))) {
        diagParts.push(`[네이티브 SD 로그] ${sdSt.logTail.slice(-600)}`);
      }
      if (isVulkanDeviceLostOrOomError(msg, sdSt?.logTail) && selectedModel?.backend?.toLowerCase() !== 'cpu') {
        diagParts.push(
          `💡 Vulkan GPU 드라이버 호환성 문제로 보입니다. [모델 설정 → 실행 환경 · 장치]에서 Backend를 'opencl'(스냅드래곤 Adreno 권장) 또는 'cpu'로 변경해 보세요.`
        );
      }
      if (diagParts.length > 0) {
        throw new Error(`${msg}\n${diagParts.join('\n')}`);
      }
    }
    throw err instanceof Error ? err : new Error(msg);
  }
}

export async function fetchSdBackendCatalog(settings: EngineSettings): Promise<{
  models: string[];
  loras: string[];
  upscalers: string[];
  samplers: string[];
  schedulers: string[];
}> {
  const base = normalizeUrl(settings.sdBaseUrl || 'http://127.0.0.1:8081').replace(
    /\/(sdapi|sdcpp)\/v1.*$/i,
    ''
  );
  const token = resolveSdToken(settings, base);

  const caps = await fetchSdCppCapabilities(base, token);
  if (caps) {
    const modelObj = caps.model as { name?: string; stem?: string } | undefined;
    const models = modelObj?.name || modelObj?.stem ? [modelObj.name || modelObj.stem || ''] : [];
    const loras = Array.isArray(caps.loras)
      ? (caps.loras as Array<{ name?: string; path?: string; display_path?: string }>)
          .map((l) => l.name || l.display_path || l.path || '')
          .filter(Boolean)
      : [];
    const upscalers = Array.isArray(caps.upscalers)
      ? (caps.upscalers as Array<{ name?: string }>).map((u) => u.name || '').filter(Boolean)
      : [];
    const samplers = Array.isArray(caps.samplers)
      ? (caps.samplers as unknown[]).map((s) => (typeof s === 'string' ? s : '')).filter(Boolean)
      : [];
    const schedulers = Array.isArray(caps.schedulers)
      ? (caps.schedulers as unknown[]).map((s) => (typeof s === 'string' ? s : '')).filter(Boolean)
      : [];
    return { models, loras, upscalers, samplers, schedulers };
  }

  const [modelsRes, lorasRes, upscalersRes, samplersRes, schedulersRes] = await Promise.all([
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/sdapi/v1/sd-models`,
      method: 'GET',
      token,
      timeoutMs: 8000,
    }).catch(() => null),
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/sdapi/v1/loras`,
      method: 'GET',
      token,
      timeoutMs: 6000,
    }).catch(() => null),
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/sdapi/v1/upscalers`,
      method: 'GET',
      token,
      timeoutMs: 6000,
    }).catch(() => null),
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/sdapi/v1/samplers`,
      method: 'GET',
      token,
      timeoutMs: 6000,
    }).catch(() => null),
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/sdapi/v1/schedulers`,
      method: 'GET',
      token,
      timeoutMs: 6000,
    }).catch(() => null),
  ]);

  const models = Array.isArray(modelsRes?.data)
    ? (modelsRes!.data as Array<{ title?: string; model_name?: string; name?: string }>)
        .map((m) => m.title || m.model_name || m.name || '')
        .filter(Boolean)
    : [];
  const loras = Array.isArray(lorasRes?.data)
    ? (lorasRes!.data as Array<{ name?: string; alias?: string; path?: string }>)
        .map((l) => l.name || l.alias || l.path || '')
        .filter(Boolean)
    : [];
  const upscalers = Array.isArray(upscalersRes?.data)
    ? (upscalersRes!.data as Array<{ name?: string }>)
        .map((u) => u.name || '')
        .filter(Boolean)
    : [];
  const samplers = Array.isArray(samplersRes?.data)
    ? (samplersRes!.data as Array<{ name?: string }>)
        .map((s) => s.name || '')
        .filter(Boolean)
    : [];
  const schedulers = Array.isArray(schedulersRes?.data)
    ? (schedulersRes!.data as Array<{ name?: string; label?: string }>)
        .map((s) => s.name || s.label || '')
        .filter(Boolean)
    : [];

  return { models, loras, upscalers, samplers, schedulers };
}

function cloneSettingsForGenerationSnapshot(settings: EngineSettings): EngineSettings {
  const studio = settings.sdStudio ? resolveSdStudioSettings(settings.sdStudio) : undefined;
  return {
    ...settings,
    activeLoras: Array.isArray(settings.activeLoras)
      ? settings.activeLoras.map((l) => ({ ...l }))
      : [],
    ...(studio
      ? {
          sdStudio: {
            ...studio,
            models: studio.models.map((m) => ({
              ...m,
              tags: [...(m.tags || [])],
              runtimeTags: [...(m.runtimeTags || [])],
              pinnedLoras: Array.isArray(m.pinnedLoras)
                ? m.pinnedLoras.map((l) => ({ ...l }))
                : undefined,
            })),
            stepCache: { ...studio.stepCache },
            vaeTiling: { ...studio.vaeTiling },
            hiresFix: { ...studio.hiresFix },
            generationOptions: { ...studio.generationOptions },
            advancedSampling: { ...studio.advancedSampling },
            slg: { ...studio.slg },
            controlNet: { ...studio.controlNet },
            photoMaker: { ...studio.photoMaker },
            pulid: { ...studio.pulid },
          },
        }
      : {}),
  };
}

/**
 * Unified Image Generation Dispatcher across all 7 active backends
 */
export async function generateStudioImage(
  settings: EngineSettings,
  params: GenerateImageParams
): Promise<GenerateImageResult> {
  if (!params.prompt.trim()) {
    throw new Error('생성할 이미지 프롬프트를 입력해 주세요.');
  }

  // Capture an immutable snapshot of settings & params at entry so concurrent UI edits cannot pollute metadata.
  const clonedSettings = cloneSettingsForGenerationSnapshot(settings);
  const frozenParams: GenerateImageParams = {
    ...params,
    prompt: String(params.prompt || ''),
    ...(params.negativePrompt !== undefined
      ? { negativePrompt: String(params.negativePrompt) }
      : {}),
  };
  const resolvedSdSettings =
    clonedSettings.imageBackend === 'sd'
      ? resolveEffectiveSdSettingsForModel(clonedSettings)
      : clonedSettings;
  const entrySnapshot = captureImageGenerationSnapshot(resolvedSdSettings, frozenParams);

  const extraHeaders =
    clonedSettings.imageBackend === 'custom_api'
      ? parseExtraHeadersJson(clonedSettings.customImageExtraHeadersJson)
      : {};

  let rawResult: GenerateImageResult;
  switch (clonedSettings.imageBackend) {
    case 'sd':
      rawResult = await generateViaLanaLocalSd(resolvedSdSettings, frozenParams);
      break;

    case 'openrouter': {
      const effectiveToken = getEffectiveImageToken(clonedSettings, 'openrouter');
      rawResult = await generateViaChatMultimodal(
        clonedSettings.openRouterImageBaseUrl || 'https://openrouter.ai/api/v1',
        clonedSettings.openRouterImageModel || 'google/gemini-nano-banana-2.1',
        effectiveToken,
        extraHeaders,
        clonedSettings,
        frozenParams,
        'openrouter'
      );
      break;
    }

    case 'novelai':
      rawResult = await generateViaNovelAi(clonedSettings, frozenParams);
      break;

    case 'forge':
      rawResult = await generateViaSdApi(
        clonedSettings.forgeBaseUrl || 'http://127.0.0.1:7860',
        clonedSettings,
        frozenParams,
        'forge',
        getEffectiveImageToken(clonedSettings, 'forge'),
        extraHeaders
      );
      break;

    case 'comfyui':
      rawResult = await generateViaComfyUi(clonedSettings, frozenParams);
      break;

    case 'custom_api': {
      const effectiveToken = getEffectiveImageToken(clonedSettings, 'custom_api');
      const proto = clonedSettings.customImageApiProtocol || 'openai_images';
      if (proto === 'chat_multimodal') {
        rawResult = await generateViaChatMultimodal(
          clonedSettings.customImageApiUrl,
          clonedSettings.customImageApiModel,
          effectiveToken,
          extraHeaders,
          clonedSettings,
          frozenParams,
          'custom_api'
        );
      } else if (proto === 'sdapi') {
        rawResult = await generateViaSdApi(
          clonedSettings.customImageApiUrl,
          clonedSettings,
          frozenParams,
          'custom_api',
          effectiveToken,
          extraHeaders
        );
      } else if (proto === 'gemini_rest') {
        rawResult = await generateViaGeminiRest(
          clonedSettings.customImageApiUrl,
          clonedSettings.customImageApiModel,
          effectiveToken,
          extraHeaders,
          clonedSettings,
          frozenParams
        );
      } else {
        rawResult = await generateViaOpenAiImages(
          clonedSettings.customImageApiUrl,
          clonedSettings.customImageApiModel,
          effectiveToken,
          extraHeaders,
          clonedSettings,
          frozenParams,
          'custom_api'
        );
      }
      break;
    }
  }

  const finalSnapshot: ImmutableImageGenerationSnapshot = Object.freeze({
    ...entrySnapshot,
    seed:
      typeof rawResult.seed === 'number' && Number.isFinite(rawResult.seed)
        ? Math.trunc(rawResult.seed)
        : entrySnapshot.seed,
    model: rawResult.model || entrySnapshot.model,
    backend: rawResult.backend || entrySnapshot.backend,
    width:
      typeof rawResult.width === 'number' && rawResult.width > 0
        ? rawResult.width
        : entrySnapshot.width,
    height:
      typeof rawResult.height === 'number' && rawResult.height > 0
        ? rawResult.height
        : entrySnapshot.height,
  });

  if (rawResult.flatDecodeDetected && typeof window !== 'undefined') {
    window.dispatchEvent(
      new CustomEvent('kora:sd-flat-decode-warning', {
        detail: {
          message:
            '단색(빈 화면) 출력이 감지되었습니다. 모델 정밀도·VAE 또는 CFG 설정을 확인해 주세요.',
          model: finalSnapshot.model,
          seed: finalSnapshot.seed,
        },
      })
    );
  }

  return {
    ...rawResult,
    generationSnapshot: finalSnapshot,
  };
}

/**
 * Probes the active image backend and fetches available live models / checkpoints / samplers / schedulers
 */
export async function testImageBackendConnection(
  settings: EngineSettings,
  overrideBackend?: ImageBackendMode
): Promise<ImageBackendProbeResult> {
  const start = performance.now();
  const backend = overrideBackend || settings.imageBackend;
  const extraHeaders =
    backend === 'custom_api'
      ? parseExtraHeadersJson(settings.customImageExtraHeadersJson)
      : {};

  try {
    if (backend === 'sd') {
      const base = normalizeUrl(settings.sdBaseUrl || 'http://127.0.0.1:8081').replace(
        /\/(sdapi|sdcpp)\/v1.*$/i,
        ''
      );
      const token = resolveSdToken(settings, base);
      try {
        const caps = await fetchSdCppCapabilities(base, token, extraHeaders);
        if (caps) {
          const cat = await fetchSdBackendCatalog(settings);
          return {
            ok: true,
            latencyMs: Math.round(performance.now() - start),
            message: `내장 SD (sdcpp API) 연결 성공 (${base}) · 모델 ${cat.models.length}개 · 샘플러 ${cat.samplers.length}개`,
            models: cat.models,
            samplers: cat.samplers,
            schedulers: cat.schedulers,
          };
        }
        const [modelsRes, samplersRes, schedulersRes] = await Promise.all([
          resolveRemoteOrJsonCall({
            targetUrl: `${base}/sdapi/v1/sd-models`,
            method: 'GET',
            token,
            extraHeaders,
            timeoutMs: 10000,
          }),
          resolveRemoteOrJsonCall({
            targetUrl: `${base}/sdapi/v1/samplers`,
            method: 'GET',
            token,
            extraHeaders,
            timeoutMs: 8000,
          }).catch(() => null),
          resolveRemoteOrJsonCall({
            targetUrl: `${base}/sdapi/v1/schedulers`,
            method: 'GET',
            token,
            extraHeaders,
            timeoutMs: 8000,
          }).catch(() => null),
        ]);
        const models = Array.isArray(modelsRes.data)
          ? (modelsRes.data as Array<{ title?: string; model_name?: string }>)
              .map((m) => m.title || m.model_name || '')
              .filter(Boolean)
          : [];
        const samplers = Array.isArray(samplersRes?.data)
          ? (samplersRes?.data as Array<{ name?: string }>)
              .map((s) => s.name || '')
              .filter(Boolean)
          : [];
        const schedulers = Array.isArray(schedulersRes?.data)
          ? (schedulersRes?.data as Array<{ name?: string; label?: string }>)
              .map((s) => s.name || s.label || '')
              .filter(Boolean)
          : [];
        return {
          ok: true,
          latencyMs: Math.round(performance.now() - start),
          message: `온디바이스 이미지 연결 성공 · ${base} · 모델 ${models.length}개 · 샘플러 ${samplers.length}개`,
          models,
          samplers,
          schedulers,
        };
      } catch (sdProbeErr) {
        const errMsg = sdProbeErr instanceof Error ? sdProbeErr.message : String(sdProbeErr);
        if (isNativeAndroidApp() && isLoopbackHttpUrl(base)) {
          try {
            const st = await KoraOnDevice.getEngineStatus({ light: false });
            if (st.hasSdBinary && !st.sdRunning) {
              return {
                ok: true,
                latencyMs: Math.round(performance.now() - start),
                message: `내장 로컬 SD 엔진 준비됨 (이미지 생성 시 자동 시작 · ${base})`,
              };
            }
            if (st.hasSdBinary === false) {
              return {
                ok: false,
                latencyMs: Math.round(performance.now() - start),
                message: `연결 실패 (${base}): ${errMsg} — 내장 sd-server 바이너리(libsd_server.so)가 없는 APK입니다. 최신 APK를 설치해 주세요.`,
              };
            }
          } catch {
            // Fall through to detailed connection error
          }
        }
        return {
          ok: false,
          latencyMs: Math.round(performance.now() - start),
          message: `연결 실패 (${base}/sdcpp/v1/capabilities): ${errMsg}`,
        };
      }
    }

    if (backend === 'openrouter') {
      const modelsUrl = deriveModelsUrl(
        settings.openRouterImageBaseUrl || 'https://openrouter.ai/api/v1'
      );
      const token = getEffectiveImageToken(settings, 'openrouter');
      const res = await resolveRemoteOrJsonCall({
        targetUrl: modelsUrl,
        method: 'GET',
        token,
        extraHeaders,
        timeoutMs: 12000,
      });
      const raw = res.data as {
        data?: Array<{
          id?: string;
          architecture?: { output_modalities?: string[] };
        }>;
      };
      const all = raw?.data || [];
      const imgModels = all
        .filter((m) => (m.architecture?.output_modalities || []).includes('image'))
        .map((m) => m.id || '')
        .filter(Boolean);
      const list =
        imgModels.length > 0
          ? imgModels
          : all.map((m) => m.id || '').filter(Boolean);
      return {
        ok: Boolean(token),
        latencyMs: Math.round(performance.now() - start),
        message: token
          ? `OpenRouter 연결 확인됨 · 실시간 이미지 모델 ${list.length}개 조회 완료`
          : `실시간 이미지 모델 ${list.length}개 조회됨 — [설정 → 모델 · API]에서 OpenRouter 키를 저장해 주세요.`,
        models: list,
      };
    }

    if (backend === 'novelai') {
      const token = getEffectiveImageToken(settings, 'novelai');
      if (!token) {
        return {
          ok: false,
          latencyMs: 0,
          message: '[설정 → 모델 · API]에서 NovelAI Persistent API 토큰(pst-...)을 저장해 주세요.',
          models: LATEST_NOVELAI_MODELS.map((m) => m.id),
        };
      }
      try {
        await resolveRemoteOrJsonCall({
          targetUrl: 'https://api.novelai.net/user/subscription',
          method: 'GET',
          token,
          timeoutMs: 12000,
        });
        return {
          ok: true,
          latencyMs: Math.round(performance.now() - start),
          message: `NovelAI 계정 연결 확인 완료 (${token.slice(0, 6)}... · V5 / V4.5 사용 가능)`,
          models: LATEST_NOVELAI_MODELS.map((m) => m.id),
        };
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'NovelAI 인증 확인에 실패했습니다.';
        return {
          ok: false,
          latencyMs: Math.round(performance.now() - start),
          message: `NovelAI 연결 실패: ${msg}`,
          models: LATEST_NOVELAI_MODELS.map((m) => m.id),
        };
      }
    }

    if (backend === 'forge') {
      const base = normalizeUrl(settings.forgeBaseUrl || 'http://127.0.0.1:7860').replace(
        /\/sdapi\/v1.*$/i,
        ''
      );
      const token = getEffectiveImageToken(settings, 'forge');
      const [modelsRes, samplersRes, schedulersRes] = await Promise.all([
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/sdapi/v1/sd-models`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 10000,
        }),
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/sdapi/v1/samplers`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 8000,
        }).catch(() => null),
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/sdapi/v1/schedulers`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 8000,
        }).catch(() => null),
      ]);
      const models = Array.isArray(modelsRes.data)
        ? (modelsRes.data as Array<{ title?: string; model_name?: string }>)
            .map((m) => m.title || m.model_name || '')
            .filter(Boolean)
        : [];
      const samplers = Array.isArray(samplersRes?.data)
        ? (samplersRes?.data as Array<{ name?: string }>)
            .map((s) => s.name || '')
            .filter(Boolean)
        : [];
      const schedulers = Array.isArray(schedulersRes?.data)
        ? (schedulersRes?.data as Array<{ name?: string; label?: string }>)
            .map((s) => s.name || s.label || '')
            .filter(Boolean)
        : [];
      return {
        ok: true,
        latencyMs: Math.round(performance.now() - start),
        message: `SD WebUI / Forge 연결 성공 · 체크포인트 ${models.length}개 · 샘플러 ${samplers.length}개`,
        models,
        samplers,
        schedulers,
      };
    }

    if (backend === 'comfyui') {
      const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
      const token = getEffectiveImageToken(settings, 'comfyui');
      const [ckptRes, unetRes, clipRes, vaeRes, loraRes, samplerRes, lastWf] = await Promise.all([
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/object_info/CheckpointLoaderSimple`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 12000,
        }),
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/object_info/UNETLoader`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 8000,
        }).catch(() => null),
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/object_info/CLIPLoader`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 8000,
        }).catch(() => null),
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/object_info/VAELoader`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 8000,
        }).catch(() => null),
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/object_info/LoraLoader`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 8000,
        }).catch(() => null),
        resolveRemoteOrJsonCall({
          targetUrl: `${base}/object_info/KSampler`,
          method: 'GET',
          token,
          extraHeaders,
          timeoutMs: 8000,
        }).catch(() => null),
        fetchLastUsedComfyWorkflow(settings).catch(() => null),
      ]);
      const ckptInfo = ckptRes.data as {
        CheckpointLoaderSimple?: {
          input?: { required?: { ckpt_name?: [string[]] } };
        };
      };
      const unetInfo = unetRes?.data as {
        UNETLoader?: {
          input?: { required?: { unet_name?: [string[]] } };
        };
      };
      const clipInfo = clipRes?.data as {
        CLIPLoader?: {
          input?: { required?: { clip_name?: [string[]]; type?: [string[]] } };
        };
      };
      const vaeInfo = vaeRes?.data as {
        VAELoader?: {
          input?: { required?: { vae_name?: [string[]] } };
        };
      };
      const loraInfo = loraRes?.data as {
        LoraLoader?: {
          input?: { required?: { lora_name?: [string[]] } };
        };
      };
      const ksInfo = samplerRes?.data as {
        KSampler?: {
          input?: {
            required?: {
              sampler_name?: [string[]];
              scheduler?: [string[]];
            };
          };
        };
      };
      const ckpts = ckptInfo?.CheckpointLoaderSimple?.input?.required?.ckpt_name?.[0] || [];
      const unets = unetInfo?.UNETLoader?.input?.required?.unet_name?.[0] || [];
      const clips = clipInfo?.CLIPLoader?.input?.required?.clip_name?.[0] || [];
      const clipTypes = clipInfo?.CLIPLoader?.input?.required?.type?.[0] || [];
      const vaes = vaeInfo?.VAELoader?.input?.required?.vae_name?.[0] || [];
      const loras = loraInfo?.LoraLoader?.input?.required?.lora_name?.[0] || [];
      const samplers = ksInfo?.KSampler?.input?.required?.sampler_name?.[0] || [];
      const schedulers = ksInfo?.KSampler?.input?.required?.scheduler?.[0] || [];
      return {
        ok: true,
        latencyMs: Math.round(performance.now() - start),
        message: `ComfyUI 연결 성공 · 체크포인트 ${ckpts.length}개 · UNET ${unets.length}개${
          lastWf ? ` · 최근 워크플로우 감지됨 (${lastWf.summary})` : ''
        }`,
        models: ckpts.length > 0 ? ckpts : unets,
        samplers,
        schedulers,
        hasLastUsedWorkflow: Boolean(lastWf),
        comfyCatalog: {
          checkpoints: ckpts,
          unets,
          clips,
          clipTypes,
          vaes,
          loras,
        },
      };
    }

    // custom_api
    const customUrl = normalizeUrl(settings.customImageApiUrl);
    if (!customUrl) {
      return {
        ok: false,
        latencyMs: 0,
        message: '[설정 → 모델 · API]에서 커스텀 API 엔드포인트 URL을 입력해 주세요.',
      };
    }
    const token = getEffectiveImageToken(settings, 'custom_api');

    if (settings.customImageApiProtocol === 'sdapi') {
      const root = customUrl.replace(/\/sdapi\/v1.*$/i, '');
      const res = await resolveRemoteOrJsonCall({
        targetUrl: `${root}/sdapi/v1/sd-models`,
        method: 'GET',
        token,
        extraHeaders,
        timeoutMs: 12000,
      });
      const models = Array.isArray(res.data)
        ? (res.data as Array<{ title?: string; model_name?: string }>)
            .map((m) => m.title || m.model_name || '')
            .filter(Boolean)
        : [];
      return {
        ok: true,
        latencyMs: Math.round(performance.now() - start),
        message: `커스텀 SDAPI 연결 성공 · 모델 ${models.length}개`,
        models,
      };
    }

    if (settings.customImageApiProtocol === 'gemini_rest') {
      const base = customUrl || 'https://generativelanguage.googleapis.com/v1beta';
      const res = await resolveRemoteOrJsonCall({
        targetUrl: `${base}/models`,
        method: 'GET',
        extraHeaders: {
          ...(token ? { 'x-goog-api-key': token } : {}),
          ...extraHeaders,
        },
        timeoutMs: 12000,
      });
      const models = (
        (res.data as { models?: Array<{ name?: string }> })?.models || []
      )
        .map((m) => (m.name || '').replace(/^models\//, ''))
        .filter((n) => /image|imagen/i.test(n));
      return {
        ok: true,
        latencyMs: Math.round(performance.now() - start),
        message: `Gemini / Imagen 엔드포인트 연결됨 · 이미지 모델 ${models.length}개`,
        models,
      };
    }

    const modelsUrl = deriveModelsUrl(
      customUrl.replace(/\/images\/(generations|edits)$/i, '')
    );
    const res = await resolveRemoteOrJsonCall({
      targetUrl: modelsUrl,
      method: 'GET',
      token,
      extraHeaders,
      timeoutMs: 12000,
    });
    const raw = res.data as { data?: Array<{ id?: string }> };
    const models = (raw?.data || []).map((m) => m.id || '').filter(Boolean);
    return {
      ok: true,
      latencyMs: Math.round(performance.now() - start),
      message: `커스텀 API 연결 성공 · 모델 ${models.length}개 조회됨`,
      models,
    };
  } catch (err) {
    return {
      ok: false,
      latencyMs: Math.round(performance.now() - start),
      message: `연결 확인 실패 (${err instanceof Error ? err.message : '응답 없음'})`,
    };
  }
}

/**
 * Uses the user's active shared LLM to convert Korean natural prompts into English tags or descriptions
 */
export async function enhanceImagePromptWithLlm(
  settings: EngineSettings,
  rawPrompt: string,
  style: 'natural' | 'danbooru'
): Promise<string> {
  const systemInstruction =
    style === 'danbooru'
      ? 'You are an expert anime/illustration prompt engineer for NovelAI Diffusion V5, Illustrious XL, MOSS-Image, and NoobAI. Convert the user input into clean, comma-separated English Danbooru tags (subject, appearance, outfit, pose, camera angle, background, lighting, quality tags). Output ONLY the comma-separated English tags with zero commentary.'
      : 'You are an expert visual prompt director for 2026 diffusion models (FLUX.2, Nano Banana 2.1, GPT-5.4 Image, MOSS-Image, Qwen-Image 2.1, Z-Image Turbo). Translate and enrich the user input into a concise, vivid English visual description covering subject, composition, lighting, atmosphere, and texture. Output ONLY the English prompt with zero commentary.';

  const res = await sendLocalLlmChat(settings, systemInstruction, [
    { role: 'user', content: rawPrompt.trim() },
  ]);
  return res.text.replace(/^["'`]+|["'`]+$/g, '').trim();
}

const GENERIC_QUALITY_TOKENS = new Set([
  'masterpiece',
  'best quality',
  'high quality',
  'absurdres',
  'highres',
  'ultra detailed',
  'ultra-detailed',
  'extremely detailed',
  '8k',
  '4k',
  'official art',
]);

export function cleanRefinedImagePromptOutput(
  raw: string,
  opts?: { stylePrefix?: string; fixedAppearance?: string }
): string {
  let text = (raw || '')
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .replace(/<thought>[\s\S]*?<\/thought>/gi, '')
    .replace(/```[a-zA-Z0-9_-]*\s*([\s\S]*?)```/g, '$1')
    .trim();

  // Strip common conversational preambles if the model added one
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .filter(
      (l) =>
        !/^(here(?:'s| is)|sure[,!.]?|certainly[,!.]?|below is|output|refined prompt|english prompt|translated prompt)\b[:\s-]*/i.test(
          l
        ) || l.includes(',')
    );
  text = lines.join(', ');
  text = text
    .replace(
      /^(?:here(?:'s| is)(?:\s+the)?(?:\s+refined|\s+english)?(?:\s+image)?\s+prompt|prompt|english prompt|translated)\s*:\s*/i,
      ''
    )
    .replace(/^["'`]+|["'`]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();

  const prefixSet = new Set<string>();
  const prefixText = (opts?.stylePrefix || '').trim();
  if (prefixText) {
    for (const part of prefixText.split(',')) {
      const k = part.trim().toLowerCase();
      if (k) prefixSet.add(k);
    }
  }
  const fixedSet = new Set<string>();
  const fixedText = (opts?.fixedAppearance || '').trim();
  if (fixedText) {
    for (const part of fixedText.split(',')) {
      const k = part.trim().toLowerCase();
      if (k) fixedSet.add(k);
    }
  }

  const seen = new Set<string>();
  const deduped = text
    .split(',')
    .map((p) => p.trim())
    .filter(Boolean)
    .filter((token) => {
      const key = token.toLowerCase();
      if (seen.has(key)) return false;
      if (prefixSet.size > 0 && (prefixSet.has(key) || GENERIC_QUALITY_TOKENS.has(key))) {
        return false;
      }
      if (fixedSet.size > 0 && fixedSet.has(key)) {
        return false;
      }
      seen.add(key);
      return true;
    });

  return deduped.join(', ');
}

export async function refineAndTranslateImagePrompt(options: {
  settings: EngineSettings;
  models: LocalModel[];
  rawPrompt: string;
  stylePrefix?: string;
  fixedAppearance?: string;
  engineMode?: PromptRefineEngineMode;
  signal?: AbortSignal;
  onStatus?: (msg: string) => void;
}): Promise<string> {
  const cleanInput = options.rawPrompt.trim();
  if (!cleanInput) {
    throw new Error('다듬을 이미지 프롬프트 초안을 먼저 입력해 주세요.');
  }

  const hasPrefix = Boolean(options.stylePrefix?.trim());
  const hasFixed = Boolean(options.fixedAppearance?.trim());
  const useNatural =
    options.settings.imageBackend === 'openrouter' ||
    options.settings.imageBackend === 'custom_api';

  const systemInstruction = [
    useNatural
      ? 'You are an expert visual prompt director for diffusion & multimodal image generation models (MOSS-Image, FLUX.2, SDXL, Illustrious, Nano Banana). Translate and enrich the user Korean/mixed draft into one vivid, cohesive English image prompt covering subject action, facial expression, outfit details, camera framing/composition, background environment, lighting, and atmosphere.'
      : 'You are an expert anime/illustration prompt engineer for diffusion models (MOSS-Image, SDXL, Illustrious, NovelAI, FLUX). Translate and enrich the user Korean/mixed draft into clean, vivid comma-separated English image prompt tags/phrases covering subject pose/action, facial expression, outfit details, composition/camera angle, background, lighting, and mood.',
    hasPrefix
      ? `A Style Prefix is ALREADY prepended by KORA ("${options.stylePrefix!.trim().slice(0, 220)}"). Do NOT repeat quality tags (like masterpiece, best quality, absurdres) or style tags already covered by that prefix.`
      : '',
    hasFixed
      ? `A character Fixed Appearance is ALREADY prepended by KORA ("${options.fixedAppearance!.trim().slice(0, 260)}"). Do NOT repeat or contradict hair color, eye color, body build, or permanent facial features; focus ONLY on action, expression, outfit details, pose, background, composition, and lighting.`
      : '',
    'CRITICAL: Output ONLY the pure English prompt text. Do NOT include greetings, explanations, labels like "Prompt:", quotation marks, or markdown code fences.',
  ]
    .filter(Boolean)
    .join('\n\n');

  const engineMode: PromptRefineEngineMode =
    options.engineMode || options.settings.promptRefineEngine || 'chat_room';

  let res: { text: string; model: string };
  if (engineMode === 'aicore') {
    const aiCoreSettings: EngineSettings = {
      ...options.settings,
      activeLlmRuntime: 'aicore',
    };
    res = await runWithLocalLlmLifecycle(
      aiCoreSettings,
      options.models,
      () =>
        sendLocalLlmChat(
          aiCoreSettings,
          systemInstruction,
          [{ role: 'user', content: cleanInput }],
          options.signal
        ),
      {
        activityLabel: 'Android AICore로 프롬프트 다듬기 중…',
        onStatus: options.onStatus,
      }
    );
  } else if (engineMode === 'local_main') {
    const installedLocalLlms = options.models.filter(
      (m) =>
        m.category === 'llm' &&
        Boolean(m.filePath) &&
        !isSdVaultModelPath(m.filePath) &&
        ((m.format || '').toUpperCase() === 'GGUF' ||
          (m.format || '').toUpperCase() === 'LITERT' ||
          /\.(gguf|litertlm|task)$/i.test(m.fileName))
    );
    const targetModel =
      installedLocalLlms.find((m) => m.id === options.settings.activeLocalModelId) ||
      installedLocalLlms[0];
    if (!targetModel) {
      throw new Error(
        '설치된 메인 로컬 LLM 모델(GGUF / LiteRT-LM)이 없습니다. [로컬 모델]에서 모델을 추가해 주세요.'
      );
    }
    const isLiteRt =
      (targetModel.format || '').toUpperCase() === 'LITERT' ||
      /\.(litertlm|task)$/i.test(targetModel.fileName);
    const localSettings: EngineSettings = {
      ...options.settings,
      activeLlmRuntime: isLiteRt ? 'litert_native' : 'llama_native',
      activeLocalModelId: targetModel.id,
    };
    res = await runWithLocalLlmLifecycle(
      localSettings,
      options.models,
      () =>
        sendLocalLlmChat(
          localSettings,
          systemInstruction,
          [{ role: 'user', content: cleanInput }],
          options.signal
        ),
      {
        activityLabel: `${targetModel.name || targetModel.fileName}로 프롬프트 다듬기 중…`,
        onStatus: options.onStatus,
      }
    );
  } else if (engineMode === 'remote_api') {
    if (!options.settings.llmBaseUrl.trim() || !options.settings.llmModelName.trim()) {
      throw new Error(
        '원격 API 주소와 모델명이 설정되지 않았습니다. [설정 → 모델 · API]에서 OpenRouter/원격 API를 설정해 주세요.'
      );
    }
    const apiSettings: EngineSettings = {
      ...options.settings,
      activeLlmRuntime: 'api',
    };
    res = await sendLocalLlmChat(
      apiSettings,
      systemInstruction,
      [{ role: 'user', content: cleanInput }],
      options.signal
    );
  } else {
    res = await runWithLocalLlmLifecycle(
      options.settings,
      options.models,
      () =>
        sendLocalLlmChat(
          options.settings,
          systemInstruction,
          [{ role: 'user', content: cleanInput }],
          options.signal
        ),
      {
        activityLabel: '채팅룸 엔진으로 프롬프트 다듬기 · 영문 번역 중…',
        onStatus: options.onStatus,
      }
    );
  }

  const cleaned = cleanRefinedImagePromptOutput(res.text, {
    stylePrefix: options.stylePrefix,
    fixedAppearance: options.fixedAppearance,
  });
  if (!cleaned) {
    throw new Error('LLM이 유효한 영문 프롬프트를 반환하지 않았습니다.');
  }
  return cleaned;
}

/**
 * Extracts a clean visual English scene prompt from recent roleplay dialogue for 1-tap chat illustration.
 * Uses the active LLM if connected, with an automatic non-LLM fallback so offline on-device generation still works.
 */
export async function buildScenePromptFromChat(
  settings: EngineSettings,
  options: {
    charName: string;
    charAppearance?: string;
    fixedAppearance?: string;
    selectedOutfitName?: string;
    selectedOutfitPrompt?: string;
    recentDialogue: string;
    signal?: AbortSignal;
    rethrowOnLlmError?: boolean;
  }
): Promise<string> {
  const cleanDialogue = options.recentDialogue
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 1400);

  const hasLlmConfigured =
    (settings.activeLlmRuntime === 'api' && Boolean(settings.llmBaseUrl.trim() && settings.llmModelName.trim())) ||
    settings.activeLlmRuntime === 'aicore' ||
    ((settings.activeLlmRuntime === 'llama_native' || settings.activeLlmRuntime === 'litert_native') &&
      Boolean(settings.activeLocalModelId));

  const fixedAppearance = options.fixedAppearance?.trim() || '';
  const selectedOutfit = (options.selectedOutfitPrompt || options.selectedOutfitName || '').trim();

  if (hasLlmConfigured && cleanDialogue) {
    try {
      const preferNatural =
        settings.imageBackend === 'openrouter' || settings.imageBackend === 'custom_api';
      const hasFixed = Boolean(fixedAppearance);
      const hasSelectedOutfit = Boolean(selectedOutfit);
      const sysPrompt = hasFixed
        ? preferNatural
          ? hasSelectedOutfit
            ? 'You are an expert visual scene director for multimodal image generation models (Nano Banana, GPT Image, Imagen, FLUX.2). KORA automatically prepends the character fixed physical appearance and selected outfit before your output. Do NOT describe or repeat hair style/color, eye color, body build, facial traits, or clothing. Read the latest chat scene and output ONE concise, vivid English visual description covering ONLY current facial expression, pose/action, camera framing, lighting, and background/environment. Output ONLY the English scene description with zero commentary or markdown.'
            : 'You are an expert visual scene director for multimodal image generation models (Nano Banana, GPT Image, Imagen, FLUX.2). KORA automatically prepends the character fixed physical appearance before your output. Do NOT describe or repeat hair style/color, eye color, body build, or permanent facial traits. Read the latest chat scene and output ONE concise, vivid English visual description covering ONLY facial expression, scene-appropriate clothing, pose/action, camera framing, lighting, and background/environment. Output ONLY the English scene description with zero commentary or markdown.'
          : hasSelectedOutfit
            ? 'You are an expert visual scene prompt generator for anime/illustration diffusion models (SD, ComfyUI, Forge, NovelAI V5, Illustrious XL, MOSS-Image, FLUX.2). KORA automatically prepends the character fixed physical appearance and selected outfit tags before your output. Do NOT repeat hair, eyes, body build, identity traits, or clothing tags. Read the latest chat scene and output ONE concise comma-separated English tag prompt covering ONLY facial expression, pose/action, camera framing, lighting, and background. Output ONLY comma-separated English tags with zero explanation or markdown.'
            : 'You are an expert visual scene prompt generator for anime/illustration diffusion models (SD, ComfyUI, Forge, NovelAI V5, Illustrious XL, MOSS-Image, FLUX.2). KORA automatically prepends the character fixed physical appearance tags before your output. Do NOT repeat hair, eyes, body build, or permanent identity tags. Read the latest chat scene and output ONE concise comma-separated English tag prompt covering ONLY facial expression, scene-appropriate clothing, pose/action, camera framing, lighting, and background. Output ONLY comma-separated English tags with zero explanation or markdown.'
        : preferNatural
          ? 'You are an expert visual scene director for multimodal image generation models (Nano Banana, GPT Image, Imagen, FLUX.2). Read the character profile and latest chat scene, then output ONE concise, vivid English visual description capturing the exact current moment: character appearance, expression, pose, clothing, camera framing, lighting, and background. When Selected Outfit is provided, strictly preserve it without contradicting it. Output ONLY the English visual prompt with zero commentary or markdown.'
          : 'You are an expert visual scene prompt generator for anime/illustration diffusion models (SD, ComfyUI, Forge, NovelAI V5, Illustrious XL, MOSS-Image, FLUX.2). Read the character profile and latest chat scene, then output ONE concise, vivid comma-separated English visual prompt/tags describing the current moment: character appearance, facial expression, pose, clothing, lighting, camera framing, and background. When Selected Outfit is provided, strictly preserve those clothing tags without contradicting them. Output ONLY the English visual prompt/tags with zero explanation or markdown.';
      const userMsg = [
        `Character: ${options.charName}`,
        fixedAppearance
          ? `Fixed Physical Appearance (AUTO-PREPENDED by system — reference only, DO NOT repeat hair/eyes/body traits): ${fixedAppearance.slice(0, 500)}`
          : '',
        selectedOutfit
          ? `Selected Outfit (${options.selectedOutfitName || 'Active'}, ${hasFixed ? 'AUTO-PREPENDED by system — reference only, DO NOT repeat or alter clothing' : 'MUST match'}): ${selectedOutfit.slice(0, 400)}`
          : '',
        !fixedAppearance && options.charAppearance
          ? `Appearance/Traits: ${options.charAppearance.slice(0, 400)}`
          : '',
        `Current Scene:\n${cleanDialogue}`,
      ]
        .filter(Boolean)
        .join('\n\n');

      const res = await sendLocalLlmChat(
        settings,
        sysPrompt,
        [{ role: 'user', content: userMsg }],
        options.signal
      );
      if (options.signal?.aborted) {
        const abortErr = new Error('장면 이미지 생성이 취소되었습니다.');
        abortErr.name = 'AbortError';
        throw abortErr;
      }
      const cleaned = res.text
        .replace(/<think>[\s\S]*?<\/think>/gi, '')
        .replace(/^["'`]+|["'`]+$/g, '')
        .trim();
      if (cleaned) return cleaned;
    } catch (err) {
      if ((err instanceof Error && err.name === 'AbortError') || options.signal?.aborted || options.rethrowOnLlmError) {
        throw err;
      }
      // Fall back smoothly if LLM is busy or unreachable
    }
  }

  // Fallback: when fixedAppearance is configured, Stage 2 prepends fixedAppearance + selectedOutfit separately
  const excerpt = cleanDialogue.slice(0, 260);
  if (fixedAppearance) {
    return ['cinematic anime illustration scene', excerpt].filter(Boolean).join(', ');
  }
  return [
    options.charName,
    selectedOutfit,
    'cinematic anime illustration scene',
    excerpt,
  ]
    .filter(Boolean)
    .join(', ');
}

// ==================== Global Lana (SD Studio) Background Generation Store ====================

export interface SdStudioCompletionEvent {
  id: string;
  dataUrl: string;
  seed: number;
  modelName: string;
  timingSummary: string;
  totalElapsedSec?: number;
  createdAt: string;
  flatDecodeDetected?: boolean;
}

export interface SdStudioGenerationSnapshot {
  generating: boolean;
  cancelling: boolean;
  startedAt: number | null;
  finishedAt: number | null;
  totalElapsedSec: number | null;
  progress: ImageGenerationProgress | null;
  error: string | null;
  resultImageUrl: string;
  resultSeed: number | null;
  resultModelName: string;
  resultTimingSummary: string;
  resultFlatDecodeWarning?: boolean;
  initImageDataUrl: string;
  controlNetImageDataUrl: string;
  ipAdapterImageDataUrl: string;
  photoMakerPreviewDataUrl: string;
}

export interface StartSdStudioGenerationInput {
  settings: EngineSettings;
  prompt: string;
  negativePrompt: string;
  steps: number;
  cfgScale: number;
  sampler: string;
  selectedModelId?: string;
  selectedModelName?: string;
  showDiffusionProcess: boolean;
  initialDiagSummary?: string;
}

interface SdStudioCallbacks {
  getSettings: () => EngineSettings;
  onUpdateSettings: (patch: Partial<EngineSettings>) => void;
  onCompletedToast?: (ev: SdStudioCompletionEvent) => void;
}

let sdGenSnapshot: SdStudioGenerationSnapshot = {
  generating: false,
  cancelling: false,
  startedAt: null,
  finishedAt: null,
  totalElapsedSec: null,
  progress: null,
  error: null,
  resultImageUrl: '',
  resultSeed: null,
  resultModelName: '',
  resultTimingSummary: '',
  initImageDataUrl: '',
  controlNetImageDataUrl: '',
  ipAdapterImageDataUrl: '',
  photoMakerPreviewDataUrl: '',
};
let sdGenAbortController: AbortController | null = null;
let sdGenCallbacks: SdStudioCallbacks | null = null;
const sdGenListeners = new Set<() => void>();

if (typeof window !== 'undefined') {
  const trimSdGenPreview = (ev: Event) => {
    if (sdGenSnapshot.generating) return;
    if (ev.type === 'kora:memory-cleanup') {
      if (sdGenSnapshot.progress) emitSdGenSnapshot({ progress: null });
    } else if (sdGenSnapshot.progress?.previewDataUrl) {
      emitSdGenSnapshot({ progress: { ...sdGenSnapshot.progress, previewDataUrl: undefined } });
    }
  };
  window.addEventListener('kora:engine-memory-trim', trimSdGenPreview);
  window.addEventListener('kora:memory-cleanup', trimSdGenPreview);
}

export type SdStudioLifecycleSnapshot = Omit<SdStudioGenerationSnapshot, 'progress'>;

function stripSdProgress(snap: SdStudioGenerationSnapshot): SdStudioLifecycleSnapshot {
  const { progress: _progress, ...rest } = snap;
  void _progress;
  return rest;
}

let sdLifecycleSnapshot: SdStudioLifecycleSnapshot = stripSdProgress(sdGenSnapshot);
const sdLifecycleListeners = new Set<() => void>();
const sdProgressListeners = new Set<() => void>();

function notifySdListeners(set: Set<() => void>): void {
  set.forEach((fn) => {
    try {
      fn();
    } catch {
      // Ignore subscriber render errors
    }
  });
}

function emitSdGenSnapshot(patch: Partial<SdStudioGenerationSnapshot>): void {
  const prev = sdGenSnapshot;
  const hasLifecycleChange = (Object.keys(patch) as Array<keyof SdStudioGenerationSnapshot>).some(
    (k) => k !== 'progress' && patch[k] !== prev[k]
  );
  sdGenSnapshot = { ...prev, ...patch };
  if (hasLifecycleChange) {
    sdLifecycleSnapshot = stripSdProgress(sdGenSnapshot);
    notifySdListeners(sdLifecycleListeners);
  }
  if (sdGenSnapshot.progress !== prev.progress) {
    notifySdListeners(sdProgressListeners);
  }
  notifySdListeners(sdGenListeners);
}

function subscribeSdLifecycle(listener: () => void): () => void {
  sdLifecycleListeners.add(listener);
  return () => sdLifecycleListeners.delete(listener);
}

function subscribeSdProgress(listener: () => void): () => void {
  sdProgressListeners.add(listener);
  return () => sdProgressListeners.delete(listener);
}

function getSdLifecycleSnapshot(): SdStudioLifecycleSnapshot {
  return sdLifecycleSnapshot;
}

function getSdProgressSnapshot(): ImageGenerationProgress | null {
  return sdGenSnapshot.progress;
}

/** Everything except `progress`: does NOT re-render on progress ticks. */
export function useSdStudioLifecycle(): SdStudioLifecycleSnapshot {
  return useSyncExternalStore(subscribeSdLifecycle, getSdLifecycleSnapshot, getSdLifecycleSnapshot);
}

/** Live progress only: use inside small leaf components. */
export function useSdStudioProgress(): ImageGenerationProgress | null {
  return useSyncExternalStore(subscribeSdProgress, getSdProgressSnapshot, getSdProgressSnapshot);
}

function subscribeSdGen(listener: () => void): () => void {
  sdGenListeners.add(listener);
  return () => sdGenListeners.delete(listener);
}

function getSdGenSnapshot(): SdStudioGenerationSnapshot {
  return sdGenSnapshot;
}

export function useSdStudioGeneration(): SdStudioGenerationSnapshot {
  return useSyncExternalStore(subscribeSdGen, getSdGenSnapshot, getSdGenSnapshot);
}

export function bindSdStudioGenerationCallbacks(callbacks: SdStudioCallbacks): () => void {
  sdGenCallbacks = callbacks;
  return () => {
    if (sdGenCallbacks === callbacks) {
      sdGenCallbacks = null;
    }
  };
}

export function setSdStudioTransientImages(
  patch: Partial<
    Pick<
      SdStudioGenerationSnapshot,
      'initImageDataUrl' | 'controlNetImageDataUrl' | 'ipAdapterImageDataUrl' | 'photoMakerPreviewDataUrl'
    >
  >
): void {
  emitSdGenSnapshot(patch);
}

export function setSdStudioGenerationError(error: string | null): void {
  emitSdGenSnapshot({ error });
}

export function cancelSdStudioGeneration(): void {
  if (!sdGenSnapshot.generating || sdGenSnapshot.cancelling) return;
  emitSdGenSnapshot({ cancelling: true });
  sdGenAbortController?.abort();
}

export async function startSdStudioGeneration(
  input: StartSdStudioGenerationInput
): Promise<void> {
  if (sdGenSnapshot.generating || sdGenAbortController) return;

  const controller = new AbortController();
  sdGenAbortController = controller;
  let latestDiagSummary = input.initialDiagSummary || '';
  const startedAt = Date.now();
  const capturedInput = Object.freeze({
    prompt: String(input.prompt || ''),
    negativePrompt: String(input.negativePrompt || ''),
    steps: input.steps,
    cfgScale: input.cfgScale,
    sampler: String(input.sampler || ''),
    selectedModelName: input.selectedModelName ? String(input.selectedModelName) : '',
    showDiffusionProcess: Boolean(input.showDiffusionProcess),
  });

  emitSdGenSnapshot({
    generating: true,
    cancelling: false,
    startedAt,
    finishedAt: null,
    totalElapsedSec: null,
    error: null,
    resultTimingSummary: '',
    resultFlatDecodeWarning: false,
    progress: {
      step: 0,
      totalSteps: capturedInput.steps,
      percent: 0,
      phase: 'SD 요청 준비 중...',
      diagSummary: latestDiagSummary || undefined,
    },
  });

  // Use `sd` backend for generation inside SdStudioView without clobbering user's global choice
  const sdRunSettings: EngineSettings = {
    ...cloneSettingsForGenerationSnapshot(input.settings),
    imageBackend: 'sd',
  };

  try {
    const res = await runWithImageBackendLifecycle(
      sdRunSettings,
      () =>
        generateStudioImage(sdRunSettings, {
          prompt: capturedInput.prompt,
          negativePrompt: capturedInput.negativePrompt,
          initImageDataUrl: sdGenSnapshot.initImageDataUrl || undefined,
          sdControlNetImageDataUrl: sdGenSnapshot.controlNetImageDataUrl || undefined,
          sdIpAdapterImageDataUrl: sdGenSnapshot.ipAdapterImageDataUrl || undefined,
          signal: controller.signal,
          onProgress: (prog) => {
            if (prog.diagSummary) {
              latestDiagSummary = prog.diagSummary;
            }
            const prev = sdGenSnapshot.progress;
            emitSdGenSnapshot({
              progress: {
                ...prog,
                accelerator: prog.accelerator || prev?.accelerator,
                fallbackReason: prog.fallbackReason || prev?.fallbackReason,
                diagSummary: prog.diagSummary || prev?.diagSummary,
                timingSummary: prog.timingSummary || prev?.timingSummary,
                previewDataUrl: capturedInput.showDiffusionProcess
                  ? prog.previewDataUrl || prev?.previewDataUrl
                  : undefined,
                lastLog: prog.lastLog || prev?.lastLog,
                logTail: prog.logTail || prev?.logTail,
              },
            });
          },
          onSdModelConverted: ({ modelId, field, convertedPath, weightType }) => {
            const liveSettings = sdGenCallbacks?.getSettings() || sdRunSettings;
            const liveStudio = resolveSdStudioSettings(liveSettings.sdStudio);
            const targetField = field === 'checkpointPath' ? 'checkpointPath' : 'diffusionModelPath';
            const nextModels = liveStudio.models.map((m) =>
              m.id === modelId
                ? {
                    ...m,
                    [targetField]: convertedPath,
                    weightType,
                  }
                : m
            );
            sdGenCallbacks?.onUpdateSettings({
              ...(liveStudio.selectedModelId === modelId || !liveStudio.selectedModelId
                ? { sdModelName: convertedPath }
                : {}),
              sdStudio: {
                ...liveStudio,
                models: nextModels,
              },
            });
            syncSdModelsRegistry(nextModels, liveSettings.activeLoras || []);
            if (typeof window !== 'undefined') {
              window.dispatchEvent(new CustomEvent('kora:sd-vault-updated'));
            }
          },
        }),
      {
        signal: controller.signal,
        activityLabel: '온디바이스 이미지 생성 중…',
      }
    );

    if (controller.signal.aborted) return;

    const finishedAt = Date.now();
    const totalElapsedSec = Math.max(0, (finishedAt - startedAt) / 1000);
    const metaSnap = res.generationSnapshot;
    const resolvedModelName = capturedInput.selectedModelName || metaSnap?.model || res.model;
    const createdAt = new Date().toISOString();
    emitSdGenSnapshot({
      finishedAt,
      totalElapsedSec,
      resultImageUrl: res.dataUrl,
      resultSeed: metaSnap?.seed ?? res.seed,
      resultModelName: resolvedModelName,
      resultTimingSummary: res.timingSummary || '',
      resultFlatDecodeWarning: Boolean(res.flatDecodeDetected),
    });

    const dims =
      res.width && res.height
        ? { width: res.width, height: res.height }
        : await probeImageDimensions(res.dataUrl);
    const galleryItem: GeneratedImageItem = {
      id: `sd-img-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      dataUrl: res.dataUrl,
      ...(res.nativePath ? { nativePath: res.nativePath } : {}),
      ...(res.thumbnailDataUrl ? { thumbnailDataUrl: res.thumbnailDataUrl } : {}),
      ...(res.fileSize ? { fileSize: res.fileSize } : {}),
      ...(res.mimeType ? { mimeType: res.mimeType } : {}),
      mediaType: 'image',
      prompt: metaSnap?.prompt || capturedInput.prompt,
      negativePrompt: metaSnap?.negativePrompt ?? capturedInput.negativePrompt,
      width: dims.width,
      height: dims.height,
      steps: metaSnap?.steps ?? capturedInput.steps,
      cfgScale: metaSnap?.cfgScale ?? capturedInput.cfgScale,
      sampler: metaSnap?.sampler || capturedInput.sampler,
      ...(metaSnap?.scheduler ? { scheduler: metaSnap.scheduler } : {}),
      ...(metaSnap?.effectiveCacheMode && metaSnap.effectiveCacheMode !== 'none'
        ? { stepCacheMode: metaSnap.effectiveCacheMode }
        : {}),
      seed: metaSnap?.seed ?? res.seed,
      model: resolvedModelName,
      backend: metaSnap?.backend || res.backend || 'sd',
      source: 'webui',
      createdAt,
    };
    await saveGalleryImageToIdb(galleryItem, { force: true });
    if (typeof window !== 'undefined') {
      window.dispatchEvent(
        new CustomEvent('kora:gallery-updated', { detail: { addedCount: 1 } })
      );
    }
    sdGenCallbacks?.onCompletedToast?.({
      id: galleryItem.id,
      dataUrl: res.dataUrl,
      seed: galleryItem.seed,
      modelName: resolvedModelName,
      timingSummary: res.timingSummary || '',
      totalElapsedSec,
      createdAt,
      ...(res.flatDecodeDetected ? { flatDecodeDetected: true } : {}),
    });
  } catch (err) {
    const finishedAt = Date.now();
    const totalElapsedSec = Math.max(0, (finishedAt - startedAt) / 1000);
    if (err instanceof Error && err.name === 'AbortError') {
      emitSdGenSnapshot({
        finishedAt,
        totalElapsedSec,
        error: '이미지 생성을 중단했습니다.',
      });
    } else {
      const rawErrMsg =
        err instanceof Error ? err.message : '이미지 생성 중 오류가 발생했습니다.';
      const withDiag =
        latestDiagSummary && !rawErrMsg.includes('[KORA-SD]')
          ? `${latestDiagSummary}\n\n${rawErrMsg}`
          : rawErrMsg;
      emitSdGenSnapshot({
        finishedAt,
        totalElapsedSec,
        error: withDiag,
      });
    }
  } finally {
    if (sdGenAbortController === controller) {
      sdGenAbortController = null;
    }
    const finalFinishedAt = sdGenSnapshot.finishedAt ?? Date.now();
    const finalTotalElapsedSec =
      sdGenSnapshot.totalElapsedSec ?? Math.max(0, (finalFinishedAt - startedAt) / 1000);
    emitSdGenSnapshot({
      generating: false,
      cancelling: false,
      finishedAt: finalFinishedAt,
      totalElapsedSec: finalTotalElapsedSec,
      progress: sdGenSnapshot.progress
        ? { ...sdGenSnapshot.progress, previewDataUrl: undefined }
        : null,
    });
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('kora:sd-generation-settled'));
    }
  }
}
