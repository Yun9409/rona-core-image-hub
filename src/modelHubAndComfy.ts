import { getImageHubAdapters, imageHubNativeBridge } from './adapters';
import type { EngineSettings } from './types/studio';
import { normalizeUrl } from './localBackends';
import {
  detectImageMime,
  getEffectiveImageToken,
  resolveRemoteOrJsonCall,
  uint8ToBase64,
  type GenerateImageResult,
} from './imageBackends';
import {
  createHttpStatusError,
  extractRecommendedLoraStrengthFromText,
  getErrorHttpStatus,
  HTML_RESPONSE_ERROR_MESSAGE,
  isLikelyHtmlResponse,
  normalizeLoraTriggerWords,
  parseSafeJsonResponse,
} from './sdStudioHelpers';
import {
  buildComfyWorkflowSchemaCache,
  saveCachedComfyWorkflowSchema,
  type ComfyObjectInfoMap,
  type ComfyPcWorkflowSchemaCache,
} from './comfyWorkflowControls';

export {
  applyComfyWorkflowOverridesToGraph,
  buildComfyOverridesFromExtractedSpec,
  buildComfyWorkflowSchemaCache,
  detectComfyWorkflowControls,
  extractChoicesFromInputSpec,
  getCandidateChoicesForModelField,
  getCandidateLoraChoices,
  getSchemaChoicesForNodeInput,
  loadCachedComfyWorkflowSchema,
  matchComfyAssetInCache,
  saveCachedComfyWorkflowSchema,
  type ComfyDynamicOverrideSpec,
  type ComfyModelFieldRole,
  type ComfyObjectInfoMap,
  type ComfyObjectInfoNode,
  type ComfyPcWorkflowSchemaCache,
  type DetectedComfyLoraNode,
  type DetectedComfyModelField,
  type DetectedComfyModelNode,
  type DetectedComfyWorkflowControls,
  type DetectedPowerLoraNode,
  type DetectedPowerLoraSlot,
  type DetectedSingleLoraNode,
  type DetectedStackLoraNode,
  type DetectedStackLoraSlot,
} from './comfyWorkflowControls';

// ============================================================================
// 1. Unified On-Device & SD/DiT Model Hub (Hugging Face · Civitai)
// ============================================================================

export type HubTargetRole =
  | 'llm'
  | 'mmproj'
  | 'sd_checkpoint'
  | 'sd_dit'
  | 'sd_lora'
  | 'sd_vae'
  | 'sd_encoder'
  | 'sd_upscaler';

export interface HubDownloadItem {
  id: string;
  name: string;
  subtitle: string;
  source: 'huggingface' | 'civitai';
  category: 'llm' | 'encoder' | 'image' | 'lora' | 'vae' | 'upscaler';
  subdir: string;
  fileName: string;
  downloadUrl: string;
  sizeLabel: string;
  sizeMB?: number;
  baseArch: string;
  autoSlot?: 'llm' | 'mmproj' | 'draft';
  runtimeTag?: string;
  repoId?: string;
  targetRole?: HubTargetRole;
  targetVault?: 'sd_vault' | 'llm_vault' | 'kora_models';
  sdCategory?: 'checkpoints' | 'loras' | 'vae' | 'encoders' | 'upscalers';
  civitaiModelId?: number;
  civitaiVersionId?: number;
  civitaiType?: string;
  civitaiBaseModel?: string;
  baseModel?: string;
  thumbnailUrl?: string;
  trainedWords?: string[];
  modelDescriptionSummary?: string;
  recommendedStrength?: number;
  sourceUrl?: string;
}

export type HuggingFaceSearchFilter =
  | 'all'
  | 'gguf'
  | 'litert'
  | 'sd_dit'
  | 'video'
  | 'lora'
  | 'vae'
  | 'encoder'
  | 'upscaler'
  | 'onnx_tflite';
export type HuggingFaceSortOption = 'downloads' | 'likes' | 'lastModified';
export type CivitaiModelTypeFilter =
  | 'all'
  | 'Checkpoint'
  | 'LORA'
  | 'LoCon'
  | 'DoRA'
  | 'VAE'
  | 'TextualInversion'
  | 'Controlnet'
  | 'Upscaler'
  | 'Hypernetwork'
  | 'AestheticGradient'
  | 'Poses'
  | 'Wildcards'
  | 'Workflows'
  | 'MotionModule'
  | 'Other';
export type CivitaiBaseModelFilter = string;
export type CivitaiSortOption = 'Most Downloaded' | 'Highest Rated' | 'Newest';
export type CivitaiPeriodOption = 'AllTime' | 'Day' | 'Week' | 'Month' | 'Year';
export type CivitaiLoraTagFilter =
  | ''
  | 'character'
  | 'style'
  | 'slider'
  | 'concept'
  | 'clothing'
  | 'poses'
  | 'background'
  | 'tool';
export type CivitaiCheckpointTypeFilter = 'all' | 'Standard' | 'Trained' | 'Merge';

export function isCivitaiLoraType(type?: string | null): boolean {
  const norm = (type || '').trim().toLowerCase();
  return norm === 'lora' || norm === 'locon' || norm === 'dora';
}

export const CIVITAI_LORA_TAG_OPTIONS: ReadonlyArray<{
  value: CivitaiLoraTagFilter;
  label: string;
}> = [
  { value: '', label: '전체' },
  { value: 'character', label: 'Character' },
  { value: 'style', label: 'Style' },
  { value: 'slider', label: 'Slider' },
  { value: 'concept', label: 'Concept' },
  { value: 'clothing', label: 'Clothing' },
  { value: 'poses', label: 'Pose' },
  { value: 'background', label: 'Background' },
  { value: 'tool', label: 'Detailer/Tool' },
];

export const CIVITAI_CHECKPOINT_TYPE_OPTIONS: ReadonlyArray<{
  value: CivitaiCheckpointTypeFilter;
  label: string;
}> = [
  { value: 'all', label: '전체' },
  { value: 'Standard', label: 'Standard' },
  { value: 'Trained', label: 'Trained' },
  { value: 'Merge', label: 'Merge' },
];

export const CIVITAI_MODEL_TYPE_OPTIONS: ReadonlyArray<{
  value: CivitaiModelTypeFilter;
  label: string;
}> = [
  { value: 'all', label: '전체' },
  { value: 'Checkpoint', label: 'Checkpoint' },
  { value: 'LORA', label: 'LORA' },
  { value: 'LoCon', label: 'LoCon' },
  { value: 'DoRA', label: 'DoRA' },
  { value: 'VAE', label: 'VAE' },
  { value: 'TextualInversion', label: 'TextualInversion' },
  { value: 'Controlnet', label: 'Controlnet' },
  { value: 'Upscaler', label: 'Upscaler' },
  { value: 'Hypernetwork', label: 'Hypernetwork' },
  { value: 'AestheticGradient', label: 'AestheticGradient' },
  { value: 'Poses', label: 'Poses' },
  { value: 'Wildcards', label: 'Wildcards' },
  { value: 'Workflows', label: 'Workflows' },
  { value: 'MotionModule', label: 'MotionModule' },
  { value: 'Other', label: 'Other' },
];

export const CIVITAI_SORT_OPTIONS: ReadonlyArray<{
  value: CivitaiSortOption;
  label: string;
}> = [
  { value: 'Most Downloaded', label: '최다 다운로드' },
  { value: 'Highest Rated', label: '최고 평점' },
  { value: 'Newest', label: '최신순' },
];

export const CIVITAI_PERIOD_OPTIONS: ReadonlyArray<{
  value: CivitaiPeriodOption;
  label: string;
}> = [
  { value: 'AllTime', label: '전체' },
  { value: 'Day', label: '오늘' },
  { value: 'Week', label: '이번 주' },
  { value: 'Month', label: '이번 달' },
  { value: 'Year', label: '올해' },
];

export interface RecommendedUpscalerSpec {
  id: string;
  name: string;
  fileName: string;
  scale: 2 | 4;
  summary: string;
  sizeLabel: string;
  sizeMB: number;
  downloadUrl: string;
  sourceUrl: string;
}

export const RECOMMENDED_UPSCALER_SPECS: ReadonlyArray<RecommendedUpscalerSpec> = [
  {
    id: 'realesrgan-x4plus',
    name: 'RealESRGAN_x4plus',
    fileName: 'RealESRGAN_x4plus.pth',
    scale: 4,
    summary: '실사·범용 4× 초해상도 업스케일러',
    sizeLabel: '64 MB',
    sizeMB: 64,
    downloadUrl:
      'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
    sourceUrl: 'https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0',
  },
  {
    id: 'realesrgan-x4plus-anime-6b',
    name: 'RealESRGAN_x4plus_anime_6B',
    fileName: 'RealESRGAN_x4plus_anime_6B.pth',
    scale: 4,
    summary: '일러스트·애니메이션 경량 4× 업스케일러',
    sizeLabel: '17 MB',
    sizeMB: 17,
    downloadUrl:
      'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth',
    sourceUrl: 'https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4',
  },
];

export function buildRecommendedUpscalerDownloadItem(
  spec: RecommendedUpscalerSpec
): HubDownloadItem {
  return {
    id: `upscaler-${spec.id}`,
    name: spec.name,
    subtitle: spec.summary,
    source: 'huggingface',
    category: 'upscaler',
    subdir: 'upscalers',
    fileName: spec.fileName,
    downloadUrl: spec.downloadUrl,
    sizeLabel: spec.sizeLabel,
    sizeMB: spec.sizeMB,
    baseArch: 'ESRGAN',
    runtimeTag: '업스케일러',
    targetRole: 'sd_upscaler',
    targetVault: 'sd_vault',
    sdCategory: 'upscalers',
    sourceUrl: spec.sourceUrl,
  };
}

export interface ModelHubLaunchContext {
  tab: 'huggingface' | 'civitai' | 'manage';
  mode?: 'all' | 'llm' | 'image' | 'video' | 'lora' | 'vae' | 'encoder' | 'upscaler' | 'draft';
  manageCategory?: 'all' | 'llm' | 'mmproj' | 'image' | 'lora' | 'vae' | 'encoder' | 'upscaler';
  draftForMainModel?: string;
  hfFilter?: HuggingFaceSearchFilter;
  hfSort?: HuggingFaceSortOption;
  civitaiType?: CivitaiModelTypeFilter;
  civitaiBase?: CivitaiBaseModelFilter;
  civitaiSort?: CivitaiSortOption;
  civitaiPeriod?: CivitaiPeriodOption;
  civitaiTag?: CivitaiLoraTagFilter;
  civitaiCheckpointType?: CivitaiCheckpointTypeFilter;
  query?: string;
  nonce?: number;
}

const ALLOWED_HF_LAUNCH_FILTERS = new Set<HuggingFaceSearchFilter>([
  'all',
  'gguf',
  'litert',
  'sd_dit',
  'video',
  'lora',
  'vae',
  'encoder',
  'upscaler',
  'onnx_tflite',
]);

const ALLOWED_CIVITAI_LAUNCH_TYPES = new Set<CivitaiModelTypeFilter>(
  CIVITAI_MODEL_TYPE_OPTIONS.map((o) => o.value)
);

const ALLOWED_MANAGE_CATEGORIES = new Set<NonNullable<ModelHubLaunchContext['manageCategory']>>([
  'all',
  'llm',
  'mmproj',
  'image',
  'lora',
  'vae',
  'encoder',
  'upscaler',
]);

export function parseModelHubLaunchParams(
  params: Record<string, unknown>
): ModelHubLaunchContext {
  const tab: ModelHubLaunchContext['tab'] =
    params.tab === 'civitai' || params.tab === 'manage' ? params.tab : 'huggingface';
  const rawMode = params.mode;
  const mode: ModelHubLaunchContext['mode'] =
    rawMode === 'all' ||
    rawMode === 'llm' ||
    rawMode === 'image' ||
    rawMode === 'video' ||
    rawMode === 'lora' ||
    rawMode === 'vae' ||
    rawMode === 'encoder' ||
    rawMode === 'upscaler' ||
    rawMode === 'draft'
      ? rawMode
      : 'image';
  const rawFilter = typeof params.hfFilter === 'string' ? params.hfFilter.trim() : '';
  let hfFilter: HuggingFaceSearchFilter | undefined = ALLOWED_HF_LAUNCH_FILTERS.has(
    rawFilter as HuggingFaceSearchFilter
  )
    ? (rawFilter as HuggingFaceSearchFilter)
    : undefined;
  if (!hfFilter && mode === 'video') {
    hfFilter = 'video';
  } else if (!hfFilter && mode === 'upscaler') {
    hfFilter = 'upscaler';
  }
  const rawCivitaiType = typeof params.civitaiType === 'string' ? params.civitaiType.trim() : '';
  const civitaiType: CivitaiModelTypeFilter | undefined = ALLOWED_CIVITAI_LAUNCH_TYPES.has(
    rawCivitaiType as CivitaiModelTypeFilter
  )
    ? (rawCivitaiType as CivitaiModelTypeFilter)
    : mode === 'upscaler' && tab === 'civitai'
      ? 'Upscaler'
      : undefined;
  const rawManageCat = typeof params.manageCategory === 'string' ? params.manageCategory.trim() : '';
  const manageCategory = ALLOWED_MANAGE_CATEGORIES.has(
    rawManageCat as NonNullable<ModelHubLaunchContext['manageCategory']>
  )
    ? (rawManageCat as NonNullable<ModelHubLaunchContext['manageCategory']>)
    : undefined;
  const query = typeof params.query === 'string' ? params.query.trim() : undefined;
  const hfSort: HuggingFaceSortOption | undefined =
    params.hfSort === 'downloads' ||
    params.hfSort === 'likes' ||
    params.hfSort === 'lastModified'
      ? params.hfSort
      : undefined;

  return {
    tab,
    mode,
    ...(manageCategory ? { manageCategory } : {}),
    ...(hfFilter ? { hfFilter } : {}),
    ...(hfSort ? { hfSort } : {}),
    ...(civitaiType ? { civitaiType } : {}),
    ...(query !== undefined ? { query } : {}),
  };
}

const IMAGE_DIFFUSION_TAG_SET = new Set([
  'text-to-image',
  'image-to-image',
  'text-to-video',
  'image-to-video',
  'diffusers',
  'stable-diffusion',
  'stable-diffusion-xl',
  'lora',
  'controlnet',
  'vae',
  'flux',
]);

function isImageDiffusionText(text: string): boolean {
  const lower = text.toLowerCase();
  return (
    lower.includes('stable-diffusion') ||
    lower.includes('stable_diffusion') ||
    lower.includes('diffusers') ||
    lower.includes('text-to-image') ||
    lower.includes('text-to-video') ||
    lower.includes('moss-image') ||
    lower.includes('moss_image') ||
    lower.includes('z-image') ||
    lower.includes('z_image') ||
    lower.includes('qwen-image') ||
    lower.includes('qwen_image') ||
    lower.includes('flux') ||
    lower.includes('sdxl') ||
    lower.includes('sd3') ||
    lower.includes('illustrious') ||
    lower.includes('noobai') ||
    lower.includes('pony') ||
    lower.includes('chroma') ||
    lower.includes('controlnet') ||
    lower.includes('wan2') ||
    lower.includes('t5xxl') ||
    lower.includes('clip_l') ||
    lower.includes('clip_g')
  );
}

/**
 * Curated Edge Gallery on-device model catalog (strictly 4 verified packages, saved under private rona_vault/llm_models/)
 */
export const CURATED_ONDEVICE_PACKAGES: HubDownloadItem[] = [
  {
    id: 'curated-embeddinggemma-2',
    name: 'EmbeddingGemma-2',
    subtitle: 'NPU/GPU · 시맨틱 검색·로어북 임베딩 · LiteRT-LM',
    source: 'huggingface',
    category: 'encoder',
    subdir: 'llm_models',
    fileName: 'embeddinggemma-2-740m.litertlm',
    downloadUrl:
      'https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/resolve/main/embeddinggemma-2-740m.litertlm',
    sizeLabel: '462 MB',
    sizeMB: 462,
    baseArch: 'LLM',
    runtimeTag: 'NPU/GPU · LiteRT',
    repoId: 'litert-community/embeddinggemma-2-740m-litert-lm',
    targetVault: 'llm_vault',
  },
  {
    id: 'curated-tinygarden-270m',
    name: 'TinyGarden-270M',
    subtitle: 'FunctionGemma 270M · 경량 함수·도구 호출 · LiteRT-LM',
    source: 'huggingface',
    category: 'llm',
    subdir: 'llm_models',
    fileName: 'tiny_garden_q8_ekv1024.litertlm',
    downloadUrl:
      'https://huggingface.co/litert-community/functiongemma-270m-ft-tiny-garden/resolve/main/tiny_garden_q8_ekv1024.litertlm',
    sizeLabel: '276 MB',
    sizeMB: 276,
    baseArch: 'LLM',
    autoSlot: 'llm',
    runtimeTag: 'FunctionGemma · LiteRT',
    repoId: 'litert-community/functiongemma-270m-ft-tiny-garden',
    targetVault: 'llm_vault',
  },
  {
    id: 'curated-mobileactions-270m',
    name: 'MobileActions-270M',
    subtitle: 'FunctionGemma 270M · 모바일 액션·에이전트 제어 · LiteRT-LM',
    source: 'huggingface',
    category: 'llm',
    subdir: 'llm_models',
    fileName: 'mobile_actions_q8_ekv1024.litertlm',
    downloadUrl:
      'https://huggingface.co/litert-community/functiongemma-270m-ft-mobile-actions/resolve/main/mobile_actions_q8_ekv1024.litertlm',
    sizeLabel: '276 MB',
    sizeMB: 276,
    baseArch: 'LLM',
    autoSlot: 'llm',
    runtimeTag: 'FunctionGemma · Agent',
    repoId: 'litert-community/functiongemma-270m-ft-mobile-actions',
    targetVault: 'llm_vault',
  },
  {
    id: 'curated-magic-touch',
    name: 'Magic touch',
    subtitle: 'MediaPipe InteractiveSegmenter · 이미지 세그멘테이션 · TFLite',
    source: 'huggingface',
    category: 'encoder',
    subdir: 'llm_models',
    fileName: 'magic_touch.tflite',
    downloadUrl:
      'https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite',
    sizeLabel: '5.9 MB',
    sizeMB: 6,
    baseArch: 'LLM',
    runtimeTag: 'MediaPipe · TFLite',
    targetVault: 'llm_vault',
  },
];

/**
 * Internal fallback URL map strictly for PC ComfyUI-Manager missing-model inspection (ComfyChair).
 * Not exposed in on-device model hub or local model downloads.
 */
const COMFY_PC_WORKFLOW_FALLBACK_URLS: Record<string, string> = {
  'flux2-vae.safetensors':
    'https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae.safetensors',
  'flux2-vae_small.safetensors':
    'https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors',
  'ae.safetensors':
    'https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors',
  'qwen_image_vae.safetensors':
    'https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors',
  't5-v1_1-xxl-encoder-q4_k_m.gguf':
    'https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q4_K_M.gguf',
  'clip_l.safetensors':
    'https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors',
  'sdxl_vae.safetensors':
    'https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl_vae.safetensors',
  'z_image_turbo-q4_k_m.gguf':
    'https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q4_K_M.gguf',
};

export interface HuggingFaceRepoSearchItem {
  repoId: string;
  downloads: number;
  likes: number;
  tags: string[];
  pipelineTag?: string;
  gated?: boolean | string;
  lastModified: string;
  fileCount?: number;
  approxSizeBytes?: number;
  hasGguf?: boolean;
  videoTaskBadges?: Array<'T2V' | 'I2V' | 'V2V'>;
}

export interface NeodragonAssetClassification {
  isCoreVideo: boolean;
  isSsd1bFirstFrame: boolean;
  sdCategory: 'checkpoints' | 'vae' | 'encoders';
  targetRole: 'sd_dit' | 'sd_vae' | 'sd_encoder';
  roleBadge: string;
}

export function isNeodragonLiteRtRepo(repoId: string): boolean {
  const low = (repoId || '').trim().toLowerCase();
  return low === 'litert-community/neo_dragon' || /neo[-_]?dragon/i.test(low);
}

export function classifyNeodragonFile(filePath: string): NeodragonAssetClassification | null {
  const base = (filePath.split('/').pop() || filePath).toLowerCase();
  if (/^dit_stage[0-2].*\.tflite$/i.test(base)) {
    return {
      isCoreVideo: true,
      isSsd1bFirstFrame: false,
      sdCategory: 'checkpoints',
      targetRole: 'sd_dit',
      roleBadge: 'Neodragon DiT',
    };
  }
  if (/^causal_video_vae_(encoder|decoder).*\.tflite$/i.test(base)) {
    return {
      isCoreVideo: true,
      isSsd1bFirstFrame: false,
      sdCategory: 'vae',
      targetRole: 'sd_vae',
      roleBadge: 'Neodragon VAE',
    };
  }
  if (/^(dt5_text_encoder|context_adapter|clip_l_text_encoder|clip_g_text_encoder).*\.tflite$/i.test(base)) {
    return {
      isCoreVideo: true,
      isSsd1bFirstFrame: false,
      sdCategory: 'encoders',
      targetRole: 'sd_encoder',
      roleBadge: 'Neodragon 인코더',
    };
  }
  if (base === 'clip_vocab.json' || base === 'clip_merges.txt' || base === 't5_spiece.model') {
    return {
      isCoreVideo: true,
      isSsd1bFirstFrame: false,
      sdCategory: 'encoders',
      targetRole: 'sd_encoder',
      roleBadge: 'Neodragon 토크나이저',
    };
  }
  if (/^ssd_1b_unet.*\.tflite$/i.test(base)) {
    return {
      isCoreVideo: false,
      isSsd1bFirstFrame: true,
      sdCategory: 'checkpoints',
      targetRole: 'sd_dit',
      roleBadge: 'T2V 첫 프레임 UNet',
    };
  }
  if (/^ssd_1b_vae_decoder.*\.tflite$/i.test(base)) {
    return {
      isCoreVideo: false,
      isSsd1bFirstFrame: true,
      sdCategory: 'vae',
      targetRole: 'sd_vae',
      roleBadge: 'T2V 첫 프레임 VAE',
    };
  }
  if (/^ssd_1b_clip_[lg].*\.tflite$/i.test(base)) {
    return {
      isCoreVideo: false,
      isSsd1bFirstFrame: true,
      sdCategory: 'encoders',
      targetRole: 'sd_encoder',
      roleBadge: 'T2V 첫 프레임 CLIP',
    };
  }
  return null;
}

const CORE_VIDEO_PIPELINE_TAGS = ['text-to-video', 'image-to-video', 'video-to-video'] as const;
const CORE_VIDEO_PIPELINE_SET = new Set<string>(CORE_VIDEO_PIPELINE_TAGS);
const CORE_VIDEO_REPO_RE =
  /(wan[-_. ]?2(\.2|\.1)?|minimax[-_. ]?h3|neo[-_. ]?dragon|ltx[-_. ]?video|hunyuan[-_. ]?video|cogvideo|mochi[-_. ]?1|skyreels|framepack|allegro|ti2v|i2v|t2v|v2v|text[-_ ]?to[-_ ]?video|image[-_ ]?to[-_ ]?video|video[-_ ]?to[-_ ]?video)/i;
const CORE_HF_API_TIMEOUT_MS = 12000;

function isVideoRepoEntry(repo: { repoId: string; tags?: string[]; pipelineTag?: string }): boolean {
  const pipe = (repo.pipelineTag || '').trim().toLowerCase();
  if (CORE_VIDEO_PIPELINE_SET.has(pipe)) return true;
  const tags = (repo.tags || []).map((t) => t.toLowerCase());
  if (tags.some((t) => CORE_VIDEO_PIPELINE_SET.has(t))) return true;
  return CORE_VIDEO_REPO_RE.test(`${repo.repoId} ${tags.join(' ')}`);
}

function inferVideoBadgesForRepo(repo: {
  repoId: string;
  tags?: string[];
  pipelineTag?: string;
}): Array<'T2V' | 'I2V' | 'V2V'> {
  const badges = new Set<'T2V' | 'I2V' | 'V2V'>();
  const pipe = (repo.pipelineTag || '').trim().toLowerCase();
  const normTags = (repo.tags || []).map((t) => t.toLowerCase());
  const text = `${repo.repoId} ${pipe} ${normTags.join(' ')}`.toLowerCase();
  if (pipe === 'text-to-video' || normTags.includes('text-to-video')) badges.add('T2V');
  if (pipe === 'image-to-video' || normTags.includes('image-to-video')) badges.add('I2V');
  if (pipe === 'video-to-video' || normTags.includes('video-to-video')) badges.add('V2V');
  if (/\bti2v\b|t2v.*i2v|i2v.*t2v/i.test(text)) {
    badges.add('T2V');
    badges.add('I2V');
  } else {
    if (/(^|[^a-z0-9])t2v([^a-z0-9]|$)/i.test(text)) badges.add('T2V');
    if (/(^|[^a-z0-9])i2v([^a-z0-9]|$)/i.test(text)) badges.add('I2V');
    if (/(^|[^a-z0-9])v2v([^a-z0-9]|$)/i.test(text)) badges.add('V2V');
  }
  if (badges.size === 0 && (/minimax[-_. ]?h3/i.test(text) || /neo[-_. ]?dragon/i.test(text))) {
    badges.add('T2V');
    badges.add('I2V');
  }
  return Array.from(badges);
}

function hasGgufHintEntry(repo: { repoId: string; tags?: string[]; hasGguf?: boolean }): boolean {
  if (typeof repo.hasGguf === 'boolean') return repo.hasGguf;
  if ((repo.repoId || '').toLowerCase().includes('gguf')) return true;
  return (repo.tags || []).some((t) => t.toLowerCase() === 'gguf');
}

async function fetchCoreHfApiJson(
  targetUrl: string,
  hfToken?: string,
  fetcher?: typeof fetch,
  signal?: AbortSignal,
  timeoutMs = CORE_HF_API_TIMEOUT_MS
): Promise<{ data: unknown; linkHeader?: string | null }> {
  const http = getImageHubAdapters().http;
  const cleanToken = http.sanitizeBearerToken(hfToken || '');
  const useDirect = Boolean(fetcher) || typeof window === 'undefined' || imageHubNativeBridge.isNativeAndroidApp();
  const activeFetch = fetcher || globalThis.fetch;

  const ctrl = new AbortController();
  let timedOut = false;
  const onExternalAbort = () => ctrl.abort();
  if (signal) {
    if (signal.aborted) ctrl.abort();
    else signal.addEventListener('abort', onExternalAbort, { once: true });
  }
  const timer =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          ctrl.abort();
        }, timeoutMs)
      : null;

  try {
    if (useDirect) {
      const headers: Record<string, string> = { Accept: 'application/json' };
      if (cleanToken) headers.Authorization = `Bearer ${cleanToken}`;
      const res = await activeFetch(targetUrl, { method: 'GET', headers, signal: ctrl.signal });
      if (!res.ok) {
        const errText = await res.text().catch(() => '');
        if (
          res.status !== 401 &&
          res.status !== 403 &&
          res.status !== 429 &&
          isLikelyHtmlResponse(res.headers.get('content-type'), errText)
        ) {
          throw new Error(HTML_RESPONSE_ERROR_MESSAGE);
        }
        throw createHttpStatusError(res.status, errText);
      }
      const data = await parseSafeJsonResponse(res);
      return { data, linkHeader: res.headers.get('link') };
    }
    const proxyRes = await activeFetch('/api/image/proxy', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...http.getWebProxyAuthHeaders(),
      },
      body: JSON.stringify({
        targetUrl,
        method: 'GET',
        token: cleanToken,
        extraHeaders: {},
        expectBinary: false,
      }),
      signal: ctrl.signal,
    });
    const proxyJson = await parseSafeJsonResponse<{
      error?: string;
      data?: unknown;
      linkHeader?: string;
    }>(proxyRes);
    if (!proxyRes.ok) {
      throw createHttpStatusError(proxyRes.status, proxyJson.error);
    }
    return {
      data: proxyJson.data,
      linkHeader: typeof proxyJson.linkHeader === 'string' ? proxyJson.linkHeader : null,
    };
  } catch (err) {
    if (timedOut) {
      throw new Error(`Hugging Face 요청 시간 초과 (${Math.round(timeoutMs / 1000)}초)`);
    }
    throw err;
  } finally {
    if (timer !== null) clearTimeout(timer);
    if (signal) signal.removeEventListener('abort', onExternalAbort);
  }
}

function buildCoreVideoHfSearchUrl(opts: {
  search?: string;
  pipelineTag?: string;
  sort: HuggingFaceSortOption;
  limit: number;
  cursor?: string | null;
}): string {
  const params = new URLSearchParams({
    sort: opts.sort,
    direction: '-1',
    limit: String(opts.limit),
  });
  if (opts.search) params.set('search', opts.search);
  if (opts.pipelineTag) params.set('pipeline_tag', opts.pipelineTag);
  if (opts.cursor && opts.cursor.trim()) params.set('cursor', opts.cursor.trim());
  for (const field of ['downloads', 'likes', 'lastModified', 'pipeline_tag', 'tags', 'gated', 'siblings']) {
    params.append('expand[]', field);
  }
  return `https://huggingface.co/api/models?${params.toString()}`;
}

async function fetchNeodragonLiteRtRepoFiles(
  repoId: string,
  hfToken?: string,
  fetcher?: typeof fetch,
  signal?: AbortSignal
): Promise<HuggingFaceRepoFile[]> {
  const treeUrl = `https://huggingface.co/api/models/${encodeURIComponent(repoId).replace(/%2F/gi, '/')}/tree/main`;
  const res = await fetchCoreHfApiJson(treeUrl, hfToken, fetcher, signal);
  const rawList = Array.isArray(res.data)
    ? (res.data as Array<{ type?: string; path?: string; size?: number; lfs?: { size?: number } }>)
    : [];
  const mapped: HuggingFaceRepoFile[] = [];
  for (const entry of rawList) {
    if (entry.type !== 'file' || !entry.path) continue;
    const cls = classifyNeodragonFile(entry.path);
    if (!cls) continue;
    const size = Number(entry.lfs?.size ?? entry.size ?? 0);
    mapped.push({
      path: entry.path,
      size: Number.isFinite(size) ? size : 0,
      downloadUrl: `https://huggingface.co/${repoId}/resolve/main/${entry.path}`,
      targetRole: cls.targetRole,
      targetVault: 'sd_vault',
      sdCategory: cls.sdCategory,
      roleBadge: cls.roleBadge,
    });
  }
  mapped.sort((a, b) => {
    const ca = classifyNeodragonFile(a.path);
    const cb = classifyNeodragonFile(b.path);
    const rankA = ca?.isCoreVideo ? 0 : 1;
    const rankB = cb?.isCoreVideo ? 0 : 1;
    if (rankA !== rankB) return rankA - rankB;
    return a.path.localeCompare(b.path);
  });
  return mapped;
}

export async function searchHuggingFaceVideoModelsPage(options: {
  query: string;
  hfToken?: string;
  hfMirrorBaseUrl?: string;
  limit?: number;
  sort?: HuggingFaceSortOption;
  cursor?: string | null;
  fetcher?: typeof fetch;
  signal?: AbortSignal;
}): Promise<HuggingFaceSearchPageResult> {
  const {
    query,
    hfToken,
    hfMirrorBaseUrl,
    limit = 20,
    sort = 'downloads',
    cursor = null,
    fetcher,
    signal,
  } = options;
  const rawQuery = query.trim();
  const fetchLimit = Math.min(60, Math.max(limit * 2, 20));

  type RawItem = {
    id?: string;
    modelId?: string;
    downloads?: number;
    likes?: number;
    tags?: string[];
    pipeline_tag?: string;
    gated?: boolean | string;
    lastModified?: string;
    siblings?: Array<{ rfilename?: string; size?: number; lfs?: { size?: number } }>;
  };

  const toVideoItem = (raw: RawItem): HuggingFaceRepoSearchItem | null => {
    const repoId = raw.id || raw.modelId || '';
    if (!repoId) return null;
    const tags = Array.isArray(raw.tags) ? raw.tags : [];
    const siblings = Array.isArray(raw.siblings) ? raw.siblings : [];
    const modelFiles = siblings.filter((s) =>
      /\.(gguf|safetensors|sft|ckpt|bin|onnx|tflite|litertlm|task)$/i.test((s.rfilename || '').toLowerCase())
    );
    const targetFiles = modelFiles.length > 0 ? modelFiles : siblings;
    let totalBytes = 0;
    for (const f of targetFiles) {
      const sz = Number(f.size ?? f.lfs?.size ?? 0);
      if (Number.isFinite(sz) && sz > 0) totalBytes += sz;
    }
    const hasGgufFile = siblings.some((s) => (s.rfilename || '').toLowerCase().endsWith('.gguf'));
    return {
      repoId,
      downloads: raw.downloads || 0,
      likes: raw.likes || 0,
      tags,
      pipelineTag: raw.pipeline_tag,
      gated: raw.gated,
      lastModified: (raw.lastModified || '').slice(0, 10),
      ...(siblings.length > 0 ? { fileCount: modelFiles.length > 0 ? modelFiles.length : siblings.length } : {}),
      ...(totalBytes > 0 ? { approxSizeBytes: totalBytes } : {}),
      hasGguf: hasGgufFile || hasGgufHintEntry({ repoId, tags }),
      videoTaskBadges: inferVideoBadgesForRepo({ repoId, tags, pipelineTag: raw.pipeline_tag }),
    };
  };

  if (rawQuery) {
    const url = rewriteHuggingFaceMirrorUrl(
      buildCoreVideoHfSearchUrl({ search: rawQuery, sort, limit: fetchLimit, cursor }),
      hfMirrorBaseUrl
    );
    const safeToken = isTrustedHuggingFaceAuthHost(url, hfMirrorBaseUrl) ? hfToken : undefined;
    const res = await fetchCoreHfApiJson(url, safeToken, fetcher, signal);
    const list = Array.isArray(res.data) ? (res.data as RawItem[]) : [];
    const nextCursor = extractHuggingFaceNextCursor(res.linkHeader ?? undefined);
    const lowerQ = rawQuery.toLowerCase();
    const mapped = list
      .map(toVideoItem)
      .filter((item): item is HuggingFaceRepoSearchItem => {
        if (!item) return false;
        if (item.repoId.toLowerCase().includes(lowerQ)) return true;
        if (isVideoRepoEntry(item)) return true;
        return (item.pipelineTag || '').toLowerCase() !== 'text-generation';
      })
      .slice(0, limit);
    return {
      items: mapped,
      nextCursor,
      hasMore: Boolean(nextCursor) || list.length >= fetchLimit,
    };
  }

  const perCallLimit = Math.min(30, Math.max(limit, 12));
  const urls = [
    ...CORE_VIDEO_PIPELINE_TAGS.map((tag) =>
      rewriteHuggingFaceMirrorUrl(
        buildCoreVideoHfSearchUrl({ pipelineTag: tag, sort, limit: perCallLimit }),
        hfMirrorBaseUrl
      )
    ),
    rewriteHuggingFaceMirrorUrl(
      buildCoreVideoHfSearchUrl({ search: 'Wan2.2 GGUF', sort, limit: perCallLimit }),
      hfMirrorBaseUrl
    ),
    rewriteHuggingFaceMirrorUrl(
      buildCoreVideoHfSearchUrl({ search: 'Neo_Dragon', sort, limit: 8 }),
      hfMirrorBaseUrl
    ),
  ];
  const settled = await Promise.allSettled(
    urls.map((u) =>
      fetchCoreHfApiJson(
        u,
        isTrustedHuggingFaceAuthHost(u, hfMirrorBaseUrl) ? hfToken : undefined,
        fetcher,
        signal
      )
    )
  );
  const byRepo = new Map<string, HuggingFaceRepoSearchItem>();
  let anySucceeded = false;
  for (const outcome of settled) {
    if (outcome.status !== 'fulfilled') continue;
    anySucceeded = true;
    const list = Array.isArray(outcome.value.data) ? (outcome.value.data as RawItem[]) : [];
    for (const raw of list) {
      const item = toVideoItem(raw);
      if (!item || !isVideoRepoEntry(item)) continue;
      if (!byRepo.has(item.repoId)) byRepo.set(item.repoId, item);
    }
  }
  if (!anySucceeded) {
    const firstRejection = settled.find((s): s is PromiseRejectedResult => s.status === 'rejected');
    if (firstRejection) throw firstRejection.reason;
  }
  const merged = Array.from(byRepo.values())
    .sort((a, b) => {
      if (sort === 'likes') return (b.likes || 0) - (a.likes || 0);
      if (sort === 'lastModified') return (b.lastModified || '').localeCompare(a.lastModified || '');
      return (b.downloads || 0) - (a.downloads || 0);
    })
    .slice(0, limit);

  return {
    items: merged,
    nextCursor: null,
    hasMore: byRepo.size > limit,
  };
}

export interface HuggingFaceRepoFile {
  path: string;
  size: number;
  downloadUrl: string;
  targetRole: HubTargetRole;
  targetVault: 'sd_vault' | 'llm_vault' | 'kora_models';
  sdCategory?: 'checkpoints' | 'loras' | 'vae' | 'encoders' | 'upscalers';
  roleBadge: string;
}

export interface HubTokenVerificationResult {
  ok: boolean;
  status?: number;
  username?: string;
  displayName?: string;
  detail?: string;
  message: string;
}

export const DEFAULT_HF_BASE_URL = 'https://huggingface.co';

export const HF_MIRROR_PRESETS: ReadonlyArray<{ label: string; value: string }> = [
  { label: '기본 도메인 · huggingface.co', value: '' },
  { label: 'HF Mirror · hf-mirror.com', value: 'https://hf-mirror.com' },
];

/**
 * Validates and normalizes an optional HTTPS Hugging Face mirror base URL.
 * Rejects non-HTTPS schemes, embedded credentials, and malformed URLs.
 * Returns '' when empty or pointing at the default huggingface.co origin.
 */
export function normalizeHuggingFaceMirrorBaseUrl(mirrorBaseUrl?: string): string {
  const raw = String(mirrorBaseUrl || '').trim();
  if (!raw) return '';
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== 'https:') return '';
    if (!parsed.hostname || parsed.username || parsed.password) return '';
    const host = parsed.hostname.toLowerCase();
    if (host === 'huggingface.co' || host === 'www.huggingface.co') return '';
    const cleanPath = parsed.pathname.replace(/\/+$/, '');
    return `${parsed.origin}${cleanPath === '/' ? '' : cleanPath}`;
  } catch {
    return '';
  }
}

/**
 * Rewrites a huggingface.co URL to the configured HTTPS mirror origin while preserving
 * path, query, and hash. Non-HuggingFace URLs or invalid/non-HTTPS mirrors are left unchanged.
 */
export function rewriteHuggingFaceMirrorUrl(
  rawUrl: string,
  mirrorBaseUrl?: string
): string {
  const cleanUrl = String(rawUrl || '').trim();
  if (!cleanUrl) return rawUrl;
  const normalizedMirror = normalizeHuggingFaceMirrorBaseUrl(mirrorBaseUrl);
  if (!normalizedMirror) return rawUrl;
  try {
    const src = new URL(cleanUrl);
    if (src.protocol !== 'https:' && src.protocol !== 'http:') return rawUrl;
    const host = src.hostname.toLowerCase();
    if (host !== 'huggingface.co' && host !== 'www.huggingface.co') {
      return rawUrl;
    }
    const mirrorParsed = new URL(normalizedMirror);
    const mirrorPathPrefix = mirrorParsed.pathname.replace(/\/+$/, '');
    const srcPath = src.pathname.startsWith('/') ? src.pathname : `/${src.pathname}`;
    return `${mirrorParsed.origin}${mirrorPathPrefix}${srcPath}${src.search}${src.hash}`;
  } catch {
    return rawUrl;
  }
}

/**
 * Security guard: Bearer tokens for Hugging Face may ONLY be attached to HTTPS URLs on
 * huggingface.co (*.huggingface.co) or the exact HTTPS mirror host explicitly configured by the user.
 */
export function isTrustedHuggingFaceAuthHost(
  rawUrl: string,
  mirrorBaseUrl?: string
): boolean {
  try {
    const parsed = new URL(String(rawUrl || '').trim());
    if (parsed.protocol !== 'https:') return false;
    const host = parsed.hostname.toLowerCase();
    if (host === 'huggingface.co' || host.endsWith('.huggingface.co')) {
      return true;
    }
    const normalizedMirror = normalizeHuggingFaceMirrorBaseUrl(mirrorBaseUrl);
    if (!normalizedMirror) return false;
    const mirrorHost = new URL(normalizedMirror).hostname.toLowerCase();
    return Boolean(mirrorHost) && host === mirrorHost;
  } catch {
    return false;
  }
}

export function isHuggingFaceNetworkErrorMessage(errOrMsg: unknown): boolean {
  const text =
    errOrMsg instanceof Error
      ? errOrMsg.message
      : typeof errOrMsg === 'string'
        ? errOrMsg
        : '';
  if (!text) return false;
  if (isGatedAccessErrorMessage(text)) return false;
  if (/저장 공간이 부족|중간에 잘렸|텍스트 인코더 파일|GGUF|safetensors|취소/i.test(text)) {
    return false;
  }
  return /timeout|timed out|시간\s*초과|시간이\s*초과|failed to fetch|network|econnreset|econnrefused|enotfound|etimedout|socket|connect|eof|ssl|tls|unreachable|unknownhost|연결|네트워크|응답하지 않습니다/i.test(
    text
  );
}

export function appendHuggingFaceMirrorHint(
  message: string,
  isHuggingFace: boolean,
  currentMirrorBaseUrl?: string
): string {
  const clean = String(message || '').trim();
  if (!isHuggingFace || !clean) return clean;
  if (clean.includes('미러')) return clean;
  if (!isHuggingFaceNetworkErrorMessage(clean)) return clean;
  const hasMirror = Boolean(normalizeHuggingFaceMirrorBaseUrl(currentMirrorBaseUrl));
  const hint = hasMirror
    ? '설정에서 다른 Hugging Face 미러 또는 기본 도메인(huggingface.co)으로 전환해 다시 시도해 보세요.'
    : '네트워크 연결이 불안정하다면 설정에서 Hugging Face 미러(예: hf-mirror.com)로 전환해 다시 시도해 보세요.';
  return `${clean} (${hint})`;
}

export function isGatedAccessErrorMessage(errOrMsg: unknown, httpStatus?: number): boolean {
  const effectiveStatus =
    typeof httpStatus === 'number' ? httpStatus : getErrorHttpStatus(errOrMsg);
  if (effectiveStatus === 401 || effectiveStatus === 403) return true;
  const text =
    errOrMsg instanceof Error
      ? errOrMsg.message
      : typeof errOrMsg === 'string'
        ? errOrMsg
        : '';
  return /\b(401|403)\b|unauthorized|forbidden|gated|접근 토큰이 필요한|인증이 필요합니다|접근 권한이 없습니다/i.test(
    text
  );
}

export function formatHubBytesLabel(sizeBytes: number): string {
  if (!Number.isFinite(sizeBytes) || sizeBytes <= 0) return '용량 미상';
  const mb = sizeBytes / (1024 * 1024);
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(2)} GB`;
  }
  if (mb >= 1) {
    return `${Math.round(mb)} MB`;
  }
  return `${Math.max(1, Math.round(sizeBytes / 1024))} KB`;
}

export async function verifyHuggingFaceToken(
  hfToken: string,
  hfMirrorBaseUrl?: string
): Promise<HubTokenVerificationResult> {
  const clean = (hfToken || '').trim().replace(/^Bearer\s+/i, '').trim();
  if (!clean) {
    return { ok: false, message: '검증할 HuggingFace Access Token을 입력해 주세요.' };
  }
  const targetUrl = rewriteHuggingFaceMirrorUrl(
    'https://huggingface.co/api/whoami-v2',
    hfMirrorBaseUrl
  );
  const safeToken = isTrustedHuggingFaceAuthHost(targetUrl, hfMirrorBaseUrl) ? clean : '';
  try {
    const res = await resolveRemoteOrJsonCall({
      targetUrl,
      method: 'GET',
      token: safeToken,
      noCache: true,
      timeoutMs: 12000,
    });
    const data = (res.data || {}) as {
      name?: string;
      fullname?: string;
      type?: string;
      auth?: { accessToken?: { displayName?: string; role?: string } };
    };
    const username = (data.name || '').trim();
    if (!username) {
      return {
        ok: false,
        message: '토큰 응답에서 HuggingFace 계정 정보를 확인하지 못했습니다.',
      };
    }
    const role =
      data.auth?.accessToken?.role || data.auth?.accessToken?.displayName || '';
    return {
      ok: true,
      username,
      displayName: data.fullname || username,
      detail: role,
      message: `유효한 토큰입니다 · 계정: @${username}${role ? ` (${role})` : ''}`,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (isGatedAccessErrorMessage(err)) {
      return {
        ok: false,
        status: 401,
        message: '유효하지 않거나 만료된 HuggingFace Access Token입니다.',
      };
    }
    return {
      ok: false,
      message: `HuggingFace 토큰 검증 실패: ${msg}`,
    };
  }
}

export async function verifyCivitaiApiKey(
  civitaiKey: string
): Promise<HubTokenVerificationResult> {
  const clean = (civitaiKey || '').trim().replace(/^Bearer\s+/i, '').trim();
  if (!clean) {
    return { ok: false, message: '검증할 Civitai API Key를 입력해 주세요.' };
  }
  try {
    const res = await resolveRemoteOrJsonCall({
      targetUrl: 'https://civitai.com/api/v1/me',
      method: 'GET',
      token: clean,
      noCache: true,
      timeoutMs: 12000,
    });
    const data = (res.data || {}) as {
      id?: number;
      username?: string;
      tier?: string;
      status?: string;
    };
    const username = (data.username || (data.id ? `user#${data.id}` : '')).trim();
    if (!username) {
      return {
        ok: false,
        message: 'Civitai 계정 정보를 확인하지 못했습니다. API Key를 다시 확인해 주세요.',
      };
    }
    const detail = [data.tier, data.status].filter(Boolean).join(' · ');
    return {
      ok: true,
      username,
      detail,
      message: `유효한 API Key입니다 · 계정: @${username}${detail ? ` (${detail})` : ''}`,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (isGatedAccessErrorMessage(err)) {
      return {
        ok: false,
        status: 401,
        message: '유효하지 않거나 만료된 Civitai API Key입니다.',
      };
    }
    return {
      ok: false,
      message: `Civitai 키 검증 실패: ${msg}`,
    };
  }
}

export function classifyHuggingFaceFile(
  repoId: string,
  filePath: string,
  repoTags: string[] = [],
  activeFilter: HuggingFaceSearchFilter = 'all'
): {
  targetRole: HubTargetRole;
  targetVault: 'sd_vault' | 'llm_vault';
  sdCategory?: 'checkpoints' | 'loras' | 'vae' | 'encoders' | 'upscalers';
  roleBadge: string;
} {
  const lowerPath = filePath.toLowerCase();
  const baseName = lowerPath.split('/').pop() || lowerPath;
  const lowerRepo = repoId.toLowerCase();
  const normTags = repoTags.map((t) => t.toLowerCase());

  if (
    activeFilter === 'upscaler' ||
    (/\.(pth|safetensors|gguf)$/i.test(baseName) &&
      /(esrgan|realesrgan|upscal|ultrasharp|remacri|swinir|nomos8k|4x[_-]|2x[_-]|x4plus|x2plus)/i.test(
        `${lowerRepo} ${lowerPath}`
      ))
  ) {
    return {
      targetRole: 'sd_upscaler',
      targetVault: 'sd_vault',
      sdCategory: 'upscalers',
      roleBadge: '업스케일러',
    };
  }

  if (/\.(litertlm|task)$/i.test(baseName)) {
    return {
      targetRole: 'llm',
      targetVault: 'llm_vault',
      roleBadge: 'LiteRT',
    };
  }
  if (/\.(tflite|onnx)$/i.test(baseName)) {
    return {
      targetRole: 'llm',
      targetVault: 'llm_vault',
      roleBadge: 'TFLite/ONNX',
    };
  }

  const isMmproj =
    baseName.includes('mmproj') ||
    baseName.includes('vision-proj') ||
    baseName.includes('vision_proj') ||
    baseName.includes('visual-proj') ||
    baseName.includes('projector');

  const repoIsDiffusion =
    activeFilter === 'sd_dit' ||
    activeFilter === 'lora' ||
    activeFilter === 'vae' ||
    activeFilter === 'encoder' ||
    normTags.some((t) => IMAGE_DIFFUSION_TAG_SET.has(t)) ||
    isImageDiffusionText(lowerRepo);

  const fileIsDiffusion =
    /\.(safetensors|sft|ckpt)$/i.test(baseName) ||
    baseName === 'tokenizer.json' ||
    (baseName.endsWith('.gguf') && (repoIsDiffusion || isImageDiffusionText(lowerPath)));

  if (!fileIsDiffusion) {
    if (isMmproj) {
      return {
        targetRole: 'mmproj',
        targetVault: 'llm_vault',
        roleBadge: '비전 mmproj',
      };
    }
    return {
      targetRole: 'llm',
      targetVault: 'llm_vault',
      roleBadge: 'LLM (GGUF)',
    };
  }

  // Image / Diffusion classification (saved strictly into rona_vault/sd_models/*)
  if (
    activeFilter === 'encoder' ||
    baseName === 'tokenizer.json' ||
    /(^|[/_-])(text_encoders?|encoders?|clip_l|clip-l|clip_g|clip-g|t5xxl|t5-v1_1-xxl|umt5|clip_vision)([/_.-]|$)/i.test(
      lowerPath
    ) ||
    (isMmproj && repoIsDiffusion)
  ) {
    return {
      targetRole: 'sd_encoder',
      targetVault: 'sd_vault',
      sdCategory: 'encoders',
      roleBadge: 'SD/DiT 인코더',
    };
  }

  if (
    activeFilter === 'vae' ||
    normTags.includes('vae') ||
    /(^|[/_-])(vae|taesd|ae\.safetensors|flux2?-vae|sdxl_vae|qwen_image_vae)([/_.-]|$)/i.test(
      lowerPath
    )
  ) {
    return {
      targetRole: 'sd_vae',
      targetVault: 'sd_vault',
      sdCategory: 'vae',
      roleBadge: 'VAE',
    };
  }

  if (
    activeFilter === 'lora' ||
    normTags.includes('lora') ||
    /(^|[/_-])(loras?|lycoris|locon|dora)([/_.-]|$)/i.test(lowerPath)
  ) {
    return {
      targetRole: 'sd_lora',
      targetVault: 'sd_vault',
      sdCategory: 'loras',
      roleBadge: 'LoRA',
    };
  }

  const isDit =
    /\b(dit|flux|moss|qwen[-_ ]?image|z[-_ ]?image|chroma|wan|ltx|lumina|hidream|anima|sd3)\b/i.test(
      `${lowerRepo} ${lowerPath} ${normTags.join(' ')}`
    ) || baseName.endsWith('.gguf');

  if (isDit) {
    return {
      targetRole: 'sd_dit',
      targetVault: 'sd_vault',
      sdCategory: 'checkpoints',
      roleBadge: 'DiT · q4_0',
    };
  }

  return {
    targetRole: 'sd_checkpoint',
    targetVault: 'sd_vault',
    sdCategory: 'checkpoints',
    roleBadge: 'Checkpoint',
  };
}

export interface HuggingFaceSearchPageResult {
  items: HuggingFaceRepoSearchItem[];
  nextCursor: string | null;
  hasMore: boolean;
}

function extractHuggingFaceNextCursor(linkHeader?: string): string | null {
  if (!linkHeader) return null;
  const match = linkHeader.match(/<([^>]+)>\s*;\s*rel=["']?next["']?/i);
  if (!match?.[1]) return null;
  try {
    const parsed = new URL(match[1]);
    return parsed.searchParams.get('cursor') || null;
  } catch {
    return null;
  }
}

export async function searchHuggingFaceModelsPage(options: {
  query: string;
  hfToken?: string;
  hfMirrorBaseUrl?: string;
  limit?: number;
  filter?: HuggingFaceSearchFilter;
  sort?: HuggingFaceSortOption;
  cursor?: string | null;
  fetcher?: typeof fetch;
  signal?: AbortSignal;
}): Promise<HuggingFaceSearchPageResult> {
  if (options.filter === 'video') {
    return searchHuggingFaceVideoModelsPage(options);
  }
  const {
    query,
    hfToken,
    hfMirrorBaseUrl,
    limit = 20,
    filter = 'all',
    sort = 'downloads',
    cursor = null,
  } = options;
  const rawQuery = query.trim();
  let effectiveQuery = rawQuery;
  if (filter === 'gguf') {
    effectiveQuery = rawQuery ? (/gguf/i.test(rawQuery) ? rawQuery : `${rawQuery} gguf`) : 'qwen3 gguf';
  } else if (filter === 'litert') {
    effectiveQuery = rawQuery
      ? /litert|task|gemma/i.test(rawQuery)
        ? rawQuery
        : `${rawQuery} litert`
      : 'litert-community';
  } else if (filter === 'sd_dit') {
    effectiveQuery = rawQuery || 'flux gguf';
  } else if (filter === 'lora') {
    effectiveQuery = rawQuery ? (/lora/i.test(rawQuery) ? rawQuery : `${rawQuery} lora`) : 'lora';
  } else if (filter === 'vae') {
    effectiveQuery = rawQuery ? (/vae/i.test(rawQuery) ? rawQuery : `${rawQuery} vae`) : 'sdxl vae';
  } else if (filter === 'encoder') {
    effectiveQuery = rawQuery
      ? /clip|t5|umt5|encoder/i.test(rawQuery)
        ? rawQuery
        : `${rawQuery} text encoder`
      : 'flux text encoder';
  } else if (filter === 'upscaler') {
    effectiveQuery = rawQuery
      ? /esrgan|upscal|swinir|ultrasharp|4x|2x/i.test(rawQuery)
        ? rawQuery
        : `${rawQuery} esrgan`
      : 'RealESRGAN';
  } else if (filter === 'onnx_tflite') {
    effectiveQuery = rawQuery
      ? /onnx|tflite/i.test(rawQuery)
        ? rawQuery
        : `${rawQuery} onnx`
      : 'onnx';
  } else if (!rawQuery) {
    effectiveQuery = 'gguf';
  }

  const fetchLimit = Math.min(100, Math.max(limit * 2, 24));
  const params = new URLSearchParams({
    search: effectiveQuery,
    sort,
    direction: '-1',
    limit: String(fetchLimit),
  });
  if (filter === 'gguf') {
    params.set('filter', 'gguf');
  } else if (filter === 'sd_dit' && !rawQuery) {
    params.set('filter', 'text-to-image');
  } else if (filter === 'lora') {
    params.set('filter', 'lora');
  }
  if (cursor && cursor.trim()) {
    params.set('cursor', cursor.trim());
  }
  const url = rewriteHuggingFaceMirrorUrl(
    `https://huggingface.co/api/models?${params.toString()}`,
    hfMirrorBaseUrl
  );
  const res = await resolveRemoteOrJsonCall({
    targetUrl: url,
    method: 'GET',
    token: isTrustedHuggingFaceAuthHost(url, hfMirrorBaseUrl) ? hfToken : undefined,
    timeoutMs: 15000,
  });
  const list = Array.isArray(res.data) ? res.data : [];
  const nextCursor = extractHuggingFaceNextCursor(res.linkHeader);
  const items = (
    list as Array<{
      id?: string;
      modelId?: string;
      downloads?: number;
      likes?: number;
      tags?: string[];
      pipeline_tag?: string;
      gated?: boolean | string;
      lastModified?: string;
    }>
  )
    .filter((item) => {
      const repoId = item.id || item.modelId || '';
      if (!repoId) return false;
      const tags = (item.tags || []).map((t) => t.toLowerCase());
      const pipe = (item.pipeline_tag || '').toLowerCase();
      const isDiff =
        tags.some((t) => IMAGE_DIFFUSION_TAG_SET.has(t)) ||
        pipe === 'text-to-image' ||
        pipe === 'image-to-image' ||
        isImageDiffusionText(repoId);

      if (filter === 'gguf' || filter === 'litert' || filter === 'onnx_tflite') {
        if (isDiff) return false;
      } else if (filter === 'sd_dit') {
        if (
          !isDiff &&
          !tags.includes('safetensors') &&
          !tags.includes('gguf') &&
          pipe === 'text-generation'
        ) {
          return false;
        }
      } else if (filter === 'lora') {
        if (
          !tags.includes('lora') &&
          !/(lora|lycoris|locon|dora)/i.test(repoId) &&
          pipe === 'text-generation'
        ) {
          return false;
        }
      } else if (filter === 'vae') {
        if (
          !tags.includes('vae') &&
          !/(vae|taesd|\bae\b)/i.test(repoId) &&
          pipe === 'text-generation'
        ) {
          return false;
        }
      } else if (filter === 'encoder') {
        if (
          !/(clip|t5|umt5|encoder|mmproj|tokenizer)/i.test(`${repoId} ${tags.join(' ')}`) &&
          pipe === 'text-generation'
        ) {
          return false;
        }
      }
      return true;
    })
    .map((item) => {
      const repoId = item.id || item.modelId || '';
      const tags = item.tags || [];
      return {
        repoId,
        downloads: item.downloads || 0,
        likes: item.likes || 0,
        tags,
        pipelineTag: item.pipeline_tag,
        gated: item.gated,
        lastModified: (item.lastModified || '').slice(0, 10),
        hasGguf: hasGgufHintEntry({ repoId, tags }),
        videoTaskBadges: inferVideoBadgesForRepo({ repoId, tags, pipelineTag: item.pipeline_tag }),
      };
    })
    .slice(0, limit);

  return {
    items,
    nextCursor,
    hasMore: Boolean(nextCursor) || list.length >= fetchLimit,
  };
}

export async function searchHuggingFaceModels(
  query: string,
  hfToken?: string,
  limit = 20,
  filter: HuggingFaceSearchFilter = 'all',
  sort: HuggingFaceSortOption = 'downloads'
): Promise<HuggingFaceRepoSearchItem[]> {
  const page = await searchHuggingFaceModelsPage({
    query,
    hfToken,
    limit,
    filter,
    sort,
  });
  return page.items;
}

export async function fetchHuggingFaceRepoFiles(
  repoId: string,
  hfToken?: string,
  filter: HuggingFaceSearchFilter = 'all',
  hintTags: string[] = [],
  fetcher?: typeof fetch,
  signal?: AbortSignal,
  hfMirrorBaseUrl?: string
): Promise<HuggingFaceRepoFile[]> {
  if (isNeodragonLiteRtRepo(repoId)) {
    const neoFiles = await fetchNeodragonLiteRtRepoFiles(repoId, hfToken, fetcher, signal).catch(() => []);
    if (neoFiles.length > 0) {
      return neoFiles.map((f) => ({
        ...f,
        downloadUrl: rewriteHuggingFaceMirrorUrl(f.downloadUrl, hfMirrorBaseUrl),
      }));
    }
  }
  const effectiveFilter: HuggingFaceSearchFilter = filter === 'video' ? 'sd_dit' : filter;
  const effectiveHintTags =
    filter === 'video' ? Array.from(new Set([...hintTags, 'text-to-video', 'video'])) : hintTags;
  // Primary: /api/models/{repoId}?blobs=true (works on any default branch, includes file sizes & gated check)
  const modelMetaUrl = rewriteHuggingFaceMirrorUrl(
    `https://huggingface.co/api/models/${repoId}?blobs=true`,
    hfMirrorBaseUrl
  );
  let rawEntries: Array<{ path: string; size: number }> = [];
  let mergedTags: string[] = [...effectiveHintTags];

  const metaRes = await resolveRemoteOrJsonCall({
    targetUrl: modelMetaUrl,
    method: 'GET',
    token: isTrustedHuggingFaceAuthHost(modelMetaUrl, hfMirrorBaseUrl) ? hfToken : undefined,
    timeoutMs: 15000,
  });
  const metaObj = (metaRes.data || {}) as {
    tags?: string[];
    pipeline_tag?: string;
    siblings?: Array<{ rfilename?: string; size?: number; lfs?: { size?: number } }>;
  };
  if (Array.isArray(metaObj.tags)) {
    mergedTags = Array.from(new Set([...mergedTags, ...metaObj.tags]));
  }
  if (metaObj.pipeline_tag) {
    mergedTags.push(metaObj.pipeline_tag);
  }
  if (Array.isArray(metaObj.siblings) && metaObj.siblings.length > 0) {
    rawEntries = metaObj.siblings
      .filter((s) => Boolean(s.rfilename))
      .map((s) => ({
        path: s.rfilename || '',
        size: s.size ?? s.lfs?.size ?? 0,
      }));
  }

  // Fallback to /tree/main if siblings lacked byte sizes
  if (rawEntries.length === 0 || rawEntries.every((e) => e.size === 0)) {
    try {
      const treeUrl = rewriteHuggingFaceMirrorUrl(
        `https://huggingface.co/api/models/${repoId}/tree/main?recursive=true`,
        hfMirrorBaseUrl
      );
      const treeRes = await resolveRemoteOrJsonCall({
        targetUrl: treeUrl,
        method: 'GET',
        token: isTrustedHuggingFaceAuthHost(treeUrl, hfMirrorBaseUrl) ? hfToken : undefined,
        timeoutMs: 15000,
      });
      const treeList = Array.isArray(treeRes.data) ? treeRes.data : [];
      const fromTree = (treeList as Array<{ type?: string; path?: string; size?: number; lfs?: { size?: number } }>)
        .filter((f) => f.type === 'file' && Boolean(f.path))
        .map((f) => ({
          path: f.path || '',
          size: f.size ?? f.lfs?.size ?? 0,
        }));
      if (fromTree.length > 0) {
        rawEntries = fromTree;
      }
    } catch {
      // Keep metaObj.siblings fallback
    }
  }

  return rawEntries
    .filter((f) => {
      if (!f.path) return false;
      const lower = f.path.toLowerCase();
      const base = lower.split('/').pop() || lower;
      if (effectiveFilter === 'gguf') {
        if (!lower.endsWith('.gguf')) return false;
        if (isImageDiffusionText(lower) && !base.includes('mmproj')) return false;
      } else if (effectiveFilter === 'litert') {
        if (!/\.(litertlm|task)$/i.test(lower)) return false;
      } else if (effectiveFilter === 'sd_dit') {
        if (!(/\.(safetensors|sft|gguf|ckpt)$/i.test(lower) || base === 'tokenizer.json')) {
          return false;
        }
      } else if (effectiveFilter === 'lora' || effectiveFilter === 'vae') {
        if (!/\.(safetensors|sft|ckpt)$/i.test(lower)) return false;
      } else if (effectiveFilter === 'encoder') {
        if (!(/\.(safetensors|sft|gguf|ckpt)$/i.test(lower) || base === 'tokenizer.json')) {
          return false;
        }
      } else if (effectiveFilter === 'upscaler') {
        if (!/\.(pth|safetensors|gguf)$/i.test(lower)) return false;
      } else if (effectiveFilter === 'onnx_tflite') {
        if (!/\.(onnx|tflite)$/i.test(lower)) return false;
      } else {
        if (
          !(
            /\.(gguf|litertlm|task|safetensors|sft|ckpt|pth|onnx|tflite)$/i.test(lower) ||
            base === 'tokenizer.json'
          )
        ) {
          return false;
        }
      }
      return true;
    })
    .map((f) => {
      const cls = classifyHuggingFaceFile(repoId, f.path, mergedTags, effectiveFilter);
      const lowerPath = f.path.toLowerCase();
      const roleBadge =
        filter === 'video' && (cls.targetRole === 'sd_dit' || cls.targetRole === 'sd_checkpoint')
          ? lowerPath.endsWith('.gguf')
            ? '영상 GGUF'
            : '영상 모델'
          : cls.roleBadge;
      return {
        path: f.path,
        size: f.size || 0,
        downloadUrl: rewriteHuggingFaceMirrorUrl(
          `https://huggingface.co/${repoId}/resolve/main/${f.path
            .split('/')
            .map((seg) => encodeURIComponent(seg))
            .join('/')}`,
          hfMirrorBaseUrl
        ),
        targetRole: cls.targetRole,
        targetVault: cls.targetVault,
        sdCategory: cls.sdCategory,
        roleBadge,
      };
    })
    .sort((a, b) => (a.size || Number.MAX_SAFE_INTEGER) - (b.size || Number.MAX_SAFE_INTEGER))
    .slice(0, 60);
}

// ============================================================================
// 1B. Civitai REST API v1 Search & Model Versions Mapper
// ============================================================================

export interface CivitaiBaseModelGroup {
  group: string;
  models: string[];
}

export const CIVITAI_DEFAULT_BASE_MODEL_GROUPS: ReadonlyArray<CivitaiBaseModelGroup> = [
  {
    group: 'SDXL / 애니',
    models: [
      'Illustrious',
      'NoobAI',
      'Pony',
      'Pony V7',
      'SDXL 1.0',
      'SDXL 0.9',
      'SDXL 1.0 LCM',
      'SDXL Distilled',
      'SDXL Turbo',
      'SDXL Lightning',
      'SDXL Hyper',
      'Animagine',
    ],
  },
  {
    group: 'Black Forest Labs',
    models: [
      'Flux.1 D',
      'Flux.1 S',
      'Flux.1 Kontext',
      'Flux.1 Krea',
      'Flux.2 D',
      'Flux.2 Klein 9B',
      'Flux.2 Klein 9B-base',
      'Flux.2 Klein 4B',
      'Flux.2 Klein 4B-base',
      'Flux.3',
      'Flux.3 Klein',
      'Flux.3 Klein-base',
      'Flux 3 Video',
    ],
  },
  {
    group: 'Krea AI',
    models: ['Krea 2', 'Krea 2 Turbo', 'Krea 3'],
  },
  {
    group: 'Anima',
    models: ['Anima'],
  },
  {
    group: 'AuraFlow',
    models: ['AuraFlow'],
  },
  {
    group: 'Chroma',
    models: ['Chroma'],
  },
  {
    group: 'Qwen / 차세대 DiT',
    models: [
      'Qwen',
      'Qwen 2',
      'Qwen 2.1',
      'Qwen 3',
      'HiDream',
      'HiDream-O1',
      'Kolors',
      'Lumina',
      'ZImageTurbo',
      'ZImageBase',
      'MOSS Image',
      'PixArt a',
      'PixArt E',
      'Playground v2',
      'Hunyuan 1',
      'Stable Cascade',
    ],
  },
  {
    group: 'SD',
    models: [
      'SD 1.5',
      'SD 1.5 LCM',
      'SD 1.5 Hyper',
      'SD 1.4',
      'SD 2.0',
      'SD 2.0 768',
      'SD 2.1',
      'SD 2.1 768',
      'SD 2.1 Unclip',
      'SD 3',
      'SD 3.5',
      'SD 3.5 Large',
      'SD 3.5 Large Turbo',
      'SD 3.5 Medium',
    ],
  },
  {
    group: 'Video',
    models: [
      'Wan Video',
      'Wan Video 1.3B t2v',
      'Wan Video 14B t2v',
      'Wan Video 14B i2v 480p',
      'Wan Video 14B i2v 720p',
      'Wan Video 2.2 TI2V-5B',
      'Wan Video 2.2 I2V-A14B',
      'Wan Video 2.2 T2V-A14B',
      'Wan Video 2.5 T2V',
      'Wan Video 2.5 I2V',
      'Wan Image 2.7',
      'Wan Video 2.7',
      'Wan Video 3.0',
      'Hunyuan Video',
      'LTXV',
      'LTXV2',
      'LTXV 2.3',
      'LTXV 2.5',
      'CogVideoX',
      'Mochi',
      'SVD',
      'SVD XT',
    ],
  },
  {
    group: '기타',
    models: ['Upscaler', 'Other'],
  },
];

const CIVITAI_BASE_MODELS_STORAGE_KEY = 'kora_civitai_base_models_v1';
const CIVITAI_BASE_MODELS_SYNCED_AT_KEY = 'kora_civitai_base_models_synced_at_v1';
const CIVITAI_ENUMS_SYNC_TTL_MS = 12 * 60 * 60 * 1000;

const CIVITAI_DEFAULT_BASE_MODEL_LIST: string[] = CIVITAI_DEFAULT_BASE_MODEL_GROUPS.flatMap(
  (g) => g.models
);

const CIVITAI_DEFAULT_GROUP_BY_LOWER: Map<string, string> = (() => {
  const map = new Map<string, string>();
  for (const g of CIVITAI_DEFAULT_BASE_MODEL_GROUPS) {
    for (const m of g.models) {
      map.set(m.toLowerCase(), g.group);
    }
  }
  return map;
})();

function classifyCivitaiBaseModelGroup(name: string): string {
  const clean = name.trim();
  const known = CIVITAI_DEFAULT_GROUP_BY_LOWER.get(clean.toLowerCase());
  if (known) return known;
  if (/^flux/i.test(clean)) return 'Black Forest Labs';
  if (/^krea/i.test(clean)) return 'Krea AI';
  if (/^(sdxl|illustrious|noobai|pony|animagine)/i.test(clean)) return 'SDXL / 애니';
  if (/^anima\b/i.test(clean)) return 'Anima';
  if (/^auraflow/i.test(clean)) return 'AuraFlow';
  if (/^chroma/i.test(clean)) return 'Chroma';
  if (/^sd\s*[123]|^stable\s*diffusion/i.test(clean)) return 'SD';
  if (/^(wan\b|hunyuan\s*video|ltxv|cogvideo|mochi|svd|sora|veo|vidu|kling|seedance)/i.test(clean)) {
    return 'Video';
  }
  if (
    /^(qwen|hidream|kolors|lumina|zimage|moss|pixart|playground|hunyuan|stable\s*cascade|fibo|ideogram|imagen|seedream|reve|muse|ming|ernie)/i.test(
      clean
    )
  ) {
    return 'Qwen / 차세대 DiT';
  }
  return '기타';
}

function readCachedCivitaiBaseModels(): string[] {
  try {
    if (typeof localStorage === 'undefined') return [];
    const raw = localStorage.getItem(CIVITAI_BASE_MODELS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
      : [];
  } catch {
    return [];
  }
}

export function loadMergedCivitaiBaseModels(): string[] {
  const seen = new Set<string>();
  const merged: string[] = [];
  for (const raw of [...CIVITAI_DEFAULT_BASE_MODEL_LIST, ...readCachedCivitaiBaseModels()]) {
    const clean = raw.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push(clean);
  }
  return merged;
}

export function mergeAndCacheCivitaiBaseModels(discovered: string[]): string[] {
  const defaultLower = new Set(CIVITAI_DEFAULT_BASE_MODEL_LIST.map((m) => m.toLowerCase()));
  const existingCustom = readCachedCivitaiBaseModels();
  const seenCustom = new Set(existingCustom.map((m) => m.trim().toLowerCase()));
  const nextCustom = [...existingCustom];
  let changed = false;

  for (const raw of discovered) {
    const clean = (raw || '').trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (defaultLower.has(key) || seenCustom.has(key)) continue;
    seenCustom.add(key);
    nextCustom.push(clean);
    changed = true;
  }

  if (changed) {
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(CIVITAI_BASE_MODELS_STORAGE_KEY, JSON.stringify(nextCustom));
      }
    } catch {
      // Ignore storage quota/availability issues
    }
  }

  return loadMergedCivitaiBaseModels();
}

export function groupCivitaiBaseModels(allModels: string[]): CivitaiBaseModelGroup[] {
  const buckets = new Map<string, string[]>();
  for (const g of CIVITAI_DEFAULT_BASE_MODEL_GROUPS) {
    buckets.set(g.group, []);
  }

  const seen = new Set<string>();
  for (const raw of allModels) {
    const clean = (raw || '').trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    const groupName = classifyCivitaiBaseModelGroup(clean);
    const list = buckets.get(groupName) || [];
    list.push(clean);
    buckets.set(groupName, list);
  }

  const otherList = buckets.get('기타');
  if (otherList && otherList.length > 1) {
    const withoutOther = otherList.filter((m) => m.toLowerCase() !== 'other');
    if (withoutOther.length !== otherList.length) {
      withoutOther.push('Other');
      buckets.set('기타', withoutOther);
    }
  }

  const result: CivitaiBaseModelGroup[] = [];
  for (const g of CIVITAI_DEFAULT_BASE_MODEL_GROUPS) {
    const models = buckets.get(g.group) || [];
    if (models.length > 0) {
      result.push({ group: g.group, models });
    }
  }
  return result;
}

export async function syncCivitaiBaseModelsFromEnums(
  civitaiToken?: string,
  force = false
): Promise<string[]> {
  if (!force) {
    try {
      if (typeof localStorage !== 'undefined') {
        const lastSynced = Number(localStorage.getItem(CIVITAI_BASE_MODELS_SYNCED_AT_KEY) || '0');
        if (lastSynced > 0 && Date.now() - lastSynced < CIVITAI_ENUMS_SYNC_TTL_MS) {
          return loadMergedCivitaiBaseModels();
        }
      }
    } catch {
      // Ignore storage read failure
    }
  }

  try {
    const res = await resolveRemoteOrJsonCall({
      targetUrl: 'https://civitai.com/api/v1/enums',
      method: 'GET',
      token: civitaiToken,
      timeoutMs: 10000,
    });
    const data = (res.data || {}) as {
      BaseModel?: unknown;
      ActiveBaseModel?: unknown;
    };
    const discovered: string[] = [];
    for (const arr of [data.ActiveBaseModel, data.BaseModel]) {
      if (Array.isArray(arr)) {
        for (const item of arr) {
          if (typeof item === 'string' && item.trim()) {
            discovered.push(item.trim());
          }
        }
      }
    }
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(CIVITAI_BASE_MODELS_SYNCED_AT_KEY, String(Date.now()));
      }
    } catch {
      // Ignore storage write failure
    }
    return discovered.length > 0
      ? mergeAndCacheCivitaiBaseModels(discovered)
      : loadMergedCivitaiBaseModels();
  } catch {
    return loadMergedCivitaiBaseModels();
  }
}

export interface CivitaiVersionFileItem {
  id: number;
  name: string;
  sizeBytes: number;
  sizeLabel: string;
  downloadUrl: string;
  primary: boolean;
  format?: string;
  fp?: string;
  downloadItem: HubDownloadItem;
}

export interface CivitaiModelVersionItem {
  id: number;
  name: string;
  baseModel: string;
  publishedAt: string;
  thumbnailUrl?: string;
  trainedWords?: string[];
  description?: string;
  files: CivitaiVersionFileItem[];
}

export interface CivitaiModelSearchItem {
  id: number;
  name: string;
  type: string;
  nsfw: boolean;
  creator: string;
  downloads: number;
  likes: number;
  tags: string[];
  baseModel: string;
  thumbnailUrl?: string;
  versions: CivitaiModelVersionItem[];
}

function classifyCivitaiTarget(
  civitaiType: string,
  baseModel: string,
  modelName: string,
  fileName: string,
  fileType?: string
): {
  targetRole: HubTargetRole;
  sdCategory: 'checkpoints' | 'loras' | 'vae' | 'encoders' | 'upscalers';
  category: HubDownloadItem['category'];
  roleBadge: string;
} {
  const normType = (fileType === 'VAE' ? 'VAE' : civitaiType || '').trim().toLowerCase();
  if (normType === 'upscaler') {
    return {
      targetRole: 'sd_upscaler',
      sdCategory: 'upscalers',
      category: 'upscaler',
      roleBadge: '업스케일러',
    };
  }
  if (normType === 'lora' || normType === 'locon' || normType === 'dora') {
    return {
      targetRole: 'sd_lora',
      sdCategory: 'loras',
      category: 'lora',
      roleBadge: 'LoRA',
    };
  }
  if (normType === 'vae') {
    return {
      targetRole: 'sd_vae',
      sdCategory: 'vae',
      category: 'vae',
      roleBadge: 'VAE',
    };
  }
  if (normType === 'textualinversion') {
    return {
      targetRole: 'sd_encoder',
      sdCategory: 'encoders',
      category: 'encoder',
      roleBadge: 'Embedding',
    };
  }

  const hay = `${baseModel} ${modelName} ${fileName}`.toLowerCase();
  const isDit =
    /\b(flux|sd\s*3|sd3|wan|chroma|qwen|moss|z-?image|lumina|hidream|anima|dit)\b/i.test(hay) ||
    fileName.toLowerCase().endsWith('.gguf');

  if (isDit) {
    return {
      targetRole: 'sd_dit',
      sdCategory: 'checkpoints',
      category: 'image',
      roleBadge: 'DiT · q4_0',
    };
  }
  return {
    targetRole: 'sd_checkpoint',
    sdCategory: 'checkpoints',
    category: 'image',
    roleBadge: 'Checkpoint',
  };
}

export interface CivitaiSearchPageResult {
  items: CivitaiModelSearchItem[];
  nextCursor: string | null;
  hasMore: boolean;
}

function extractCivitaiNextCursor(metadata?: {
  nextCursor?: string | number | null;
  nextPage?: string | null;
}): string | null {
  if (!metadata) return null;
  if (metadata.nextCursor !== undefined && metadata.nextCursor !== null) {
    const raw = String(metadata.nextCursor).trim();
    if (raw) return raw;
  }
  if (typeof metadata.nextPage === 'string' && metadata.nextPage.trim()) {
    try {
      const parsed = new URL(metadata.nextPage);
      const c = parsed.searchParams.get('cursor');
      if (c && c.trim()) return c.trim();
    } catch {
      // ignore malformed URL
    }
  }
  return null;
}

const CIVITAI_LORA_TAG_MATCH_KEYWORDS: Record<Exclude<CivitaiLoraTagFilter, ''>, readonly string[]> = {
  character: ['character', 'anime character', 'celebrity', 'vtuber', 'cosplay', 'persona', 'original character'],
  style: ['style', 'artstyle', 'art style', 'illustration', 'aesthetic', 'painterly', 'watercolor', 'sketch', 'anime style'],
  slider: ['slider', 'sliders', 'leco'],
  concept: ['concept', 'effect', 'lighting', 'mood', 'theme', 'composition', 'action'],
  clothing: ['clothing', 'outfit', 'costume', 'dress', 'uniform', 'fashion', 'armor', 'lingerie', 'jacket', 'swimsuit'],
  poses: ['poses', 'pose', 'sitting', 'standing', 'action', 'expression', 'angle'],
  background: ['background', 'backgrounds', 'scenery', 'landscape', 'environment', 'interior', 'architecture', 'city', 'room'],
  tool: ['tool', 'detail', 'detailer', 'enhancer', 'tweaker', 'fix', 'helper', 'offset', 'quality', 'hands', 'lighting'],
};

export function matchesCivitaiLoraTagItem(
  item: { name?: string; tags?: string[] },
  tag: CivitaiLoraTagFilter
): boolean {
  if (!tag) return true;
  const keywords = CIVITAI_LORA_TAG_MATCH_KEYWORDS[tag] || [tag];
  const normTags = (item.tags || []).map((t) => String(t || '').trim().toLowerCase()).filter(Boolean);
  for (const t of normTags) {
    if (t === tag) return true;
    for (const kw of keywords) {
      if (t === kw || (kw.length >= 4 && t.includes(kw))) return true;
    }
  }
  const lowerName = String(item.name || '').toLowerCase();
  if (lowerName) {
    if (lowerName.includes(tag)) return true;
    for (const kw of keywords) {
      if (kw.length >= 4 && lowerName.includes(kw)) return true;
    }
  }
  return false;
}

export async function searchCivitaiModelsPage(options: {
  query?: string;
  type?: CivitaiModelTypeFilter;
  baseModel?: CivitaiBaseModelFilter;
  sort?: CivitaiSortOption;
  period?: CivitaiPeriodOption;
  tag?: CivitaiLoraTagFilter;
  checkpointType?: CivitaiCheckpointTypeFilter;
  nsfw?: boolean;
  civitaiToken?: string;
  limit?: number;
  cursor?: string | null;
}): Promise<CivitaiSearchPageResult> {
  const {
    query = '',
    type = 'Checkpoint',
    baseModel = 'all',
    sort = 'Most Downloaded',
    period = 'AllTime',
    tag = '',
    checkpointType = 'all',
    nsfw = false,
    civitaiToken,
    limit = 20,
    cursor = null,
  } = options;

  const cleanQuery = query.trim();
  const effectiveLoraTag: CivitaiLoraTagFilter = isCivitaiLoraType(type) ? (tag || '') : '';
  const effectiveCkptType: CivitaiCheckpointTypeFilter =
    type === 'Checkpoint' ? (checkpointType || 'all') : 'all';
  // Civitai /api/v1/models returns 0 results when `query` and `tag` are combined in the same request.
  // Use server `tag` directly when browsing without query, and apply cursor-paged client+alias tag matching when query is set.
  const useClientTagFilter = Boolean(cleanQuery && effectiveLoraTag);
  const useClientStandardCkptFilter = effectiveCkptType === 'Standard';
  const requestedLimit = Math.min(40, Math.max(1, limit));

  const buildRequestUrl = (reqQuery: string, reqTag: string, reqCursor: string | null, reqLimit: number): string => {
    const params = new URLSearchParams();
    params.set('limit', String(Math.min(40, Math.max(1, reqLimit))));
    params.set('sort', sort);
    params.set('period', period);
    params.set('nsfw', nsfw ? 'true' : 'false');
    if (type && type !== 'all') {
      params.set('types', type);
    }
    if (reqQuery) {
      // Civitai v1 forbids combining `query` with `page` (HTTP 400); strictly use `cursor` pagination.
      params.set('query', reqQuery);
    }
    if (reqTag) {
      params.set('tag', reqTag);
    }
    if (effectiveCkptType === 'Trained' || effectiveCkptType === 'Merge') {
      params.set('checkpointType', effectiveCkptType);
    }
    if (reqCursor && reqCursor.trim()) {
      params.set('cursor', reqCursor.trim());
    }
    const cleanBase = (baseModel || '').trim();
    if (cleanBase && cleanBase !== 'all') {
      if (cleanBase === 'SDXL') {
        params.append('baseModels', 'SDXL 1.0');
      } else if (cleanBase === 'Flux') {
        params.append('baseModels', 'Flux.1 D');
        params.append('baseModels', 'Flux.1 S');
      } else if (cleanBase.toLowerCase() === 'z-image') {
        params.append('baseModels', 'ZImageTurbo');
        params.append('baseModels', 'ZImageBase');
      } else {
        params.append('baseModels', cleanBase);
      }
    }
    return `https://civitai.com/api/v1/models?${params.toString()}`;
  };

  type RawCivitaiResponse = {
    metadata?: {
      nextCursor?: string | number | null;
      nextPage?: string | null;
    };
    items?: Array<{
      id?: number;
      name?: string;
      description?: string;
      type?: string;
      nsfw?: boolean;
      tags?: string[];
      creator?: { username?: string };
      stats?: { downloadCount?: number; thumbsUpCount?: number };
      modelVersions?: Array<{
        id?: number;
        name?: string;
        description?: string;
        trainedWords?: string[];
        baseModel?: string;
        baseModelType?: string;
        publishedAt?: string;
        downloadUrl?: string;
        images?: Array<{
          url?: string;
          type?: string;
          nsfw?: boolean | string;
          nsfwLevel?: number;
        }>;
        files?: Array<{
          id?: number;
          name?: string;
          type?: string;
          sizeKB?: number;
          downloadUrl?: string;
          primary?: boolean;
          metadata?: { format?: string; size?: string; fp?: string };
        }>;
      }>;
    }>;
  };

  const fetchOneRawPage = async (
    reqQuery: string,
    reqTag: string,
    reqCursor: string | null,
    reqLimit: number
  ): Promise<RawCivitaiResponse> => {
    const url = buildRequestUrl(reqQuery, reqTag, reqCursor, reqLimit);
    const res = await resolveRemoteOrJsonCall({
      targetUrl: url,
      method: 'GET',
      token: civitaiToken,
      timeoutMs: 18000,
    });
    return (res.data || {}) as RawCivitaiResponse;
  };

  const mapRawItems = (rawItems: NonNullable<RawCivitaiResponse['items']>): CivitaiModelSearchItem[] => {
    const discoveredBaseModels: string[] = [];
    for (const m of rawItems) {
      for (const v of m?.modelVersions || []) {
        const bm = (v?.baseModel || '').trim();
        if (bm) discoveredBaseModels.push(bm);
      }
    }
    if (discoveredBaseModels.length > 0) {
      mergeAndCacheCivitaiBaseModels(discoveredBaseModels);
    }

    return rawItems
      .filter((m) => Boolean(m?.id && m?.name) && (nsfw || !m.nsfw))
      .filter((m) => {
        if (useClientStandardCkptFilter) {
          const vers = Array.isArray(m.modelVersions) ? m.modelVersions : [];
          if (vers.length > 0) {
            const hasStandard = vers.some((v) => {
              const bmt = (v?.baseModelType || '').trim().toLowerCase();
              return !bmt || bmt === 'standard';
            });
            if (!hasStandard) return false;
          }
        }
        if (effectiveLoraTag) {
          if (useClientTagFilter) {
            return matchesCivitaiLoraTagItem(m, effectiveLoraTag);
          }
        }
        return true;
      })
      .map((m) => {
        const modelId = m.id!;
        const modelName = (m.name || '').trim();
        const modelType = m.type || (type && type !== 'all' ? type : 'Other');
        const versions: CivitaiModelVersionItem[] = (m.modelVersions || [])
          .filter((v) => Boolean(v?.id))
          .slice(0, 8)
          .map((v) => {
            const verId = v.id!;
            const verName = (v.name || 'v1.0').trim();
            const verBase = (v.baseModel || '').trim() || 'SDXL';
            const trainedWords = normalizeLoraTriggerWords(v.trainedWords);
            const modelPlain = stripHtmlToPlainText(m.description || '');
            const verPlain = stripHtmlToPlainText(v.description || '');
            const combinedPlain = [verPlain, modelPlain].filter(Boolean).join('\n');
            const modelDescriptionSummary = combinedPlain
              ? combinedPlain.slice(0, 280).trim()
              : undefined;
            const recommendedStrength = extractRecommendedLoraStrengthFromText(combinedPlain);
            const sourceUrl = `https://civitai.com/models/${modelId}?modelVersionId=${verId}`;

            const candidateImgs = (v.images || []).filter((img) => {
              if (!img?.url || img.type === 'video') return false;
              if (!nsfw) {
                if (img.nsfw === true) return false;
                if (typeof img.nsfw === 'string' && img.nsfw !== 'None') return false;
                if (typeof img.nsfwLevel === 'number' && img.nsfwLevel > 2) return false;
              }
              return true;
            });
            const thumb = candidateImgs[0]?.url;

            const rawFiles = Array.isArray(v.files) ? v.files : [];
            const validFiles = rawFiles.filter(
              (f) => Boolean(f?.name) && f.type !== 'Training Data'
            );
            const effectiveFiles = validFiles.length > 0 ? validFiles : rawFiles;

            const mappedFiles: CivitaiVersionFileItem[] = effectiveFiles
              .filter((f) => Boolean(f?.name))
              .map((f, idx) => {
                const fName = (f.name || `civitai_${verId}.safetensors`).trim();
                const sizeBytes = Math.max(0, Math.round((f.sizeKB || 0) * 1024));
                const sizeMB = Math.max(1, Math.round(sizeBytes / (1024 * 1024)));
                const sizeLabel = formatHubBytesLabel(sizeBytes);
                const dlUrl =
                  f.downloadUrl ||
                  v.downloadUrl ||
                  `https://civitai.com/api/download/models/${verId}`;
                const cls = classifyCivitaiTarget(
                  modelType,
                  verBase,
                  modelName,
                  fName,
                  f.type
                );

                const downloadItem: HubDownloadItem = {
                  id: `civitai-${modelId}-${verId}-${f.id || idx}`,
                  name: `${modelName} (${verName})`,
                  subtitle: `${verBase} · ${modelType}`,
                  source: 'civitai',
                  category: cls.category,
                  subdir: cls.sdCategory,
                  fileName: fName,
                  downloadUrl: dlUrl,
                  sizeLabel,
                  sizeMB,
                  baseArch: verBase as HubDownloadItem['baseArch'],
                  runtimeTag: cls.roleBadge,
                  targetRole: cls.targetRole,
                  targetVault: 'sd_vault',
                  sdCategory: cls.sdCategory,
                  civitaiModelId: modelId,
                  civitaiVersionId: verId,
                  civitaiType: modelType,
                  civitaiBaseModel: verBase,
                  thumbnailUrl: thumb,
                  ...(trainedWords.length > 0 ? { trainedWords } : {}),
                  ...(modelDescriptionSummary ? { modelDescriptionSummary } : {}),
                  ...(recommendedStrength !== undefined ? { recommendedStrength } : {}),
                  sourceUrl,
                };

                return {
                  id: f.id || idx,
                  name: fName,
                  sizeBytes,
                  sizeLabel,
                  downloadUrl: dlUrl,
                  primary: Boolean(f.primary || idx === 0),
                  format: f.metadata?.format,
                  fp: f.metadata?.fp,
                  downloadItem,
                };
              });

            return {
              id: verId,
              name: verName,
              baseModel: verBase,
              publishedAt: (v.publishedAt || '').slice(0, 10),
              thumbnailUrl: thumb,
              ...(trainedWords.length > 0 ? { trainedWords } : {}),
              ...(v.description ? { description: v.description } : {}),
              files: mappedFiles,
            };
          })
          .filter((v) => v.files.length > 0);

        const firstThumb = versions.find((v) => v.thumbnailUrl)?.thumbnailUrl;
        const primaryBase = versions[0]?.baseModel || '';

        return {
          id: modelId,
          name: modelName,
          type: modelType,
          nsfw: Boolean(m.nsfw),
          creator: m.creator?.username || 'Civitai',
          downloads: m.stats?.downloadCount || 0,
          likes: m.stats?.thumbsUpCount || 0,
          tags: (m.tags || []).slice(0, 8),
          baseModel: primaryBase,
          thumbnailUrl: firstThumb,
          versions,
        };
      })
      .filter((m) => m.versions.length > 0);
  };

  if (useClientTagFilter) {
    const collected: CivitaiModelSearchItem[] = [];
    const seenIds = new Set<number>();
    let walkCursor: string | null = cursor;
    let lastNextCursor: string | null = null;
    const maxPages = 3;

    for (let pageStep = 0; pageStep < maxPages; pageStep++) {
      const payload = await fetchOneRawPage(cleanQuery, '', walkCursor, 40);
      const rawItems = Array.isArray(payload.items) ? payload.items : [];
      const mapped = mapRawItems(rawItems);
      for (const item of mapped) {
        if (!seenIds.has(item.id)) {
          seenIds.add(item.id);
          collected.push(item);
        }
      }
      const nextC = extractCivitaiNextCursor(payload.metadata);
      lastNextCursor = nextC && nextC !== walkCursor ? nextC : null;
      if (collected.length >= requestedLimit || !lastNextCursor || rawItems.length === 0) {
        break;
      }
      walkCursor = lastNextCursor;
    }

    // Fallback when initial query-only pass had 0 tag matches: combine query + tag keyword
    if (collected.length === 0 && !cursor) {
      const fallbackQuery = `${cleanQuery} ${effectiveLoraTag}`.trim();
      const payload = await fetchOneRawPage(fallbackQuery, '', null, 40);
      const rawItems = Array.isArray(payload.items) ? payload.items : [];
      const mapped = mapRawItems(rawItems);
      for (const item of mapped) {
        if (!seenIds.has(item.id)) {
          seenIds.add(item.id);
          collected.push(item);
        }
      }
      lastNextCursor = extractCivitaiNextCursor(payload.metadata);
    }

    return {
      items: collected,
      nextCursor: lastNextCursor,
      hasMore: Boolean(lastNextCursor),
    };
  }

  const serverTag = effectiveLoraTag;
  const payload = await fetchOneRawPage(
    cleanQuery,
    serverTag,
    cursor,
    useClientStandardCkptFilter ? Math.max(requestedLimit, 30) : requestedLimit
  );
  const rawItems = Array.isArray(payload.items) ? payload.items : [];
  const items = mapRawItems(rawItems);
  const nextCursor = extractCivitaiNextCursor(payload.metadata);
  return {
    items,
    nextCursor,
    hasMore: Boolean(nextCursor),
  };
}

export async function searchCivitaiModels(options: {
  query?: string;
  type?: CivitaiModelTypeFilter;
  baseModel?: CivitaiBaseModelFilter;
  sort?: CivitaiSortOption;
  period?: CivitaiPeriodOption;
  tag?: CivitaiLoraTagFilter;
  checkpointType?: CivitaiCheckpointTypeFilter;
  nsfw?: boolean;
  civitaiToken?: string;
  limit?: number;
}): Promise<CivitaiModelSearchItem[]> {
  const page = await searchCivitaiModelsPage(options);
  return page.items;
}

// ============================================================================
// 1C. Official Model Page Detail Fetchers, Safe HTML Sanitizer & Caches
// ============================================================================

export interface CivitaiModelVersionDetail {
  id: number;
  name: string;
  baseModel: string;
  publishedAt: string;
  descriptionHtml: string;
  descriptionPlain: string;
  trainedWords: string[];
  recommendedStrength?: number;
}

export interface CivitaiModelPageDetail {
  id: number;
  name: string;
  type: string;
  creator: string;
  tags: string[];
  nsfw: boolean;
  descriptionHtml: string;
  descriptionPlain: string;
  sourceUrl: string;
  versionsById: Record<number, CivitaiModelVersionDetail>;
}

export interface HuggingFaceModelPageDetail {
  repoId: string;
  author?: string;
  pipelineTag?: string;
  libraryName?: string;
  license?: string;
  baseModels: string[];
  tags: string[];
  instancePrompt?: string;
  lastModified?: string;
  readmeBodyMarkdown: string;
  readmeSafeHtml: string;
  sourceUrl: string;
}

const civitaiModelDetailCache = new Map<number, CivitaiModelPageDetail>();
const civitaiVersionDetailCache = new Map<number, CivitaiModelVersionDetail>();
const hfModelDetailCache = new Map<string, HuggingFaceModelPageDetail>();

const SAFE_HTML_TAGS = new Set([
  'p',
  'br',
  'strong',
  'b',
  'em',
  'i',
  'u',
  's',
  'code',
  'pre',
  'ul',
  'ol',
  'li',
  'blockquote',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'a',
  'hr',
  'span',
  'div',
  'table',
  'thead',
  'tbody',
  'tr',
  'th',
  'td',
]);

const BLOCKED_HTML_TAGS = new Set([
  'script',
  'style',
  'iframe',
  'object',
  'embed',
  'svg',
  'math',
  'form',
  'input',
  'button',
  'textarea',
  'select',
  'img',
  'video',
  'audio',
  'link',
  'meta',
]);

function escapeHtmlText(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function sanitizeModelHubHtml(rawHtml: string): string {
  const input = (rawHtml || '').trim();
  if (!input) return '';
  if (typeof DOMParser === 'undefined') {
    return input
      .replace(/<script[\s\S]*?<\/script>/gi, '')
      .replace(/<style[\s\S]*?<\/style>/gi, '')
      .replace(/<[^>]+>/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }
  const doc = new DOMParser().parseFromString(input, 'text/html');
  const sanitizeNode = (node: Node): Node | null => {
    if (node.nodeType === Node.TEXT_NODE) {
      return document.createTextNode(node.textContent || '');
    }
    if (node.nodeType !== Node.ELEMENT_NODE) {
      return null;
    }
    const el = node as HTMLElement;
    const tag = el.tagName.toLowerCase();
    if (BLOCKED_HTML_TAGS.has(tag)) {
      return null;
    }
    if (!SAFE_HTML_TAGS.has(tag)) {
      const frag = document.createDocumentFragment();
      el.childNodes.forEach((child) => {
        const cleaned = sanitizeNode(child);
        if (cleaned) frag.appendChild(cleaned);
      });
      return frag;
    }
    const safeEl = document.createElement(tag);
    if (tag === 'a') {
      const href = (el.getAttribute('href') || '').trim();
      if (/^https?:\/\//i.test(href)) {
        safeEl.setAttribute('href', href);
        safeEl.setAttribute('target', '_blank');
        safeEl.setAttribute('rel', 'noopener noreferrer nofollow');
      }
    }
    el.childNodes.forEach((child) => {
      const cleaned = sanitizeNode(child);
      if (cleaned) safeEl.appendChild(cleaned);
    });
    return safeEl;
  };

  const container = document.createElement('div');
  doc.body.childNodes.forEach((child) => {
    const cleaned = sanitizeNode(child);
    if (cleaned) container.appendChild(cleaned);
  });
  return container.innerHTML;
}

export function stripHtmlToPlainText(html: string): string {
  const raw = (html || '').trim();
  if (!raw) return '';
  const withBreaks = raw
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<\/(p|div|li|h[1-6]|tr)>/gi, '\n');
  if (typeof DOMParser !== 'undefined') {
    const doc = new DOMParser().parseFromString(withBreaks, 'text/html');
    return (doc.body.textContent || '')
      .replace(/\r/g, '')
      .replace(/\n{3,}/g, '\n\n')
      .trim();
  }
  return withBreaks
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function stripYamlFrontmatter(markdown: string): {
  frontmatter: Record<string, string | string[]>;
  body: string;
} {
  const raw = (markdown || '').replace(/^\uFEFF/, '');
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/);
  if (!match) {
    return { frontmatter: {}, body: raw.trim() };
  }
  const yamlBlock = match[1];
  const body = (match[2] || '').trim();
  const frontmatter: Record<string, string | string[]> = {};
  let currentKey = '';
  for (const line of yamlBlock.split(/\r?\n/)) {
    const listItem = line.match(/^\s*-\s+(.+)$/);
    if (listItem && currentKey) {
      const val = listItem[1].trim().replace(/^['"]|['"]$/g, '');
      const existing = frontmatter[currentKey];
      if (Array.isArray(existing)) {
        existing.push(val);
      } else {
        frontmatter[currentKey] = [val];
      }
      continue;
    }
    const kv = line.match(/^([A-Za-z0-9_.-]+)\s*:\s*(.*)$/);
    if (kv) {
      currentKey = kv[1].trim();
      const rawVal = kv[2].trim();
      if (rawVal.startsWith('[') && rawVal.endsWith(']')) {
        frontmatter[currentKey] = rawVal
          .slice(1, -1)
          .split(',')
          .map((s) => s.trim().replace(/^['"]|['"]$/g, ''))
          .filter(Boolean);
      } else if (rawVal) {
        frontmatter[currentKey] = rawVal.replace(/^['"]|['"]$/g, '');
      } else {
        frontmatter[currentKey] = [];
      }
    }
  }
  return { frontmatter, body };
}

function formatInlineMarkdown(rawLine: string): string {
  const codeSpans: string[] = [];
  let text = escapeHtmlText(rawLine).replace(/`([^`]+)`/g, (_, code: string) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });
  text = text.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_, label: string, url: string) =>
      `<a href="${url}" target="_blank" rel="noopener noreferrer nofollow">${label}</a>`
  );
  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  text = text.replace(/\u0000CODE(\d+)\u0000/g, (_, idx: string) => codeSpans[Number(idx)] || '');
  return text;
}

export function renderSimpleMarkdownToSafeHtml(markdown: string): string {
  const src = (markdown || '').trim();
  if (!src) return '';
  const lines = src.replace(/\r\n/g, '\n').split('\n');
  const out: string[] = [];
  let inCode = false;
  let codeLines: string[] = [];
  let listType: 'ul' | 'ol' | null = null;
  let paraLines: string[] = [];

  const flushPara = () => {
    if (paraLines.length === 0) return;
    out.push(`<p>${paraLines.map(formatInlineMarkdown).join('<br />')}</p>`);
    paraLines = [];
  };
  const closeList = () => {
    if (!listType) return;
    out.push(`</${listType}>`);
    listType = null;
  };

  for (const line of lines) {
    if (/^```/.test(line.trim())) {
      flushPara();
      closeList();
      if (!inCode) {
        inCode = true;
        codeLines = [];
      } else {
        inCode = false;
        out.push(`<pre><code>${escapeHtmlText(codeLines.join('\n'))}</code></pre>`);
        codeLines = [];
      }
      continue;
    }
    if (inCode) {
      codeLines.push(line);
      continue;
    }
    const trimmed = line.trim();
    if (!trimmed) {
      flushPara();
      closeList();
      continue;
    }
    if (/^[-*_]{3,}$/.test(trimmed)) {
      flushPara();
      closeList();
      out.push('<hr />');
      continue;
    }
    const heading = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      flushPara();
      closeList();
      const lvl = Math.min(4, heading[1].length);
      out.push(`<h${lvl}>${formatInlineMarkdown(heading[2])}</h${lvl}>`);
      continue;
    }
    const ulMatch = trimmed.match(/^[-*+]\s+(.+)$/);
    if (ulMatch) {
      flushPara();
      if (listType !== 'ul') {
        closeList();
        listType = 'ul';
        out.push('<ul>');
      }
      out.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
      continue;
    }
    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      flushPara();
      if (listType !== 'ol') {
        closeList();
        listType = 'ol';
        out.push('<ol>');
      }
      out.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
      continue;
    }
    closeList();
    paraLines.push(trimmed);
  }

  if (inCode && codeLines.length > 0) {
    out.push(`<pre><code>${escapeHtmlText(codeLines.join('\n'))}</code></pre>`);
  }
  flushPara();
  closeList();
  return out.join('');
}

function mapCivitaiVersionDetail(raw: {
  id?: number;
  name?: string;
  baseModel?: string;
  publishedAt?: string;
  description?: string;
  trainedWords?: string[];
}): CivitaiModelVersionDetail {
  const descriptionHtml = sanitizeModelHubHtml(raw.description || '');
  const descriptionPlain = stripHtmlToPlainText(descriptionHtml || raw.description || '');
  return {
    id: raw.id || 0,
    name: (raw.name || 'v1.0').trim(),
    baseModel: (raw.baseModel || '').trim(),
    publishedAt: (raw.publishedAt || '').slice(0, 10),
    descriptionHtml,
    descriptionPlain,
    trainedWords: normalizeLoraTriggerWords(raw.trainedWords),
    recommendedStrength: extractRecommendedLoraStrengthFromText(descriptionPlain),
  };
}

export async function fetchCivitaiModelVersionDetail(
  versionId: number,
  civitaiToken?: string
): Promise<CivitaiModelVersionDetail | null> {
  if (!versionId) return null;
  const cached = civitaiVersionDetailCache.get(versionId);
  if (cached) return cached;
  const res = await resolveRemoteOrJsonCall({
    targetUrl: `https://civitai.com/api/v1/model-versions/${versionId}`,
    method: 'GET',
    token: civitaiToken,
    timeoutMs: 15000,
  });
  const data = (res.data || {}) as {
    id?: number;
    name?: string;
    baseModel?: string;
    publishedAt?: string;
    description?: string;
    trainedWords?: string[];
  };
  if (!data.id) return null;
  const detail = mapCivitaiVersionDetail(data);
  civitaiVersionDetailCache.set(versionId, detail);
  return detail;
}

export async function fetchCivitaiModelPageDetail(
  modelId: number,
  civitaiToken?: string
): Promise<CivitaiModelPageDetail> {
  const cached = civitaiModelDetailCache.get(modelId);
  if (cached) return cached;

  const res = await resolveRemoteOrJsonCall({
    targetUrl: `https://civitai.com/api/v1/models/${modelId}`,
    method: 'GET',
    token: civitaiToken,
    timeoutMs: 15000,
  });

  const data = (res.data || {}) as {
    id?: number;
    name?: string;
    type?: string;
    nsfw?: boolean;
    tags?: string[];
    description?: string;
    creator?: { username?: string };
    modelVersions?: Array<{
      id?: number;
      name?: string;
      baseModel?: string;
      publishedAt?: string;
      description?: string;
      trainedWords?: string[];
    }>;
  };

  const descriptionHtml = sanitizeModelHubHtml(data.description || '');
  const descriptionPlain = stripHtmlToPlainText(descriptionHtml || data.description || '');
  const versionsById: Record<number, CivitaiModelVersionDetail> = {};
  for (const rawVer of data.modelVersions || []) {
    if (!rawVer?.id) continue;
    const mapped = mapCivitaiVersionDetail(rawVer);
    if (mapped.recommendedStrength === undefined) {
      mapped.recommendedStrength = extractRecommendedLoraStrengthFromText(descriptionPlain);
    }
    versionsById[rawVer.id] = mapped;
    civitaiVersionDetailCache.set(rawVer.id, mapped);
  }

  const firstVerId = data.modelVersions?.[0]?.id;
  const detail: CivitaiModelPageDetail = {
    id: data.id || modelId,
    name: (data.name || '').trim(),
    type: (data.type || '').trim(),
    creator: (data.creator?.username || 'Civitai').trim(),
    tags: Array.isArray(data.tags) ? data.tags.slice(0, 16) : [],
    nsfw: Boolean(data.nsfw),
    descriptionHtml,
    descriptionPlain,
    sourceUrl: firstVerId
      ? `https://civitai.com/models/${modelId}?modelVersionId=${firstVerId}`
      : `https://civitai.com/models/${modelId}`,
    versionsById,
  };
  civitaiModelDetailCache.set(modelId, detail);
  return detail;
}

export async function fetchHuggingFaceModelPageDetail(
  repoId: string,
  hfToken?: string,
  hfMirrorBaseUrl?: string
): Promise<HuggingFaceModelPageDetail> {
  const cleanRepo = (repoId || '').trim();
  const cached = hfModelDetailCache.get(cleanRepo);
  if (cached) return cached;

  const metaUrl = rewriteHuggingFaceMirrorUrl(
    `https://huggingface.co/api/models/${cleanRepo}`,
    hfMirrorBaseUrl
  );
  const readmeUrl = rewriteHuggingFaceMirrorUrl(
    `https://huggingface.co/${cleanRepo}/raw/main/README.md`,
    hfMirrorBaseUrl
  );
  const [metaRes, readmeRes] = await Promise.all([
    resolveRemoteOrJsonCall({
      targetUrl: metaUrl,
      method: 'GET',
      token: isTrustedHuggingFaceAuthHost(metaUrl, hfMirrorBaseUrl) ? hfToken : undefined,
      timeoutMs: 15000,
    }),
    resolveRemoteOrJsonCall({
      targetUrl: readmeUrl,
      method: 'GET',
      token: isTrustedHuggingFaceAuthHost(readmeUrl, hfMirrorBaseUrl) ? hfToken : undefined,
      extraHeaders: { Accept: 'text/plain, text/markdown, */*' },
      timeoutMs: 15000,
    }).catch(() => null),
  ]);

  const meta = (metaRes.data || {}) as {
    author?: string;
    pipeline_tag?: string;
    library_name?: string;
    lastModified?: string;
    tags?: string[];
    cardData?: {
      license?: string | string[];
      base_model?: string | string[];
      tags?: string[];
      instance_prompt?: string;
    };
  };

  const rawReadme =
    readmeRes && typeof readmeRes.data === 'string' ? readmeRes.data : '';
  const { frontmatter, body } = stripYamlFrontmatter(rawReadme);

  const rawLicense = meta.cardData?.license ?? frontmatter.license;
  const license = Array.isArray(rawLicense)
    ? rawLicense.join(', ')
    : typeof rawLicense === 'string'
      ? rawLicense
      : undefined;

  const rawBase = meta.cardData?.base_model ?? frontmatter.base_model;
  const baseModels = Array.isArray(rawBase)
    ? rawBase.filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
    : typeof rawBase === 'string' && rawBase.trim()
      ? [rawBase.trim()]
      : [];

  const fmTags = Array.isArray(frontmatter.tags) ? frontmatter.tags : [];
  const mergedTags = Array.from(
    new Set([
      ...(Array.isArray(meta.tags) ? meta.tags : []),
      ...(Array.isArray(meta.cardData?.tags) ? meta.cardData!.tags! : []),
      ...fmTags,
    ])
  ).slice(0, 18);

  const instancePrompt =
    (typeof meta.cardData?.instance_prompt === 'string' && meta.cardData.instance_prompt.trim()) ||
    (typeof frontmatter.instance_prompt === 'string' && frontmatter.instance_prompt.trim()) ||
    undefined;

  const readmeBodyMarkdown = body.slice(0, 24000);
  const readmeSafeHtml = renderSimpleMarkdownToSafeHtml(readmeBodyMarkdown);

  const detail: HuggingFaceModelPageDetail = {
    repoId: cleanRepo,
    author: meta.author,
    pipelineTag: meta.pipeline_tag,
    libraryName: meta.library_name,
    license,
    baseModels,
    tags: mergedTags,
    instancePrompt,
    lastModified: (meta.lastModified || '').slice(0, 10),
    readmeBodyMarkdown,
    readmeSafeHtml,
    sourceUrl: `https://huggingface.co/${cleanRepo}`,
  };
  hfModelDetailCache.set(cleanRepo, detail);
  return detail;
}

// ============================================================================
// 2. ComfyChair-Style PC ComfyUI JSON Workflow Analyzer, Auto-Installer & Runner
// ============================================================================

export type ComfyApiNode = {
  class_type: string;
  inputs: Record<string, unknown>;
  _meta?: { title?: string };
};

export type ComfyApiGraph = Record<string, ComfyApiNode>;

export interface ComfyEditableField {
  nodeId: string;
  nodeTitle: string;
  classType: string;
  inputKey: string;
  kind: 'positive' | 'negative' | 'seed' | 'steps' | 'cfg' | 'width' | 'height' | 'sampler' | 'scheduler' | 'model' | 'text';
  value: string | number;
}

export interface ComfyMissingNodeItem {
  classType: string;
  nodeIds: string[];
  packageName?: string;
  repoUrl?: string;
  installableViaManager: boolean;
}

export interface ComfyMissingModelItem {
  fileName: string;
  inputKey: string;
  nodeId: string;
  classType: string;
  targetFolder: string;
  downloadUrl?: string;
  modelType?: string;
  installableViaManager: boolean;
}

export interface ComfyPcCatalog {
  checkpoints: string[];
  unets: string[];
  clips: string[];
  clipTypes: string[];
  vaes: string[];
  loras: string[];
  samplers: string[];
  schedulers: string[];
}

export interface ComfyWorkflowInspection {
  format: 'api' | 'ui_graph' | 'invalid';
  nodeCount: number;
  hasComfyManager: boolean;
  editableFields: ComfyEditableField[];
  missingNodes: ComfyMissingNodeItem[];
  missingModels: ComfyMissingModelItem[];
  installedCheckpoints: string[];
  installedCatalog?: ComfyPcCatalog;
  error?: string;
}

function extractComfyChoiceList(
  objectInfo: Record<string, { input?: { required?: Record<string, unknown>; optional?: Record<string, unknown> } }>,
  nodeName: string,
  inputKey: string
): string[] {
  const node = objectInfo[nodeName];
  const def = node?.input?.required?.[inputKey] ?? node?.input?.optional?.[inputKey];
  return Array.isArray(def) && Array.isArray(def[0]) ? (def[0] as string[]) : [];
}

/**
 * Fetches real installed models, text encoders, VAEs, LoRAs, and samplers directly from PC ComfyUI `/object_info/*`
 */
export async function fetchComfyPcCatalog(
  settings: EngineSettings
): Promise<ComfyPcCatalog> {
  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const token = getEffectiveImageToken(settings, 'comfyui');
  const extraHeaders: Record<string, string> = {};

  const [ckptRes, unetRes, clipRes, vaeRes, loraRes, ksRes] = await Promise.all([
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
      timeoutMs: 10000,
    }).catch(() => null),
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/object_info/CLIPLoader`,
      method: 'GET',
      token,
      extraHeaders,
      timeoutMs: 10000,
    }).catch(() => null),
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/object_info/VAELoader`,
      method: 'GET',
      token,
      extraHeaders,
      timeoutMs: 10000,
    }).catch(() => null),
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/object_info/LoraLoader`,
      method: 'GET',
      token,
      extraHeaders,
      timeoutMs: 10000,
    }).catch(() => null),
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/object_info/KSampler`,
      method: 'GET',
      token,
      extraHeaders,
      timeoutMs: 10000,
    }).catch(() => null),
  ]);

  const merged: Record<
    string,
    { input?: { required?: Record<string, unknown>; optional?: Record<string, unknown> } }
  > = {
    ...((ckptRes.data as Record<string, never>) || {}),
    ...((unetRes?.data as Record<string, never>) || {}),
    ...((clipRes?.data as Record<string, never>) || {}),
    ...((vaeRes?.data as Record<string, never>) || {}),
    ...((loraRes?.data as Record<string, never>) || {}),
    ...((ksRes?.data as Record<string, never>) || {}),
  };

  return {
    checkpoints: extractComfyChoiceList(merged, 'CheckpointLoaderSimple', 'ckpt_name'),
    unets: extractComfyChoiceList(merged, 'UNETLoader', 'unet_name'),
    clips: extractComfyChoiceList(merged, 'CLIPLoader', 'clip_name'),
    clipTypes: extractComfyChoiceList(merged, 'CLIPLoader', 'type'),
    vaes: extractComfyChoiceList(merged, 'VAELoader', 'vae_name'),
    loras: extractComfyChoiceList(merged, 'LoraLoader', 'lora_name'),
    samplers: extractComfyChoiceList(merged, 'KSampler', 'sampler_name'),
    schedulers: extractComfyChoiceList(merged, 'KSampler', 'scheduler'),
  };
}

export interface ParsedComfyWorkflow {
  format: 'api' | 'ui_graph' | 'invalid';
  apiGraph: ComfyApiGraph | null;
  uiNodeTypes: string[];
  error?: string;
}

export function parseComfyWorkflowJson(rawJson: string): ParsedComfyWorkflow {
  const trimmed = rawJson.trim();
  if (!trimmed) {
    return { format: 'invalid', apiGraph: null, uiNodeTypes: [], error: 'JSON 내용이 비어 있습니다.' };
  }
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object') {
      return { format: 'invalid', apiGraph: null, uiNodeTypes: [], error: '올바른 JSON 객체가 아닙니다.' };
    }

    // Wrapped `{ prompt: { ... } }` format
    if (parsed.prompt && typeof parsed.prompt === 'object' && !Array.isArray(parsed.prompt)) {
      const inner = parsed.prompt as Record<string, unknown>;
      const entries = Object.entries(inner).filter(
        ([, v]) =>
          v &&
          typeof v === 'object' &&
          typeof (v as Record<string, unknown>).class_type === 'string' &&
          ((v as Record<string, unknown>).class_type as string).trim().length > 0
      );
      if (entries.length > 0) {
        return {
          format: 'api',
          apiGraph: Object.fromEntries(entries) as ComfyApiGraph,
          uiNodeTypes: [],
        };
      }
    }

    // Standard ComfyUI API format (`{ "3": { class_type: "...", inputs: {...} } }`)
    const apiEntries = Object.entries(parsed).filter(
      ([, v]) =>
        v &&
        typeof v === 'object' &&
        typeof (v as Record<string, unknown>).class_type === 'string' &&
        ((v as Record<string, unknown>).class_type as string).trim().length > 0
    );
    if (apiEntries.length > 0) {
      return {
        format: 'api',
        apiGraph: Object.fromEntries(apiEntries) as ComfyApiGraph,
        uiNodeTypes: [],
      };
    }

    // Standard ComfyUI UI Graph format (`{ nodes: [...], links: [...] }`)
    if (Array.isArray(parsed.nodes)) {
      const types = (parsed.nodes as Array<{ type?: string }>)
        .map((n) => n.type || '')
        .filter(Boolean);
      return {
        format: 'ui_graph',
        apiGraph: null,
        uiNodeTypes: Array.from(new Set(types)),
      };
    }

    return {
      format: 'invalid',
      apiGraph: null,
      uiNodeTypes: [],
      error: 'ComfyUI 워크플로우 JSON 형식이 아닙니다 (API Export JSON을 권장합니다).',
    };
  } catch (err) {
    return {
      format: 'invalid',
      apiGraph: null,
      uiNodeTypes: [],
      error: `JSON 구문 오류: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

export function extractComfyEditableFields(graph: ComfyApiGraph): ComfyEditableField[] {
  const fields: ComfyEditableField[] = [];
  const entries = Object.entries(graph);

  // Detect positive vs negative CLIPTextEncode links from KSampler nodes
  const positiveNodeIds = new Set<string>();
  const negativeNodeIds = new Set<string>();
  for (const [, node] of entries) {
    const posRef = node.inputs?.positive;
    const negRef = node.inputs?.negative;
    if (Array.isArray(posRef) && typeof posRef[0] === 'string') {
      positiveNodeIds.add(posRef[0]);
    }
    if (Array.isArray(negRef) && typeof negRef[0] === 'string') {
      negativeNodeIds.add(negRef[0]);
    }
  }

  for (const [nodeId, node] of entries) {
    const title = node._meta?.title || node.class_type;
    const inputs = node.inputs || {};
    const lowerClass = node.class_type.toLowerCase();
    const lowerTitle = title.toLowerCase();

    for (const [key, val] of Object.entries(inputs)) {
      if (Array.isArray(val) || val === null || typeof val === 'object') continue;

      if (
        (key === 'text' || key === 'prompt' || key === 'clip_l' || key === 't5xxl') &&
        typeof val === 'string'
      ) {
        const isNeg =
          negativeNodeIds.has(nodeId) ||
          lowerTitle.includes('neg') ||
          lowerTitle.includes('부정');
        const isPos =
          positiveNodeIds.has(nodeId) ||
          lowerTitle.includes('pos') ||
          lowerTitle.includes('긍정') ||
          lowerClass.includes('textencode');
        fields.push({
          nodeId,
          nodeTitle: title,
          classType: node.class_type,
          inputKey: key,
          kind: isNeg ? 'negative' : isPos ? 'positive' : 'text',
          value: val,
        });
      } else if ((key === 'seed' || key === 'noise_seed') && typeof val === 'number') {
        fields.push({ nodeId, nodeTitle: title, classType: node.class_type, inputKey: key, kind: 'seed', value: val });
      } else if (key === 'steps' && typeof val === 'number') {
        fields.push({ nodeId, nodeTitle: title, classType: node.class_type, inputKey: key, kind: 'steps', value: val });
      } else if (key === 'cfg' && typeof val === 'number') {
        fields.push({ nodeId, nodeTitle: title, classType: node.class_type, inputKey: key, kind: 'cfg', value: val });
      } else if (key === 'width' && typeof val === 'number') {
        fields.push({ nodeId, nodeTitle: title, classType: node.class_type, inputKey: key, kind: 'width', value: val });
      } else if (key === 'height' && typeof val === 'number') {
        fields.push({ nodeId, nodeTitle: title, classType: node.class_type, inputKey: key, kind: 'height', value: val });
      } else if (key === 'sampler_name' && typeof val === 'string') {
        fields.push({ nodeId, nodeTitle: title, classType: node.class_type, inputKey: key, kind: 'sampler', value: val });
      } else if (key === 'scheduler' && typeof val === 'string') {
        fields.push({ nodeId, nodeTitle: title, classType: node.class_type, inputKey: key, kind: 'scheduler', value: val });
      } else if (
        /^(ckpt_name|unet_name|lora_name|vae_name|clip_name|clip_name1|clip_name2|control_net_name|model_name)$/.test(
          key
        ) &&
        typeof val === 'string'
      ) {
        fields.push({ nodeId, nodeTitle: title, classType: node.class_type, inputKey: key, kind: 'model', value: val });
      }
    }
  }

  return fields;
}

const MODEL_INPUT_KEY_FOLDERS: Record<string, string> = {
  ckpt_name: 'checkpoints',
  unet_name: 'diffusion_models',
  lora_name: 'loras',
  vae_name: 'vae',
  clip_name: 'text_encoders',
  clip_name1: 'text_encoders',
  clip_name2: 'text_encoders',
  control_net_name: 'controlnet',
  model_name: 'upscale_models',
};

function normalizeModelBasename(name: string): string {
  return name.replace(/\\/g, '/').split('/').pop()?.toLowerCase() || name.toLowerCase();
}

/**
 * ComfyChair-style Preflight Inspector:
 * Checks PC ComfyUI `/object_info` + ComfyUI-Manager mappings to detect missing custom nodes & missing models
 */
export async function inspectComfyWorkflowOnPc(
  settings: EngineSettings,
  rawJson: string
): Promise<ComfyWorkflowInspection> {
  const parsed = parseComfyWorkflowJson(rawJson);
  if (parsed.format === 'invalid') {
    return {
      format: 'invalid',
      nodeCount: 0,
      hasComfyManager: false,
      editableFields: [],
      missingNodes: [],
      missingModels: [],
      installedCheckpoints: [],
      error: parsed.error,
    };
  }

  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const token = getEffectiveImageToken(settings, 'comfyui');
  const extraHeaders: Record<string, string> = {};

  // 1. Fetch PC ComfyUI /object_info
  const objRes = await resolveRemoteOrJsonCall({
    targetUrl: `${base}/object_info`,
    method: 'GET',
    token,
    extraHeaders,
    timeoutMs: 20000,
  });

  const objectInfo = (objRes.data || {}) as Record<
    string,
    {
      input?: {
        required?: Record<string, unknown>;
        optional?: Record<string, unknown>;
      };
    }
  >;

  // Extract installed model catalogs directly from PC ComfyUI /object_info
  const installedCatalog: ComfyPcCatalog = {
    checkpoints: extractComfyChoiceList(objectInfo, 'CheckpointLoaderSimple', 'ckpt_name'),
    unets: extractComfyChoiceList(objectInfo, 'UNETLoader', 'unet_name'),
    clips: extractComfyChoiceList(objectInfo, 'CLIPLoader', 'clip_name'),
    clipTypes: extractComfyChoiceList(objectInfo, 'CLIPLoader', 'type'),
    vaes: extractComfyChoiceList(objectInfo, 'VAELoader', 'vae_name'),
    loras: extractComfyChoiceList(objectInfo, 'LoraLoader', 'lora_name'),
    samplers: extractComfyChoiceList(objectInfo, 'KSampler', 'sampler_name'),
    schedulers: extractComfyChoiceList(objectInfo, 'KSampler', 'scheduler'),
  };
  const installedCheckpoints = installedCatalog.checkpoints;

  // 2. Check ComfyUI-Manager mappings (PC first, then fallback to official GitHub registry)
  let hasComfyManager = false;
  let nodeRepoMap: Record<string, { repoUrl: string; title: string }> = {};
  let managerModels: Array<{
    filename?: string;
    name?: string;
    url?: string;
    type?: string;
    save_path?: string;
  }> = [];

  try {
    const mapRes = await resolveRemoteOrJsonCall({
      targetUrl: `${base}/customnode/getmappings?mode=local`,
      method: 'GET',
      token,
      extraHeaders,
      timeoutMs: 8000,
    });
    if (mapRes.data && typeof mapRes.data === 'object') {
      hasComfyManager = true;
      for (const [repoUrl, val] of Object.entries(mapRes.data as Record<string, unknown>)) {
        if (Array.isArray(val) && Array.isArray(val[0])) {
          const title = (val[1] as { title_aux?: string })?.title_aux || repoUrl.split('/').pop() || repoUrl;
          for (const cls of val[0] as string[]) {
            nodeRepoMap[cls] = { repoUrl, title };
          }
        }
      }
    }
  } catch {
    // Try public ComfyUI-Manager extension-node-map.json fallback so user still sees exact GitHub links
    try {
      const ghMapRes = await resolveRemoteOrJsonCall({
        targetUrl:
          'https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/extension-node-map.json',
        method: 'GET',
        timeoutMs: 8000,
      });
      if (ghMapRes.data && typeof ghMapRes.data === 'object') {
        for (const [repoUrl, val] of Object.entries(ghMapRes.data as Record<string, unknown>)) {
          if (Array.isArray(val) && Array.isArray(val[0])) {
            const title = (val[1] as { title_aux?: string })?.title_aux || repoUrl.split('/').pop() || repoUrl;
            for (const cls of val[0] as string[]) {
              nodeRepoMap[cls] = { repoUrl, title };
            }
          }
        }
      }
    } catch {
      // Ignore offline fallback
    }
  }

  // Fetch ComfyUI-Manager model list if Manager is available
  if (hasComfyManager) {
    try {
      const modRes = await resolveRemoteOrJsonCall({
        targetUrl: `${base}/externalmodel/getlist?mode=local`,
        method: 'GET',
        token,
        extraHeaders,
        timeoutMs: 8000,
      });
      const list = (modRes.data as { models?: typeof managerModels })?.models;
      if (Array.isArray(list)) managerModels = list;
    } catch {
      // Ignore if endpoint version differs
    }
  } else {
    try {
      const ghModRes = await resolveRemoteOrJsonCall({
        targetUrl:
          'https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/model-list.json',
        method: 'GET',
        timeoutMs: 8000,
      });
      const list = (ghModRes.data as { models?: typeof managerModels })?.models;
      if (Array.isArray(list)) managerModels = list;
    } catch {
      // Ignore
    }
  }

  const missingNodesMap = new Map<string, ComfyMissingNodeItem>();
  const missingModels: ComfyMissingModelItem[] = [];

  if (parsed.format === 'ui_graph') {
    for (const cls of parsed.uiNodeTypes) {
      // Skip built-in LiteGraph UI-only utility nodes
      if (['Note', 'Reroute', 'PrimitiveNode', 'MarkdownNote'].includes(cls)) continue;
      if (!objectInfo[cls]) {
        const mapped = nodeRepoMap[cls];
        missingNodesMap.set(cls, {
          classType: cls,
          nodeIds: [],
          packageName: mapped?.title,
          repoUrl: mapped?.repoUrl,
          installableViaManager: hasComfyManager && Boolean(mapped?.repoUrl),
        });
      }
    }
    return {
      format: 'ui_graph',
      nodeCount: parsed.uiNodeTypes.length,
      hasComfyManager,
      editableFields: [],
      missingNodes: Array.from(missingNodesMap.values()),
      missingModels: [],
      installedCheckpoints,
      installedCatalog,
    };
  }

  const graph = parsed.apiGraph!;
  const editableFields = extractComfyEditableFields(graph);

  for (const [nodeId, node] of Object.entries(graph)) {
    const cls = node.class_type;
    const def = objectInfo[cls];

    if (!def) {
      const existing = missingNodesMap.get(cls);
      if (existing) {
        existing.nodeIds.push(nodeId);
      } else {
        const mapped = nodeRepoMap[cls];
        missingNodesMap.set(cls, {
          classType: cls,
          nodeIds: [nodeId],
          packageName: mapped?.title,
          repoUrl: mapped?.repoUrl,
          installableViaManager: hasComfyManager && Boolean(mapped?.repoUrl),
        });
      }
      continue;
    }

    // Check model loader inputs against allowed choices in PC ComfyUI /object_info
    const allInputDefs: Record<string, unknown> = {
      ...(def.input?.required || {}),
      ...(def.input?.optional || {}),
    };

    for (const [key, val] of Object.entries(node.inputs || {})) {
      if (typeof val !== 'string' || !val.trim()) continue;
      if (!(key in MODEL_INPUT_KEY_FOLDERS)) continue;

      const inputSchema = allInputDefs[key];
      const allowedList =
        Array.isArray(inputSchema) && Array.isArray(inputSchema[0])
          ? (inputSchema[0] as string[])
          : null;

      if (allowedList) {
        const wantedBase = normalizeModelBasename(val);
        const found = allowedList.some(
          (candidate) =>
            candidate === val || normalizeModelBasename(candidate) === wantedBase
        );
        if (!found) {
          const wantedStem = wantedBase.replace(/\.[^.]+$/, '');
          const matchedRegistry = managerModels.find(
            (m) =>
              (m.filename && normalizeModelBasename(m.filename) === wantedBase) ||
              (m.name && m.name.trim().toLowerCase() === wantedStem)
          );
          const curatedMatch = CURATED_ONDEVICE_PACKAGES.find(
            (c) => normalizeModelBasename(c.fileName) === wantedBase
          );
          const downloadUrl =
            matchedRegistry?.url ||
            curatedMatch?.downloadUrl ||
            COMFY_PC_WORKFLOW_FALLBACK_URLS[wantedBase];
          missingModels.push({
            fileName: val,
            inputKey: key,
            nodeId,
            classType: cls,
            targetFolder:
              matchedRegistry?.save_path || MODEL_INPUT_KEY_FOLDERS[key] || 'checkpoints',
            downloadUrl,
            modelType: matchedRegistry?.type || MODEL_INPUT_KEY_FOLDERS[key],
            installableViaManager: hasComfyManager && Boolean(downloadUrl),
          });
        }
      }
    }
  }

  return {
    format: 'api',
    nodeCount: Object.keys(graph).length,
    hasComfyManager,
    editableFields,
    missingNodes: Array.from(missingNodesMap.values()),
    missingModels,
    installedCheckpoints,
    installedCatalog,
  };
}

/**
 * Installs a missing custom node on PC ComfyUI via ComfyUI-Manager API
 */
export async function installComfyMissingNodeOnPc(
  settings: EngineSettings,
  item: ComfyMissingNodeItem
): Promise<string> {
  if (!item.repoUrl) {
    throw new Error(`'${item.classType}' 노드의 GitHub 저장소를 찾지 못했습니다.`);
  }
  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const token = getEffectiveImageToken(settings, 'comfyui');
  const extraHeaders: Record<string, string> = {};

  await resolveRemoteOrJsonCall({
    targetUrl: `${base}/customnode/install`,
    method: 'POST',
    token,
    extraHeaders,
    payload: {
      id: item.repoUrl,
      reference: item.repoUrl,
      files: [item.repoUrl],
      install_type: 'git-clone',
      title: item.packageName || item.classType,
      version: 'latest',
      selected_version: 'latest',
    },
    timeoutMs: 120000,
  });

  return `${item.packageName || item.classType} 설치 요청 완료 (설치 후 ComfyUI PC 재시작 필요)`;
}

/**
 * Installs a missing model on PC ComfyUI via ComfyUI-Manager API
 */
export async function installComfyMissingModelOnPc(
  settings: EngineSettings,
  item: ComfyMissingModelItem
): Promise<string> {
  if (!item.downloadUrl) {
    throw new Error(`'${item.fileName}'의 자동 다운로드 URL을 찾지 못했습니다.`);
  }
  const rawFileName = String(item.fileName || '').trim();
  if (
    !rawFileName ||
    rawFileName.includes('..') ||
    rawFileName.startsWith('/') ||
    rawFileName.startsWith('\\') ||
    /[\x00-\x1f]/.test(rawFileName)
  ) {
    throw new Error('유효하지 않은 모델 파일명입니다.');
  }
  const safeFileName = rawFileName.split(/[\\/]/).pop()?.trim() || '';
  if (!safeFileName || safeFileName === '.' || safeFileName === '..') {
    throw new Error('유효하지 않은 모델 파일명입니다.');
  }
  const safeTargetFolder = String(item.targetFolder || 'checkpoints').trim();
  if (
    !safeTargetFolder ||
    safeTargetFolder.includes('..') ||
    safeTargetFolder.startsWith('/') ||
    safeTargetFolder.startsWith('\\') ||
    /[\x00-\x1f:]/.test(safeTargetFolder)
  ) {
    throw new Error('유효하지 않은 ComfyUI 대상 폴더 경로입니다.');
  }

  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const token = getEffectiveImageToken(settings, 'comfyui');
  const extraHeaders: Record<string, string> = {};

  await resolveRemoteOrJsonCall({
    targetUrl: `${base}/model/install`,
    method: 'POST',
    token,
    extraHeaders,
    payload: {
      name: safeFileName,
      filename: safeFileName,
      url: item.downloadUrl,
      type: item.modelType || safeTargetFolder,
      save_path: safeTargetFolder,
      base: 'custom',
    },
    timeoutMs: 180000,
  });

  return `${safeFileName} PC 자동 다운로드 완료 (${safeTargetFolder})`;
}

/**
 * Reboots PC ComfyUI via ComfyUI-Manager so newly installed custom nodes activate immediately
 */
export async function rebootComfyPcServer(settings: EngineSettings): Promise<void> {
  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const token = getEffectiveImageToken(settings, 'comfyui');
  const extraHeaders: Record<string, string> = {};

  await resolveRemoteOrJsonCall({
    targetUrl: `${base}/manager/reboot`,
    method: 'GET',
    token,
    extraHeaders,
    timeoutMs: 15000,
  }).catch(() => undefined);
}

/**
 * Runs a ComfyUI API JSON workflow on PC with mobile field overrides applied
 */
export async function runComfyWorkflowOnPc(
  settings: EngineSettings,
  graph: ComfyApiGraph,
  fieldOverrides: Record<string, string | number>,
  signal?: AbortSignal
): Promise<GenerateImageResult> {
  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const token = getEffectiveImageToken(settings, 'comfyui');
  const extraHeaders: Record<string, string> = {};

  // Deep clone and apply user edits (`"${nodeId}.${inputKey}": value`)
  const cloned = JSON.parse(JSON.stringify(graph)) as ComfyApiGraph;
  let usedSeed = Math.floor(Math.random() * 2147483647);

  // Randomize any negative default seeds inside workflow nodes
  for (const node of Object.values(cloned)) {
    if (!node?.inputs) continue;
    for (const seedKey of ['seed', 'noise_seed'] as const) {
      const rawSeed = node.inputs[seedKey];
      if (typeof rawSeed === 'number' && rawSeed < 0) {
        node.inputs[seedKey] = usedSeed;
      }
    }
  }

  for (const [compoundKey, val] of Object.entries(fieldOverrides)) {
    const dotIdx = compoundKey.indexOf('.');
    if (dotIdx <= 0) continue;
    const nodeId = compoundKey.slice(0, dotIdx);
    const inputKey = compoundKey.slice(dotIdx + 1);
    if (cloned[nodeId]?.inputs) {
      if ((inputKey === 'seed' || inputKey === 'noise_seed') && Number(val) < 0) {
        cloned[nodeId].inputs[inputKey] = usedSeed;
      } else {
        cloned[nodeId].inputs[inputKey] = val;
        if (inputKey === 'seed' || inputKey === 'noise_seed') {
          usedSeed = Number(val);
        }
      }
    }
  }

  const clientId = `kora-chair-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  const submitRes = await resolveRemoteOrJsonCall({
    targetUrl: `${base}/prompt`,
    method: 'POST',
    token,
    extraHeaders,
    payload: { prompt: cloned, client_id: clientId },
    timeoutMs: 30000,
    signal,
  });

  const submitData = submitRes.data as {
    prompt_id?: string;
    error?: { message?: string; details?: string };
  };
  if (submitData?.error?.message) {
    throw new Error(`PC ComfyUI 오류: ${submitData.error.message} ${submitData.error.details || ''}`.trim());
  }

  const promptId = submitData?.prompt_id;
  if (!promptId) {
    throw new Error('PC ComfyUI가 prompt_id를 반환하지 않았습니다. 누락 노드나 모델이 없는지 확인해 주세요.');
  }

  const interruptPc = () => {
    void resolveRemoteOrJsonCall({
      targetUrl: `${base}/interrupt`,
      method: 'POST',
      token,
      extraHeaders,
      payload: {},
      timeoutMs: 5000,
    }).catch(() => {});
  };

  // Poll with generous deadline & transient-error retry, prioritizing final `output` images
  const pollStart = Date.now();
  const pollDeadlineMs = Math.max(180_000, (settings.requestTimeoutSec ?? 180) * 1000 * 2);
  let consecutivePollErrors = 0;

  while (true) {
    if (signal?.aborted) {
      interruptPc();
      const err = new Error('ComfyUI 실행이 취소되었습니다.');
      err.name = 'AbortError';
      throw err;
    }
    if (Date.now() - pollStart > pollDeadlineMs) {
      interruptPc();
      throw new Error('PC ComfyUI 워크플로우 응답 대기 시간이 초과되었습니다.');
    }
    await new Promise((r) => setTimeout(r, 1200));
    if (signal?.aborted) {
      interruptPc();
      const err = new Error('ComfyUI 실행이 취소되었습니다.');
      err.name = 'AbortError';
      throw err;
    }

    let histRes: Awaited<ReturnType<typeof resolveRemoteOrJsonCall>>;
    try {
      histRes = await resolveRemoteOrJsonCall({
        targetUrl: `${base}/history/${promptId}`,
        method: 'GET',
        token,
        extraHeaders,
        timeoutMs: 20000,
        signal,
      });
      consecutivePollErrors = 0;
    } catch (pollErr) {
      if (pollErr instanceof Error && pollErr.name === 'AbortError') {
        interruptPc();
        throw pollErr;
      }
      consecutivePollErrors += 1;
      if (consecutivePollErrors >= 3) {
        throw pollErr;
      }
      continue;
    }

    const record = (
      histRes.data as Record<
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
      >
    )?.[promptId];

    if (record?.status?.status_str === 'error') {
      const errEntry = record.status.messages?.find(([tag]) => tag === 'execution_error');
      const detail = errEntry?.[1]?.exception_message;
      throw new Error(
        `PC ComfyUI 실행 오류: ${
          typeof detail === 'string' && detail ? detail.slice(0, 260) : 'PC ComfyUI 콘솔 로그를 확인해 주세요.'
        }`
      );
    }

    if (record?.outputs) {
      const allImages = Object.values(record.outputs).flatMap((nodeOut) =>
        Array.isArray(nodeOut?.images) ? nodeOut.images : []
      );
      const outputImg = allImages.find(
        (im) => im?.filename && (im.type || 'output') === 'output'
      );
      const pickedImg = outputImg || allImages.find((im) => Boolean(im?.filename));
      if (pickedImg?.filename) {
        const qs = new URLSearchParams({
          filename: pickedImg.filename,
          subfolder: pickedImg.subfolder || '',
          type: pickedImg.type || 'output',
        });
        const viewRes = await resolveRemoteOrJsonCall({
          targetUrl: `${base}/view?${qs.toString()}`,
          method: 'GET',
          token,
          extraHeaders,
          expectBinary: true,
          timeoutMs: 60000,
          signal,
        });
        if (viewRes.bytes && viewRes.bytes.length > 0) {
          const mime = detectImageMime(viewRes.bytes);
          return {
            dataUrl: `data:${mime};base64,${uint8ToBase64(viewRes.bytes)}`,
            seed: usedSeed,
            model: 'ComfyUI PC Workflow',
            backend: 'comfyui',
          };
        }
      }
    }

    if (record?.status?.completed) {
      throw new Error('PC ComfyUI 실행은 완료되었지만 이미지 출력 노드가 없습니다.');
    }
  }
}

export function buildComfyWorkflowTemplate(
  kind: 'sdxl' | 'dit',
  selection: {
    checkpoint?: string;
    unet?: string;
    clip?: string;
    clipType?: string;
    vae?: string;
    prompt?: string;
    negativePrompt?: string;
    width?: number;
    height?: number;
    steps?: number;
    cfg?: number;
    seed?: number;
  }
): string {
  const pos = (selection.prompt || 'masterpiece, best quality, anime illustration').trim();
  const neg = (selection.negativePrompt || 'lowres, bad anatomy, blurry, worst quality').trim();
  const width = selection.width || 832;
  const height = selection.height || 1216;
  const resolvedSeed =
    typeof selection.seed === 'number' && Number.isFinite(selection.seed) && selection.seed >= 0
      ? Math.floor(selection.seed)
      : Math.floor(Math.random() * 2147483647);

  if (kind === 'sdxl') {
    return JSON.stringify(
      {
        '4': {
          class_type: 'CheckpointLoaderSimple',
          inputs: { ckpt_name: selection.checkpoint || '' },
          _meta: { title: 'Load Checkpoint' },
        },
        '5': {
          class_type: 'EmptyLatentImage',
          inputs: { width, height, batch_size: 1 },
          _meta: { title: 'Empty Latent' },
        },
        '6': {
          class_type: 'CLIPTextEncode',
          inputs: { text: pos, clip: ['4', 1] },
          _meta: { title: 'Positive Prompt' },
        },
        '7': {
          class_type: 'CLIPTextEncode',
          inputs: { text: neg, clip: ['4', 1] },
          _meta: { title: 'Negative Prompt' },
        },
        '3': {
          class_type: 'KSampler',
          inputs: {
            seed: resolvedSeed,
            steps: selection.steps || 28,
            cfg: selection.cfg || 5.5,
            sampler_name: 'euler_ancestral',
            scheduler: 'karras',
            denoise: 1,
            model: ['4', 0],
            positive: ['6', 0],
            negative: ['7', 0],
            latent_image: ['5', 0],
          },
          _meta: { title: 'KSampler' },
        },
        '8': {
          class_type: 'VAEDecode',
          inputs: { samples: ['3', 0], vae: ['4', 2] },
          _meta: { title: 'VAE Decode' },
        },
        '9': {
          class_type: 'SaveImage',
          inputs: { filename_prefix: 'KoraStudio', images: ['8', 0] },
          _meta: { title: 'Save Image' },
        },
      },
      null,
      2
    );
  }

  return JSON.stringify(
    {
      '1': {
        class_type: 'UNETLoader',
        inputs: { unet_name: selection.unet || '', weight_dtype: 'default' },
        _meta: { title: 'Load Diffusion Model' },
      },
      '2': {
        class_type: 'CLIPLoader',
        inputs: { clip_name: selection.clip || '', type: selection.clipType || 'flux2' },
        _meta: { title: 'Load Text Encoder' },
      },
      '3': {
        class_type: 'VAELoader',
        inputs: { vae_name: selection.vae || '' },
        _meta: { title: 'Load VAE' },
      },
      '4': {
        class_type: 'EmptySD3LatentImage',
        inputs: { width, height, batch_size: 1 },
        _meta: { title: 'Empty Latent' },
      },
      '6': {
        class_type: 'CLIPTextEncode',
        inputs: { text: pos, clip: ['2', 0] },
        _meta: { title: 'Positive Prompt' },
      },
      '7': {
        class_type: 'CLIPTextEncode',
        inputs: { text: neg, clip: ['2', 0] },
        _meta: { title: 'Negative Prompt' },
      },
      '8': {
        class_type: 'KSampler',
        inputs: {
          seed: resolvedSeed,
          steps: selection.steps || 24,
          cfg: selection.cfg || 4.0,
          sampler_name: 'euler',
          scheduler: 'simple',
          denoise: 1,
          model: ['1', 0],
          positive: ['6', 0],
          negative: ['7', 0],
          latent_image: ['4', 0],
        },
        _meta: { title: 'KSampler' },
      },
      '9': {
        class_type: 'VAEDecode',
        inputs: { samples: ['8', 0], vae: ['3', 0] },
        _meta: { title: 'VAE Decode' },
      },
      '10': {
        class_type: 'SaveImage',
        inputs: { filename_prefix: 'KoraStudio_DiT', images: ['9', 0] },
        _meta: { title: 'Save Image' },
      },
    },
    null,
    2
  );
}

export interface ComfyCharacterWorkflowValidation {
  ok: boolean;
  format: 'api' | 'ui_graph' | 'invalid';
  normalizedJson?: string;
  nodeCount: number;
  positiveCount: number;
  negativeCount: number;
  hasPlaceholder: boolean;
  positivePreview?: string;
  negativePreview?: string;
  summary?: string;
  error?: string;
}

/**
 * Validates and summarizes a per-character ComfyUI workflow JSON.
 * Rejects non-API UI graph files with explicit Export (API) guidance rather than failing silently.
 */
export function validateAndSummarizeComfyWorkflow(
  rawJson: string
): ComfyCharacterWorkflowValidation {
  const parsed = parseComfyWorkflowJson(rawJson);
  if (parsed.format === 'ui_graph') {
    return {
      ok: false,
      format: 'ui_graph',
      nodeCount: 0,
      positiveCount: 0,
      negativeCount: 0,
      hasPlaceholder: false,
      error: "ComfyUI에서 'Export (API)'로 내보낸 JSON 파일을 선택해 주세요.",
    };
  }
  if (parsed.format !== 'api' || !parsed.apiGraph) {
    return {
      ok: false,
      format: 'invalid',
      nodeCount: 0,
      positiveCount: 0,
      negativeCount: 0,
      hasPlaceholder: false,
      error: parsed.error || '올바른 ComfyUI API JSON 파일이 아닙니다.',
    };
  }

  const graph = parsed.apiGraph;
  const fields = extractComfyEditableFields(graph);
  const posFields = fields.filter((f) => f.kind === 'positive');
  const negFields = fields.filter((f) => f.kind === 'negative');
  const modelField = fields.find((f) => f.kind === 'model');
  const samplerField = fields.find((f) => f.kind === 'sampler');
  const nodeCount = Object.keys(graph).length;
  const hasPlaceholder = /\{\{(positive|prompt)\}\}/.test(rawJson);

  const summaryParts = [`노드 ${nodeCount}개`];
  if (posFields.length > 0 || negFields.length > 0) {
    summaryParts.push(`긍정 ${posFields.length} · 부정 ${negFields.length}`);
  }
  if (modelField && typeof modelField.value === 'string' && modelField.value.trim()) {
    summaryParts.push(modelField.value.replace(/\\/g, '/').split('/').pop() || modelField.value);
  } else if (samplerField && typeof samplerField.value === 'string' && samplerField.value.trim()) {
    summaryParts.push(samplerField.value);
  }

  return {
    ok: true,
    format: 'api',
    normalizedJson: JSON.stringify(graph),
    nodeCount,
    positiveCount: posFields.length,
    negativeCount: negFields.length,
    hasPlaceholder,
    positivePreview:
      typeof posFields[0]?.value === 'string' ? posFields[0].value.trim().slice(0, 140) : undefined,
    negativePreview:
      typeof negFields[0]?.value === 'string' ? negFields[0].value.trim().slice(0, 140) : undefined,
    summary: summaryParts.join(' · '),
  };
}

async function fetchComfyModelsFolder(
  base: string,
  folder: string,
  token: string,
  signal?: AbortSignal
): Promise<string[]> {
  try {
    const res = await resolveRemoteOrJsonCall({
      targetUrl: `${base}/models/${encodeURIComponent(folder)}`,
      method: 'GET',
      token,
      extraHeaders: {},
      timeoutMs: 10000,
      signal,
    });
    return Array.isArray(res.data)
      ? res.data.filter((x): x is string => typeof x === 'string')
      : [];
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    return [];
  }
}

/**
 * Fetches PC ComfyUI `/object_info` (and `/models/loras`, with per-class & `/models/*` fallback),
 * builds the schema/file cache, persists it to localStorage, and returns it.
 */
export async function fetchComfyWorkflowSchemaCatalog(
  settings: EngineSettings,
  graph?: ComfyApiGraph | null,
  signal?: AbortSignal
): Promise<ComfyPcWorkflowSchemaCache> {
  const base = normalizeUrl(settings.comfyBaseUrl || 'http://127.0.0.1:8188');
  const token = getEffectiveImageToken(settings, 'comfyui');
  const graphClassTypes = graph
    ? Array.from(
        new Set(
          Object.values(graph)
            .map((n) => n?.class_type)
            .filter((c): c is string => typeof c === 'string' && c.trim().length > 0)
        )
      )
    : [];

  let objectInfo: ComfyObjectInfoMap = {};
  let objInfoSucceeded = false;
  let firstError: unknown = null;

  const [objResult, lorasFromModels] = await Promise.all([
    resolveRemoteOrJsonCall({
      targetUrl: `${base}/object_info`,
      method: 'GET',
      token,
      extraHeaders: {},
      timeoutMs: 20000,
      signal,
    }).catch((err) => {
      if (err instanceof Error && err.name === 'AbortError') throw err;
      firstError = err;
      return null;
    }),
    fetchComfyModelsFolder(base, 'loras', token, signal),
  ]);

  if (objResult?.data && typeof objResult.data === 'object' && !Array.isArray(objResult.data)) {
    objectInfo = objResult.data as ComfyObjectInfoMap;
    objInfoSucceeded = Object.keys(objectInfo).length > 0;
  }

  let extraFolders: Partial<ComfyPcWorkflowSchemaCache['folderFallbacks']> = {
    loras: lorasFromModels,
  };

  if (!objInfoSucceeded) {
    const fallbackClasses = Array.from(
      new Set([
        ...graphClassTypes,
        'CheckpointLoaderSimple',
        'UNETLoader',
        'CLIPLoader',
        'DualCLIPLoader',
        'VAELoader',
        'LoraLoader',
        'LoraLoaderModelOnly',
      ])
    ).slice(0, 48);

    const [perNodeResults, ckpts, diffModels, unets, textEnc, clips, vaes] = await Promise.all([
      Promise.all(
        fallbackClasses.map((cls) =>
          resolveRemoteOrJsonCall({
            targetUrl: `${base}/object_info/${encodeURIComponent(cls)}`,
            method: 'GET',
            token,
            extraHeaders: {},
            timeoutMs: 10000,
            signal,
          })
            .then((res) =>
              res.data && typeof res.data === 'object' ? (res.data as ComfyObjectInfoMap) : null
            )
            .catch((err) => {
              if (err instanceof Error && err.name === 'AbortError') throw err;
              return null;
            })
        )
      ),
      fetchComfyModelsFolder(base, 'checkpoints', token, signal),
      fetchComfyModelsFolder(base, 'diffusion_models', token, signal),
      fetchComfyModelsFolder(base, 'unet', token, signal),
      fetchComfyModelsFolder(base, 'text_encoders', token, signal),
      fetchComfyModelsFolder(base, 'clip', token, signal),
      fetchComfyModelsFolder(base, 'vae', token, signal),
    ]);

    for (const part of perNodeResults) {
      if (part) {
        Object.assign(objectInfo, part);
      }
    }

    extraFolders = {
      checkpoints: ckpts,
      unets: Array.from(new Set([...diffModels, ...unets])),
      clips: Array.from(new Set([...textEnc, ...clips])),
      vaes,
      loras: lorasFromModels,
    };

    const hasAnyData =
      Object.keys(objectInfo).length > 0 ||
      ckpts.length > 0 ||
      diffModels.length > 0 ||
      unets.length > 0 ||
      textEnc.length > 0 ||
      clips.length > 0 ||
      vaes.length > 0 ||
      lorasFromModels.length > 0;

    if (!hasAnyData) {
      const msg =
        firstError instanceof Error
          ? firstError.message
          : 'PC ComfyUI 서버에서 /object_info 및 모델 목록을 불러오지 못했습니다.';
      throw new Error(msg);
    }
  }

  const cache = buildComfyWorkflowSchemaCache(base, objectInfo, extraFolders, graphClassTypes);
  saveCachedComfyWorkflowSchema(cache);
  return cache;
}
