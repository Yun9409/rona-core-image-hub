import type {
  EngineSettings,
  LocalModel,
  VisionAspectRatio,
  VisionImageStyleCategory,
  VisionReversePromptResult,
} from './types/studio';
import { sendVisionLlmPrompt } from './localBackends';
import { imageHubNativeBridge } from './adapters';
const { isNativeAndroidApp } = imageHubNativeBridge;
import {
  getActiveAiCoreRuntimeInfo,
  resolveMmprojPathForModel,
  runWithLocalLlmLifecycle,
} from './onDeviceLifecycle';

export const VISION_UNSUPPORTED_MESSAGE =
  '현재 선택된 모델은 이미지 인식을 지원하지 않습니다. 비전 지원 모델(API 또는 멀티모달 로컬 모델)로 전환해 주세요';

const STYLE_LABEL_MAP: Record<VisionImageStyleCategory, string> = {
  photorealistic: '실사 · 포토리얼',
  '2d_anime': '2D 애니메이션 · 일러스트',
  semi_realistic: '반실사 · 2.5D',
  '3d_cg': '3D CG · 렌더링',
  oil_painting: '유화 · 회화',
  watercolor: '수채화',
  pixel_art: '픽셀 아트',
  other: '기타 화풍',
};

const ASPECT_DIMENSIONS_MAP: Record<VisionAspectRatio, { width: number; height: number }> = {
  portrait: { width: 832, height: 1216 },
  landscape: { width: 1216, height: 832 },
  square: { width: 1024, height: 1024 },
};

export function getVisionAspectDimensions(ratio: VisionAspectRatio): {
  width: number;
  height: number;
} {
  return ASPECT_DIMENSIONS_MAP[ratio] || ASPECT_DIMENSIONS_MAP.square;
}

export function getVisionStyleLabel(category: VisionImageStyleCategory): string {
  return STYLE_LABEL_MAP[category] || STYLE_LABEL_MAP.other;
}

function findActiveLocalModel(
  settings: EngineSettings,
  models: LocalModel[],
  runtime: 'llama_native' | 'litert_native'
): LocalModel | undefined {
  const localLlms = models.filter(
    (m) =>
      m.category === 'llm' &&
      Boolean(m.filePath) &&
      ((m.format || '').toUpperCase() === 'GGUF' ||
        (m.format || '').toUpperCase() === 'LITERT' ||
        /\.(gguf|litertlm|task)$/i.test(m.fileName))
  );
  const wantLiteRt = runtime === 'litert_native';
  const matchesRuntime = (m: LocalModel) => {
    const isLiteRt =
      (m.format || '').toUpperCase() === 'LITERT' ||
      /\.(litertlm|task)$/i.test(m.fileName);
    return wantLiteRt ? isLiteRt : !isLiteRt;
  };
  return (
    localLlms.find((m) => m.id === settings.activeLocalModelId && matchesRuntime(m)) ||
    localLlms.find(matchesRuntime)
  );
}

function isLikelyTextOnlyLiteRtModel(model: LocalModel): boolean {
  const hay = `${model.name} ${model.fileName}`.toLowerCase();
  if (
    /gemma[-_.\s]?4|gemma[-_.\s]?3n|\be[24]b\b|vision|vl|omni|multimodal|paligemma|pixtral|llava/i.test(
      hay
    )
  ) {
    return false;
  }
  if (
    /qwen|llama|phi|deepseek|mistral|smollm|gemma[-_.\s]?2|gemma[-_.\s]?3[-_.\s]?1b/i.test(
      hay
    )
  ) {
    return true;
  }
  return false;
}

export function checkActiveLlmVisionSupport(
  settings: EngineSettings,
  models: LocalModel[]
): { supported: boolean; reason?: string; modelLabel?: string } {
  if (settings.activeLlmRuntime === 'aicore') {
    if (!isNativeAndroidApp()) {
      return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
    }
    const aiInfo = getActiveAiCoreRuntimeInfo();
    if (aiInfo && !aiInfo.supportsVision) {
      return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
    }
    return { supported: true, modelLabel: aiInfo?.modelName || 'Gemini Nano (AICore)' };
  }

  if (settings.activeLlmRuntime === 'llama_native') {
    if (!isNativeAndroidApp()) {
      return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
    }
    const target = findActiveLocalModel(settings, models, 'llama_native');
    if (!target) {
      return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
    }
    if (settings.llamaMmprojModelId === 'off') {
      return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
    }
    const mmprojPath = resolveMmprojPathForModel(settings, models, target, {
      requireVision: true,
    });
    if (!mmprojPath) {
      return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
    }
    return { supported: true, modelLabel: target.name || target.fileName };
  }

  if (settings.activeLlmRuntime === 'litert_native') {
    if (!isNativeAndroidApp()) {
      return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
    }
    const target = findActiveLocalModel(settings, models, 'litert_native');
    if (!target || isLikelyTextOnlyLiteRtModel(target)) {
      return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
    }
    return { supported: true, modelLabel: target.name || target.fileName };
  }

  if (!settings.llmBaseUrl.trim() || !settings.llmModelName.trim()) {
    return { supported: false, reason: VISION_UNSUPPORTED_MESSAGE };
  }
  return { supported: true, modelLabel: settings.llmModelName.trim() };
}

function normalizeStyleCategory(raw: unknown): VisionImageStyleCategory {
  const s = String(raw || '')
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_');
  if (s.includes('photo') || s.includes('real_photo') || s === 'realistic') {
    return 'photorealistic';
  }
  if (s.includes('semi') || s.includes('2.5d') || s.includes('2_5d')) {
    return 'semi_realistic';
  }
  if (s.includes('anime') || s.includes('2d') || s.includes('illustration') || s.includes('manga')) {
    return '2d_anime';
  }
  if (s.includes('3d') || s.includes('cg') || s.includes('render')) {
    return '3d_cg';
  }
  if (s.includes('oil')) return 'oil_painting';
  if (s.includes('water')) return 'watercolor';
  if (s.includes('pixel')) return 'pixel_art';
  return 'other';
}

function normalizeAspectRatio(raw: unknown): VisionAspectRatio {
  const s = String(raw || '').trim().toLowerCase();
  if (
    s.includes('portrait') ||
    s.includes('vertical') ||
    s.includes('tall') ||
    s.includes('세로') ||
    s === '2:3' ||
    s === '3:4' ||
    s === '9:16'
  ) {
    return 'portrait';
  }
  if (
    s.includes('landscape') ||
    s.includes('horizontal') ||
    s.includes('wide') ||
    s.includes('가로') ||
    s === '3:2' ||
    s === '4:3' ||
    s === '16:9'
  ) {
    return 'landscape';
  }
  return 'square';
}

function parseVisionReversePromptResponse(
  rawText: string,
  userHint: string,
  analyzedByModel: string
): VisionReversePromptResult {
  const cleaned = rawText
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/```$/i, '')
    .trim();

  let parsedObj: Record<string, unknown> | null = null;
  const firstBrace = cleaned.indexOf('{');
  const lastBrace = cleaned.lastIndexOf('}');
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    try {
      const candidate = JSON.parse(cleaned.slice(firstBrace, lastBrace + 1));
      if (candidate && typeof candidate === 'object' && !Array.isArray(candidate)) {
        parsedObj = candidate as Record<string, unknown>;
      }
    } catch {
      // Fallback to heuristic parsing below
    }
  }

  let styleCategory: VisionImageStyleCategory = '2d_anime';
  let positivePrompt = '';
  let negativePrompt =
    'lowres, bad anatomy, bad hands, blurry, worst quality, low quality, watermark, text';
  let aspectRatio: VisionAspectRatio = 'portrait';

  if (parsedObj) {
    styleCategory = normalizeStyleCategory(
      parsedObj.style_category ?? parsedObj.styleCategory ?? parsedObj.style
    );
    const rawPos =
      parsedObj.positive_prompt ??
      parsedObj.positivePrompt ??
      parsedObj.prompt ??
      parsedObj.description;
    if (typeof rawPos === 'string' && rawPos.trim()) {
      positivePrompt = rawPos.trim();
    }
    const rawNeg =
      parsedObj.negative_prompt ??
      parsedObj.negativePrompt ??
      parsedObj.negative ??
      parsedObj.uc;
    if (typeof rawNeg === 'string' && rawNeg.trim()) {
      negativePrompt = rawNeg.trim();
    }
    aspectRatio = normalizeAspectRatio(
      parsedObj.aspect_ratio ?? parsedObj.aspectRatio ?? parsedObj.orientation
    );
  } else {
    const posMatch = /(?:positive[_\s]*prompt|prompt)\s*:\s*([^\n]+)/i.exec(cleaned);
    const negMatch = /(?:negative[_\s]*prompt|negative)\s*:\s*([^\n]+)/i.exec(cleaned);
    positivePrompt = (posMatch?.[1] || cleaned)
      .replace(/^["'`]+|["'`]+$/g, '')
      .trim();
    if (negMatch?.[1]?.trim()) {
      negativePrompt = negMatch[1].replace(/^["'`]+|["'`]+$/g, '').trim();
    }
    if (/photoreal|photo|real/i.test(cleaned)) styleCategory = 'photorealistic';
  }

  if (!positivePrompt) {
    throw new Error('비전 모델이 유효한 이미지 프롬프트를 반환하지 못했습니다.');
  }

  const dims = getVisionAspectDimensions(aspectRatio);
  return {
    styleCategory,
    styleLabel: getVisionStyleLabel(styleCategory),
    positivePrompt,
    negativePrompt,
    aspectRatio,
    suggestedWidth: dims.width,
    suggestedHeight: dims.height,
    ...(userHint ? { appliedUserHint: userHint } : {}),
    analyzedByModel,
    analyzedAt: new Date().toISOString(),
  };
}

function isVisionUnsupportedRuntimeError(err: unknown): boolean {
  const msg = (err instanceof Error ? err.message : String(err || '')).toLowerCase();
  return (
    msg.includes('mmproj') ||
    msg.includes('multimodal') ||
    msg.includes('image_url') ||
    msg.includes('image input') ||
    msg.includes('does not support image') ||
    msg.includes('not support vision') ||
    msg.includes('vision is not supported') ||
    msg.includes('no vision') ||
    msg.includes('cannot process image') ||
    msg.includes('unsupported content type') ||
    msg.includes('expected string') ||
    msg.includes('does not support media')
  );
}

export async function analyzeImageWithVisionLlm(options: {
  settings: EngineSettings;
  models: LocalModel[];
  imageDataUrl: string;
  userModificationHint?: string;
  signal?: AbortSignal;
  onStatus?: (msg: string) => void;
}): Promise<VisionReversePromptResult> {
  const { settings, models, imageDataUrl, signal, onStatus } = options;
  const userHint = (options.userModificationHint || '').trim();

  const support = checkActiveLlmVisionSupport(settings, models);
  if (!support.supported) {
    throw new Error(support.reason || VISION_UNSUPPORTED_MESSAGE);
  }

  const systemInstruction = [
    'You are an expert AI image-generation reverse-prompt engineer.',
    'Inspect the input image carefully and output ONLY a single valid JSON object (no markdown fences, no commentary) with this exact schema:',
    '{"style_category":"photorealistic|2d_anime|semi_realistic|3d_cg|oil_painting|watercolor|pixel_art|other","positive_prompt":"detailed English prompt","negative_prompt":"recommended English negative prompt","aspect_ratio":"portrait|landscape|square"}',
    'Requirements for positive_prompt:',
    '- Write rich, accurate English image-generation tags/phrases covering: art style & medium, subject gender/age/appearance (hair, eyes, skin, body), facial expression, outfit & accessories, pose & action, background & environment, camera angle/framing, lighting & shadows, and color palette.',
    '- Keep it concise yet highly descriptive (around 40-100 words or comma-separated tags).',
    '- Requirements for negative_prompt: list clear English quality & artifact exclusions tailored to the detected style.',
  ].join('\n');

  const userPrompt = userHint
    ? [
        'Analyze this reference image and produce the JSON reverse-prompt.',
        `IMPORTANT USER MODIFICATION REQUEST: "${userHint}"`,
        'Preserve the reference image\'s core art style, subject identity/appearance, framing, and quality from the image, while cleanly applying the user\'s requested modification into positive_prompt (and updating negative_prompt if needed so it does not conflict).',
      ].join('\n\n')
    : 'Analyze this reference image in detail and produce the JSON reverse-prompt for generating a visually similar image.';

  onStatus?.('비전 AI로 이미지 스타일·구도 분석 중...');

  try {
    const res = await runWithLocalLlmLifecycle(
      settings,
      models,
      () =>
        sendVisionLlmPrompt(
          settings,
          systemInstruction,
          userPrompt,
          imageDataUrl,
          signal
        ),
      {
        requireVision: true,
        onStatus,
        activityKind: 'llm',
        activityLabel: '비전 이미지 역추출 중…',
      }
    );

    return parseVisionReversePromptResponse(
      res.text,
      userHint,
      res.model || support.modelLabel || 'Vision LLM'
    );
  } catch (err) {
    if (signal?.aborted || (err instanceof Error && err.name === 'AbortError')) {
      throw err;
    }
    if (isVisionUnsupportedRuntimeError(err)) {
      throw new Error(VISION_UNSUPPORTED_MESSAGE);
    }
    throw err;
  }
}
