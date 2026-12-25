import { useSyncExternalStore } from 'react';
import type {
  ActiveLoraItem,
  EngineSettings,
  LocalModel,
  QuantType,
  SdCheckpointArch,
  SdDitArch,
  SdModelConfig,
} from './types/studio';
import {
  appendHuggingFaceMirrorHint,
  classifyHuggingFaceFile,
  fetchCivitaiModelVersionDetail,
  isGatedAccessErrorMessage,
  isTrustedHuggingFaceAuthHost,
  normalizeHuggingFaceMirrorBaseUrl,
  rewriteHuggingFaceMirrorUrl,
  type HubDownloadItem,
  type HubTargetRole,
} from './modelHubAndComfy';
import { imageHubNativeBridge } from './adapters';
import type {
  NativeDownloadStatus,
  SdVaultCategory,
  SdVaultFileEntry,
} from './nativeBridge';
const { isNativeAndroidApp, KoraOnDevice } = imageHubNativeBridge;
import { isImageDiffusionGgufFile, isMmprojModelFile } from './onDeviceLifecycle';
import {
  autoPairFamilyEncodersAndVae,
  buildHubComponentCandidates,
  createSdModelConfig,
  getAutoPairedComponentFields,
  inferLoraBaseModelFromHints,
  isDitModelCandidate,
  isExcludedImageModelPath,
  isSdVaultModelPath,
  normalizeLoraTriggerWords,
  normalizeModelMatchKey,
  resolveSdStudioSettings,
  saveLoraMetadata,
  stripModelFileExtension,
  syncSdModelsRegistry,
} from './sdStudioHelpers';

const PROCESSED_KEYS_LS = 'kora_hub_processed_downloads_v1';
const ACTIVE_META_LS = 'kora_hub_active_download_meta_v1';
const DOWNLOAD_QUEUE_LS = 'kora_hub_download_queue_v1';

export interface HubRegistrationEvent {
  id: string;
  role: HubTargetRole;
  displayName: string;
  fileName: string;
  filePath: string;
  badge: string;
  autoSlot?: 'llm' | 'mmproj' | 'draft';
  localModelId?: string;
  sdModelId?: string;
  loraId?: string;
  createdAt: number;
}

export interface HubDownloadErrorInfo {
  message: string;
  isGated: boolean;
  provider?: 'huggingface' | 'civitai';
  itemName?: string;
}

export interface HubDownloadManagerSnapshot {
  activeItem: HubDownloadItem | null;
  nativeStatus: NativeDownloadStatus | null;
  queue: HubDownloadItem[];
  notice: string | null;
  error: HubDownloadErrorInfo | null;
  latestRegistration: HubRegistrationEvent | null;
}

interface HubStoreBindings {
  getSettings: () => EngineSettings;
  getModels: () => LocalModel[];
  onAddLocalModel: (model: LocalModel) => void;
  onUpdateSettings: (patch: Partial<EngineSettings>) => void;
  onRegisteredToast?: (event: HubRegistrationEvent) => void;
}

let storeBindings: HubStoreBindings | null = null;
let pollTimer: ReturnType<typeof setInterval> | null = null;
let pollInFlight = false;
let lifecycleInstalled = false;

function readProcessedSet(): Set<string> {
  try {
    if (typeof localStorage === 'undefined') return new Set();
    const raw = localStorage.getItem(PROCESSED_KEYS_LS);
    if (!raw) return new Set();
    const arr = JSON.parse(raw);
    return Array.isArray(arr) ? new Set(arr.filter((x): x is string => typeof x === 'string')) : new Set();
  } catch {
    return new Set();
  }
}

function saveProcessedSet(set: Set<string>): void {
  try {
    if (typeof localStorage === 'undefined') return;
    const trimmed = Array.from(set).slice(-150);
    localStorage.setItem(PROCESSED_KEYS_LS, JSON.stringify(trimmed));
  } catch {
    // Ignore storage quota errors
  }
}

const processedKeys = readProcessedSet();

function markProcessedKey(key: string): void {
  if (!key) return;
  processedKeys.add(key);
  saveProcessedSet(processedKeys);
}

function loadSavedActiveMeta(): HubDownloadItem | null {
  try {
    if (typeof localStorage === 'undefined') return null;
    const raw = localStorage.getItem(ACTIVE_META_LS);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as HubDownloadItem;
    return parsed && typeof parsed.fileName === 'string' ? parsed : null;
  } catch {
    return null;
  }
}

function saveActiveMeta(item: HubDownloadItem | null): void {
  try {
    if (typeof localStorage === 'undefined') return;
    if (!item) {
      localStorage.removeItem(ACTIVE_META_LS);
    } else {
      localStorage.setItem(ACTIVE_META_LS, JSON.stringify(item));
    }
  } catch {
    // Ignore
  }
}

function loadSavedQueue(): HubDownloadItem[] {
  try {
    if (typeof localStorage === 'undefined') return [];
    const raw = localStorage.getItem(DOWNLOAD_QUEUE_LS);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? (parsed as HubDownloadItem[]).filter((x) => Boolean(x && x.fileName && x.downloadUrl))
      : [];
  } catch {
    return [];
  }
}

function saveQueue(list: HubDownloadItem[]): void {
  try {
    if (typeof localStorage === 'undefined') return;
    if (list.length === 0) {
      localStorage.removeItem(DOWNLOAD_QUEUE_LS);
    } else {
      localStorage.setItem(DOWNLOAD_QUEUE_LS, JSON.stringify(list));
    }
  } catch {
    // Ignore
  }
}

let snapshot: HubDownloadManagerSnapshot = {
  activeItem: loadSavedActiveMeta(),
  nativeStatus: null,
  queue: loadSavedQueue(),
  notice: null,
  error: null,
  latestRegistration: null,
};

const listeners = new Set<() => void>();

function emitChange(patch: Partial<HubDownloadManagerSnapshot>): void {
  snapshot = { ...snapshot, ...patch };
  listeners.forEach((fn) => fn());
}

export function subscribeHubDownloadManager(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getHubDownloadManagerSnapshot(): HubDownloadManagerSnapshot {
  return snapshot;
}

export function useHubDownloadManager(): HubDownloadManagerSnapshot {
  return useSyncExternalStore(
    subscribeHubDownloadManager,
    getHubDownloadManagerSnapshot,
    getHubDownloadManagerSnapshot
  );
}

export function clearHubDownloadFeedback(): void {
  emitChange({ notice: null, error: null });
}

function buildCompletedKey(st: NativeDownloadStatus): string {
  return `${st.downloadId || ''}|${(st.targetPath || st.fileName || '').trim().toLowerCase()}`;
}

export function resolveEffectiveHubItemTarget(item: HubDownloadItem): {
  targetRole: HubTargetRole;
  targetVault: 'sd_vault' | 'llm_vault';
  sdCategory?: SdVaultCategory;
  subdir: string;
} {
  if (item.targetRole && item.targetVault) {
    const vault = item.targetVault === 'sd_vault' ? 'sd_vault' : 'llm_vault';
    return {
      targetRole: item.targetRole,
      targetVault: vault,
      sdCategory: item.sdCategory,
      subdir:
        vault === 'sd_vault'
          ? item.sdCategory || 'checkpoints'
          : 'llm_models',
    };
  }

  if (item.source === 'civitai') {
    const t = (item.civitaiType || '').toLowerCase();
    if (t === 'upscaler' || item.category === 'upscaler') {
      return {
        targetRole: 'sd_upscaler',
        targetVault: 'sd_vault',
        sdCategory: 'upscalers',
        subdir: 'upscalers',
      };
    }
    if (t === 'lora' || t === 'locon' || t === 'dora' || item.category === 'lora') {
      return {
        targetRole: 'sd_lora',
        targetVault: 'sd_vault',
        sdCategory: 'loras',
        subdir: 'loras',
      };
    }
    if (t === 'vae' || item.category === 'vae') {
      return {
        targetRole: 'sd_vae',
        targetVault: 'sd_vault',
        sdCategory: 'vae',
        subdir: 'vae',
      };
    }
    if (t === 'textualinversion') {
      return {
        targetRole: 'sd_encoder',
        targetVault: 'sd_vault',
        sdCategory: 'encoders',
        subdir: 'encoders',
      };
    }
    const isDit = isDitModelCandidate({
      name: `${item.name} ${item.civitaiBaseModel || ''} ${item.fileName}`,
    });
    return {
      targetRole: isDit ? 'sd_dit' : 'sd_checkpoint',
      targetVault: 'sd_vault',
      sdCategory: 'checkpoints',
      subdir: 'checkpoints',
    };
  }

  const cls = classifyHuggingFaceFile(
    item.repoId || item.subtitle || '',
    item.fileName,
    []
  );
  return {
    targetRole: cls.targetRole,
    targetVault: cls.targetVault,
    sdCategory: cls.sdCategory,
    subdir:
      cls.targetVault === 'sd_vault'
        ? cls.sdCategory || 'checkpoints'
        : 'llm_models',
  };
}

function inferProviderForUrl(
  url: string,
  fallbackSource?: HubDownloadItem['source'],
  hfMirrorBaseUrl?: string
): 'huggingface' | 'civitai' | '' {
  try {
    const parsed = new URL(url);
    const host = parsed.hostname.toLowerCase();
    if (host === 'huggingface.co' || host.endsWith('.huggingface.co')) {
      return 'huggingface';
    }
    if (host === 'civitai.com' || host.endsWith('.civitai.com')) {
      return 'civitai';
    }
    if (isTrustedHuggingFaceAuthHost(url, hfMirrorBaseUrl)) {
      return 'huggingface';
    }
    return '';
  } catch {
    if (fallbackSource === 'civitai') return 'civitai';
    if (fallbackSource === 'huggingface') return 'huggingface';
    return '';
  }
}

function inferQuantFromFileName(fileName: string, isLiteRtOrAux: boolean): QuantType {
  const lower = fileName.toLowerCase();
  if (lower.includes('q4_k')) return 'Q4_K_M';
  if (lower.includes('q5_k')) return 'Q5_K_M';
  if (lower.includes('q4_0')) return 'Q4_0';
  if (lower.includes('iq4')) return 'IQ4_XS';
  if (lower.includes('q8')) return 'Q8_0';
  if (lower.includes('fp16') || lower.includes('f16')) return 'FP16';
  if (lower.includes('bf16')) return 'BF16';
  if (isLiteRtOrAux) return 'INT4';
  return 'Q4_K_M';
}

function inferDitArchFromHints(haystack: string): SdDitArch {
  const h = haystack.toLowerCase();
  if (/\bmoss\b|moss[-_ ]?image/i.test(h)) return 'moss';
  if (/\banima\b|qwen[-_ ]?image/i.test(h)) return 'anima_qwen';
  if (/\bflux\b|\bchroma\b/i.test(h)) return 'flux';
  if (/\bsd\s*3(?:\.5)?\b/i.test(h)) return 'sd3';
  if (/\bwan(?:\s*2|\b)/i.test(h)) return 'wan';
  if (/\bz[-_ ]?image\b/i.test(h)) return 'z_image';
  return 'other_dit';
}

function inferCheckpointArchFromHints(haystack: string): SdCheckpointArch {
  const h = haystack.toLowerCase();
  if (/\b(sd\s*1\.5|sd15|v1-5)\b/i.test(h)) return 'sd15';
  return 'sdxl';
}

function recoverItemFromNativeStatus(st: NativeDownloadStatus): HubDownloadItem {
  if (st.metaJson) {
    try {
      const parsed = JSON.parse(st.metaJson) as HubDownloadItem;
      if (parsed && typeof parsed.fileName === 'string') {
        return parsed;
      }
    } catch {
      // Fall through
    }
  }
  const saved = loadSavedActiveMeta();
  if (
    saved &&
    saved.fileName.trim().toLowerCase() === (st.fileName || '').trim().toLowerCase()
  ) {
    return saved;
  }

  const targetPath = (st.targetPath || '').replace(/\\/g, '/');
  const lowerPath = targetPath.toLowerCase();
  const fileName = st.fileName || targetPath.split('/').pop() || 'model.gguf';
  const sizeMB =
    st.totalBytes > 0 ? Math.max(1, Math.round(st.totalBytes / (1024 * 1024))) : 100;

  if (isSdVaultModelPath(targetPath)) {
    let targetRole: HubTargetRole = 'sd_checkpoint';
    let sdCategory: SdVaultCategory = 'checkpoints';
    let category: HubDownloadItem['category'] = 'image';
    if (lowerPath.includes('/loras/')) {
      targetRole = 'sd_lora';
      sdCategory = 'loras';
      category = 'lora';
    } else if (lowerPath.includes('/vae/')) {
      targetRole = 'sd_vae';
      sdCategory = 'vae';
      category = 'vae';
    } else if (lowerPath.includes('/encoders/')) {
      targetRole = 'sd_encoder';
      sdCategory = 'encoders';
      category = 'encoder';
    } else if (lowerPath.includes('/upscalers/')) {
      targetRole = 'sd_upscaler';
      sdCategory = 'upscalers';
      category = 'upscaler';
    } else if (isDitModelCandidate({ name: fileName, diffusionModelPath: targetPath })) {
      targetRole = 'sd_dit';
    }
    return {
      id: `recovered-${st.downloadId || Date.now()}`,
      name: stripModelFileExtension(fileName),
      subtitle: '완료된 이미지 모델',
      source: 'huggingface',
      category,
      subdir: sdCategory,
      fileName,
      downloadUrl: '',
      sizeLabel: `${sizeMB} MB`,
      sizeMB,
      baseArch: 'SDXL',
      targetRole,
      targetVault: 'sd_vault',
      sdCategory,
    };
  }

  const isMmproj = isMmprojModelFile(fileName);
  return {
    id: `recovered-${st.downloadId || Date.now()}`,
    name: stripModelFileExtension(fileName),
    subtitle: '완료된 온디바이스 모델',
    source: 'huggingface',
    category: isMmproj ? 'encoder' : 'llm',
    subdir: 'llm_models',
    fileName,
    downloadUrl: '',
    sizeLabel: `${sizeMB} MB`,
    sizeMB,
    baseArch: 'LLM',
    autoSlot: isMmproj ? 'mmproj' : 'llm',
    targetRole: isMmproj ? 'mmproj' : 'llm',
    targetVault: 'llm_vault',
  };
}

async function pairSdModelsWithLlmVaultAsset(
  newAsset: LocalModel | null,
  filePath: string,
  fileName: string,
  isMmproj: boolean
): Promise<number> {
  if (!storeBindings) return 0;
  const lowerName = fileName.toLowerCase();
  if (!lowerName.endsWith('.gguf')) return 0;
  if (!isMmproj && isImageDiffusionGgufFile(fileName)) return 0;

  const curSettings = storeBindings.getSettings();
  const studio = resolveSdStudioSettings(curSettings.sdStudio);
  if (!studio.models.some((m) => m.kind !== 'api')) return 0;

  let vaultFiles: SdVaultFileEntry[] = [];
  if (isNativeAndroidApp()) {
    try {
      const res = await KoraOnDevice.listSdVaultFiles();
      vaultFiles = res.files || [];
    } catch {
      vaultFiles = [];
    }
  }

  const localModels = newAsset
    ? [newAsset, ...storeBindings.getModels()]
    : storeBindings.getModels();
  const candidates = buildHubComponentCandidates({
    vaultFiles,
    localModels,
    extraCandidates: [
      {
        path: filePath,
        name: fileName,
        category: isMmproj ? 'mmproj' : 'llm',
      },
    ],
  });

  let linkedCount = 0;
  const nextModels = studio.models.map((m) => {
    if (m.kind === 'api') return m;
    const paired = autoPairFamilyEncodersAndVae(m, candidates, {
      replaceExisting: false,
      existingModels: studio.models,
    });
    if (getAutoPairedComponentFields(m, paired).length === 0) return m;
    linkedCount += 1;
    return createSdModelConfig({
      ...m,
      ...paired,
      id: m.id,
      name: m.name,
    });
  });

  if (linkedCount > 0) {
    storeBindings.onUpdateSettings({
      sdStudio: {
        ...studio,
        models: nextModels,
      },
    });
    syncSdModelsRegistry(nextModels, curSettings.activeLoras || []);
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('kora:sd-vault-updated'));
    }
  }
  return linkedCount;
}

async function registerCompletedDownloadToStores(
  rawItem: HubDownloadItem | null,
  st: NativeDownloadStatus
): Promise<HubRegistrationEvent | null> {
  if (!storeBindings) return null;
  const item = rawItem || recoverItemFromNativeStatus(st);
  const filePath = (st.targetPath || '').trim();
  const fileName = (st.fileName || item.fileName || '').trim();
  if (!filePath || !fileName) return null;

  const target = resolveEffectiveHubItemTarget(item);
  const settings = storeBindings.getSettings();
  const sizeBytes = st.totalBytes || st.downloadedBytes || (item.sizeMB || 100) * 1024 * 1024;

  // -------------------------------------------------------------------------
  // A. Image Models (Checkpoint / DiT / LoRA / VAE / Encoder) -> rona_vault/sd_models
  // -------------------------------------------------------------------------
  if (target.targetVault === 'sd_vault' || isSdVaultModelPath(filePath)) {
    const studio = resolveSdStudioSettings(settings.sdStudio);
    let vaultFiles: SdVaultFileEntry[] = [];
    if (isNativeAndroidApp()) {
      try {
        const res = await KoraOnDevice.listSdVaultFiles();
        vaultFiles = res.files || [];
      } catch {
        // Use fallback candidate entry below
      }
    }
    const vaultCandidates = buildHubComponentCandidates({
      vaultFiles,
      localModels: storeBindings.getModels(),
      extraCandidates: [
        {
          path: filePath,
          name: fileName,
          category: target.sdCategory || 'checkpoints',
        },
      ],
    });

    if (target.targetRole === 'sd_lora') {
      const displayName =
        item.name && item.name !== item.fileName
          ? item.name
          : stripModelFileExtension(fileName);
      let trainedWords = normalizeLoraTriggerWords(item.trainedWords);
      let notes = item.modelDescriptionSummary || '';
      let recommendedStrength = item.recommendedStrength;
      let resolvedBaseModel = inferLoraBaseModelFromHints({
        explicitBaseModel: item.civitaiBaseModel || item.baseModel,
        repoId: item.repoId,
        fileName,
      });
      const sourceUrl =
        item.sourceUrl ||
        (item.civitaiModelId
          ? `https://civitai.com/models/${item.civitaiModelId}${
              item.civitaiVersionId ? `?modelVersionId=${item.civitaiVersionId}` : ''
            }`
          : item.repoId
            ? `https://huggingface.co/${item.repoId}`
            : undefined);

      if (
        item.source === 'civitai' &&
        item.civitaiVersionId &&
        (trainedWords.length === 0 || !resolvedBaseModel)
      ) {
        const verDetail = await fetchCivitaiModelVersionDetail(
          item.civitaiVersionId,
          settings.civitaiToken
        ).catch(() => null);
        if (verDetail) {
          if (trainedWords.length === 0 && verDetail.trainedWords.length > 0) {
            trainedWords = verDetail.trainedWords;
          }
          if (!resolvedBaseModel && verDetail.baseModel) {
            resolvedBaseModel = inferLoraBaseModelFromHints({
              explicitBaseModel: verDetail.baseModel,
              fileName,
            });
          }
          if (!notes && verDetail.descriptionPlain) {
            notes = verDetail.descriptionPlain.slice(0, 280);
          }
          if (recommendedStrength === undefined && verDetail.recommendedStrength !== undefined) {
            recommendedStrength = verDetail.recommendedStrength;
          }
        }
      }

      const existingLoras = [...(settings.activeLoras || [])];
      const normPath = filePath.toLowerCase();
      const idx = existingLoras.findIndex(
        (l) =>
          (l.filePath || '').trim().toLowerCase() === normPath ||
          normalizeModelMatchKey(l.name) === normalizeModelMatchKey(fileName)
      );
      const provisionalId =
        idx >= 0
          ? existingLoras[idx].id
          : `hub-lora-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

      const savedMeta = saveLoraMetadata(
        { id: provisionalId, name: displayName, filePath, fileName },
        {
          triggerWords: trainedWords,
          recommendedStrength,
          ...(resolvedBaseModel ? { baseModel: resolvedBaseModel } : {}),
          displayName,
          notes: notes || undefined,
          sourceUrl,
        },
        { overwriteExisting: false }
      );

      let loraId: string;
      if (idx >= 0) {
        loraId = existingLoras[idx].id;
        existingLoras[idx] = {
          ...existingLoras[idx],
          name: displayName,
          filePath,
          enabled: true,
        };
      } else {
        loraId = provisionalId;
        const initialWeight =
          typeof savedMeta.recommendedStrength === 'number' &&
          Number.isFinite(savedMeta.recommendedStrength)
            ? savedMeta.recommendedStrength
            : 1.0;
        const createdLora: ActiveLoraItem = {
          id: loraId,
          name: displayName,
          filePath,
          weight: initialWeight,
          enabled: true,
        };
        existingLoras.push(createdLora);
      }

      const activePerModel =
        studio.selectedModelId && studio.sdPerModelSettings?.[studio.selectedModelId]
          ? {
              ...studio.sdPerModelSettings,
              [studio.selectedModelId]: {
                ...studio.sdPerModelSettings[studio.selectedModelId],
                loras: existingLoras.map((l) => ({ ...l })),
              },
            }
          : studio.sdPerModelSettings;

      storeBindings.onUpdateSettings({
        activeLoras: existingLoras,
        ...(activePerModel !== studio.sdPerModelSettings
          ? {
              sdStudio: {
                ...studio,
                sdPerModelSettings: activePerModel,
              },
            }
          : {}),
      });
      syncSdModelsRegistry(studio.models, existingLoras);
      if (typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent('kora:sd-vault-updated'));
      }
      return {
        id: `reg-${Date.now()}`,
        role: 'sd_lora',
        displayName,
        fileName,
        filePath,
        badge: 'LoRA',
        loraId,
        createdAt: Date.now(),
      };
    }

    if (target.targetRole === 'sd_upscaler') {
      const displayName =
        item.name && item.name !== item.fileName
          ? item.name
          : stripModelFileExtension(fileName);
      if (typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent('kora:sd-vault-updated'));
      }
      return {
        id: `reg-${Date.now()}`,
        role: 'sd_upscaler',
        displayName,
        fileName,
        filePath,
        badge: '업스케일러',
        createdAt: Date.now(),
      };
    }

    if (target.targetRole === 'sd_vae' || target.targetRole === 'sd_encoder') {
      const displayName = stripModelFileExtension(fileName);
      let linkedCount = 0;
      const nextModels = studio.models.map((m) => {
        if (m.kind === 'api') return m;
        const paired = autoPairFamilyEncodersAndVae(m, vaultCandidates, {
          replaceExisting: false,
          existingModels: studio.models,
        });
        if (getAutoPairedComponentFields(m, paired).length === 0) return m;
        linkedCount += 1;
        return createSdModelConfig({
          ...m,
          ...paired,
          id: m.id,
          name: m.name,
        });
      });
      if (linkedCount > 0) {
        storeBindings.onUpdateSettings({
          sdStudio: {
            ...studio,
            models: nextModels,
          },
        });
        syncSdModelsRegistry(nextModels, settings.activeLoras || []);
      }
      if (typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent('kora:sd-vault-updated'));
      }
      const isTokenizer = fileName.toLowerCase().endsWith('.json');
      const baseBadge =
        target.targetRole === 'sd_vae' ? 'VAE' : isTokenizer ? 'Tokenizer' : '인코더';
      return {
        id: `reg-${Date.now()}`,
        role: target.targetRole,
        displayName,
        fileName,
        filePath,
        badge: linkedCount > 0 ? `${baseBadge} · ${linkedCount}개 모델 자동 연결` : baseBadge,
        createdAt: Date.now(),
      };
    }

    // Checkpoint or DiT model
    const hintText = `${item.name} ${item.civitaiBaseModel || ''} ${item.repoId || ''} ${fileName}`;
    const isDit =
      target.targetRole === 'sd_dit' ||
      isDitModelCandidate({
        name: hintText,
      });
    const cleanDisplayName =
      item.name && item.name !== item.fileName
        ? item.name
        : stripModelFileExtension(fileName);

    const baseDraft: Partial<SdModelConfig> & { name: string } = {
      name: cleanDisplayName,
      kind: isDit ? 'dit' : 'checkpoint',
      ditArch: isDit ? inferDitArchFromHints(hintText) : undefined,
      checkpointArch: !isDit ? inferCheckpointArchFromHints(hintText) : undefined,
      diffusionModelPath: isDit ? filePath : undefined,
      checkpointPath: !isDit ? filePath : undefined,
      weightType: isDit ? 'q4_0' : 'default',
      downloaded: true,
    };

    const pairedDraft = autoPairFamilyEncodersAndVae(baseDraft, vaultCandidates, {
      replaceExisting: false,
      existingModels: studio.models,
    });

    const normTargetPath = filePath.toLowerCase();
    const existingIdx = studio.models.findIndex((m) => {
      const p1 = (m.checkpointPath || '').trim().toLowerCase();
      const p2 = (m.diffusionModelPath || '').trim().toLowerCase();
      return (p1 && p1 === normTargetPath) || (p2 && p2 === normTargetPath);
    });

    const created = createSdModelConfig({
      ...pairedDraft,
      id: existingIdx >= 0 ? studio.models[existingIdx].id : undefined,
      name: cleanDisplayName,
      kind: isDit ? 'dit' : 'checkpoint',
    });

    const nextModels =
      existingIdx >= 0
        ? studio.models.map((m, i) => (i === existingIdx ? created : m))
        : [created, ...studio.models];
    const shouldAutoSelect = !studio.selectedModelId;
    const nextSelectedId = shouldAutoSelect ? created.id : studio.selectedModelId;

    storeBindings.onUpdateSettings({
      ...(shouldAutoSelect ? { sdModelName: filePath } : {}),
      sdStudio: {
        ...studio,
        models: nextModels,
        selectedModelId: nextSelectedId,
      },
    });
    syncSdModelsRegistry(nextModels, settings.activeLoras || []);
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('kora:sd-vault-updated'));
    }
    return {
      id: `reg-${Date.now()}`,
      role: isDit ? 'sd_dit' : 'sd_checkpoint',
      displayName: created.name,
      fileName,
      filePath,
      badge: isDit ? 'DiT · q4_0' : 'Checkpoint',
      sdModelId: created.id,
      createdAt: Date.now(),
    };
  }

  // -------------------------------------------------------------------------
  // B. Text / Vision LLMs (GGUF / LiteRT .litertlm, .task / mmproj) -> rona_vault/llm_models/
  // -------------------------------------------------------------------------
  const existingModels = storeBindings.getModels();
  const normPath = filePath.toLowerCase();
  const lowerName = fileName.toLowerCase();
  const isMmproj = target.targetRole === 'mmproj' || isMmprojModelFile(fileName);
  const isDraftSlot =
    item.autoSlot === 'draft' &&
    !isMmproj &&
    lowerName.endsWith('.gguf') &&
    !isImageDiffusionGgufFile(fileName) &&
    !isExcludedImageModelPath(filePath);
  const activeMainPath = (
    existingModels.find((m) => m.id === settings.activeLocalModelId)?.filePath || ''
  )
    .trim()
    .toLowerCase();
  const canAutoLinkDraft =
    isDraftSlot && (!activeMainPath || activeMainPath !== normPath);

  const already = existingModels.find((m) => {
    const mPath = (m.filePath || '').trim().toLowerCase();
    if (normPath && mPath) return mPath === normPath;
    return m.fileName.trim().toLowerCase() === lowerName;
  });

  if (already) {
    if (isMmproj && !settings.llamaMmprojModelId) {
      storeBindings.onUpdateSettings({ llamaMmprojModelId: already.id });
    } else if (canAutoLinkDraft) {
      storeBindings.onUpdateSettings({ llamaDraftModelPath: already.filePath || filePath });
    }
    const linkedSdCount = await pairSdModelsWithLlmVaultAsset(
      already,
      filePath,
      fileName,
      isMmproj
    );
    const baseBadge = canAutoLinkDraft
      ? '드래프트(-md) 연결됨'
      : isMmproj
        ? '비전 mmproj'
        : already.format;
    return {
      id: `reg-${Date.now()}`,
      role: isMmproj ? 'mmproj' : 'llm',
      autoSlot: canAutoLinkDraft ? 'draft' : isMmproj ? 'mmproj' : 'llm',
      displayName: already.name || already.fileName,
      fileName,
      filePath,
      badge: linkedSdCount > 0 ? `${baseBadge} · 이미지 ${linkedSdCount}개 연결` : baseBadge,
      localModelId: already.id,
      createdAt: Date.now(),
    };
  }

  const isLiteRt = lowerName.endsWith('.litertlm') || lowerName.endsWith('.task');
  const isTflite = lowerName.endsWith('.tflite');
  const isOnnx = lowerName.endsWith('.onnx');
  const format: LocalModel['format'] = isLiteRt
    ? 'LITERT'
    : isTflite
      ? 'TFLITE'
      : isOnnx
        ? 'ONNX'
        : 'GGUF';
  const category: LocalModel['category'] =
    isMmproj || isTflite || isOnnx || lowerName.includes('embedding')
      ? 'encoder'
      : 'llm';
  const newId = `hub-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  const cleanName = fileName.replace(/\.(gguf|litertlm|task|tflite|onnx)$/i, '');

  const newModel: LocalModel = {
    id: newId,
    name: cleanName,
    fileName,
    filePath,
    category,
    format,
    engine: isLiteRt || isTflite ? 'litert' : isOnnx ? 'external' : 'llama.cpp',
    baseArch: 'LLM',
    quantization: inferQuantFromFileName(fileName, isLiteRt || isTflite || isOnnx),
    sizeMB: Math.max(1, Math.round(sizeBytes / (1024 * 1024)) || item.sizeMB || 100),
    addedAt: new Date().toISOString().slice(0, 10),
    source: item.source === 'civitai' ? 'civitai' : 'huggingface',
  };

  storeBindings.onAddLocalModel(newModel);
  if (isMmproj) {
    storeBindings.onUpdateSettings({ llamaMmprojModelId: newId });
  } else if (canAutoLinkDraft) {
    storeBindings.onUpdateSettings({ llamaDraftModelPath: filePath });
  }
  const linkedSdCount = await pairSdModelsWithLlmVaultAsset(
    newModel,
    filePath,
    fileName,
    isMmproj
  );
  const baseBadge = canAutoLinkDraft
    ? '드래프트(-md) 연결됨'
    : isMmproj
      ? '비전 mmproj'
      : format;

  return {
    id: `reg-${Date.now()}`,
    role: isMmproj ? 'mmproj' : 'llm',
    autoSlot: canAutoLinkDraft ? 'draft' : isMmproj ? 'mmproj' : 'llm',
    displayName: newModel.name,
    fileName,
    filePath,
    badge: linkedSdCount > 0 ? `${baseBadge} · 이미지 ${linkedSdCount}개 연결` : baseBadge,
    localModelId: newId,
    createdAt: Date.now(),
  };
}

function stopPollTimer(): void {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

async function launchNextQueuedItemIfIdle(): Promise<void> {
  if (!isNativeAndroidApp() || !storeBindings) return;
  if (snapshot.queue.length === 0) return;

  const [nextItem, ...restQueue] = snapshot.queue;
  saveQueue(restQueue);
  emitChange({ queue: restQueue });
  await startImmediateNativeDownload(nextItem);
}

async function pollNativeStatusOnce(): Promise<void> {
  if (!isNativeAndroidApp() || pollInFlight) return;
  pollInFlight = true;
  try {
    const st = await KoraOnDevice.getDownloadStatus();
    if (st.active) {
      const currentItem = snapshot.activeItem || recoverItemFromNativeStatus(st);
      if (!snapshot.activeItem) {
        saveActiveMeta(currentItem);
      }
      emitChange({
        activeItem: currentItem,
        nativeStatus: st,
      });
      ensurePollTimerRunning();
      return;
    }

    stopPollTimer();

    if (st.status === 'completed' && st.targetPath) {
      const key = buildCompletedKey(st);
      if (!processedKeys.has(key)) {
        markProcessedKey(key);
        const regEvent = await registerCompletedDownloadToStores(snapshot.activeItem, st);
        saveActiveMeta(null);
        emitChange({
          activeItem: null,
          nativeStatus: st,
          notice: regEvent
            ? `모델 등록 완료: ${regEvent.displayName} (${regEvent.badge})`
            : `다운로드 완료: ${st.fileName}`,
          error: null,
          latestRegistration: regEvent || snapshot.latestRegistration,
        });
        if (regEvent && storeBindings?.onRegisteredToast) {
          storeBindings.onRegisteredToast(regEvent);
        }
      } else if (snapshot.activeItem) {
        saveActiveMeta(null);
        emitChange({ activeItem: null, nativeStatus: st });
      }
      await launchNextQueuedItemIfIdle();
      return;
    }

    if (st.status === 'error') {
      const failedItem = snapshot.activeItem;
      const curMirror = storeBindings?.getSettings()?.hfMirrorBaseUrl;
      const gated = isGatedAccessErrorMessage(st.error, st.httpStatus);
      const provider = failedItem
        ? inferProviderForUrl(failedItem.downloadUrl, failedItem.source, curMirror)
        : undefined;
      saveActiveMeta(null);
      if (snapshot.activeItem || !snapshot.error) {
        const baseMsg = st.error || '다운로드 중 오류가 발생했습니다.';
        const enrichedMsg = gated
          ? '접근 토큰이 필요한 모델입니다. 설정에서 토큰을 입력하거나 라이선스 동의를 확인해 주세요.'
          : appendHuggingFaceMirrorHint(
              baseMsg,
              provider === 'huggingface' || failedItem?.source === 'huggingface',
              curMirror
            );
        emitChange({
          activeItem: null,
          nativeStatus: st,
          error: {
            message: enrichedMsg,
            isGated: gated,
            provider: provider || undefined,
            itemName: failedItem?.name || st.fileName,
          },
        });
      }
      await launchNextQueuedItemIfIdle();
      return;
    }

    if (st.status === 'cancelled') {
      if (snapshot.activeItem) {
        saveActiveMeta(null);
        emitChange({
          activeItem: null,
          nativeStatus: st,
          notice: '다운로드가 취소되었으며 임시(.part) 파일을 정리했습니다.',
        });
      }
      await launchNextQueuedItemIfIdle();
      return;
    }

    if (snapshot.activeItem) {
      saveActiveMeta(null);
      emitChange({ activeItem: null, nativeStatus: st });
    }
  } catch {
    // Ignore transient bridge hiccup
  } finally {
    pollInFlight = false;
  }
}

function ensurePollTimerRunning(): void {
  if (pollTimer || !isNativeAndroidApp()) return;
  pollTimer = setInterval(() => {
    void pollNativeStatusOnce();
  }, 550);
}

async function startImmediateNativeDownload(item: HubDownloadItem): Promise<void> {
  if (!storeBindings) return;
  const settings = storeBindings.getSettings();
  const target = resolveEffectiveHubItemTarget(item);
  const hfMirrorBaseUrl = normalizeHuggingFaceMirrorBaseUrl(settings.hfMirrorBaseUrl);
  const effectiveDownloadUrl = rewriteHuggingFaceMirrorUrl(item.downloadUrl, hfMirrorBaseUrl);
  const provider = inferProviderForUrl(effectiveDownloadUrl, item.source, hfMirrorBaseUrl);
  // Strict token isolation: HF requests ONLY get hfToken on trusted HTTPS HF/mirror host; Civitai requests ONLY get civitaiToken
  const authToken =
    provider === 'huggingface'
      ? isTrustedHuggingFaceAuthHost(effectiveDownloadUrl, hfMirrorBaseUrl)
        ? (settings.hfToken || '').trim()
        : ''
      : provider === 'civitai'
        ? (settings.civitaiToken || '').trim()
        : '';

  const enrichedItem: HubDownloadItem = {
    ...item,
    downloadUrl: effectiveDownloadUrl,
    targetRole: target.targetRole,
    targetVault: target.targetVault,
    sdCategory: target.sdCategory,
    subdir: target.subdir,
  };

  saveActiveMeta(enrichedItem);
  emitChange({
    activeItem: enrichedItem,
    error: null,
    notice: null,
  });

  try {
    await KoraOnDevice.downloadModelFile({
      url: enrichedItem.downloadUrl,
      fileName: enrichedItem.fileName,
      subdir: target.subdir,
      authToken,
      authProvider: provider,
      ...(hfMirrorBaseUrl ? { hfMirrorBaseUrl } : {}),
      targetVault: target.targetVault,
      sdCategory: target.sdCategory,
      metaJson: JSON.stringify(enrichedItem),
    });
    ensurePollTimerRunning();
    void pollNativeStatusOnce();
  } catch (err) {
    saveActiveMeta(null);
    const msg = err instanceof Error ? err.message : '다운로드 시작 실패';
    const gated = isGatedAccessErrorMessage(msg);
    emitChange({
      activeItem: null,
      error: {
        message: gated
          ? '접근 토큰이 필요한 모델입니다. 설정에서 토큰을 입력하거나 라이선스 동의를 확인해 주세요.'
          : appendHuggingFaceMirrorHint(
              msg,
              provider === 'huggingface' || item.source === 'huggingface',
              hfMirrorBaseUrl
            ),
        isGated: gated,
        provider: provider || undefined,
        itemName: item.name,
      },
    });
  }
}

export async function enqueueOrStartHubDownload(item: HubDownloadItem): Promise<void> {
  emitChange({ error: null, notice: null });

  if (!isNativeAndroidApp()) {
    const resolvedTarget = resolveEffectiveHubItemTarget(item);
    if (
      resolvedTarget.targetRole === 'sd_lora' &&
      ((item.trainedWords && item.trainedWords.length > 0) ||
        item.recommendedStrength !== undefined ||
        item.civitaiBaseModel ||
        item.baseModel ||
        item.sourceUrl)
    ) {
      const resolvedBase = inferLoraBaseModelFromHints({
        explicitBaseModel: item.civitaiBaseModel || item.baseModel,
        repoId: item.repoId,
        fileName: item.fileName,
      });
      saveLoraMetadata(
        {
          name: item.name && item.name !== item.fileName ? item.name : stripModelFileExtension(item.fileName),
          fileName: item.fileName,
        },
        {
          triggerWords: normalizeLoraTriggerWords(item.trainedWords),
          recommendedStrength: item.recommendedStrength,
          ...(resolvedBase ? { baseModel: resolvedBase } : {}),
          notes: item.modelDescriptionSummary,
          sourceUrl: item.sourceUrl,
        },
        { overwriteExisting: false }
      );
    }
    if (typeof document !== 'undefined') {
      const mirrorBase = storeBindings?.getSettings()?.hfMirrorBaseUrl;
      const a = document.createElement('a');
      a.href = rewriteHuggingFaceMirrorUrl(item.downloadUrl, mirrorBase);
      a.download = item.fileName;
      a.rel = 'noopener noreferrer';
      a.target = '_blank';
      a.click();
    }
    emitChange({
      notice: `${item.fileName} 브라우저 다운로드를 시작했습니다 (Android APK에서는 네이티브 스트리밍으로 비공개 보관함 rona_vault/에 직접 저장·자동 등록됩니다).`,
    });
    return;
  }

  try {
    const st = await KoraOnDevice.getDownloadStatus();
    if (st.active || snapshot.activeItem) {
      const alreadyQueued =
        snapshot.activeItem?.id === item.id ||
        snapshot.queue.some((q) => q.id === item.id);
      if (alreadyQueued) {
        emitChange({
          notice: `"${item.fileName}" 항목은 이미 다운로드 큐에 있습니다.`,
        });
        return;
      }
      const nextQueue = [...snapshot.queue, item];
      saveQueue(nextQueue);
      emitChange({
        queue: nextQueue,
        notice: `다운로드 큐에 추가됨 (${nextQueue.length}개 대기): ${item.fileName}`,
      });
      ensurePollTimerRunning();
      return;
    }
  } catch {
    // Proceed to start download
  }

  await startImmediateNativeDownload(item);
}

export function removeQueuedHubDownload(itemId: string): void {
  const nextQueue = snapshot.queue.filter((q) => q.id !== itemId);
  saveQueue(nextQueue);
  emitChange({ queue: nextQueue });
}

export function clearQueuedHubDownloads(): void {
  saveQueue([]);
  emitChange({ queue: [] });
}

export async function cancelActiveHubDownload(alsoClearQueue = false): Promise<void> {
  if (alsoClearQueue) {
    saveQueue([]);
    emitChange({ queue: [] });
  }
  if (!isNativeAndroidApp()) return;
  await KoraOnDevice.cancelDownload().catch(() => undefined);
  void pollNativeStatusOnce();
}

export async function reconcileHubDownloadsNow(): Promise<void> {
  if (!isNativeAndroidApp()) return;
  await pollNativeStatusOnce();
}

export function bindModelHubStoreCallbacks(bindings: HubStoreBindings): () => void {
  storeBindings = bindings;

  if (isNativeAndroidApp() && !lifecycleInstalled && typeof window !== 'undefined') {
    lifecycleInstalled = true;
    const onResumeOrVisible = () => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
        return;
      }
      void reconcileHubDownloadsNow();
    };
    window.addEventListener('kora:native-resume', onResumeOrVisible);
    window.addEventListener('focus', onResumeOrVisible);
    document.addEventListener('visibilitychange', onResumeOrVisible);
  }

  void reconcileHubDownloadsNow();

  return () => {
    if (storeBindings === bindings) {
      storeBindings = null;
    }
  };
}
