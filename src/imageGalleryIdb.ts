import { Capacitor } from '@capacitor/core';
import type { GallerySourceType, GeneratedImageItem } from './types/studio';
import { getNativeWebViewFetch } from './localBackends';
import { imageHubNativeBridge } from './adapters';
const { KoraOnDevice, isNativeAndroidApp } = imageHubNativeBridge;

const VIDEO_EXT_RE = /\.(mp4|webm|mov|m4v)(\?|#|$)/i;

export function isVideoGalleryItem(item?: Partial<GeneratedImageItem> | null): boolean {
  if (!item) return false;
  if (item.mediaType === 'video') return true;
  if (item.mimeType && item.mimeType.toLowerCase().startsWith('video/')) return true;
  if (item.dataUrl && item.dataUrl.toLowerCase().startsWith('data:video/')) return true;
  if (item.fileName && VIDEO_EXT_RE.test(item.fileName)) return true;
  if (item.nativePath && VIDEO_EXT_RE.test(item.nativePath)) return true;
  return false;
}

export function resolveGalleryPosterUrl(item?: Partial<GeneratedImageItem> | null): string {
  if (!item) return '';
  if (item.thumbnailDataUrl && item.thumbnailDataUrl.startsWith('data:image/')) {
    return item.thumbnailDataUrl;
  }
  if (
    item.dataUrl &&
    (item.dataUrl.startsWith('data:image/') ||
      item.dataUrl.startsWith('http://localhost/') ||
      item.dataUrl.startsWith('https://localhost/') ||
      item.dataUrl.startsWith('capacitor://'))
  ) {
    return item.dataUrl;
  }
  return '';
}

export function resolveGalleryVideoUrl(item?: Partial<GeneratedImageItem> | null): string {
  if (!item) return '';
  if (item.dataUrl && item.dataUrl.toLowerCase().startsWith('data:video/')) {
    return item.dataUrl;
  }
  if (isNativeAndroidApp() && item.nativePath) {
    try {
      return Capacitor.convertFileSrc(item.nativePath);
    } catch {
      // Fallback to dataUrl below
    }
  }
  if (item.dataUrl && item.dataUrl.toLowerCase().startsWith('data:video/')) {
    return item.dataUrl;
  }
  return '';
}

const DB_NAME = 'kora_image_gallery_v1';
const DB_VERSION = 2;
const STORE_IMAGES = 'images';
/** Lightweight metadata + thumbnail records (full-res Base64 stays only in STORE_IMAGES). */
const STORE_META = 'image_meta';
const INLINE_DATA_URL_MAX_CHARS = 48 * 1024;
const META_THUMB_MAX_SIDE = 320;
const TOMBSTONE_STORAGE_KEY = 'kora_gallery_deleted_v1';
const TOMBSTONE_MAX_ENTRIES = 10000;
const NATIVE_SYNC_BATCH_LIMIT = 28;
const NATIVE_SYNC_MAX_BATCHES = 200;

const EXCLUDED_GAME_PATH_RE =
  /(^|\/)(rona_vault\/(games|sd_models|llm_models)|kora_vault\/(games|sd_models|llm_models)|\.rpgmaker_games|rpgmaker_games|korapcgames|\.koragames|koragames|pc_games|gamenative|kora_fonts|risu_ota|kora_web_ota|risuai|kora_locale|kora_locale_backup|www\/img|img\/(pictures|characters|faces|tilesets|enemies|battlebacks\d*|parallaxes|system|titles\d*|animations|sv_actors|sv_enemies)|data\/(fgimage|bgimage|image)|graphics\/(pictures|characters|faces|tilesets|battlers|animations|titles\d*|system|parallaxes)|streamingassets|resources\/app)(\/|$)|_data\//i;

export function isExcludedGameGalleryItem(item?: Partial<GeneratedImageItem> | null): boolean {
  if (!item) return false;
  const rawPath = (item.nativePath || '').replace(/\\/g, '/').trim();
  if (rawPath && EXCLUDED_GAME_PATH_RE.test(rawPath)) {
    return true;
  }
  return false;
}

function normalizeNativePath(p?: string): string {
  return (p || '').trim().replace(/\\/g, '/').toLowerCase();
}

function extractCandidateFileName(item: Partial<GeneratedImageItem>): string {
  if (item.fileName && item.fileName.trim()) {
    return item.fileName.trim().split(/[/\\]/).pop() || '';
  }
  if (item.nativePath && item.nativePath.trim()) {
    return item.nativePath.trim().split(/[/\\]/).pop() || '';
  }
  const m = (item.prompt || '').match(/원본\s*다운로드\s*\(([^)]+)\)/);
  return m?.[1]?.trim().split(/[/\\]/).pop() || '';
}

function estimateDataUrlByteSize(dataUrl?: string): number {
  if (!dataUrl || typeof dataUrl !== 'string') return 0;
  const commaIdx = dataUrl.indexOf(',');
  if (commaIdx < 0) return 0;
  const header = dataUrl.slice(0, commaIdx).toLowerCase();
  if (!header.includes(';base64')) return 0;
  const b64 = dataUrl.slice(commaIdx + 1).trim();
  if (!b64) return 0;
  let padding = 0;
  if (b64.endsWith('==')) padding = 2;
  else if (b64.endsWith('=')) padding = 1;
  return Math.max(0, Math.floor((b64.length * 3) / 4) - padding);
}

export function computeDataUrlFingerprint(dataUrl?: string): string {
  if (!dataUrl || typeof dataUrl !== 'string') return '';
  const commaIdx = dataUrl.indexOf(',');
  const payload = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1).trim() : dataUrl.trim();
  if (payload.length <= 64) return '';
  const len = payload.length;
  const head = payload.slice(0, 96);
  const midStart = Math.max(0, Math.floor(len / 2) - 48);
  const mid = payload.slice(midStart, midStart + 96);
  const tail = payload.slice(Math.max(0, len - 96));
  return `fp:${len}:${head}:${mid}:${tail}`;
}

function fingerprintOf(item?: { dataUrl?: string; dataUrlFingerprint?: string } | null): string {
  if (!item) return '';
  if (item.dataUrlFingerprint) return item.dataUrlFingerprint;
  return computeDataUrlFingerprint(item.dataUrl);
}

function buildNameSizeKey(fileName?: string, fileSize?: number): string {
  const base = (fileName || '').trim().split(/[/\\]/).pop()?.toLowerCase() || '';
  if (!base || !fileSize || !Number.isFinite(fileSize) || fileSize <= 0) return '';
  return `${base}:${Math.floor(fileSize)}`;
}

interface GalleryTombstones {
  ids: string[];
  fileKeys: string[];
  contentHashes: string[];
  fingerprints: string[];
  nativePaths: string[];
  mediaUris: string[];
  nameSizeKeys: string[];
}

interface TombstoneMatchTarget {
  id?: string;
  source?: string;
  fileName?: string;
  nativePath?: string;
  mediaUri?: string;
  contentHash?: string;
  fileSize?: number;
  dataUrl?: string;
  dataUrlFingerprint?: string;
}

interface GalleryTombstoneSets {
  ids: Set<string>;
  fileKeys: Set<string>;
  contentHashes: Set<string>;
  fingerprints: Set<string>;
  nativePaths: Set<string>;
  mediaUris: Set<string>;
  nameSizeKeys: Set<string>;
}

let tombstoneCache: GalleryTombstones | null = null;
let tombstoneSetCache: GalleryTombstoneSets | null = null;

if (typeof window !== 'undefined') {
  const dropTombstoneCaches = () => {
    // Lazily reloaded from localStorage on next read
    tombstoneCache = null;
    tombstoneSetCache = null;
  };
  window.addEventListener('kora:engine-memory-trim', dropTombstoneCaches);
  window.addEventListener('kora:memory-cleanup', dropTombstoneCaches);
}

function buildTombstoneSets(data: GalleryTombstones): GalleryTombstoneSets {
  return {
    ids: new Set(data.ids),
    fileKeys: new Set(data.fileKeys),
    contentHashes: new Set(data.contentHashes),
    fingerprints: new Set(data.fingerprints),
    nativePaths: new Set(data.nativePaths),
    mediaUris: new Set(data.mediaUris),
    nameSizeKeys: new Set(data.nameSizeKeys),
  };
}

function sanitizeStringArray(val: unknown): string[] {
  return Array.isArray(val) ? val.filter((v): v is string => typeof v === 'string' && v.length > 0) : [];
}

function loadGalleryTombstones(): GalleryTombstones {
  if (tombstoneCache) return tombstoneCache;
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(TOMBSTONE_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<GalleryTombstones>;
        tombstoneCache = {
          ids: sanitizeStringArray(parsed.ids),
          fileKeys: sanitizeStringArray(parsed.fileKeys),
          contentHashes: sanitizeStringArray(parsed.contentHashes),
          fingerprints: sanitizeStringArray(parsed.fingerprints),
          nativePaths: sanitizeStringArray(parsed.nativePaths),
          mediaUris: sanitizeStringArray(parsed.mediaUris),
          nameSizeKeys: sanitizeStringArray(parsed.nameSizeKeys),
        };
        tombstoneSetCache = buildTombstoneSets(tombstoneCache);
        return tombstoneCache;
      }
    }
  } catch {
    // Ignore storage read error
  }
  tombstoneCache = {
    ids: [],
    fileKeys: [],
    contentHashes: [],
    fingerprints: [],
    nativePaths: [],
    mediaUris: [],
    nameSizeKeys: [],
  };
  tombstoneSetCache = buildTombstoneSets(tombstoneCache);
  return tombstoneCache;
}

function loadGalleryTombstoneSets(): GalleryTombstoneSets {
  if (!tombstoneCache || !tombstoneSetCache) {
    tombstoneSetCache = buildTombstoneSets(loadGalleryTombstones());
  }
  return tombstoneSetCache;
}

function saveGalleryTombstones(data: GalleryTombstones): void {
  const next: GalleryTombstones = {
    ids: data.ids.slice(-TOMBSTONE_MAX_ENTRIES),
    fileKeys: data.fileKeys.slice(-TOMBSTONE_MAX_ENTRIES),
    contentHashes: data.contentHashes.slice(-TOMBSTONE_MAX_ENTRIES),
    fingerprints: data.fingerprints.slice(-TOMBSTONE_MAX_ENTRIES),
    nativePaths: data.nativePaths.slice(-TOMBSTONE_MAX_ENTRIES),
    mediaUris: data.mediaUris.slice(-TOMBSTONE_MAX_ENTRIES),
    nameSizeKeys: data.nameSizeKeys.slice(-TOMBSTONE_MAX_ENTRIES),
  };
  tombstoneCache = next;
  tombstoneSetCache = buildTombstoneSets(next);
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(TOMBSTONE_STORAGE_KEY, JSON.stringify(next));
    }
  } catch {
    // Ignore storage write error
  }
}

function clearGalleryTombstone(target: TombstoneMatchTarget): void {
  const sets = loadGalleryTombstoneSets();
  let changed = false;
  if (target.id && sets.ids.delete(target.id)) changed = true;
  const hash = (target.contentHash || '').trim().toLowerCase();
  if (hash && sets.contentHashes.delete(hash)) changed = true;
  const fp = fingerprintOf(target);
  if (fp && sets.fingerprints.delete(fp)) changed = true;
  const normPath = normalizeNativePath(target.nativePath);
  if (normPath && sets.nativePaths.delete(normPath)) changed = true;
  const uri = (target.mediaUri || '').trim();
  if (uri && sets.mediaUris.delete(uri)) changed = true;
  const fn = (target.fileName || '').trim().split(/[/\\]/).pop()?.toLowerCase() || '';
  const size =
    target.fileSize && target.fileSize > 0
      ? target.fileSize
      : estimateDataUrlByteSize(target.dataUrl);
  const nsKey = buildNameSizeKey(fn, size);
  if (nsKey && sets.nameSizeKeys.delete(nsKey)) changed = true;
  if (fn) {
    if (sets.fileKeys.delete(`any:${fn}`)) changed = true;
    if (target.source && sets.fileKeys.delete(`${target.source}:${fn}`)) changed = true;
  }
  if (!changed) return;
  saveGalleryTombstones({
    ids: Array.from(sets.ids),
    fileKeys: Array.from(sets.fileKeys),
    contentHashes: Array.from(sets.contentHashes),
    fingerprints: Array.from(sets.fingerprints),
    nativePaths: Array.from(sets.nativePaths),
    mediaUris: Array.from(sets.mediaUris),
    nameSizeKeys: Array.from(sets.nameSizeKeys),
  });
}

function recordDeletedGalleryTombstones(items: GeneratedImageItem[]): void {
  if (items.length === 0) return;
  const cur = loadGalleryTombstones();
  const idSet = new Set(cur.ids);
  const fileKeySet = new Set(cur.fileKeys);
  const hashSet = new Set(cur.contentHashes);
  const fpSet = new Set(cur.fingerprints);
  const pathSet = new Set(cur.nativePaths);
  const uriSet = new Set(cur.mediaUris);
  const nameSizeSet = new Set(cur.nameSizeKeys);

  for (const item of items) {
    if (item.id) idSet.add(item.id);
    const hash = (item.contentHash || '').trim().toLowerCase();
    if (hash) hashSet.add(hash);
    const fp = fingerprintOf(item);
    if (fp) fpSet.add(fp);
    const normPath = normalizeNativePath(item.nativePath);
    if (normPath) pathSet.add(normPath);
    const uri = (item.mediaUri || '').trim();
    if (uri) uriSet.add(uri);
    const fn = extractCandidateFileName(item).toLowerCase();
    const size = item.fileSize && item.fileSize > 0 ? item.fileSize : estimateDataUrlByteSize(item.dataUrl);
    const nsKey = buildNameSizeKey(fn, size);
    if (nsKey) nameSizeSet.add(nsKey);

    // Only fall back to bare filename keys when no stronger content/path key exists
    // so deleting e.g. ComfyUI_00001_.png does not block a brand-new image with the same name later.
    if (fn && !hash && !fp && !nsKey && !normPath && !uri) {
      const cat = getGallerySourceCategory(item);
      fileKeySet.add(`${cat}:${fn}`);
      fileKeySet.add(`any:${fn}`);
    }
  }
  saveGalleryTombstones({
    ids: Array.from(idSet),
    fileKeys: Array.from(fileKeySet),
    contentHashes: Array.from(hashSet),
    fingerprints: Array.from(fpSet),
    nativePaths: Array.from(pathSet),
    mediaUris: Array.from(uriSet),
    nameSizeKeys: Array.from(nameSizeSet),
  });
}

function isGalleryItemTombstoned(target: TombstoneMatchTarget): boolean {
  const sets = loadGalleryTombstoneSets();
  if (target.id && sets.ids.has(target.id)) return true;
  const hash = (target.contentHash || '').trim().toLowerCase();
  if (hash && sets.contentHashes.has(hash)) return true;
  const fp = fingerprintOf(target);
  if (fp && sets.fingerprints.has(fp)) return true;
  const normPath = normalizeNativePath(target.nativePath);
  if (normPath && sets.nativePaths.has(normPath)) return true;
  const uri = (target.mediaUri || '').trim();
  if (uri && sets.mediaUris.has(uri)) return true;
  const fn = (target.fileName || '').trim().split(/[/\\]/).pop()?.toLowerCase() || '';
  const size =
    target.fileSize && target.fileSize > 0
      ? target.fileSize
      : estimateDataUrlByteSize(target.dataUrl);
  const nsKey = buildNameSizeKey(fn, size);
  if (nsKey && sets.nameSizeKeys.has(nsKey)) return true;
  if (fn) {
    if (sets.fileKeys.has(`any:${fn}`)) return true;
    if (target.source && sets.fileKeys.has(`${target.source}:${fn}`)) return true;
  }
  return false;
}

export function getGallerySourceCategory(
  item?: Partial<GeneratedImageItem> | null,
): GallerySourceType {
  if (!item) return 'webui';
  if (
    item.source === 'webui' ||
    item.source === 'chat' ||
    item.source === 'import'
  ) {
    return item.source;
  }
  const id = (item.id || '').toLowerCase();
  const model = (item.model || '').toLowerCase();
  const sampler = (item.sampler || '').toLowerCase();
  if (
    id.startsWith('webui-') ||
    id.startsWith('ext-webui-') ||
    sampler.includes('webui') ||
    model.includes('웹ui') ||
    model.includes('webui') ||
    item.backend === 'comfyui' ||
    item.backend === 'forge'
  ) {
    return 'webui';
  }
  if (id.startsWith('import-') || sampler === 'import') {
    return 'import';
  }
  return 'chat';
}

export interface SyncUnifiedGalleryOptions {
  drainAll?: boolean;
  onBatch?: (
    items: GeneratedImageItem[],
    progress: { addedCount: number; prunedCount: number; hasMore: boolean },
  ) => void;
}

export interface SyncUnifiedGalleryResult {
  addedCount: number;
  prunedCount: number;
  hasMore: boolean;
  items: GeneratedImageItem[];
}

let inFlightNativeSync: Promise<SyncUnifiedGalleryResult> | null = null;
let inFlightNativeSyncDrainAll = false;
let pendingDrainAllSync: Promise<SyncUnifiedGalleryResult> | null = null;

function parseGalleryTimestampMs(raw?: string): number {
  if (!raw) return 0;
  const ms = Date.parse(raw);
  if (Number.isFinite(ms)) return ms;
  return 0;
}

function compareCreatedAtDesc(a?: string, b?: string): number {
  const ta = parseGalleryTimestampMs(a);
  const tb = parseGalleryTimestampMs(b);
  if (ta !== tb) return tb - ta;
  return (b || '').localeCompare(a || '');
}

function sortGalleryNewestFirst(list: GeneratedImageItem[]): GeneratedImageItem[] {
  return [...list].sort((a, b) => compareCreatedAtDesc(a.createdAt, b.createdAt));
}

function isRenderableGalleryItem(item: unknown): item is GeneratedImageItem {
  if (!item || typeof item !== 'object') return false;
  const candidate = item as Partial<GeneratedImageItem>;
  if (typeof candidate.id !== 'string' || !candidate.id.trim()) return false;
  const hasMedia =
    (typeof candidate.dataUrl === 'string' && candidate.dataUrl.length > 0) ||
    (typeof candidate.thumbnailDataUrl === 'string' && candidate.thumbnailDataUrl.length > 0) ||
    (typeof candidate.nativePath === 'string' && candidate.nativePath.length > 0);
  return hasMedia;
}

function itemRichnessScore(item: GeneratedImageItem): number {
  let score = 0;
  if (item.dataUrl || item.hasFullDataUrl) score += 4;
  if (item.contentHash) score += 2;
  if (item.nativePath) score += 2;
  if (item.fileSize && item.fileSize > 0) score += 1;
  if (item.prompt && !item.prompt.startsWith('ComfyUI_') && !item.prompt.startsWith('webui-')) {
    score += 1;
  }
  return score;
}

function deduplicateGalleryItems(items: GeneratedImageItem[]): {
  unique: GeneratedImageItem[];
  duplicateIds: string[];
} {
  const ordered = [...items].sort((a, b) => {
    const cmp = compareCreatedAtDesc(a.createdAt, b.createdAt);
    if (cmp !== 0) return cmp;
    return itemRichnessScore(b) - itemRichnessScore(a);
  });

  const seenIds = new Set<string>();
  const seenHashes = new Set<string>();
  const seenFingerprints = new Set<string>();
  const seenNativePaths = new Set<string>();
  const seenMediaUris = new Set<string>();
  const seenNameSizeKeys = new Set<string>();

  const unique: GeneratedImageItem[] = [];
  const duplicateIds: string[] = [];

  for (const item of ordered) {
    if (!isRenderableGalleryItem(item)) continue;
    const hash = (item.contentHash || '').trim().toLowerCase();
    const fp = fingerprintOf(item);
    const normPath = normalizeNativePath(item.nativePath);
    const uri = (item.mediaUri || '').trim();
    const fn = extractCandidateFileName(item);
    const size = item.fileSize && item.fileSize > 0 ? item.fileSize : estimateDataUrlByteSize(item.dataUrl);
    const nsKey = buildNameSizeKey(fn, size);

    const isDup =
      seenIds.has(item.id) ||
      (hash !== '' && seenHashes.has(hash)) ||
      (fp !== '' && seenFingerprints.has(fp)) ||
      (normPath !== '' && seenNativePaths.has(normPath)) ||
      (uri !== '' && seenMediaUris.has(uri)) ||
      (nsKey !== '' && seenNameSizeKeys.has(nsKey));

    if (isDup) {
      if (!seenIds.has(item.id)) {
        duplicateIds.push(item.id);
      }
      continue;
    }

    seenIds.add(item.id);
    if (hash) seenHashes.add(hash);
    if (fp) seenFingerprints.add(fp);
    if (normPath) seenNativePaths.add(normPath);
    if (uri) seenMediaUris.add(uri);
    if (nsKey) seenNameSizeKeys.add(nsKey);
    unique.push(item);
  }

  return { unique, duplicateIds };
}

function toTombstoneTarget(item: GeneratedImageItem): TombstoneMatchTarget {
  return {
    id: item.id,
    source: getGallerySourceCategory(item),
    fileName: extractCandidateFileName(item),
    nativePath: item.nativePath,
    mediaUri: item.mediaUri,
    contentHash: item.contentHash,
    fileSize: item.fileSize,
    dataUrl: item.dataUrl,
    dataUrlFingerprint: item.dataUrlFingerprint,
  };
}

export async function syncUnifiedGalleryFromNative(
  currentItems?: GeneratedImageItem[],
  options?: SyncUnifiedGalleryOptions,
): Promise<SyncUnifiedGalleryResult> {
  const drainAll = Boolean(options?.drainAll);
  const onBatch = options?.onBatch;

  if (inFlightNativeSync) {
    if (!drainAll || inFlightNativeSyncDrainAll) {
      return inFlightNativeSync;
    }
    if (!pendingDrainAllSync) {
      const running = inFlightNativeSync;
      pendingDrainAllSync = running
        .catch(() => undefined)
        .then(() => syncUnifiedGalleryFromNative(undefined, { drainAll: true, onBatch }))
        .finally(() => {
          pendingDrainAllSync = null;
        });
    }
    return pendingDrainAllSync;
  }

  inFlightNativeSyncDrainAll = drainAll;
  inFlightNativeSync = (async () => {
    let fallbackBase: GeneratedImageItem[] = [];
    try {
      const rawBase = currentItems ? [...currentItems] : await loadGalleryImagesFromIdb();
      const clientPruneIds: string[] = [];
      const nonExcluded = rawBase.filter((item) => {
        if (!isRenderableGalleryItem(item)) return false;
        if (isExcludedGameGalleryItem(item)) {
          if (item.id) clientPruneIds.push(item.id);
          return false;
        }
        return !isGalleryItemTombstoned(toTombstoneTarget(item));
      });

      const dedupedBase = deduplicateGalleryItems(nonExcluded);
      let workingBase = dedupedBase.unique;
      fallbackBase = workingBase;
      const allInitialPruneIds = [...clientPruneIds, ...dedupedBase.duplicateIds];
      if (allInitialPruneIds.length > 0) {
        await deleteGalleryImagesFromIdbOnly(allInitialPruneIds);
      }

      if (!isNativeAndroidApp()) {
        return {
          addedCount: 0,
          prunedCount: clientPruneIds.length,
          hasMore: false,
          items: sortGalleryNewestFirst(workingBase),
        };
      }

      const seenIds = new Set<string>();
      const seenHashes = new Set<string>();
      const seenFingerprints = new Set<string>();
      const seenNativePaths = new Set<string>();
      const seenMediaUris = new Set<string>();
      const seenNameSizeKeys = new Set<string>();

      const registerSeenKeys = (item: GeneratedImageItem) => {
        if (item.id) seenIds.add(item.id);
        const hash = (item.contentHash || '').trim().toLowerCase();
        if (hash) seenHashes.add(hash);
        const fp = fingerprintOf(item);
        if (fp) seenFingerprints.add(fp);
        const normPath = normalizeNativePath(item.nativePath);
        if (normPath) seenNativePaths.add(normPath);
        const uri = (item.mediaUri || '').trim();
        if (uri) seenMediaUris.add(uri);
        const fn = extractCandidateFileName(item);
        const size = item.fileSize && item.fileSize > 0 ? item.fileSize : estimateDataUrlByteSize(item.dataUrl);
        const nsKey = buildNameSizeKey(fn, size);
        if (nsKey) seenNameSizeKeys.add(nsKey);
      };

      const hasDuplicateKey = (candidate: TombstoneMatchTarget): boolean => {
        if (candidate.id && seenIds.has(candidate.id)) return true;
        const hash = (candidate.contentHash || '').trim().toLowerCase();
        if (hash && seenHashes.has(hash)) return true;
        const fp = fingerprintOf(candidate);
        if (fp && seenFingerprints.has(fp)) return true;
        const normPath = normalizeNativePath(candidate.nativePath);
        if (normPath && seenNativePaths.has(normPath)) return true;
        const uri = (candidate.mediaUri || '').trim();
        if (uri && seenMediaUris.has(uri)) return true;
        const fn = (candidate.fileName || '').trim().split(/[/\\]/).pop() || '';
        const size =
          candidate.fileSize && candidate.fileSize > 0
            ? candidate.fileSize
            : estimateDataUrlByteSize(candidate.dataUrl);
        const nsKey = buildNameSizeKey(fn, size);
        if (nsKey && seenNameSizeKeys.has(nsKey)) return true;
        return false;
      };

      for (const baseItem of workingBase) {
        registerSeenKeys(baseItem);
      }

      const allNewItems: GeneratedImageItem[] = [];
      let totalPruned = clientPruneIds.length;
      let hasMore = false;

      const filterLiveItems = (list: GeneratedImageItem[]): GeneratedImageItem[] => {
        const filtered = list.filter(
          (it) =>
            isRenderableGalleryItem(it) &&
            !isExcludedGameGalleryItem(it) &&
            !isGalleryItemTombstoned(toTombstoneTarget(it)),
        );
        return deduplicateGalleryItems(filtered).unique;
      };

      const emitSnapshot = () => {
        const merged = filterLiveItems([...allNewItems, ...workingBase]);
        onBatch?.(merged, {
          addedCount: allNewItems.length,
          prunedCount: totalPruned,
          hasMore,
        });
        return merged;
      };

      // 1. Drain newly auto-captured WebUI Browser queue images (two-phase: ack only after IDB write succeeds)
      const ackedQueueKeys: string[] = [];
      try {
        const drained = await KoraOnDevice.drainCapturedWebUiImages({ deferDelete: true });
        const drainedList = Array.isArray(drained?.images) ? drained.images : [];
        const pendingCaptureItems: Array<{ item: GeneratedImageItem; queueKey?: string }> = [];
        for (const img of drainedList) {
          if (!img) continue;
          const id = img.id || '';
          const fn = img.fileName || '';
          const isVid =
            img.mediaType === 'video' ||
            Boolean(img.mimeType?.startsWith('video/')) ||
            Boolean(fn && VIDEO_EXT_RE.test(fn)) ||
            Boolean(img.dataUrl?.startsWith('data:video/'));
          if (!img.dataUrl && !img.thumbnailDataUrl && !(isVid && img.nativePath)) {
            if (img.queueKey) ackedQueueKeys.push(img.queueKey);
            continue;
          }
          const resolvedId = id || `webui-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
          const resolvedDataUrl = img.dataUrl || img.thumbnailDataUrl || '';
          const resolvedSize =
            typeof img.fileSize === 'number' && img.fileSize > 0
              ? img.fileSize
              : estimateDataUrlByteSize(resolvedDataUrl);
          const item: GeneratedImageItem = {
            id: resolvedId,
            dataUrl: resolvedDataUrl,
            ...(isVid ? { mediaType: 'video' as const } : {}),
            ...(img.mimeType ? { mimeType: img.mimeType } : {}),
            ...(img.thumbnailDataUrl ? { thumbnailDataUrl: img.thumbnailDataUrl } : {}),
            ...(typeof img.durationSec === 'number' && img.durationSec > 0 ? { durationSec: img.durationSec } : {}),
            prompt: img.prompt || (isVid ? 'WebUI 생성 영상' : 'WebUI 저장 이미지'),
            negativePrompt: '',
            width: img.width || 1024,
            height: img.height || 1024,
            steps: 0,
            cfgScale: 0,
            sampler: 'webui-browser',
            seed: 0,
            model: img.model || 'WebUI 브라우저',
            backend: 'comfyui',
            source: 'webui',
            ...(fn ? { fileName: fn } : {}),
            ...(img.nativePath ? { nativePath: img.nativePath } : {}),
            sourceUrl: img.sourceUrl || '',
            ...(img.contentHash ? { contentHash: img.contentHash } : {}),
            ...(resolvedSize > 0 ? { fileSize: resolvedSize } : {}),
            createdAt: img.createdAt || new Date().toISOString(),
          };
          const target = toTombstoneTarget(item);
          if (
            isExcludedGameGalleryItem(item) ||
            isGalleryItemTombstoned(target) ||
            hasDuplicateKey(target)
          ) {
            if (item.id) seenIds.add(item.id);
            if (img.queueKey) ackedQueueKeys.push(img.queueKey);
            continue;
          }
          registerSeenKeys(item);
          pendingCaptureItems.push({ item, queueKey: img.queueKey });
        }
        if (pendingCaptureItems.length > 0) {
          try {
            const savedMeta = await saveGalleryImagesBatchToIdb(
              pendingCaptureItems.map((entry) => entry.item),
            );
            const savedIds = new Set(savedMeta.map((m) => m.id));
            for (const metaItem of savedMeta) {
              registerSeenKeys(metaItem);
              allNewItems.push(metaItem);
            }
            for (const entry of pendingCaptureItems) {
              if (entry.queueKey && savedIds.has(entry.item.id)) {
                ackedQueueKeys.push(entry.queueKey);
              }
            }
          } catch {
            // Fallback per-item persistence so partial failures don't drop the whole queue
            for (const entry of pendingCaptureItems) {
              try {
                const metaItem = await saveGalleryImageToIdb(entry.item);
                registerSeenKeys(metaItem);
                if (entry.queueKey) ackedQueueKeys.push(entry.queueKey);
                allNewItems.push(metaItem);
              } catch {
                // Skip failed item without acking its queueKey so it isn't deleted prematurely
              }
            }
          }
        }
        if (allNewItems.length > 0) {
          emitSnapshot();
        }
      } catch {
        if (allNewItems.length > 0) {
          emitSnapshot();
        }
      } finally {
        if (ackedQueueKeys.length > 0) {
          await KoraOnDevice.ackCapturedWebUiImages({ keys: ackedQueueKeys }).catch(() => {});
        }
      }

      // 2. Scan WebUI private vault folder (kora_vault) in safe incremental batches (no 24/99-image cap)
      try {
        const maxBatches = drainAll ? NATIVE_SYNC_MAX_BATCHES : 1;
        let consecutiveEmptyBatches = 0;
        for (let batchIdx = 0; batchIdx < maxBatches; batchIdx += 1) {
          const tombstones = loadGalleryTombstones();
          const allKnownItems = [...allNewItems, ...workingBase];
          const existingItemsPayload =
            batchIdx === 0
              ? allKnownItems
                  .filter(
                    (it) =>
                      it.id.startsWith('ext-webui-') ||
                      it.id.startsWith('webui-') ||
                      Boolean(it.nativePath) ||
                      Boolean(it.mediaUri) ||
                      Boolean(it.contentHash),
                  )
                  .map((it) => ({
                    id: it.id,
                    source: getGallerySourceCategory(it),
                    fileName: extractCandidateFileName(it) || undefined,
                    nativePath: it.nativePath || undefined,
                    mediaUri: it.mediaUri || undefined,
                    contentHash: it.contentHash || undefined,
                    fileSize:
                      it.fileSize && it.fileSize > 0
                        ? it.fileSize
                        : estimateDataUrlByteSize(it.dataUrl) || undefined,
                  }))
              : undefined;

          const existingFileKeys = Array.from(
            new Set([
              ...seenNameSizeKeys,
              ...tombstones.nameSizeKeys,
              ...Array.from(seenNativePaths).map((p) => `path:${p}`),
              ...tombstones.nativePaths.map((p) => `path:${p}`),
              ...Array.from(seenMediaUris).map((u) => `uri:${u}`),
              ...tombstones.mediaUris.map((u) => `uri:${u}`),
            ]),
          );

          const scanned = await KoraOnDevice.scanExternalGalleryImages({
            existingIds: Array.from(new Set([...seenIds, ...tombstones.ids])),
            existingHashes: Array.from(new Set([...seenHashes, ...tombstones.contentHashes])),
            existingFileKeys,
            ...(existingItemsPayload && existingItemsPayload.length > 0
              ? { existingItems: existingItemsPayload }
              : {}),
            limit: NATIVE_SYNC_BATCH_LIMIT,
          });

          // Remove any leaked game-asset entries flagged by native scan from IndexedDB ONLY (never touch disk)
          if (Array.isArray(scanned?.pruneIds) && scanned.pruneIds.length > 0) {
            const pruneSet = new Set(
              scanned.pruneIds.filter((v): v is string => typeof v === 'string' && v.length > 0),
            );
            if (pruneSet.size > 0) {
              await deleteGalleryImagesFromIdbOnly(Array.from(pruneSet));
              const beforeLen = workingBase.length;
              workingBase = workingBase.filter((it) => !pruneSet.has(it.id));
              totalPruned += Math.max(0, beforeLen - workingBase.length);
              for (const pid of pruneSet) {
                seenIds.delete(pid);
              }
            }
          }

          hasMore = Boolean(scanned?.hasMore);
          const batchImages = Array.isArray(scanned?.images) ? scanned.images : [];
          let batchAdded = 0;
          const pendingScanItems: GeneratedImageItem[] = [];

          for (const img of batchImages) {
            if (!img || !img.id) continue;
            const isVid =
              img.mediaType === 'video' ||
              Boolean(img.mimeType?.startsWith('video/')) ||
              Boolean(img.fileName && VIDEO_EXT_RE.test(img.fileName)) ||
              Boolean(img.dataUrl?.startsWith('data:video/'));
            if (!img.dataUrl && !img.thumbnailDataUrl && !(isVid && img.nativePath)) {
              seenIds.add(img.id);
              continue;
            }
            const resolvedDataUrl = img.dataUrl || img.thumbnailDataUrl || '';
            const resolvedSize =
              typeof img.fileSize === 'number' && img.fileSize > 0
                ? img.fileSize
                : estimateDataUrlByteSize(resolvedDataUrl);
            const item: GeneratedImageItem = {
              id: img.id,
              dataUrl: resolvedDataUrl,
              ...(isVid ? { mediaType: 'video' as const } : {}),
              ...(img.mimeType ? { mimeType: img.mimeType } : {}),
              ...(img.thumbnailDataUrl ? { thumbnailDataUrl: img.thumbnailDataUrl } : {}),
              ...(typeof img.durationSec === 'number' && img.durationSec > 0 ? { durationSec: img.durationSec } : {}),
              prompt:
                img.prompt ||
                (isVid ? 'WebUI 생성 영상' : 'WebUI 생성 이미지'),
              negativePrompt: '',
              width: img.width || 1024,
              height: img.height || 1024,
              steps: 0,
              cfgScale: 0,
              sampler: 'webui-browser',
              seed: 0,
              model: img.model || 'WebUI 브라우저',
              backend: 'comfyui',
              source: 'webui',
              fileName: img.fileName || '',
              ...(img.nativePath ? { nativePath: img.nativePath } : {}),
              ...(img.mediaUri ? { mediaUri: img.mediaUri } : {}),
              ...(img.contentHash ? { contentHash: img.contentHash } : {}),
              ...(resolvedSize > 0 ? { fileSize: resolvedSize } : {}),
              createdAt: img.createdAt || new Date().toISOString(),
            };
            const target = toTombstoneTarget(item);
            if (
              isExcludedGameGalleryItem(item) ||
              isGalleryItemTombstoned(target) ||
              hasDuplicateKey(target)
            ) {
              seenIds.add(item.id);
              continue;
            }
            registerSeenKeys(item);
            pendingScanItems.push(item);
          }

          if (pendingScanItems.length > 0) {
            try {
              const savedMeta = await saveGalleryImagesBatchToIdb(pendingScanItems);
              for (const metaItem of savedMeta) {
                registerSeenKeys(metaItem);
                allNewItems.push(metaItem);
                batchAdded += 1;
              }
            } catch {
              for (const item of pendingScanItems) {
                try {
                  const metaItem = await saveGalleryImageToIdb(item);
                  registerSeenKeys(metaItem);
                  allNewItems.push(metaItem);
                  batchAdded += 1;
                } catch {
                  // Skip failed item so remaining batch items still persist
                }
              }
            }
          }

          if (batchAdded > 0 || (Array.isArray(scanned?.pruneIds) && scanned.pruneIds.length > 0)) {
            emitSnapshot();
          }

          if (batchAdded > 0) {
            consecutiveEmptyBatches = 0;
          } else {
            consecutiveEmptyBatches += 1;
          }

          if (!hasMore || batchImages.length === 0 || (batchAdded === 0 && consecutiveEmptyBatches >= 3)) {
            break;
          }
        }
      } catch {
        // Ignore scan errors gracefully
      }

      const merged = filterLiveItems([...allNewItems, ...workingBase]);
      const liveNewCount = allNewItems.filter(
        (it) => !isExcludedGameGalleryItem(it) && !isGalleryItemTombstoned(toTombstoneTarget(it)),
      ).length;
      if ((liveNewCount > 0 || totalPruned > 0) && typeof window !== 'undefined') {
        window.dispatchEvent(
          new CustomEvent('kora:gallery-updated', {
            detail: { addedCount: liveNewCount, prunedCount: totalPruned },
          }),
        );
      }
      return {
        addedCount: liveNewCount,
        prunedCount: totalPruned,
        hasMore,
        items: merged,
      };
    } catch {
      return {
        addedCount: 0,
        prunedCount: 0,
        hasMore: false,
        items: sortGalleryNewestFirst(fallbackBase),
      };
    }
  })().finally(() => {
    inFlightNativeSync = null;
    inFlightNativeSyncDrainAll = false;
  });

  return inFlightNativeSync;
}

let sharedGalleryDbPromise: Promise<IDBDatabase> | null = null;

function openGalleryDb(): Promise<IDBDatabase> {
  if (sharedGalleryDbPromise) return sharedGalleryDbPromise;
  const openPromise = new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_IMAGES)) {
        const store = db.createObjectStore(STORE_IMAGES, { keyPath: 'id' });
        store.createIndex('createdAt', 'createdAt', { unique: false });
      }
      if (!db.objectStoreNames.contains(STORE_META)) {
        const metaStore = db.createObjectStore(STORE_META, { keyPath: 'id' });
        metaStore.createIndex('createdAt', 'createdAt', { unique: false });
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => {
        if (sharedGalleryDbPromise === openPromise) {
          sharedGalleryDbPromise = null;
        }
        try {
          db.close();
        } catch {
          // Ignore close error
        }
      };
      db.onclose = () => {
        if (sharedGalleryDbPromise === openPromise) {
          sharedGalleryDbPromise = null;
        }
      };
      resolve(db);
    };
    req.onerror = () => {
      if (sharedGalleryDbPromise === openPromise) {
        sharedGalleryDbPromise = null;
      }
      reject(req.error || new Error('IndexedDB gallery open failed'));
    };
    req.onblocked = () => {
      if (sharedGalleryDbPromise === openPromise) {
        sharedGalleryDbPromise = null;
      }
    };
  });
  sharedGalleryDbPromise = openPromise;
  return openPromise;
}

function isLightweightMediaUrl(url?: string): boolean {
  if (!url) return true;
  if (url.length <= INLINE_DATA_URL_MAX_CHARS) return true;
  return (
    url.startsWith('http://localhost/') ||
    url.startsWith('https://localhost/') ||
    url.startsWith('capacitor://') ||
    url.startsWith('file://')
  );
}

async function buildCompactGalleryThumbnail(dataUrl: string): Promise<string> {
  if (!dataUrl || !dataUrl.startsWith('data:image/') || dataUrl.length <= INLINE_DATA_URL_MAX_CHARS) return '';
  if (typeof document === 'undefined' || typeof Image === 'undefined') return '';
  return new Promise<string>((resolve) => {
    const img = new Image();
    img.onload = () => {
      try {
        const w = img.naturalWidth || 0;
        const h = img.naturalHeight || 0;
        if (w <= 0 || h <= 0) {
          resolve('');
          return;
        }
        const scale = Math.min(1, META_THUMB_MAX_SIDE / Math.max(w, h));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(w * scale));
        canvas.height = Math.max(1, Math.round(h * scale));
        const ctx = canvas.getContext('2d');
        if (!ctx) {
          resolve('');
          return;
        }
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        let out = canvas.toDataURL('image/webp', 0.78);
        if (!out.startsWith('data:image/webp')) out = canvas.toDataURL('image/jpeg', 0.78);
        canvas.width = 0;
        canvas.height = 0;
        resolve(out);
      } catch {
        resolve('');
      } finally {
        img.onload = null;
        img.onerror = null;
        img.src = '';
      }
    };
    img.onerror = () => resolve('');
    img.src = dataUrl;
  });
}

/** Strip heavy Base64 from a stored record; keeps metadata, fingerprint and compact thumbnail. */
async function toGalleryMetaRecord(item: GeneratedImageItem): Promise<GeneratedImageItem> {
  const full = item.dataUrl || '';
  if (isLightweightMediaUrl(full)) {
    return { ...item, hasFullDataUrl: false };
  }
  let thumb = item.thumbnailDataUrl || '';
  if (!thumb) thumb = await buildCompactGalleryThumbnail(full);
  if (!thumb) {
    // Cannot build a thumbnail (e.g. video data URL / decode failure): keep the original untouched.
    return { ...item, hasFullDataUrl: false };
  }
  const size = item.fileSize && item.fileSize > 0 ? item.fileSize : estimateDataUrlByteSize(full);
  return {
    ...item,
    dataUrl: '',
    thumbnailDataUrl: thumb,
    dataUrlFingerprint: item.dataUrlFingerprint || computeDataUrlFingerprint(full),
    ...(size > 0 ? { fileSize: size } : {}),
    hasFullDataUrl: true,
  };
}

let metaMigrationPromise: Promise<void> | null = null;
let metaMigrationDone = false;

/** One-time, resumable migration images -> image_meta. Holds only one full record in RAM at a time. */
async function ensureGalleryMetaMigrated(): Promise<void> {
  if (metaMigrationDone || typeof indexedDB === 'undefined') return;
  if (!metaMigrationPromise) {
    metaMigrationPromise = (async () => {
      let db: IDBDatabase | null = null;
      try {
        db = await openGalleryDb();
        const idbReq = <T,>(req: IDBRequest<T>) =>
          new Promise<T>((resolve, reject) => {
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => reject(req.error);
          });
        const keysTx = db.transaction([STORE_IMAGES, STORE_META], 'readonly');
        const imageKeys = (await idbReq(keysTx.objectStore(STORE_IMAGES).getAllKeys())) as IDBValidKey[];
        const metaKeys = new Set<IDBValidKey>(
          (await idbReq(keysTx.objectStore(STORE_META).getAllKeys())) as IDBValidKey[],
        );
        const missing = imageKeys.filter((k) => !metaKeys.has(k));
        for (const key of missing) {
          const rec = (await idbReq(
            db.transaction(STORE_IMAGES, 'readonly').objectStore(STORE_IMAGES).get(key),
          )) as GeneratedImageItem | undefined;
          if (!rec || typeof rec.id !== 'string') continue;
          const meta = await toGalleryMetaRecord(rec);
          await idbReq(db.transaction(STORE_META, 'readwrite').objectStore(STORE_META).put(meta));
        }
        metaMigrationDone = true;
      } catch {
        // Retry on next call
      } finally {
        metaMigrationPromise = null;
      }
    })();
  }
  await metaMigrationPromise;
}

/** Load a single full-resolution record (original Base64 / URL) on demand. */
export async function loadFullGalleryImageById(id: string): Promise<GeneratedImageItem | null> {
  if (typeof indexedDB === 'undefined' || !id) return null;
  try {
    const d = await openGalleryDb();
    return await new Promise<GeneratedImageItem | null>((resolve) => {
      const req = d.transaction(STORE_IMAGES, 'readonly').objectStore(STORE_IMAGES).get(id);
      req.onsuccess = () => resolve((req.result as GeneratedImageItem | undefined) || null);
      req.onerror = () => resolve(null);
    });
  } catch {
    return null;
  }
}

/** Returns the item with its full dataUrl restored when it was stripped to metadata. */
export async function resolveFullGalleryItem(item: GeneratedImageItem): Promise<GeneratedImageItem> {
  if (!item || item.dataUrl || !item.hasFullDataUrl) return item;
  const full = await loadFullGalleryImageById(item.id);
  return full && full.dataUrl ? full : item;
}

export async function deleteGalleryImagesFromIdbOnly(ids: string[]): Promise<void> {
  if (typeof indexedDB === 'undefined' || !ids || ids.length === 0) return;
  try {
    const db = await openGalleryDb();
    await new Promise<void>((resolve) => {
      const tx = db.transaction([STORE_IMAGES, STORE_META], 'readwrite');
      const store = tx.objectStore(STORE_IMAGES);
      const metaStore = tx.objectStore(STORE_META);
      for (const id of ids) {
        if (id) {
          store.delete(id);
          metaStore.delete(id);
        }
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    });
  } catch {
    // Ignore IDB prune error
  }
}

async function readAllRawGalleryImagesFromIdb(): Promise<GeneratedImageItem[]> {
  if (typeof indexedDB === 'undefined') return [];
  await ensureGalleryMetaMigrated();
  try {
    const db = await openGalleryDb();
    return await new Promise<GeneratedImageItem[]>((resolve) => {
      const tx = db.transaction(STORE_META, 'readonly');
      const req = tx.objectStore(STORE_META).getAll();
      req.onsuccess = () => {
        const rawList = Array.isArray(req.result)
          ? (req.result as GeneratedImageItem[])
          : [];
        resolve(rawList);
      };
      req.onerror = () => resolve([]);
      tx.onerror = () => resolve([]);
      tx.onabort = () => resolve([]);
    });
  } catch {
    return [];
  }
}

export async function loadGalleryImagesFromIdb(): Promise<GeneratedImageItem[]> {
  if (typeof indexedDB === 'undefined') return [];
  try {
    const rawList = await readAllRawGalleryImagesFromIdb();
    const leakedIds: string[] = [];
    const clean = rawList.filter((item) => {
      if (!isRenderableGalleryItem(item)) {
        if (item && typeof (item as Partial<GeneratedImageItem>).id === 'string' && (item as Partial<GeneratedImageItem>).id) {
          leakedIds.push((item as Partial<GeneratedImageItem>).id!);
        }
        return false;
      }
      if (isExcludedGameGalleryItem(item)) {
        leakedIds.push(item.id);
        return false;
      }
      return !isGalleryItemTombstoned(toTombstoneTarget(item));
    });
    const { unique, duplicateIds } = deduplicateGalleryItems(clean);
    const idsToPrune = Array.from(new Set([...leakedIds, ...duplicateIds]));
    if (idsToPrune.length > 0) {
      void deleteGalleryImagesFromIdbOnly(idsToPrune);
    }
    return unique;
  } catch {
    return [];
  }
}

export async function loadRecentGalleryImagesFromIdb(
  limit: number,
  offset = 0,
): Promise<GeneratedImageItem[]> {
  if (typeof indexedDB === 'undefined') return [];
  const safeLimit = Math.max(1, Math.floor(limit));
  const safeOffset = Math.max(0, Math.floor(offset));
  const needCount = safeOffset + safeLimit;
  await ensureGalleryMetaMigrated();
  let db: IDBDatabase | null = null;
  try {
    db = await openGalleryDb();
    const result = await new Promise<GeneratedImageItem[] | null>((resolve) => {
      try {
        const tx = db!.transaction(STORE_META, 'readonly');
        const store = tx.objectStore(STORE_META);
        if (!store.indexNames.contains('createdAt')) {
          resolve(null);
          return;
        }
        const index = store.index('createdAt');
        const cursorReq = index.openCursor(null, 'prev');
        const collected: GeneratedImageItem[] = [];
        const seenIds = new Set<string>();
        const seenHashes = new Set<string>();
        const seenFingerprints = new Set<string>();
        const seenNativePaths = new Set<string>();
        const seenMediaUris = new Set<string>();
        const seenNameSizeKeys = new Set<string>();

        cursorReq.onsuccess = () => {
          const cursor = cursorReq.result;
          if (!cursor) {
            resolve(collected);
            return;
          }
          const item = cursor.value as GeneratedImageItem;
          if (
            isRenderableGalleryItem(item) &&
            !isExcludedGameGalleryItem(item) &&
            !isGalleryItemTombstoned(toTombstoneTarget(item))
          ) {
            const hash = (item.contentHash || '').trim().toLowerCase();
            const fp = fingerprintOf(item);
            const normPath = normalizeNativePath(item.nativePath);
            const uri = (item.mediaUri || '').trim();
            const fn = extractCandidateFileName(item);
            const size =
              item.fileSize && item.fileSize > 0
                ? item.fileSize
                : estimateDataUrlByteSize(item.dataUrl);
            const nsKey = buildNameSizeKey(fn, size);
            const isDup =
              seenIds.has(item.id) ||
              (hash !== '' && seenHashes.has(hash)) ||
              (fp !== '' && seenFingerprints.has(fp)) ||
              (normPath !== '' && seenNativePaths.has(normPath)) ||
              (uri !== '' && seenMediaUris.has(uri)) ||
              (nsKey !== '' && seenNameSizeKeys.has(nsKey));
            if (!isDup) {
              seenIds.add(item.id);
              if (hash) seenHashes.add(hash);
              if (fp) seenFingerprints.add(fp);
              if (normPath) seenNativePaths.add(normPath);
              if (uri) seenMediaUris.add(uri);
              if (nsKey) seenNameSizeKeys.add(nsKey);
              collected.push(item);
              if (collected.length >= needCount) {
                resolve(collected);
                return;
              }
            }
          }
          cursor.continue();
        };
        cursorReq.onerror = () => resolve(null);
        tx.onerror = () => resolve(null);
        tx.onabort = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
    if (result !== null) {
      return result.slice(safeOffset, safeOffset + safeLimit);
    }
  } catch {
    // Fallback to full load below
  }
  const full = await loadGalleryImagesFromIdb();
  return full.slice(safeOffset, safeOffset + safeLimit);
}

export function probeImageDimensions(
  dataUrl: string,
): Promise<{ width: number; height: number }> {
  // Fast synchronous IHDR parse for PNG data URLs without decoding full bitmap on main thread
  if (typeof dataUrl === 'string' && /^data:image\/png;base64,/i.test(dataUrl)) {
    try {
      const commaIdx = dataUrl.indexOf(',');
      if (commaIdx > 0) {
        const headB64 = dataUrl.slice(commaIdx + 1, commaIdx + 45).replace(/\s+/g, '');
        if (headB64.length >= 32) {
          const bin = atob(headB64.slice(0, 32));
          if (
            bin.length >= 24 &&
            bin.charCodeAt(0) === 0x89 &&
            bin.charCodeAt(1) === 0x50 &&
            bin.charCodeAt(2) === 0x4e &&
            bin.charCodeAt(3) === 0x47 &&
            bin.slice(12, 16) === 'IHDR'
          ) {
            const w =
              ((bin.charCodeAt(16) << 24) |
                (bin.charCodeAt(17) << 16) |
                (bin.charCodeAt(18) << 8) |
                bin.charCodeAt(19)) >>>
              0;
            const h =
              ((bin.charCodeAt(20) << 24) |
                (bin.charCodeAt(21) << 16) |
                (bin.charCodeAt(22) << 8) |
                bin.charCodeAt(23)) >>>
              0;
            if (w > 0 && h > 0 && w <= 32768 && h <= 32768) {
              return Promise.resolve({ width: w, height: h });
            }
          }
        }
      }
    } catch {
      // Fall through to Image probe
    }
  }
  return new Promise((resolve) => {
    if (typeof Image === 'undefined') {
      resolve({ width: 1024, height: 1024 });
      return;
    }
    const img = new Image();
    img.onload = () =>
      resolve({ width: img.naturalWidth || 1024, height: img.naturalHeight || 1024 });
    img.onerror = () => resolve({ width: 1024, height: 1024 });
    img.src = dataUrl;
  });
}

/** Persists the full record + a lightweight meta record. Returns the lightweight meta record. */
export async function saveGalleryImageToIdb(
  item: GeneratedImageItem,
  opts?: { force?: boolean },
): Promise<GeneratedImageItem> {
  if (typeof indexedDB === 'undefined') return item;
  if (!item || !item.id) return item;
  if (isExcludedGameGalleryItem(item)) {
    return item;
  }
  const target = toTombstoneTarget(item);
  if (opts?.force) {
    clearGalleryTombstone(target);
  } else if (isGalleryItemTombstoned(target)) {
    return item;
  }
  const meta = await toGalleryMetaRecord(item);
  const fullRecord: GeneratedImageItem = meta.hasFullDataUrl
    ? { ...item, thumbnailDataUrl: meta.thumbnailDataUrl, dataUrlFingerprint: meta.dataUrlFingerprint }
    : item;
  const db = await openGalleryDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction([STORE_IMAGES, STORE_META], 'readwrite');
    tx.objectStore(STORE_IMAGES).put(fullRecord);
    tx.objectStore(STORE_META).put(meta);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error || new Error('갤러리 저장 트랜잭션에 실패했습니다.'));
    tx.onabort = () => reject(tx.error || new Error('갤러리 저장 트랜잭션이 중단되었습니다.'));
  });
  return meta;
}

/**
 * Persists multiple gallery items in a single IndexedDB readwrite transaction
 * after preparing compact thumbnails in bounded parallel batches.
 */
export async function saveGalleryImagesBatchToIdb(
  items: GeneratedImageItem[],
  opts?: { force?: boolean; concurrency?: number },
): Promise<GeneratedImageItem[]> {
  if (!Array.isArray(items) || items.length === 0) return [];
  if (typeof indexedDB === 'undefined') return items;

  const eligible: GeneratedImageItem[] = [];
  for (const item of items) {
    if (!item || !item.id || isExcludedGameGalleryItem(item)) continue;
    const target = toTombstoneTarget(item);
    if (opts?.force) {
      clearGalleryTombstone(target);
    } else if (isGalleryItemTombstoned(target)) {
      continue;
    }
    eligible.push(item);
  }
  if (eligible.length === 0) return [];

  const concurrency = Math.max(1, Math.min(8, Math.floor(opts?.concurrency ?? 4)));
  const prepared: Array<{ fullRecord: GeneratedImageItem; meta: GeneratedImageItem }> = new Array(
    eligible.length,
  );
  let cursor = 0;

  async function worker(): Promise<void> {
    while (true) {
      const idx = cursor;
      cursor += 1;
      if (idx >= eligible.length) return;
      const item = eligible[idx];
      const meta = await toGalleryMetaRecord(item);
      const fullRecord: GeneratedImageItem = meta.hasFullDataUrl
        ? { ...item, thumbnailDataUrl: meta.thumbnailDataUrl, dataUrlFingerprint: meta.dataUrlFingerprint }
        : item;
      prepared[idx] = { fullRecord, meta };
    }
  }

  await Promise.all(
    Array.from({ length: Math.min(concurrency, eligible.length) }, () => worker()),
  );

  const livePrepared = opts?.force
    ? prepared
    : prepared.filter((entry) => !isGalleryItemTombstoned(toTombstoneTarget(entry.fullRecord)));
  if (livePrepared.length === 0) return [];

  const db = await openGalleryDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction([STORE_IMAGES, STORE_META], 'readwrite');
    const imagesStore = tx.objectStore(STORE_IMAGES);
    const metaStore = tx.objectStore(STORE_META);
    for (const entry of livePrepared) {
      imagesStore.put(entry.fullRecord);
      metaStore.put(entry.meta);
    }
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error || new Error('갤러리 일괄 저장 트랜잭션에 실패했습니다.'));
    tx.onabort = () => reject(tx.error || new Error('갤러리 일괄 저장 트랜잭션이 중단되었습니다.'));
  });
  return livePrepared.map((entry) => entry.meta);
}

export async function deleteGalleryImageFromIdb(id: string): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  try {
    const db = await openGalleryDb();
    await new Promise<void>((resolve) => {
      const tx = db.transaction([STORE_IMAGES, STORE_META], 'readwrite');
      tx.objectStore(STORE_IMAGES).delete(id);
      tx.objectStore(STORE_META).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    });
  } catch {
    // Ignore
  }
}

export async function clearGalleryImagesInIdb(): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  try {
    const db = await openGalleryDb();
    await new Promise<void>((resolve) => {
      const tx = db.transaction([STORE_IMAGES, STORE_META], 'readwrite');
      tx.objectStore(STORE_IMAGES).clear();
      tx.objectStore(STORE_META).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    });
  } catch {
    // Ignore
  }
}

export async function deleteGalleryItemsCompletely(
  targets: GeneratedImageItem[],
): Promise<{ deletedCount: number; nativeDeleted: number }> {
  if (targets.length === 0) return { deletedCount: 0, nativeDeleted: 0 };

  // Expand targets to include any duplicate twins stored in IndexedDB sharing the same content/path/uri
  const targetById = new Map<string, GeneratedImageItem>();
  const targetHashes = new Set<string>();
  const targetFps = new Set<string>();
  const targetPaths = new Set<string>();
  const targetUris = new Set<string>();

  const registerTarget = (item: GeneratedImageItem) => {
    if (!item?.id) return;
    targetById.set(item.id, item);
    const h = (item.contentHash || '').trim().toLowerCase();
    if (h) targetHashes.add(h);
    const fp = fingerprintOf(item);
    if (fp) targetFps.add(fp);
    const np = normalizeNativePath(item.nativePath);
    if (np) targetPaths.add(np);
    const uri = (item.mediaUri || '').trim();
    if (uri) targetUris.add(uri);
  };

  for (const t of targets) {
    registerTarget(t);
  }

  try {
    const allStored = await readAllRawGalleryImagesFromIdb();
    for (const stored of allStored) {
      if (!stored || !stored.id || targetById.has(stored.id)) continue;
      const h = (stored.contentHash || '').trim().toLowerCase();
      const fp = fingerprintOf(stored);
      const np = normalizeNativePath(stored.nativePath);
      const uri = (stored.mediaUri || '').trim();
      if (
        (h && targetHashes.has(h)) ||
        (fp && targetFps.has(fp)) ||
        (np && targetPaths.has(np)) ||
        (uri && targetUris.has(uri))
      ) {
        registerTarget(stored);
      }
    }
  } catch {
    // Proceed with caller-supplied targets if IDB scan fails
  }

  const expandedTargets = Array.from(targetById.values());
  if (expandedTargets.length === 0) return { deletedCount: 0, nativeDeleted: 0 };

  // 1. Persist tombstones immediately so concurrent/subsequent native syncs cannot resurrect deleted items
  recordDeletedGalleryTombstones(expandedTargets);

  // 2. Delete all target records from IndexedDB
  if (typeof indexedDB !== 'undefined') {
    try {
      const db = await openGalleryDb();
      await new Promise<void>((resolve) => {
        const tx = db.transaction([STORE_IMAGES, STORE_META], 'readwrite');
        const store = tx.objectStore(STORE_IMAGES);
        const metaStore = tx.objectStore(STORE_META);
        for (const item of expandedTargets) {
          if (item.id) {
            store.delete(item.id);
            metaStore.delete(item.id);
          }
        }
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      });
    } catch {
      // Ignore IDB delete error
    }
  }

  // 3. Delete source files inside private KORA vault (kora_vault) in Android native layer
  let nativeDeleted = 0;
  if (isNativeAndroidApp()) {
    const diskTargets = expandedTargets.filter((item) => {
      const cat = getGallerySourceCategory(item);
      if (cat === 'import' || cat === 'chat') {
        return Boolean(item.nativePath || item.mediaUri);
      }
      return true;
    });
    if (diskTargets.length > 0) {
      try {
        const res = await KoraOnDevice.deleteExternalGalleryImages({
          items: diskTargets.map((item) => {
            const size =
              item.fileSize && item.fileSize > 0
                ? item.fileSize
                : estimateDataUrlByteSize(item.dataUrl);
            return {
              id: item.id,
              source: getGallerySourceCategory(item),
              fileName: extractCandidateFileName(item) || undefined,
              nativePath: item.nativePath || undefined,
              mediaUri: item.mediaUri || undefined,
              ...(item.contentHash ? { contentHash: item.contentHash } : {}),
              ...(size > 0 ? { fileSize: size } : {}),
            };
          }),
        });
        nativeDeleted = (res.deletedFiles || 0) + (res.deletedMediaRows || 0);
      } catch {
        // Keep local deletion & tombstones intact even if OS denies scoped storage delete on third-party files
      }
    }
  }

  if (typeof window !== 'undefined') {
    window.dispatchEvent(
      new CustomEvent('kora:gallery-updated', {
        detail: { deletedIds: expandedTargets.map((t) => t.id) },
      }),
    );
  }

  return { deletedCount: targets.length, nativeDeleted };
}

export async function clearAllGalleryItemsCompletely(
  currentItems: GeneratedImageItem[],
): Promise<{ deletedCount: number; nativeDeleted: number }> {
  const idbItems = await readAllRawGalleryImagesFromIdb();
  const byId = new Map<string, GeneratedImageItem>();
  for (const it of [...currentItems, ...idbItems]) {
    if (it?.id) byId.set(it.id, it);
  }
  const res = await deleteGalleryItemsCompletely(Array.from(byId.values()));
  await clearGalleryImagesInIdb();
  return res;
}
