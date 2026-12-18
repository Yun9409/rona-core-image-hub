import type {
  ComfyPowerLoraSlotOverride,
  ComfySingleLoraOverride,
  ComfyStackLoraSlotOverride,
  ComfyWorkflowOverrides,
} from './types/studio';

export interface ComfyApiNodeLike {
  class_type: string;
  inputs: Record<string, unknown>;
  _meta?: { title?: string };
}

export type ComfyApiGraphLike = Record<string, ComfyApiNodeLike>;

export interface ComfyObjectInfoNode {
  input?: {
    required?: Record<string, unknown>;
    optional?: Record<string, unknown>;
  };
  output?: string[];
  output_name?: string[];
  display_name?: string;
  category?: string;
}

export type ComfyObjectInfoMap = Record<string, ComfyObjectInfoNode>;

export interface ComfyPcWorkflowSchemaCache {
  version: 1;
  baseUrl: string;
  fetchedAt: string;
  loras: string[];
  pools: Record<string, string[]>;
  nodeSchemas: Record<
    string,
    {
      outputs: string[];
      choicePools: Record<string, string>;
    }
  >;
  folderFallbacks: {
    checkpoints: string[];
    unets: string[];
    clips: string[];
    vaes: string[];
    loras: string[];
  };
}

export type ComfyModelFieldRole = 'checkpoint' | 'unet' | 'clip' | 'vae' | 'model';

export interface DetectedComfyModelField {
  nodeId: string;
  inputKey: string;
  role: ComfyModelFieldRole;
  defaultValue: string;
  detectedVia: 'schema' | 'heuristic';
}

export interface DetectedComfyModelNode {
  nodeId: string;
  nodeTitle: string;
  classType: string;
  flowOrder: number;
  primaryRole: ComfyModelFieldRole;
  fields: DetectedComfyModelField[];
}

export type ComfySwitchFormat =
  | { type: 'boolean' }
  | { type: 'string'; onValue: string; offValue: string };

export interface DetectedPowerLoraSlot {
  slotKey: string;
  on: boolean;
  lora: string;
  strength: number;
  strengthTwo?: number;
}

export interface DetectedPowerLoraNode {
  kind: 'power_lora';
  nodeId: string;
  nodeTitle: string;
  classType: string;
  flowOrder: number;
  supportsAddRemove: true;
  slots: DetectedPowerLoraSlot[];
}

export interface DetectedSingleLoraNode {
  kind: 'single_lora';
  nodeId: string;
  nodeTitle: string;
  classType: string;
  flowOrder: number;
  loraKey: string;
  strengthModelKey?: string;
  strengthClipKey?: string;
  enabledKey?: string;
  switchFormat?: ComfySwitchFormat;
  defaultEnabled: boolean;
  defaultLora: string;
  defaultStrength: number;
  defaultStrengthClip?: number;
}

export interface DetectedStackLoraSlot {
  index: number;
  loraKey: string;
  strengthModelKey?: string;
  strengthClipKey?: string;
  switchKey?: string;
  switchFormat?: ComfySwitchFormat;
  defaultEnabled: boolean;
  defaultLora: string;
  defaultStrength: number;
  defaultStrengthClip?: number;
}

export interface DetectedStackLoraNode {
  kind: 'stack_lora';
  nodeId: string;
  nodeTitle: string;
  classType: string;
  flowOrder: number;
  slots: DetectedStackLoraSlot[];
}

export type DetectedComfyLoraNode =
  | DetectedPowerLoraNode
  | DetectedSingleLoraNode
  | DetectedStackLoraNode;

export interface DetectedComfyWorkflowControls {
  modelNodes: DetectedComfyModelNode[];
  loraNodes: DetectedComfyLoraNode[];
}

const SCHEMA_CACHE_STORAGE_KEY = 'kora_comfy_workflow_schema_cache_v1';

const MODEL_FILE_EXT_RE = /\.(safetensors|gguf|ckpt|pt|pth|bin|sft)$/i;
const MODEL_INPUT_KEY_RE = /(ckpt|checkpoint|unet|diffusion|model|clip|vae).*name/i;
const MODEL_SCHEMA_OUTPUT_RE = /(MODEL|CLIP|VAE|CHECKPOINT|LORA|CONTROL_NET|UPSCALE_MODEL)/i;
const MODEL_OUTPUT_LOADER_RE = /(MODEL|CLIP|VAE|CHECKPOINT)/i;
const MODEL_OUTPUT_KEY_RE =
  /(ckpt|checkpoint|unet|diffusion|model|clip|vae|encoder|text_encoder).*(name|path|file)/i;

const NON_MODEL_TEXT_KEYS = new Set([
  'text',
  'prompt',
  'positive',
  'negative',
  'string',
  'wildcard',
  'filename_prefix',
  'notes',
  'comment',
  'text_g',
  'text_l',
  'clip_l',
  't5xxl',
  'sampler_name',
  'scheduler',
  'weight_dtype',
  'dtype',
  'type',
  'device',
  'clip_type',
]);

const ROLE_PRIORITY: Record<ComfyModelFieldRole, number> = {
  checkpoint: 0,
  unet: 1,
  clip: 2,
  vae: 3,
  model: 4,
};

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return Boolean(val && typeof val === 'object' && !Array.isArray(val));
}

function isLinkArray(val: unknown): boolean {
  return Array.isArray(val);
}

function dedupeStringsPreserveOrder(items: Iterable<string>): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    if (typeof item !== 'string') continue;
    if (!item || seen.has(item)) continue;
    seen.add(item);
    out.push(item);
  }
  return out;
}

function normalizeCacheBaseUrl(raw?: string): string {
  return (raw || '').trim().replace(/\/+$/, '').toLowerCase() || 'default';
}

function compareNodeIds(a: string, b: string): number {
  const na = Number(a);
  const nb = Number(b);
  if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb;
  return a.localeCompare(b, undefined, { numeric: true });
}

function findInputKeyInsensitive(
  inputs: Record<string, unknown>,
  candidates: string[],
  predicate?: (val: unknown) => boolean
): string | undefined {
  const lowerMap = new Map<string, string>();
  for (const k of Object.keys(inputs)) {
    lowerMap.set(k.toLowerCase(), k);
  }
  for (const cand of candidates) {
    const actual = lowerMap.get(cand.toLowerCase());
    if (actual !== undefined && (!predicate || predicate(inputs[actual]))) {
      return actual;
    }
  }
  return undefined;
}

export function extractChoicesFromInputSpec(spec: unknown): string[] {
  if (!Array.isArray(spec) || spec.length === 0) return [];
  if (Array.isArray(spec[0])) {
    return spec[0].filter((x): x is string => typeof x === 'string');
  }
  if (spec[0] === 'COMBO' && isPlainObject(spec[1]) && Array.isArray(spec[1].options)) {
    return spec[1].options.filter((x): x is string => typeof x === 'string');
  }
  return [];
}

function getAllObjectInfoInputSpecs(nodeDef?: ComfyObjectInfoNode): Record<string, unknown> {
  if (!nodeDef?.input) return {};
  return {
    ...(nodeDef.input.required || {}),
    ...(nodeDef.input.optional || {}),
  };
}

export function buildComfyWorkflowSchemaCache(
  baseUrl: string,
  objectInfo: ComfyObjectInfoMap,
  extraFolders?: Partial<ComfyPcWorkflowSchemaCache['folderFallbacks']>,
  extraClassTypes: string[] = []
): ComfyPcWorkflowSchemaCache {
  const extraSet = new Set(extraClassTypes);
  const pools: Record<string, string[]> = {};
  const poolHashToId = new Map<string, string>();
  let poolCounter = 0;

  const registerPool = (items: string[]): string => {
    const clean = dedupeStringsPreserveOrder(items);
    const sig = JSON.stringify(clean);
    const existing = poolHashToId.get(sig);
    if (existing) return existing;
    const id = `p${poolCounter++}`;
    pools[id] = clean;
    poolHashToId.set(sig, id);
    return id;
  };

  const collectedLoras: string[] = [];
  const collectLorasFromNode = (clsName: string) => {
    const specs = getAllObjectInfoInputSpecs(objectInfo[clsName]);
    for (const key of ['lora_name', 'lora', 'lora_file']) {
      if (specs[key]) {
        collectedLoras.push(...extractChoicesFromInputSpec(specs[key]));
      }
    }
  };
  collectLorasFromNode('LoraLoader');
  collectLorasFromNode('LoraLoaderModelOnly');
  for (const [clsName, def] of Object.entries(objectInfo)) {
    const specs = getAllObjectInfoInputSpecs(def);
    for (const [inputKey, spec] of Object.entries(specs)) {
      if (/^lora(_name|_file)?$/i.test(inputKey) || (/lora/i.test(clsName) && /lora/i.test(inputKey))) {
        const choices = extractChoicesFromInputSpec(spec);
        if (choices.length > 0 && (choices.some((c) => MODEL_FILE_EXT_RE.test(c)) || /^lora_name$/i.test(inputKey))) {
          collectedLoras.push(...choices);
        }
      }
    }
  }
  if (Array.isArray(extraFolders?.loras)) {
    collectedLoras.push(...extraFolders.loras);
  }
  const loras = dedupeStringsPreserveOrder(collectedLoras);

  const checkpoints = dedupeStringsPreserveOrder([
    ...extractChoicesFromInputSpec(getAllObjectInfoInputSpecs(objectInfo.CheckpointLoaderSimple).ckpt_name),
    ...(extraFolders?.checkpoints || []),
  ]);
  const unets = dedupeStringsPreserveOrder([
    ...extractChoicesFromInputSpec(getAllObjectInfoInputSpecs(objectInfo.UNETLoader).unet_name),
    ...(extraFolders?.unets || []),
  ]);
  const clips = dedupeStringsPreserveOrder([
    ...extractChoicesFromInputSpec(getAllObjectInfoInputSpecs(objectInfo.CLIPLoader).clip_name),
    ...extractChoicesFromInputSpec(getAllObjectInfoInputSpecs(objectInfo.DualCLIPLoader).clip_name1),
    ...extractChoicesFromInputSpec(getAllObjectInfoInputSpecs(objectInfo.DualCLIPLoader).clip_name2),
    ...(extraFolders?.clips || []),
  ]);
  const vaes = dedupeStringsPreserveOrder([
    ...extractChoicesFromInputSpec(getAllObjectInfoInputSpecs(objectInfo.VAELoader).vae_name),
    ...(extraFolders?.vaes || []),
  ]);

  const nodeSchemas: ComfyPcWorkflowSchemaCache['nodeSchemas'] = {};
  for (const [clsName, def] of Object.entries(objectInfo)) {
    const outputs = Array.isArray(def.output)
      ? def.output.filter((o): o is string => typeof o === 'string')
      : [];
    const specs = getAllObjectInfoInputSpecs(def);
    const choiceEntries: Array<[string, string[]]> = [];
    let hasModelChoices = false;

    for (const [inputKey, spec] of Object.entries(specs)) {
      const choices = extractChoicesFromInputSpec(spec);
      if (choices.length > 0) {
        choiceEntries.push([inputKey, choices]);
        if (choices.some((c) => MODEL_FILE_EXT_RE.test(c))) {
          hasModelChoices = true;
        }
      }
    }

    const hasRelevantOutput = outputs.some((o) => MODEL_SCHEMA_OUTPUT_RE.test(o));
    if (extraSet.has(clsName) || hasRelevantOutput || hasModelChoices) {
      const choicePools: Record<string, string> = {};
      for (const [inputKey, choices] of choiceEntries) {
        choicePools[inputKey] = registerPool(choices);
      }
      nodeSchemas[clsName] = { outputs, choicePools };
    }
  }

  return {
    version: 1,
    baseUrl: normalizeCacheBaseUrl(baseUrl),
    fetchedAt: new Date().toISOString(),
    loras,
    pools,
    nodeSchemas,
    folderFallbacks: {
      checkpoints,
      unets,
      clips,
      vaes,
      loras,
    },
  };
}

interface StoredSchemaCacheEnvelope {
  version: 1;
  latestUrl: string;
  byUrl: Record<string, ComfyPcWorkflowSchemaCache>;
}

export function loadCachedComfyWorkflowSchema(baseUrl?: string): ComfyPcWorkflowSchemaCache | null {
  try {
    if (typeof localStorage === 'undefined') return null;
    const raw = localStorage.getItem(SCHEMA_CACHE_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (!isPlainObject(parsed)) return null;

    if (isPlainObject(parsed.byUrl)) {
      const env = parsed as unknown as StoredSchemaCacheEnvelope;
      const targetKey = normalizeCacheBaseUrl(baseUrl);
      if (targetKey !== 'default' && env.byUrl[targetKey]) {
        return env.byUrl[targetKey];
      }
      if (env.latestUrl && env.byUrl[env.latestUrl]) {
        return env.byUrl[env.latestUrl];
      }
      const firstKey = Object.keys(env.byUrl)[0];
      return firstKey ? env.byUrl[firstKey] : null;
    }

    if (parsed.version === 1 && isPlainObject(parsed.pools) && isPlainObject(parsed.nodeSchemas)) {
      return parsed as unknown as ComfyPcWorkflowSchemaCache;
    }
    return null;
  } catch {
    return null;
  }
}

export function saveCachedComfyWorkflowSchema(cache: ComfyPcWorkflowSchemaCache): void {
  try {
    if (typeof localStorage === 'undefined') return;
    let envelope: StoredSchemaCacheEnvelope = {
      version: 1,
      latestUrl: cache.baseUrl,
      byUrl: {},
    };
    const raw = localStorage.getItem(SCHEMA_CACHE_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as unknown;
      if (isPlainObject(parsed) && isPlainObject(parsed.byUrl)) {
        envelope = {
          version: 1,
          latestUrl: cache.baseUrl,
          byUrl: { ...(parsed.byUrl as Record<string, ComfyPcWorkflowSchemaCache>) },
        };
      }
    }
    envelope.byUrl[cache.baseUrl] = cache;
    envelope.latestUrl = cache.baseUrl;

    try {
      localStorage.setItem(SCHEMA_CACHE_STORAGE_KEY, JSON.stringify(envelope));
    } catch {
      // Keep only the newest entry if storage quota is tight
      localStorage.setItem(
        SCHEMA_CACHE_STORAGE_KEY,
        JSON.stringify({
          version: 1,
          latestUrl: cache.baseUrl,
          byUrl: { [cache.baseUrl]: cache },
        })
      );
    }
  } catch {
    // Ignore storage quota or private browsing failures
  }
}

export function getSchemaChoicesForNodeInput(
  cache: ComfyPcWorkflowSchemaCache | null | undefined,
  classType: string,
  inputKey: string
): string[] {
  const poolId = cache?.nodeSchemas?.[classType]?.choicePools?.[inputKey];
  if (!poolId) return [];
  const items = cache?.pools?.[poolId];
  return Array.isArray(items) ? [...items] : [];
}

export function getCandidateChoicesForModelField(
  field: Pick<DetectedComfyModelField, 'role' | 'inputKey'> & { classType: string },
  cache: ComfyPcWorkflowSchemaCache | null | undefined
): string[] {
  if (!cache) return [];
  const exact = getSchemaChoicesForNodeInput(cache, field.classType, field.inputKey);
  if (exact.length > 0) return exact;

  switch (field.role) {
    case 'checkpoint':
      return [...(cache.folderFallbacks?.checkpoints || [])];
    case 'unet':
      return [...(cache.folderFallbacks?.unets || [])];
    case 'clip':
      return [...(cache.folderFallbacks?.clips || [])];
    case 'vae':
      return [...(cache.folderFallbacks?.vaes || [])];
    case 'model':
    default:
      return dedupeStringsPreserveOrder([
        ...(cache.folderFallbacks?.unets || []),
        ...(cache.folderFallbacks?.checkpoints || []),
      ]);
  }
}

export function getCandidateLoraChoices(
  node: Pick<DetectedComfyLoraNode, 'classType'>,
  cache: ComfyPcWorkflowSchemaCache | null | undefined,
  slotInputKey?: string
): string[] {
  if (!cache) return [];
  const nodeChoices = slotInputKey
    ? getSchemaChoicesForNodeInput(cache, node.classType, slotInputKey)
    : [];
  return dedupeStringsPreserveOrder([...nodeChoices, ...(cache.loras || [])]);
}

function computeWorkflowFlowOrder(graph: ComfyApiGraphLike): Map<string, number> {
  const nodeIds = Object.keys(graph).sort(compareNodeIds);
  const nodeSet = new Set(nodeIds);
  const adj = new Map<string, string[]>();
  const inDegree = new Map<string, number>();
  const depth = new Map<string, number>();

  for (const id of nodeIds) {
    adj.set(id, []);
    inDegree.set(id, 0);
    depth.set(id, 0);
  }

  for (const dstId of nodeIds) {
    const inputs = graph[dstId]?.inputs;
    if (!isPlainObject(inputs)) continue;
    const seenSrc = new Set<string>();
    for (const val of Object.values(inputs)) {
      if (!Array.isArray(val) || val.length < 2) continue;
      const rawSrc = val[0];
      if (typeof rawSrc !== 'string' && typeof rawSrc !== 'number') continue;
      const srcId = String(rawSrc);
      if (srcId === dstId || !nodeSet.has(srcId) || seenSrc.has(srcId)) continue;
      seenSrc.add(srcId);
      adj.get(srcId)!.push(dstId);
      inDegree.set(dstId, (inDegree.get(dstId) || 0) + 1);
    }
  }

  const queue: string[] = [];
  for (const id of nodeIds) {
    if ((inDegree.get(id) || 0) === 0) {
      queue.push(id);
    }
  }

  let maxDepth = 0;
  let head = 0;
  while (head < queue.length) {
    const cur = queue[head++];
    const curDepth = depth.get(cur) || 0;
    for (const next of adj.get(cur) || []) {
      const nextDepth = curDepth + 1;
      if (nextDepth > (depth.get(next) || 0)) {
        depth.set(next, nextDepth);
        if (nextDepth > maxDepth) maxDepth = nextDepth;
      }
      const rem = (inDegree.get(next) || 0) - 1;
      inDegree.set(next, rem);
      if (rem === 0) {
        queue.push(next);
      }
    }
  }

  for (const id of nodeIds) {
    if ((inDegree.get(id) || 0) > 0) {
      depth.set(id, maxDepth + 1);
    }
  }

  return depth;
}

function inferSwitchFormat(
  val: unknown,
  schemaChoices: string[] = []
): { enabled: boolean; format: ComfySwitchFormat } {
  if (typeof val === 'boolean') {
    return { enabled: val, format: { type: 'boolean' } };
  }
  const str = typeof val === 'string' ? val : 'On';
  const trimmed = str.trim();
  const enabled = !/^(off|false|disabled?|no|0)$/i.test(trimmed);

  if (schemaChoices.length >= 2) {
    const onChoice = schemaChoices.find((c) => /^(on|true|enabled?|yes|1)$/i.test(c.trim()));
    const offChoice = schemaChoices.find((c) => /^(off|false|disabled?|no|0)$/i.test(c.trim()));
    if (onChoice && offChoice) {
      return { enabled, format: { type: 'string', onValue: onChoice, offValue: offChoice } };
    }
  }

  if (/^(on|off)$/i.test(trimmed)) {
    const isUpperFirst = /^[A-Z]/.test(trimmed);
    const isAllUpper = trimmed === trimmed.toUpperCase() && trimmed !== trimmed.toLowerCase();
    return {
      enabled,
      format: {
        type: 'string',
        onValue: isAllUpper ? 'ON' : isUpperFirst ? 'On' : 'on',
        offValue: isAllUpper ? 'OFF' : isUpperFirst ? 'Off' : 'off',
      },
    };
  }
  if (/^(enabled|disabled)$/i.test(trimmed)) {
    const isUpperFirst = /^[A-Z]/.test(trimmed);
    return {
      enabled,
      format: {
        type: 'string',
        onValue: isUpperFirst ? 'Enabled' : 'enabled',
        offValue: isUpperFirst ? 'Disabled' : 'disabled',
      },
    };
  }
  if (/^(true|false)$/i.test(trimmed)) {
    const isUpperFirst = /^[A-Z]/.test(trimmed);
    return {
      enabled,
      format: {
        type: 'string',
        onValue: isUpperFirst ? 'True' : 'true',
        offValue: isUpperFirst ? 'False' : 'false',
      },
    };
  }
  if (/^(yes|no)$/i.test(trimmed)) {
    const isUpperFirst = /^[A-Z]/.test(trimmed);
    return {
      enabled,
      format: {
        type: 'string',
        onValue: isUpperFirst ? 'Yes' : 'yes',
        offValue: isUpperFirst ? 'No' : 'no',
      },
    };
  }
  return { enabled, format: { type: 'string', onValue: 'On', offValue: 'Off' } };
}

function isPowerLoraSlotObject(val: unknown): val is Record<string, unknown> {
  if (!isPlainObject(val)) return false;
  return 'lora' in val && ('on' in val || 'strength' in val || typeof val.lora === 'string');
}

function isPowerLoraNode(node: ComfyApiNodeLike): boolean {
  const inputs = node.inputs || {};
  if ('PowerLoraLoaderHeaderWidget' in inputs || '➕ Add Lora' in inputs) return true;
  if (/power\s*lora\s*loader/i.test(node.class_type)) return true;
  if (/rgthree/i.test(node.class_type) && /lora/i.test(node.class_type)) return true;
  return Object.values(inputs).some((v) => isPowerLoraSlotObject(v));
}

function extractPowerLoraSlots(inputs: Record<string, unknown>): DetectedPowerLoraSlot[] {
  const entries = Object.entries(inputs).filter(
    ([key, val]) => isPowerLoraSlotObject(val) || (/^lora_\d+$/i.test(key) && isPlainObject(val))
  );
  entries.sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }));

  return entries.map(([slotKey, rawVal]) => {
    const obj = rawVal as Record<string, unknown>;
    const rawStrength = Number(obj.strength);
    const rawStrengthTwo =
      obj.strengthTwo !== undefined && obj.strengthTwo !== null ? Number(obj.strengthTwo) : NaN;
    return {
      slotKey,
      on: obj.on === undefined ? true : Boolean(obj.on),
      lora: typeof obj.lora === 'string' ? obj.lora : '',
      strength: Number.isFinite(rawStrength) ? rawStrength : 1,
      ...(Number.isFinite(rawStrengthTwo) ? { strengthTwo: rawStrengthTwo } : {}),
    };
  });
}

function findIndexedNumericKey(
  inputs: Record<string, unknown>,
  index: number,
  exactCandidates: string[],
  isClip: boolean
): string | undefined {
  const exact = findInputKeyInsensitive(inputs, exactCandidates, (v) => typeof v === 'number');
  if (exact) return exact;

  const idxRegex = new RegExp(`(^|_)${index}($|_)`);
  for (const [key, val] of Object.entries(inputs)) {
    if (typeof val !== 'number') continue;
    if (!idxRegex.test(key)) continue;
    if (!/(strength|weight|wt|str)/i.test(key)) continue;
    const keyIsClip = /clip/i.test(key);
    if (isClip && keyIsClip) return key;
    if (!isClip && !keyIsClip) return key;
  }
  return undefined;
}

function detectStackLoraNode(
  nodeId: string,
  nodeTitle: string,
  node: ComfyApiNodeLike,
  flowOrder: number,
  schemaCache?: ComfyPcWorkflowSchemaCache | null
): DetectedStackLoraNode | null {
  const inputs = node.inputs || {};
  const indexedMatches = new Map<number, string>();

  for (const [key, val] of Object.entries(inputs)) {
    if (typeof val !== 'string') continue;
    const m1 = /^(?:lora_name|lora|lora_file)_?(\d+)$/i.exec(key);
    const m2 = /^lora_(\d+)_name$/i.exec(key);
    const rawIdx = m1?.[1] ?? m2?.[1];
    if (!rawIdx) continue;
    const idx = Number(rawIdx);
    if (Number.isInteger(idx) && idx >= 0 && !indexedMatches.has(idx)) {
      indexedMatches.set(idx, key);
    }
  }

  if (indexedMatches.size === 0) return null;

  const sortedIndices = Array.from(indexedMatches.keys()).sort((a, b) => a - b);
  const hasExplicitStackSupport = sortedIndices.some((i) => {
    const sw = findInputKeyInsensitive(inputs, [
      `switch_${i}`,
      `enabled_${i}`,
      `on_${i}`,
      `lora_${i}_on`,
      `enable_${i}`,
      `use_lora_${i}`,
      `toggle_${i}`,
    ]);
    const wt = findIndexedNumericKey(
      inputs,
      i,
      [
        `model_weight_${i}`,
        `strength_model_${i}`,
        `model_str_${i}`,
        `lora_wt_${i}`,
        `strength_${i}`,
        `weight_${i}`,
      ],
      false
    );
    return Boolean(sw || wt);
  });

  if (sortedIndices.length < 2 && !hasExplicitStackSupport) {
    return null;
  }

  const slots: DetectedStackLoraSlot[] = sortedIndices.map((i) => {
    const loraKey = indexedMatches.get(i)!;
    const defaultLora = String(inputs[loraKey] ?? '');
    const strengthModelKey = findIndexedNumericKey(
      inputs,
      i,
      [
        `model_weight_${i}`,
        `strength_model_${i}`,
        `model_str_${i}`,
        `lora_wt_${i}`,
        `strength_${i}`,
        `weight_${i}`,
        `lora_strength_${i}`,
        `lora_${i}_strength`,
        `lora_${i}_model_strength`,
        `lora_model_strength_${i}`,
      ],
      false
    );
    const strengthClipKey = findIndexedNumericKey(
      inputs,
      i,
      [
        `clip_weight_${i}`,
        `strength_clip_${i}`,
        `clip_str_${i}`,
        `lora_${i}_clip_strength`,
        `lora_clip_strength_${i}`,
      ],
      true
    );
    const switchKey = findInputKeyInsensitive(
      inputs,
      [
        `switch_${i}`,
        `enabled_${i}`,
        `on_${i}`,
        `lora_${i}_on`,
        `enable_${i}`,
        `use_lora_${i}`,
        `toggle_${i}`,
      ],
      (v) => typeof v === 'boolean' || typeof v === 'string'
    );

    const defaultStrength =
      strengthModelKey && typeof inputs[strengthModelKey] === 'number'
        ? (inputs[strengthModelKey] as number)
        : 1;
    const defaultStrengthClip =
      strengthClipKey && typeof inputs[strengthClipKey] === 'number'
        ? (inputs[strengthClipKey] as number)
        : undefined;

    let switchFormat: ComfySwitchFormat | undefined;
    let defaultEnabled: boolean;
    if (switchKey) {
      const swChoices = getSchemaChoicesForNodeInput(schemaCache, node.class_type, switchKey);
      const inferred = inferSwitchFormat(inputs[switchKey], swChoices);
      switchFormat = inferred.format;
      defaultEnabled = inferred.enabled;
    } else {
      const cleanLora = defaultLora.trim().toLowerCase();
      defaultEnabled =
        cleanLora !== '' &&
        cleanLora !== 'none' &&
        (defaultStrength !== 0 || (defaultStrengthClip !== undefined && defaultStrengthClip !== 0));
    }

    return {
      index: i,
      loraKey,
      strengthModelKey,
      strengthClipKey,
      switchKey,
      switchFormat,
      defaultEnabled,
      defaultLora,
      defaultStrength,
      defaultStrengthClip,
    };
  });

  return {
    kind: 'stack_lora',
    nodeId,
    nodeTitle,
    classType: node.class_type,
    flowOrder,
    slots,
  };
}

function detectSingleLoraNode(
  nodeId: string,
  nodeTitle: string,
  node: ComfyApiNodeLike,
  flowOrder: number,
  schemaCache?: ComfyPcWorkflowSchemaCache | null
): DetectedSingleLoraNode | null {
  const inputs = node.inputs || {};
  let loraKey = findInputKeyInsensitive(
    inputs,
    ['lora_name', 'lora', 'lora_file', 'lora_path'],
    (v) => typeof v === 'string'
  );
  if (!loraKey) {
    loraKey = Object.keys(inputs).find(
      (k) => typeof inputs[k] === 'string' && /lora.*name/i.test(k)
    );
  }
  if (!loraKey) return null;

  const strengthModelKey = findInputKeyInsensitive(
    inputs,
    [
      'strength_model',
      'lora_model_strength',
      'model_strength',
      'strength',
      'lora_strength',
      'weight',
      'lora_wt',
    ],
    (v) => typeof v === 'number'
  );
  const strengthClipKey = findInputKeyInsensitive(
    inputs,
    ['strength_clip', 'lora_clip_strength', 'clip_strength'],
    (v) => typeof v === 'number'
  );

  if (!strengthModelKey && !/lora/i.test(node.class_type)) {
    return null;
  }

  const enabledKey = findInputKeyInsensitive(
    inputs,
    ['enabled', 'switch', 'on', 'enable'],
    (v) => typeof v === 'boolean' || typeof v === 'string'
  );

  const defaultLora = String(inputs[loraKey] ?? '');
  const defaultStrength =
    strengthModelKey && typeof inputs[strengthModelKey] === 'number'
      ? (inputs[strengthModelKey] as number)
      : 1;
  const defaultStrengthClip =
    strengthClipKey && typeof inputs[strengthClipKey] === 'number'
      ? (inputs[strengthClipKey] as number)
      : undefined;

  let switchFormat: ComfySwitchFormat | undefined;
  let defaultEnabled: boolean;
  if (enabledKey) {
    const swChoices = getSchemaChoicesForNodeInput(schemaCache, node.class_type, enabledKey);
    const inferred = inferSwitchFormat(inputs[enabledKey], swChoices);
    switchFormat = inferred.format;
    defaultEnabled = inferred.enabled;
  } else {
    const isZero =
      defaultStrength === 0 && (defaultStrengthClip === undefined || defaultStrengthClip === 0);
    const cleanLora = defaultLora.trim().toLowerCase();
    defaultEnabled = !isZero && cleanLora !== 'none';
  }

  return {
    kind: 'single_lora',
    nodeId,
    nodeTitle,
    classType: node.class_type,
    flowOrder,
    loraKey,
    strengthModelKey,
    strengthClipKey,
    enabledKey,
    switchFormat,
    defaultEnabled,
    defaultLora,
    defaultStrength,
    defaultStrengthClip,
  };
}

function inferModelFieldRole(
  inputKey: string,
  classType: string,
  outputs: string[]
): ComfyModelFieldRole {
  const lowerKey = inputKey.toLowerCase();
  const lowerCls = classType.toLowerCase();
  const upperOuts = outputs.map((o) => o.toUpperCase());

  if (lowerKey.includes('ckpt') || lowerKey.includes('checkpoint')) return 'checkpoint';
  if (lowerKey.includes('vae')) return 'vae';
  if (lowerKey.includes('clip') || lowerKey.includes('t5') || lowerKey.includes('encoder')) {
    return 'clip';
  }
  if (lowerKey.includes('unet') || lowerKey.includes('diffusion')) return 'unet';

  if (upperOuts.includes('VAE') && !upperOuts.includes('MODEL') && !upperOuts.includes('CLIP')) {
    return 'vae';
  }
  if (upperOuts.includes('CLIP') && !upperOuts.includes('MODEL')) return 'clip';
  if (upperOuts.includes('MODEL') && upperOuts.includes('CLIP') && upperOuts.includes('VAE')) {
    return 'checkpoint';
  }

  if (lowerCls.includes('checkpoint')) return 'checkpoint';
  if (lowerCls.includes('vae')) return 'vae';
  if (lowerCls.includes('clip')) return 'clip';
  if (lowerCls.includes('unet') || lowerCls.includes('diffusion')) return 'unet';
  return 'model';
}

export function detectComfyWorkflowControls(
  graph: ComfyApiGraphLike,
  schemaCache?: ComfyPcWorkflowSchemaCache | null
): DetectedComfyWorkflowControls {
  const flowOrderMap = computeWorkflowFlowOrder(graph);
  const sortedNodeEntries = Object.entries(graph).sort(([idA], [idB]) => {
    const fa = flowOrderMap.get(idA) ?? 0;
    const fb = flowOrderMap.get(idB) ?? 0;
    if (fa !== fb) return fa - fb;
    return compareNodeIds(idA, idB);
  });

  const loraNodes: DetectedComfyLoraNode[] = [];
  const claimedLoraKeys = new Set<string>();
  const pureLoraNodeIds = new Set<string>();

  // 1. Detect all 3 LoRA node patterns first so LoRA fields are not duplicated in model loaders
  for (const [nodeId, node] of sortedNodeEntries) {
    if (!node || typeof node.class_type !== 'string' || !isPlainObject(node.inputs)) continue;
    const nodeTitle = node._meta?.title || node.class_type;
    const flowOrder = flowOrderMap.get(nodeId) ?? 0;

    if (isPowerLoraNode(node)) {
      const slots = extractPowerLoraSlots(node.inputs);
      loraNodes.push({
        kind: 'power_lora',
        nodeId,
        nodeTitle,
        classType: node.class_type,
        flowOrder,
        supportsAddRemove: true,
        slots,
      });
      pureLoraNodeIds.add(nodeId);
      continue;
    }

    const stackNode = detectStackLoraNode(nodeId, nodeTitle, node, flowOrder, schemaCache);
    if (stackNode) {
      loraNodes.push(stackNode);
      pureLoraNodeIds.add(nodeId);
      for (const s of stackNode.slots) {
        claimedLoraKeys.add(`${nodeId}.${s.loraKey}`);
      }
      continue;
    }

    const singleNode = detectSingleLoraNode(nodeId, nodeTitle, node, flowOrder, schemaCache);
    if (singleNode) {
      loraNodes.push(singleNode);
      if (/lora/i.test(node.class_type)) {
        pureLoraNodeIds.add(nodeId);
      }
      claimedLoraKeys.add(`${nodeId}.${singleNode.loraKey}`);
    }
  }

  // 2. Detect Model / CLIP / VAE loaders (/object_info schema first, offline heuristic fallback)
  const modelNodes: DetectedComfyModelNode[] = [];
  for (const [nodeId, node] of sortedNodeEntries) {
    if (!node || typeof node.class_type !== 'string' || !isPlainObject(node.inputs)) continue;
    const nodeTitle = node._meta?.title || node.class_type;
    const flowOrder = flowOrderMap.get(nodeId) ?? 0;
    const nodeSchema = schemaCache?.nodeSchemas?.[node.class_type];
    const outputs = nodeSchema?.outputs || [];
    const hasLoaderOutput = outputs.some((o) => MODEL_OUTPUT_LOADER_RE.test(o));

    const detectedFields: DetectedComfyModelField[] = [];
    for (const [inputKey, val] of Object.entries(node.inputs)) {
      if (isLinkArray(val) || typeof val !== 'string') continue;
      if (claimedLoraKeys.has(`${nodeId}.${inputKey}`)) continue;
      if (pureLoraNodeIds.has(nodeId) && /lora/i.test(inputKey)) continue;
      if (NON_MODEL_TEXT_KEYS.has(inputKey.toLowerCase())) continue;

      const schemaChoices = getSchemaChoicesForNodeInput(schemaCache, node.class_type, inputKey);
      const schemaHasModelExt = schemaChoices.some((c) => MODEL_FILE_EXT_RE.test(c));
      const trimmedVal = val.trim();
      const valHasModelExt = !val.includes('\n') && MODEL_FILE_EXT_RE.test(trimmedVal);
      const keyMatchesModel = MODEL_INPUT_KEY_RE.test(inputKey) && !/lora/i.test(inputKey);
      const keyMatchesOutputLoader = MODEL_OUTPUT_KEY_RE.test(inputKey) && !/lora/i.test(inputKey);

      let detectedVia: 'schema' | 'heuristic' | null = null;
      if (schemaHasModelExt) {
        detectedVia = 'schema';
      } else if (hasLoaderOutput && (valHasModelExt || keyMatchesModel || keyMatchesOutputLoader)) {
        detectedVia = 'schema';
      } else if (valHasModelExt || keyMatchesModel) {
        detectedVia = 'heuristic';
      }

      if (!detectedVia) continue;

      detectedFields.push({
        nodeId,
        inputKey,
        role: inferModelFieldRole(inputKey, node.class_type, outputs),
        defaultValue: val,
        detectedVia,
      });
    }

    if (detectedFields.length > 0) {
      detectedFields.sort((a, b) => ROLE_PRIORITY[a.role] - ROLE_PRIORITY[b.role]);
      modelNodes.push({
        nodeId,
        nodeTitle,
        classType: node.class_type,
        flowOrder,
        primaryRole: detectedFields[0].role,
        fields: detectedFields,
      });
    }
  }

  modelNodes.sort((a, b) => {
    if (a.flowOrder !== b.flowOrder) return a.flowOrder - b.flowOrder;
    if (ROLE_PRIORITY[a.primaryRole] !== ROLE_PRIORITY[b.primaryRole]) {
      return ROLE_PRIORITY[a.primaryRole] - ROLE_PRIORITY[b.primaryRole];
    }
    const titleCmp = a.nodeTitle.localeCompare(b.nodeTitle);
    return titleCmp !== 0 ? titleCmp : compareNodeIds(a.nodeId, b.nodeId);
  });

  loraNodes.sort((a, b) => {
    if (a.flowOrder !== b.flowOrder) return a.flowOrder - b.flowOrder;
    const titleCmp = a.nodeTitle.localeCompare(b.nodeTitle);
    return titleCmp !== 0 ? titleCmp : compareNodeIds(a.nodeId, b.nodeId);
  });

  return { modelNodes, loraNodes };
}

function hasAnyOverrides(overrides?: ComfyWorkflowOverrides | null): boolean {
  if (!overrides) return false;
  return Boolean(
    (overrides.modelInputs && Object.keys(overrides.modelInputs).length > 0) ||
      (overrides.powerLoras && Object.keys(overrides.powerLoras).length > 0) ||
      (overrides.singleLoras && Object.keys(overrides.singleLoras).length > 0) ||
      (overrides.stackLoras && Object.keys(overrides.stackLoras).length > 0)
  );
}

function writeSwitchValue(
  inputs: Record<string, unknown>,
  key: string,
  enabled: boolean,
  format?: ComfySwitchFormat
): void {
  if (format?.type === 'string') {
    inputs[key] = enabled ? format.onValue : format.offValue;
    return;
  }
  if (typeof inputs[key] === 'string') {
    const inferred = inferSwitchFormat(inputs[key]);
    if (inferred.format.type === 'string') {
      inputs[key] = enabled ? inferred.format.onValue : inferred.format.offValue;
      return;
    }
  }
  inputs[key] = enabled;
}

/**
 * Non-destructively clones `graph` and applies user overrides to detected Model/CLIP/VAE and LoRA nodes.
 * Never clamps strength values. Unrecognized nodes and non-overridden inputs pass through untouched.
 */
export function applyComfyWorkflowOverridesToGraph<T extends ComfyApiGraphLike>(
  graph: T,
  overrides?: ComfyWorkflowOverrides | null,
  schemaCache?: ComfyPcWorkflowSchemaCache | null
): T {
  const cloned = JSON.parse(JSON.stringify(graph)) as T;
  if (!hasAnyOverrides(overrides)) return cloned;

  const detected = detectComfyWorkflowControls(cloned, schemaCache);
  const modelNodeMap = new Map(detected.modelNodes.map((n) => [n.nodeId, n]));
  const loraNodeMap = new Map(detected.loraNodes.map((n) => [n.nodeId, n]));

  // 1. Model / CLIP / VAE loader overrides
  if (overrides?.modelInputs) {
    for (const [nodeId, fieldOverrides] of Object.entries(overrides.modelInputs)) {
      const node = cloned[nodeId];
      const detectedModel = modelNodeMap.get(nodeId);
      if (!node?.inputs || !detectedModel || !isPlainObject(fieldOverrides)) continue;
      const allowedKeys = new Set(detectedModel.fields.map((f) => f.inputKey));
      for (const [inputKey, value] of Object.entries(fieldOverrides)) {
        if (!allowedKeys.has(inputKey)) continue;
        if (typeof value !== 'string') continue;
        if (!(inputKey in node.inputs) || isLinkArray(node.inputs[inputKey])) continue;
        node.inputs[inputKey] = value;
      }
    }
  }

  // 2. Pattern (A): Dynamic object-slot LoRA nodes (Power Lora Loader (rgthree) etc.)
  if (overrides?.powerLoras) {
    for (const [nodeId, slotOverrides] of Object.entries(overrides.powerLoras)) {
      const node = cloned[nodeId];
      const detectedLora = loraNodeMap.get(nodeId);
      if (!node?.inputs || detectedLora?.kind !== 'power_lora' || !Array.isArray(slotOverrides)) {
        continue;
      }
      // Remove only existing LoRA slot objects; preserve header widget, add button, model link, etc.
      for (const [key, val] of Object.entries(node.inputs)) {
        if (isPowerLoraSlotObject(val) || (/^lora_\d+$/i.test(key) && isPlainObject(val))) {
          delete node.inputs[key];
        }
      }
      let nextIdx = 1;
      for (const slot of slotOverrides) {
        if (!slot || typeof slot.lora !== 'string' || slot.lora.trim().length === 0) continue;
        const parsedStrength = Number(slot.strength);
        const strength = Number.isFinite(parsedStrength) ? parsedStrength : 1;
        const parsedTwo =
          slot.strengthTwo !== undefined && slot.strengthTwo !== null
            ? Number(slot.strengthTwo)
            : NaN;
        const entry: Record<string, unknown> = {
          on: Boolean(slot.on),
          lora: slot.lora,
          strength,
          ...(Number.isFinite(parsedTwo) ? { strengthTwo: parsedTwo } : {}),
        };
        node.inputs[`lora_${nextIdx++}`] = entry;
      }
    }
  }

  // 3. Pattern (B): Standard single LoRA nodes
  if (overrides?.singleLoras) {
    for (const [nodeId, singleOv] of Object.entries(overrides.singleLoras)) {
      const node = cloned[nodeId];
      const detectedLora = loraNodeMap.get(nodeId);
      if (!node?.inputs || detectedLora?.kind !== 'single_lora' || !singleOv) continue;

      if (typeof singleOv.lora === 'string' && singleOv.lora.length > 0 && !isLinkArray(node.inputs[detectedLora.loraKey])) {
        node.inputs[detectedLora.loraKey] = singleOv.lora;
      }

      if (singleOv.enabled) {
        if (detectedLora.enabledKey && !isLinkArray(node.inputs[detectedLora.enabledKey])) {
          writeSwitchValue(node.inputs, detectedLora.enabledKey, true, detectedLora.switchFormat);
        }
        if (
          detectedLora.strengthModelKey &&
          !isLinkArray(node.inputs[detectedLora.strengthModelKey]) &&
          Number.isFinite(Number(singleOv.strength))
        ) {
          node.inputs[detectedLora.strengthModelKey] = Number(singleOv.strength);
        }
        if (
          detectedLora.strengthClipKey &&
          !isLinkArray(node.inputs[detectedLora.strengthClipKey]) &&
          singleOv.strengthClip !== undefined &&
          Number.isFinite(Number(singleOv.strengthClip))
        ) {
          node.inputs[detectedLora.strengthClipKey] = Number(singleOv.strengthClip);
        }
      } else {
        if (detectedLora.enabledKey && !isLinkArray(node.inputs[detectedLora.enabledKey])) {
          writeSwitchValue(node.inputs, detectedLora.enabledKey, false, detectedLora.switchFormat);
        }
        if (detectedLora.strengthModelKey && !isLinkArray(node.inputs[detectedLora.strengthModelKey])) {
          node.inputs[detectedLora.strengthModelKey] = 0;
        }
        if (detectedLora.strengthClipKey && !isLinkArray(node.inputs[detectedLora.strengthClipKey])) {
          node.inputs[detectedLora.strengthClipKey] = 0;
        }
      }
    }
  }

  // 4. Pattern (C): Multi-slot stack LoRA nodes
  if (overrides?.stackLoras) {
    for (const [nodeId, slotMap] of Object.entries(overrides.stackLoras)) {
      const node = cloned[nodeId];
      const detectedLora = loraNodeMap.get(nodeId);
      if (!node?.inputs || detectedLora?.kind !== 'stack_lora' || !isPlainObject(slotMap)) {
        continue;
      }
      const slotMetaByIndex = new Map(detectedLora.slots.map((s) => [s.index, s]));
      for (const [rawIdx, slotOv] of Object.entries(slotMap)) {
        const slotIdx = Number(rawIdx);
        const slotMeta = slotMetaByIndex.get(slotIdx);
        if (!slotMeta || !slotOv) continue;

        if (typeof slotOv.lora === 'string' && !isLinkArray(node.inputs[slotMeta.loraKey])) {
          node.inputs[slotMeta.loraKey] = slotOv.lora;
        }

        if (slotMeta.switchKey && !isLinkArray(node.inputs[slotMeta.switchKey])) {
          writeSwitchValue(node.inputs, slotMeta.switchKey, Boolean(slotOv.enabled), slotMeta.switchFormat);
        }

        if (slotOv.enabled) {
          if (
            slotMeta.strengthModelKey &&
            !isLinkArray(node.inputs[slotMeta.strengthModelKey]) &&
            Number.isFinite(Number(slotOv.strength))
          ) {
            node.inputs[slotMeta.strengthModelKey] = Number(slotOv.strength);
          }
          if (
            slotMeta.strengthClipKey &&
            !isLinkArray(node.inputs[slotMeta.strengthClipKey]) &&
            slotOv.strengthClip !== undefined &&
            Number.isFinite(Number(slotOv.strengthClip))
          ) {
            node.inputs[slotMeta.strengthClipKey] = Number(slotOv.strengthClip);
          }
        } else {
          // If stack slot has no dedicated switch or even with switch, ensure 0 when no switch exists
          if (!slotMeta.switchKey) {
            if (slotMeta.strengthModelKey && !isLinkArray(node.inputs[slotMeta.strengthModelKey])) {
              node.inputs[slotMeta.strengthModelKey] = 0;
            }
            if (slotMeta.strengthClipKey && !isLinkArray(node.inputs[slotMeta.strengthClipKey])) {
              node.inputs[slotMeta.strengthClipKey] = 0;
            }
          } else {
            // Preserve user's numeric strength value in stack node when switch handles OFF,
            // while still applying the updated strength value if user edited it
            if (
              slotMeta.strengthModelKey &&
              !isLinkArray(node.inputs[slotMeta.strengthModelKey]) &&
              Number.isFinite(Number(slotOv.strength))
            ) {
              node.inputs[slotMeta.strengthModelKey] = Number(slotOv.strength);
            }
            if (
              slotMeta.strengthClipKey &&
              !isLinkArray(node.inputs[slotMeta.strengthClipKey]) &&
              slotOv.strengthClip !== undefined &&
              Number.isFinite(Number(slotOv.strengthClip))
            ) {
              node.inputs[slotMeta.strengthClipKey] = Number(slotOv.strengthClip);
            }
          }
        }
      }
    }
  }

  return cloned;
}

function normalizeAssetPathSlash(raw: string): string {
  return raw.replace(/\\/g, '/').trim().toLowerCase();
}

function normalizeAssetBasename(raw: string): string {
  const slash = normalizeAssetPathSlash(raw);
  return slash.split('/').pop() || slash;
}

function stripAssetExtension(raw: string): string {
  return raw.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf|sft)$/i, '');
}

/**
 * Matches a requested model/LoRA filename against a list of PC ComfyUI candidates
 * (exact -> slash-insensitive -> basename -> extensionless stem), returning the verbatim PC string.
 */
export function matchComfyAssetInCache(
  requestedName: string,
  candidates: string[]
): string | null {
  const clean = (requestedName || '').trim();
  if (!clean || candidates.length === 0) return null;

  if (candidates.includes(clean)) return clean;

  const targetSlash = normalizeAssetPathSlash(clean);
  for (const cand of candidates) {
    if (normalizeAssetPathSlash(cand) === targetSlash) return cand;
  }

  const targetBase = normalizeAssetBasename(clean);
  for (const cand of candidates) {
    if (normalizeAssetBasename(cand) === targetBase) return cand;
  }

  const targetStem = stripAssetExtension(targetBase);
  if (targetStem) {
    for (const cand of candidates) {
      if (stripAssetExtension(normalizeAssetBasename(cand)) === targetStem) {
        return cand;
      }
    }
  }

  return null;
}

export interface ComfyDynamicOverrideSpec {
  models?: Array<{ role: ComfyModelFieldRole; name: string }>;
  loras?: Array<{
    name: string;
    strength: number;
    strengthClip?: number;
    enabled: boolean;
  }>;
}

/**
 * Builds non-destructive `ComfyWorkflowOverrides` from an extracted/edited model+LoRA spec
 * mapped onto the target ComfyUI API graph's detected Model/CLIP/VAE and LoRA nodes.
 */
export function buildComfyOverridesFromExtractedSpec(
  graph: ComfyApiGraphLike,
  schemaCache: ComfyPcWorkflowSchemaCache | null | undefined,
  spec: ComfyDynamicOverrideSpec,
  baseOverrides?: ComfyWorkflowOverrides | null
): ComfyWorkflowOverrides | undefined {
  const detected = detectComfyWorkflowControls(graph, schemaCache);
  const nextModelInputs: Record<string, Record<string, string>> = {};
  if (baseOverrides?.modelInputs) {
    for (const [nodeId, fields] of Object.entries(baseOverrides.modelInputs)) {
      nextModelInputs[nodeId] = { ...fields };
    }
  }

  const requestedModels = (spec.models || []).filter((m) => m.name && m.name.trim());
  if (requestedModels.length > 0 && detected.modelNodes.length > 0) {
    const resolveForField = (
      field: DetectedComfyModelField & { classType: string },
      requested: string
    ) => {
      const choices = getCandidateChoicesForModelField(field, schemaCache);
      return (choices.length > 0 ? matchComfyAssetInCache(requested, choices) : null) || requested;
    };

    // Match each detected model field by exact role first, or checkpoint <-> unet <-> model fallback
    for (const mNode of detected.modelNodes) {
      for (const field of mNode.fields) {
        const directMatch = requestedModels.find((rm) => rm.role === field.role);
        const primaryFallback =
          field.role === 'checkpoint' || field.role === 'unet' || field.role === 'model'
            ? requestedModels.find(
                (rm) => rm.role === 'checkpoint' || rm.role === 'unet' || rm.role === 'model'
              )
            : undefined;
        const chosen = directMatch || primaryFallback;
        if (!chosen) continue;
        const resolved = resolveForField(
          { ...field, classType: mNode.classType },
          chosen.name.trim()
        );
        if (!nextModelInputs[mNode.nodeId]) nextModelInputs[mNode.nodeId] = {};
        nextModelInputs[mNode.nodeId][field.inputKey] = resolved;
      }
    }
  }

  const nextPowerLoras: Record<string, ComfyPowerLoraSlotOverride[]> = {
    ...(baseOverrides?.powerLoras || {}),
  };
  const nextSingleLoras: Record<string, ComfySingleLoraOverride> = {
    ...(baseOverrides?.singleLoras || {}),
  };
  const nextStackLoras: Record<string, Record<number, ComfyStackLoraSlotOverride>> = {
    ...(baseOverrides?.stackLoras || {}),
  };

  if (spec.loras !== undefined && detected.loraNodes.length > 0) {
    const enabledLoras = spec.loras.filter(
      (l) => l.enabled && l.name && l.name.trim() && l.name.trim().toLowerCase() !== 'none'
    );

    const resolveLoraName = (node: DetectedComfyLoraNode, rawName: string, slotKey?: string) => {
      const choices = getCandidateLoraChoices(node, schemaCache, slotKey);
      return (choices.length > 0 ? matchComfyAssetInCache(rawName, choices) : null) || rawName;
    };

    const powerNode = detected.loraNodes.find((n) => n.kind === 'power_lora');
    if (powerNode && powerNode.kind === 'power_lora') {
      nextPowerLoras[powerNode.nodeId] = enabledLoras.map((l, idx) => ({
        id: `ext-${idx}`,
        on: true,
        lora: resolveLoraName(powerNode, l.name.trim()),
        strength: Number.isFinite(l.strength) ? l.strength : 1,
        ...(l.strengthClip !== undefined && Number.isFinite(l.strengthClip)
          ? { strengthTwo: l.strengthClip }
          : {}),
      }));
    } else {
      let cursor = 0;
      for (const node of detected.loraNodes) {
        if (node.kind === 'stack_lora') {
          const slotMap: Record<number, ComfyStackLoraSlotOverride> = {};
          for (const slot of node.slots) {
            const item = enabledLoras[cursor++];
            if (item) {
              slotMap[slot.index] = {
                index: slot.index,
                enabled: true,
                lora: resolveLoraName(node, item.name.trim(), slot.loraKey),
                strength: Number.isFinite(item.strength) ? item.strength : 1,
                ...(item.strengthClip !== undefined && Number.isFinite(item.strengthClip)
                  ? { strengthClip: item.strengthClip }
                  : {}),
              };
            } else {
              slotMap[slot.index] = {
                index: slot.index,
                enabled: false,
                lora: slot.defaultLora || 'None',
                strength: 0,
              };
            }
          }
          nextStackLoras[node.nodeId] = slotMap;
        } else if (node.kind === 'single_lora') {
          const item = enabledLoras[cursor++];
          if (item) {
            nextSingleLoras[node.nodeId] = {
              enabled: true,
              lora: resolveLoraName(node, item.name.trim(), node.loraKey),
              strength: Number.isFinite(item.strength) ? item.strength : 1,
              ...(item.strengthClip !== undefined && Number.isFinite(item.strengthClip)
                ? { strengthClip: item.strengthClip }
                : {}),
            };
          } else {
            nextSingleLoras[node.nodeId] = {
              enabled: false,
              lora: node.defaultLora || 'None',
              strength: 0,
            };
          }
        }
      }
    }
  }

  const out: ComfyWorkflowOverrides = {
    ...(Object.keys(nextModelInputs).length > 0 ? { modelInputs: nextModelInputs } : {}),
    ...(Object.keys(nextPowerLoras).length > 0 ? { powerLoras: nextPowerLoras } : {}),
    ...(Object.keys(nextSingleLoras).length > 0 ? { singleLoras: nextSingleLoras } : {}),
    ...(Object.keys(nextStackLoras).length > 0 ? { stackLoras: nextStackLoras } : {}),
  };

  return Object.keys(out).length > 0 ? out : undefined;
}

export type {
  ComfyPowerLoraSlotOverride,
  ComfySingleLoraOverride,
  ComfyStackLoraSlotOverride,
  ComfyWorkflowOverrides,
};
