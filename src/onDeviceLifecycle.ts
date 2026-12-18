import { getImageHubAdapters } from './adapters';
export const dedicateResourcesForLocalImageGeneration = (opts?: { onStatus?: (phase: string) => void; signal?: AbortSignal }) => getImageHubAdapters().ai.dedicateResourcesForLocalImageGeneration(opts);
export const hasActiveLocalImageSlot = (...a: any[]) => getImageHubAdapters().ai.hasActiveLocalImageSlot(...a);
export const runWithImageBackendLifecycle = (...a: any[]) => getImageHubAdapters().ai.runWithImageBackendLifecycle(...a);
export const runWithLocalLlmLifecycle = (...a: any[]) => getImageHubAdapters().ai.runWithLocalLlmLifecycle(...a);
export const isImageDiffusionGgufFile = (...a: any[]) => getImageHubAdapters().ai.isImageDiffusionGgufFile(...a);
export const isMmprojModelFile = (...a: any[]) => getImageHubAdapters().ai.isMmprojModelFile(...a);
export const getActiveAiCoreRuntimeInfo = (...a: any[]) => getImageHubAdapters().ai.getActiveAiCoreRuntimeInfo(...a);
export const resolveMmprojPathForModel = (...a: any[]) => getImageHubAdapters().ai.resolveMmprojPathForModel(...a);
