import type { KoraOnDevicePlugin } from './nativeBridge';

export interface ImageHubAdapters {
  native: {
    isNativeAndroidApp: () => boolean;
    KoraOnDevice: any;
    getLocalSdAuthToken: () => string;
    setLocalSdAuthToken: (token?: string, port?: number) => void;
    convertFileSrc?: (path: string) => string;
    capacitorHttpRequest?: (opts: any) => Promise<any>;
  };
  http: {
    buildHttpFallbackUrl: (...a: any[]) => any;
    buildHttpsUpgradeUrl: (...a: any[]) => any;
    deriveChatCompletionsUrl: (...a: any[]) => any;
    deriveModelsUrl: (...a: any[]) => any;
    getNativeWebViewFetch: (...a: any[]) => any;
    getWebProxyAuthHeaders: (...a: any[]) => any;
    isLocalOrLanUrl: (...a: any[]) => any;
    isLoopbackHttpUrl: (...a: any[]) => any;
    isPlainHttpNetworkFailure: (...a: any[]) => any;
    isPlainHttpToHttpsPortResponse: (...a: any[]) => any;
    isPrivateOrLocalCleartextAllowed: (...a: any[]) => any;
    isTlsProtocolMismatchError: (...a: any[]) => any;
    normalizeUrl: (...a: any[]) => any;
    parseExtraHeadersJson: (...a: any[]) => any;
    recordHttpFallbackForOrigin: (...a: any[]) => any;
    recordHttpsUpgradeForOrigin: (...a: any[]) => any;
    resolveEffectiveHttpUrl: (...a: any[]) => any;
    sanitizeBearerToken: (...a: any[]) => any;
  };
  ai: {
    sendLocalLlmChat: (...a: any[]) => any;
    sendVisionLlmPrompt: (...a: any[]) => any;
    dedicateResourcesForLocalImageGeneration: (opts?: { onStatus?: (phase: string) => void; signal?: AbortSignal }) => Promise<any>;
    hasActiveLocalImageSlot: (...a: any[]) => any;
    runWithImageBackendLifecycle: (...a: any[]) => any;
    runWithLocalLlmLifecycle: (...a: any[]) => any;
    isImageDiffusionGgufFile: (...a: any[]) => any;
    isMmprojModelFile: (...a: any[]) => any;
    getActiveAiCoreRuntimeInfo: (...a: any[]) => any;
    resolveMmprojPathForModel: (...a: any[]) => any;
  };
  codecs: {
    boundedUnzipBytes: (...a: any[]) => any;
  };
}

let currentAdapters: ImageHubAdapters = {
  native: {
    isNativeAndroidApp: () => false,
    KoraOnDevice: new Proxy({}, {
      get(_t, prop) {
        return async () => { throw new Error('KoraOnDevice.' + String(prop) + ' adapter not configured'); };
      },
    }),
    getLocalSdAuthToken: () => '',
    setLocalSdAuthToken: () => {},
  },
  http: {
    buildHttpFallbackUrl: (u: string) => u,
    buildHttpsUpgradeUrl: (u: string) => u,
    deriveChatCompletionsUrl: (u: string) => u,
    deriveModelsUrl: (u: string) => u,
    getNativeWebViewFetch: () => fetch.bind(globalThis),
    getWebProxyAuthHeaders: () => ({}),
    isLocalOrLanUrl: () => false,
    isLoopbackHttpUrl: () => false,
    isPlainHttpNetworkFailure: () => false,
    isPlainHttpToHttpsPortResponse: () => false,
    isPrivateOrLocalCleartextAllowed: () => true,
    isTlsProtocolMismatchError: () => false,
    normalizeUrl: (u: string) => (u || '').trim().replace(/\/+$/, ''),
    parseExtraHeadersJson: () => ({}),
    recordHttpFallbackForOrigin: () => {},
    recordHttpsUpgradeForOrigin: () => {},
    resolveEffectiveHttpUrl: (u: string) => u,
    sanitizeBearerToken: (t: string) => (t || '').trim(),
  },
  ai: {
    sendLocalLlmChat: async () => { throw new Error('sendLocalLlmChat adapter not configured'); },
    sendVisionLlmPrompt: async () => { throw new Error('sendVisionLlmPrompt adapter not configured'); },
    dedicateResourcesForLocalImageGeneration: async () => {},
    hasActiveLocalImageSlot: () => false,
    runWithImageBackendLifecycle: async (_s: any, _m: any, fn: any) => fn(),
    runWithLocalLlmLifecycle: async (_s: any, _m: any, _p: any, fn: any) => fn(),
    isImageDiffusionGgufFile: () => false,
    isMmprojModelFile: () => false,
    getActiveAiCoreRuntimeInfo: () => null,
    resolveMmprojPathForModel: () => undefined,
  },
  codecs: {
    boundedUnzipBytes: () => { throw new Error('boundedUnzipBytes adapter not configured'); },
  },
};

export function configureImageHubAdapters(partial: {
  native?: Partial<ImageHubAdapters['native']>;
  http?: Partial<ImageHubAdapters['http']>;
  ai?: Partial<ImageHubAdapters['ai']>;
  codecs?: Partial<ImageHubAdapters['codecs']>;
}): void {
  currentAdapters = {
    native: { ...currentAdapters.native, ...(partial.native || {}) },
    http: { ...currentAdapters.http, ...(partial.http || {}) },
    ai: { ...currentAdapters.ai, ...(partial.ai || {}) },
    codecs: { ...currentAdapters.codecs, ...(partial.codecs || {}) },
  };
}

export function getImageHubAdapters(): ImageHubAdapters {
  return currentAdapters;
}

/** Adapter-injected KoraOnDevice bridge accessor (avoids bundling a duplicate nativeBridge runtime). */
export const imageHubNativeBridge = {
  KoraOnDevice: new Proxy({} as KoraOnDevicePlugin, {
    get(_target, prop) {
      const impl = currentAdapters.native.KoraOnDevice;
      const value = impl?.[prop as keyof typeof impl];
      return typeof value === 'function' ? value.bind(impl) : value;
    },
  }),
  isNativeAndroidApp: (): boolean => currentAdapters.native.isNativeAndroidApp(),
  getLocalSdAuthToken: (): string => currentAdapters.native.getLocalSdAuthToken(),
  setLocalSdAuthToken: (token?: string, port?: number): void =>
    currentAdapters.native.setLocalSdAuthToken(token, port),
};
