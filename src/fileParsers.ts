import { getImageHubAdapters } from './adapters';
export const boundedUnzipBytes = (...a: any[]) => getImageHubAdapters().codecs.boundedUnzipBytes(...a);
