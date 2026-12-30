import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  configureImageHubAdapters,
  createSdModelConfig,
  generateStudioImage,
  invalidateNativeSdReadyCache,
} from '../dist/index.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const nativeBridgeSrc = readFileSync(path.join(here, '..', 'src', 'nativeBridge.ts'), 'utf8').replace(/\r\n/g, '\n');

const PNG_1X1_B64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a8b8AAAAASUVORK5CYII=';

describe('Batch 16: startSdServer cfgScale forwarding', () => {
  it('declares optional cfgScale on StartSdServerParams', () => {
    assert.match(nativeBridgeSrc, /export interface StartSdServerParams\s*\{[\s\S]*?cfgScale\?:\s*number;/);
  });

  it('forwards effective cfgScale (1, 4.5, and per-model bound cfgScale) to KoraOnDevice.startSdServer', async () => {
    const startCalls = [];

    const server = http.createServer((req, res) => {
      if (req.url === '/sdcpp/v1/capabilities') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ upscalers: [], loras: [] }));
        return;
      }
      if (req.url === '/sdcpp/v1/img_gen') {
        req.resume();
        req.on('end', () => {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ id: 'job-cfg', poll_url: '/sdcpp/v1/jobs/job-cfg' }));
        });
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = server.address().port;
    const rootBase = `http://127.0.0.1:${port}`;

    try {
      configureImageHubAdapters({
        native: {
          isNativeAndroidApp: () => true,
          getLocalSdAuthToken: () => 'sd-tok',
          setLocalSdAuthToken: () => {},
          KoraOnDevice: {
            async startSdServer(params) {
              startCalls.push(params);
              return {
                ok: true,
                reused: false,
                baseUrl: rootBase,
                port,
                localApiToken: 'sd-tok',
                backend: 'Hexagon NPU',
                availRamMb: 6144,
                totalRamMb: 12288,
              };
            },
            async getSdServerStatus() {
              return {
                running: true,
                exitCode: -1,
                crashReason: '',
                port,
                baseUrl: rootBase,
                backend: 'Hexagon NPU',
                modelName: 'qwen-image-turbo',
                loadedComponents: '',
                stage: 'idle',
                timingCycleId: startCalls.length,
                timingCycleDone: true,
                timingSummary: 'TE 0.2s · DiT 1.0s · VAE 0.3s',
                lastLog: '',
                logTail: '',
              };
            },
            async pollSdJob() {
              return {
                httpStatus: 200,
                status: 'completed',
                nativeDiag: {
                  running: true,
                  backend: 'Hexagon NPU',
                  timingCycleId: startCalls.length,
                  timingCycleDone: true,
                },
                result: {
                  output_format: 'png',
                  images: [{ index: 0, b64_json: PNG_1X1_B64 }],
                },
              };
            },
            async stopSdServer() {
              return { ok: true };
            },
            async listSdVaultFiles() {
              return { files: [] };
            },
            async inspectVaultStorage() {
              return { llmFiles: [] };
            },
          },
        },
        http: {
          isLocalOrLanUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')),
          isLoopbackHttpUrl: (u) => /^http:\/\/127\.0\.0\.1:/i.test(String(u || '')),
          isPrivateOrLocalCleartextAllowed: () => true,
        },
        ai: {
          dedicateResourcesForLocalImageGeneration: async () => {},
          hasActiveLocalImageSlot: () => true,
        },
      });

      const model = createSdModelConfig({
        id: 'model-turbo',
        name: 'Qwen Image Turbo',
        kind: 'dit',
        diffusionModelPath: 'qwen_image_turbo.gguf',
        vaePath: 'qwen_image_vae.safetensors',
        llmPath: 'qwen2.5_vl_7b_q4.gguf',
      });

      const baseSettings = {
        imageBackend: 'sd',
        sdBaseUrl: rootBase,
        sdModelName: 'qwen_image_turbo.gguf',
        imgWidth: 512,
        imgHeight: 512,
        imgSteps: 8,
        imgCfgScale: 1,
        imgSampler: 'euler',
        imgScheduler: 'simple',
        imgSeed: 42,
        imgPromptPrefix: '',
        imgNegativePrompt: '',
        sdStudio: {
          models: [model],
          selectedModelId: model.id,
        },
      };

      // Case 1: cfgScale = 1 (distilled / turbo DiT)
      invalidateNativeSdReadyCache();
      await generateStudioImage(baseSettings, { prompt: 'hello landscape' });
      assert.equal(startCalls.length, 1);
      assert.equal(startCalls[0].cfgScale, 1);

      // Case 2: cfgScale = 4.5 (explicit settings override)
      invalidateNativeSdReadyCache();
      await generateStudioImage({ ...baseSettings, imgCfgScale: 4.5 }, { prompt: 'portrait' });
      assert.equal(startCalls.length, 2);
      assert.equal(startCalls[1].cfgScale, 4.5);

      // Case 3: per-model bound cfgScale = 1 takes precedence over stale top-level imgCfgScale = 7
      invalidateNativeSdReadyCache();
      await generateStudioImage(
        {
          ...baseSettings,
          imgCfgScale: 7,
          sdStudio: {
            models: [model],
            selectedModelId: model.id,
            sdPerModelSettings: {
              [model.id]: {
                cfgScale: 1,
                steps: 8,
              },
            },
          },
        },
        { prompt: 'bound turbo' }
      );
      assert.equal(startCalls.length, 3);
      assert.equal(startCalls[2].cfgScale, 1);

      // Case 4: invalid NaN imgCfgScale omits cfgScale (undefined)
      invalidateNativeSdReadyCache();
      await generateStudioImage({ ...baseSettings, imgCfgScale: Number.NaN }, { prompt: 'invalid cfg' });
      assert.equal(startCalls.length, 4);
      assert.equal(startCalls[3].cfgScale, undefined);
    } finally {
      invalidateNativeSdReadyCache();
      server.close();
    }
  });
});
