import * as ort from 'onnxruntime-web/webgpu';
import type {
  CropRegion,
  EngineError,
  TileRect,
} from '../types/upscaler';

export const ORT_VERSION = '1.31.1';
export const SCALE_FACTOR = 4;
export const MODEL_INPUT_NAME = 'input';
export const MODEL_OUTPUT_NAME = 'output';

// Explicitly pin WASM/JSEP worker assets to the matching jsDelivr CDN dist folder
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
ort.env.wasm.numThreads =
  typeof self !== 'undefined' && self.crossOriginIsolated
    ? Math.min(navigator.hardwareConcurrency || 4, 4)
    : 1;
// Silence benign C++ EP assignment warnings (e.g. shape ops assigned to CPU) emitted to stderr
ort.env.logLevel = 'error';

export interface WebGpuCapability {
  supported: boolean;
  reason?: string;
}

export async function detectWebGpuSupport(): Promise<WebGpuCapability> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    return { supported: false, reason: 'navigator.gpu is unavailable in this browser.' };
  }

  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown | null> } }).gpu;
    if (!gpu) {
      return { supported: false, reason: 'WebGPU interface unavailable.' };
    }
    const adapter = await gpu.requestAdapter();
    if (!adapter) {
      return { supported: false, reason: 'No compatible WebGPU hardware adapter found.' };
    }
    return { supported: true };
  } catch (err) {
    return {
      supported: false,
      reason: err instanceof Error ? err.message : 'WebGPU adapter initialization failed.',
    };
  }
}

export interface SessionInitResult {
  session: ort.InferenceSession;
}

export async function createUpscalerSession(
  modelBytes: Uint8Array
): Promise<SessionInitResult> {
  const capability = await detectWebGpuSupport();
  if (!capability.supported) {
    throw new Error(
      capability.reason ?? 'WebGPU is not available in this browser.'
    );
  }

  // CRITICAL: preferredLayout: 'NCHW' is mandatory for 4x-nomos2-hq-atd-fp32.onnx
  // to avoid severe WebGPU convolution layout corruption.
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: [
      {
        name: 'webgpu',
        preferredLayout: 'NCHW',
      },
    ],
    logSeverityLevel: 3,
  });

  return { session };
}

export function buildTilePlan(
  regionWidth: number,
  regionHeight: number,
  tileSize: number,
  overlap: number
): TileRect[] {
  if (regionWidth <= tileSize && regionHeight <= tileSize) {
    return [
      {
        index: 0,
        row: 0,
        col: 0,
        coreX: 0,
        coreY: 0,
        coreW: regionWidth,
        coreH: regionHeight,
        padX: 0,
        padY: 0,
        padW: regionWidth,
        padH: regionHeight,
        cropLeft: 0,
        cropTop: 0,
        status: 'pending',
      },
    ];
  }

  const tiles: TileRect[] = [];
  const cols = Math.max(1, Math.ceil(regionWidth / tileSize));
  const rows = Math.max(1, Math.ceil(regionHeight / tileSize));

  let index = 0;
  for (let row = 0; row < rows; row++) {
    const coreY = row * tileSize;
    const coreH = Math.min(tileSize, regionHeight - coreY);

    for (let col = 0; col < cols; col++) {
      const coreX = col * tileSize;
      const coreW = Math.min(tileSize, regionWidth - coreX);

      const padX = Math.max(0, coreX - overlap);
      const padY = Math.max(0, coreY - overlap);
      const padRight = Math.min(regionWidth, coreX + coreW + overlap);
      const padBottom = Math.min(regionHeight, coreY + coreH + overlap);

      tiles.push({
        index,
        row,
        col,
        coreX,
        coreY,
        coreW,
        coreH,
        padX,
        padY,
        padW: padRight - padX,
        padH: padBottom - padY,
        cropLeft: coreX - padX,
        cropTop: coreY - padY,
        status: 'pending',
      });
      index += 1;
    }
  }

  return tiles;
}

/**
 * Converts RGBA ImageData to planar RGB float32 normalized to [0, 1] with shape [1, 3, height, width].
 */
export function imageDataToPlanarFloat32(imageData: ImageData): Float32Array {
  const { data, width, height } = imageData;
  const pixelCount = width * height;
  const planar = new Float32Array(3 * pixelCount);
  const inv255 = 1 / 255;

  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;

  for (let i = 0; i < pixelCount; i++) {
    const rgbaIdx = i * 4;
    planar[i] = data[rgbaIdx] * inv255;
    planar[gOffset + i] = data[rgbaIdx + 1] * inv255;
    planar[bOffset + i] = data[rgbaIdx + 2] * inv255;
  }

  return planar;
}

/**
 * Crops the exact interior core region from a planar RGB [1, 3, outH, outW] float32 tensor,
 * safely clamping RGB to [0, 255] and setting alpha to 255.
 */
export function planarFloat32ToCroppedImageData(
  planar: Float32Array,
  outW: number,
  outH: number,
  cropX: number,
  cropY: number,
  cropW: number,
  cropH: number
): ImageData {
  const planeSize = outW * outH;
  const gOffset = planeSize;
  const bOffset = planeSize * 2;

  const rgba = new Uint8ClampedArray(cropW * cropH * 4);

  let dstIdx = 0;
  for (let y = 0; y < cropH; y++) {
    const srcRowStart = (cropY + y) * outW + cropX;
    for (let x = 0; x < cropW; x++) {
      const srcIdx = srcRowStart + x;

      const rRaw = planar[srcIdx];
      const gRaw = planar[gOffset + srcIdx];
      const bRaw = planar[bOffset + srcIdx];

      const r = Number.isFinite(rRaw) ? Math.max(0, Math.min(255, Math.round(rRaw * 255))) : 0;
      const g = Number.isFinite(gRaw) ? Math.max(0, Math.min(255, Math.round(gRaw * 255))) : 0;
      const b = Number.isFinite(bRaw) ? Math.max(0, Math.min(255, Math.round(bRaw * 255))) : 0;

      rgba[dstIdx] = r;
      rgba[dstIdx + 1] = g;
      rgba[dstIdx + 2] = b;
      rgba[dstIdx + 3] = 255;
      dstIdx += 4;
    }
  }

  return new ImageData(rgba, cropW, cropH);
}

export function classifyEngineError(err: unknown): EngineError {
  const rawMessage = err instanceof Error ? err.message : String(err);
  const lower = rawMessage.toLowerCase();

  if (
    lower.includes('device') && (lower.includes('lost') || lower.includes('destroyed') || lower.includes('gpu'))
  ) {
    return {
      code: 'device-lost',
      title: 'WebGPU device lost',
      message:
        'The GPU driver reset or timed out during tile execution. Lower the tile size to 128 px and try again.',
      suggestLowerTile: true,
    };
  }

  if (
    lower.includes('oom') ||
    lower.includes('out of memory') ||
    lower.includes('allocation') ||
    lower.includes('buffer') ||
    lower.includes('memory')
  ) {
    return {
      code: 'oom',
      title: 'Insufficient GPU memory',
      message:
        'Tile allocation exceeded available GPU VRAM. Try reducing tile size to 128 px.',
      suggestLowerTile: true,
    };
  }

  return {
    code: 'inference',
    title: 'WebGPU inference error',
    message: rawMessage || 'Unexpected error during WebGPU ONNX model execution.',
    suggestLowerTile: true,
  };
}

function yieldToMainThread(): Promise<void> {
  return new Promise((resolve) => {
    requestAnimationFrame(() => {
      setTimeout(resolve, 0);
    });
  });
}

export interface RunTiledUpscaleParams {
  session: ort.InferenceSession;
  sourceCanvas: HTMLCanvasElement;
  region: CropRegion;
  tileSize: number;
  overlap: number;
  outputCanvas: HTMLCanvasElement;
  signal: AbortSignal;
  onPlanReady?: (tiles: TileRect[]) => void;
  onTileStart?: (tile: TileRect) => void;
  onTileInferenceStart?: (tile: TileRect) => void;
  onTileComplete?: (tile: TileRect, tileDurationMs: number, completedCount: number, totalCount: number) => void;
}

export interface RunTiledUpscaleResult {
  cancelled: boolean;
  completedTiles: number;
  totalTiles: number;
}

export async function runTiledUpscale({
  session,
  sourceCanvas,
  region,
  tileSize,
  overlap,
  outputCanvas,
  signal,
  onPlanReady,
  onTileStart,
  onTileInferenceStart,
  onTileComplete,
}: RunTiledUpscaleParams): Promise<RunTiledUpscaleResult> {
  const srcCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
  if (!srcCtx) {
    throw new Error('Could not initialize 2D source canvas context.');
  }

  const outW = region.width * SCALE_FACTOR;
  const outH = region.height * SCALE_FACTOR;
  outputCanvas.width = outW;
  outputCanvas.height = outH;

  const outCtx = outputCanvas.getContext('2d');
  if (!outCtx) {
    throw new Error('Could not initialize 2D output canvas context.');
  }
  outCtx.clearRect(0, 0, outW, outH);

  const tiles = buildTilePlan(region.width, region.height, tileSize, overlap);
  onPlanReady?.(tiles);

  const inputName = session.inputNames.includes(MODEL_INPUT_NAME)
    ? MODEL_INPUT_NAME
    : session.inputNames[0] ?? MODEL_INPUT_NAME;
  const outputName = session.outputNames.includes(MODEL_OUTPUT_NAME)
    ? MODEL_OUTPUT_NAME
    : session.outputNames[0] ?? MODEL_OUTPUT_NAME;

  let completedTiles = 0;

  for (let i = 0; i < tiles.length; i++) {
    if (signal.aborted) {
      return { cancelled: true, completedTiles, totalTiles: tiles.length };
    }

    const tile = tiles[i];
    onTileStart?.(tile);

    // Yield before heavy tile work so active tile indicator renders cleanly
    await yieldToMainThread();
    if (signal.aborted) {
      return { cancelled: true, completedTiles, totalTiles: tiles.length };
    }

    const tileStart = performance.now();
    const tileImageData = srcCtx.getImageData(
      region.x + tile.padX,
      region.y + tile.padY,
      tile.padW,
      tile.padH
    );

    const inputFloat32 = imageDataToPlanarFloat32(tileImageData);
    let inputTensor: ort.Tensor | null = null;
    let outputTensor: ort.Tensor | null = null;

    try {
      inputTensor = new ort.Tensor('float32', inputFloat32, [1, 3, tile.padH, tile.padW]);
      onTileInferenceStart?.(tile);
      const feeds: Record<string, ort.Tensor> = { [inputName]: inputTensor };
      const results = await session.run(feeds);
      outputTensor = results[outputName] ?? Object.values(results)[0] ?? null;

      if (!outputTensor) {
        throw new Error(`Model did not return expected output tensor "${outputName}".`);
      }

      const rawOutput = outputTensor.data as Float32Array;
      const outTileW = tile.padW * SCALE_FACTOR;
      const outTileH = tile.padH * SCALE_FACTOR;

      const croppedOutImage = planarFloat32ToCroppedImageData(
        rawOutput,
        outTileW,
        outTileH,
        tile.cropLeft * SCALE_FACTOR,
        tile.cropTop * SCALE_FACTOR,
        tile.coreW * SCALE_FACTOR,
        tile.coreH * SCALE_FACTOR
      );

      outCtx.putImageData(
        croppedOutImage,
        tile.coreX * SCALE_FACTOR,
        tile.coreY * SCALE_FACTOR
      );
    } finally {
      // Mandatory per-tile VRAM & tensor cleanup to prevent GPU memory exhaustion
      inputTensor?.dispose();
      outputTensor?.dispose();
    }

    const tileDuration = performance.now() - tileStart;
    completedTiles += 1;
    onTileComplete?.(tile, tileDuration, completedTiles, tiles.length);

    // Yield to paint progressive canvas updates and handle cancel clicks
    await yieldToMainThread();
  }

  return { cancelled: false, completedTiles, totalTiles: tiles.length };
}
