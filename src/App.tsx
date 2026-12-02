import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type * as ort from 'onnxruntime-web/webgpu';
import { StudioSidebar } from './components/StudioSidebar';
import { ViewportStage } from './components/ViewportStage';
import {
  clearModelCache,
  getCachePreference,
  loadModelFromCache,
  saveModelToCache,
  setCachePreference,
} from './lib/modelCache';
import {
  buildTilePlan,
  classifyEngineError,
  createUpscalerSession,
  detectWebGpuSupport,
  runTiledUpscale,
} from './lib/onnxEngine';
import {
  DEFAULT_MODEL_FILENAME,
  DEFAULT_MODEL_URL,
  fetchModelWithProgress,
} from './lib/modelFetcher';
import {
  BUILTIN_SAMPLES,
  loadFileToSourceImage,
  loadSampleToSourceImage,
} from './lib/samples';
import type {
  CropRegion,
  CropSize,
  EngineError,
  ExportFormat,
  InferencePhase,
  InferenceTelemetry,
  ModelDownloadState,
  ModelMeta,
  SourceImageData,
  TileOverlap,
  TileRect,
  TileSize,
} from './types/upscaler';

const EMPTY_TELEMETRY: InferenceTelemetry = {
  completedTiles: 0,
  totalTiles: 0,
  elapsedMs: 0,
  avgMsPerTile: 0,
  etaMs: 0,
};

function computeCenteredCrop(imgW: number, imgH: number, requestedSize: CropSize): CropRegion {
  const width = Math.min(requestedSize, imgW);
  const height = Math.min(requestedSize, imgH);
  return {
    x: Math.max(0, Math.floor((imgW - width) / 2)),
    y: Math.max(0, Math.floor((imgH - height) / 2)),
    width,
    height,
  };
}

const EMPTY_DOWNLOAD_STATE: ModelDownloadState = {
  active: false,
  downloadedBytes: 0,
  totalBytes: null,
};

export default function App() {
  // ONNX session & raw model bytes refs
  const sessionRef = useRef<ort.InferenceSession | null>(null);
  const modelBytesRef = useRef<Uint8Array | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const downloadAbortRef = useRef<AbortController | null>(null);
  const outputCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const elapsedTimerRef = useRef<number | null>(null);
  const originalTitleRef = useRef<string>(
    typeof document !== 'undefined' ? document.title : 'HYPR SCALE'
  );

  // Model & backend state
  const [modelMeta, setModelMeta] = useState<ModelMeta | null>(null);
  const [isModelLoading, setIsModelLoading] = useState(false);
  const [isHydratingCache, setIsHydratingCache] = useState(false);
  const [downloadState, setDownloadState] = useState<ModelDownloadState>(EMPTY_DOWNLOAD_STATE);
  const [cacheEnabled, setCacheEnabled] = useState<boolean>(() => getCachePreference());
  const [hasCachedModel, setHasCachedModel] = useState(false);
  const [webGpuSupported, setWebGpuSupported] = useState<boolean | null>(null);
  const [webGpuNotice, setWebGpuNotice] = useState<string | null>(null);
  const [isSessionReady, setIsSessionReady] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  // Source image & crop state
  const [sourceImage, setSourceImage] = useState<SourceImageData | null>(null);
  const [isLoadingImage, setIsLoadingImage] = useState(false);
  const [cropMode, setCropMode] = useState(false);
  const [cropSize, setCropSize] = useState<CropSize>(256);
  const [cropRegion, setCropRegion] = useState<CropRegion | null>(null);
  const [editingCrop, setEditingCrop] = useState(false);

  // Inference settings & run state
  const [tileSize, setTileSize] = useState<TileSize>(192);
  const [overlap, setOverlap] = useState<TileOverlap>(16);
  const [phase, setPhase] = useState<InferencePhase>('idle');
  const [tiles, setTiles] = useState<TileRect[]>([]);
  const [telemetry, setTelemetry] = useState<InferenceTelemetry>(EMPTY_TELEMETRY);
  const [statusText, setStatusText] = useState<string | null>(null);
  const [engineError, setEngineError] = useState<EngineError | null>(null);
  const [hasOutput, setHasOutput] = useState(false);
  const [outputRegion, setOutputRegion] = useState<CropRegion | null>(null);
  const [outputVersion, setOutputVersion] = useState(0);

  // Export state
  const [exportFormat, setExportFormat] = useState<ExportFormat>('png');
  const [exportQuality, setExportQuality] = useState<number>(0.92);
  const [isExporting, setIsExporting] = useState(false);

  const stopElapsedTimer = useCallback(() => {
    if (elapsedTimerRef.current !== null) {
      window.clearInterval(elapsedTimerRef.current);
      elapsedTimerRef.current = null;
    }
  }, []);

  // Dynamically update browser tab title during inference and restore when finished/cancelled
  useEffect(() => {
    if (phase === 'running') {
      const pct =
        telemetry.totalTiles > 0
          ? Math.min(100, Math.round((telemetry.completedTiles / telemetry.totalTiles) * 100))
          : 0;
      document.title = `[${pct}%] Upscaling...`;
    } else {
      document.title = originalTitleRef.current;
    }
  }, [phase, telemetry.completedTiles, telemetry.totalTiles]);

  useEffect(() => {
    const savedTitle = originalTitleRef.current;
    return () => {
      document.title = savedTitle;
    };
  }, []);

  const initializeSessionFromBytes = useCallback(async (bytes: Uint8Array) => {
    setIsModelLoading(true);
    setEngineError(null);

    try {
      if (sessionRef.current) {
        try {
          await sessionRef.current.release();
        } catch {
          // Ignore release errors on stale sessions
        }
        sessionRef.current = null;
      }

      const result = await createUpscalerSession(bytes);
      sessionRef.current = result.session;
      setIsSessionReady(true);
    } catch (err) {
      setIsSessionReady(false);
      setEngineError({
        code: 'init',
        title: 'Failed to initialize WebGPU session',
        message:
          err instanceof Error
            ? err.message
            : 'Could not create WebGPU ONNX Runtime session from the model file.',
      });
    } finally {
      setIsModelLoading(false);
    }
  }, []);

  // Cache-first loader: check IndexedDB first, otherwise stream from Hugging Face, cache, and initialize
  const loadModelCacheFirst = useCallback(async () => {
    downloadAbortRef.current?.abort();
    setEngineError(null);
    setNotice(null);

    // 1. Check IndexedDB cache first
    const cached = await loadModelFromCache();
    if (cached) {
      setHasCachedModel(true);
      setIsHydratingCache(true);
      const bytes = new Uint8Array(cached.buffer);
      modelBytesRef.current = bytes;
      setModelMeta({
        name: cached.name,
        sizeBytes: cached.sizeBytes,
        lastModified: cached.lastModified,
        fromCache: true,
        source: 'cache',
      });
      await initializeSessionFromBytes(bytes);
      setIsHydratingCache(false);
      return;
    }

    // 2. Cache miss: stream model from Hugging Face with live MB progress
    const controller = new AbortController();
    downloadAbortRef.current = controller;
    setDownloadState({ active: true, downloadedBytes: 0, totalBytes: null });

    try {
      const { buffer, sizeBytes } = await fetchModelWithProgress(
        DEFAULT_MODEL_URL,
        controller.signal,
        (downloadedBytes, totalBytes) => {
          setDownloadState({ active: true, downloadedBytes, totalBytes });
        }
      );

      if (controller.signal.aborted) return;

      setDownloadState(EMPTY_DOWNLOAD_STATE);
      const bytes = new Uint8Array(buffer);
      modelBytesRef.current = bytes;

      let savedToCache = false;
      try {
        await saveModelToCache({
          name: DEFAULT_MODEL_FILENAME,
          sizeBytes,
          lastModified: Date.now(),
          buffer,
          savedAt: Date.now(),
        });
        savedToCache = true;
        setHasCachedModel(true);
      } catch (cacheErr) {
        setNotice(
          cacheErr instanceof Error
            ? `Model downloaded, but IndexedDB cache failed: ${cacheErr.message}`
            : 'Model downloaded, but browser storage quota prevented IndexedDB caching.'
        );
      }

      setModelMeta({
        name: DEFAULT_MODEL_FILENAME,
        sizeBytes,
        lastModified: Date.now(),
        fromCache: savedToCache,
        source: 'remote',
      });

      await initializeSessionFromBytes(bytes);
    } catch (err) {
      setDownloadState(EMPTY_DOWNLOAD_STATE);
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      if (controller.signal.aborted) {
        return;
      }
      setEngineError({
        code: 'download',
        title: 'Model download failed',
        message:
          err instanceof Error
            ? `${err.message}. Click Load Model to retry.`
            : 'Could not download model from Hugging Face. Click Load Model to retry.',
      });
    } finally {
      if (downloadAbortRef.current === controller) {
        downloadAbortRef.current = null;
      }
    }
  }, [initializeSessionFromBytes]);

  // Detect WebGPU capability and auto-load model (IndexedDB first -> Hugging Face fetch) on mount
  useEffect(() => {
    let unmounted = false;

    const bootstrap = async () => {
      const gpu = await detectWebGpuSupport();
      if (unmounted) return;

      setWebGpuSupported(gpu.supported);
      if (!gpu.supported) {
        setWebGpuNotice(
          gpu.reason
            ? `WebGPU is required to run HYPR SCALE (${gpu.reason}). Please open this app in a WebGPU-capable browser such as Chrome, Edge, Brave, or Safari 18+.`
            : 'WebGPU is required to run HYPR SCALE. Please open this app in a WebGPU-capable browser such as Chrome, Edge, Brave, or Safari 18+.'
        );
        return;
      }

      setWebGpuNotice(null);
      setTileSize(192);
      await loadModelCacheFirst();
    };

    bootstrap();

    return () => {
      unmounted = true;
      stopElapsedTimer();
      abortControllerRef.current?.abort();
      downloadAbortRef.current?.abort();
      if (sessionRef.current) {
        sessionRef.current.release().catch(() => {});
        sessionRef.current = null;
      }
    };
  }, [loadModelCacheFirst, stopElapsedTimer]);

  const handleLoadRemoteModel = useCallback(() => {
    if (webGpuSupported === false) return;
    void loadModelCacheFirst();
  }, [loadModelCacheFirst, webGpuSupported]);

  const handleCancelModelDownload = useCallback(() => {
    downloadAbortRef.current?.abort();
    setDownloadState(EMPTY_DOWNLOAD_STATE);
  }, []);

  // Toggle IndexedDB cache preference
  const handleToggleCache = useCallback(
    async (enabled: boolean) => {
      setCacheEnabled(enabled);
      setCachePreference(enabled);

      if (enabled && modelBytesRef.current && modelMeta) {
        try {
          const copyBuffer = modelBytesRef.current.slice().buffer;
          await saveModelToCache({
            name: modelMeta.name,
            sizeBytes: modelMeta.sizeBytes,
            lastModified: modelMeta.lastModified,
            buffer: copyBuffer,
            savedAt: Date.now(),
          });
          setHasCachedModel(true);
          setModelMeta((prev) => (prev ? { ...prev, fromCache: true } : null));
        } catch (cacheErr) {
          setEngineError({
            code: 'cache',
            title: 'IndexedDB cache unavailable',
            message:
              cacheErr instanceof Error
                ? cacheErr.message
                : 'Browser storage quota exceeded while saving model.',
          });
        }
      }
    },
    [modelMeta]
  );

  const handleClearCache = useCallback(async () => {
    try {
      await clearModelCache();
      setHasCachedModel(false);
      setModelMeta((prev) => (prev ? { ...prev, fromCache: false } : null));
    } catch (err) {
      setEngineError({
        code: 'cache',
        title: 'Failed to clear cache',
        message: err instanceof Error ? err.message : 'Unable to delete cached model entry.',
      });
    }
  }, []);

  // Apply newly decoded source image
  const applyNewSourceImage = useCallback(
    (img: SourceImageData) => {
      setSourceImage(img);
      setCropRegion(computeCenteredCrop(img.width, img.height, cropSize));
      setHasOutput(false);
      setOutputRegion(null);
      setTiles([]);
      setPhase('idle');
      setTelemetry(EMPTY_TELEMETRY);
      setEngineError(null);
      setEditingCrop(cropMode);
    },
    [cropSize, cropMode]
  );

  const handleSelectImageFile = useCallback(
    async (file: File) => {
      if (!file.type.startsWith('image/')) {
        setEngineError({
          code: 'validation',
          title: 'Unsupported image format',
          message: `"${file.name}" is not a supported image. Please drop a PNG, JPEG, or WebP file.`,
        });
        return;
      }

      setIsLoadingImage(true);
      setEngineError(null);
      try {
        const img = await loadFileToSourceImage(file);
        applyNewSourceImage(img);
      } catch (err) {
        setEngineError({
          code: 'validation',
          title: 'Could not decode image',
          message: err instanceof Error ? err.message : 'Failed to load image file.',
        });
      } finally {
        setIsLoadingImage(false);
      }
    },
    [applyNewSourceImage]
  );

  const handleClearImage = useCallback(() => {
    setSourceImage(null);
    setCropRegion(null);
    setHasOutput(false);
    setOutputRegion(null);
    setTiles([]);
    setPhase('idle');
    setTelemetry(EMPTY_TELEMETRY);
    setStatusText(null);
    setEngineError(null);
    setEditingCrop(false);
  }, []);

  const handleSelectSample = useCallback(
    async (sampleId: string) => {
      const preset = BUILTIN_SAMPLES.find((s) => s.id === sampleId);
      if (!preset) return;
      setIsLoadingImage(true);
      setEngineError(null);
      try {
        const img = await loadSampleToSourceImage(preset);
        applyNewSourceImage(img);
      } catch (err) {
        setEngineError({
          code: 'validation',
          title: 'Could not load sample image',
          message: err instanceof Error ? err.message : 'Sample asset failed to decode.',
        });
      } finally {
        setIsLoadingImage(false);
      }
    },
    [applyNewSourceImage]
  );

  // Crop mode handlers
  const handleToggleCropMode = useCallback(
    (enabled: boolean) => {
      setCropMode(enabled);
      if (enabled && sourceImage) {
        setCropRegion((prev) => prev ?? computeCenteredCrop(sourceImage.width, sourceImage.height, cropSize));
        setEditingCrop(true);
      } else {
        setEditingCrop(false);
      }
    },
    [sourceImage, cropSize]
  );

  const handleChangeCropSize = useCallback(
    (nextSize: CropSize) => {
      setCropSize(nextSize);
      if (!sourceImage) return;
      setCropRegion((prev) => {
        const width = Math.min(nextSize, sourceImage.width);
        const height = Math.min(nextSize, sourceImage.height);
        if (!prev) {
          return computeCenteredCrop(sourceImage.width, sourceImage.height, nextSize);
        }
        const centerX = prev.x + prev.width / 2;
        const centerY = prev.y + prev.height / 2;
        const maxX = Math.max(0, sourceImage.width - width);
        const maxY = Math.max(0, sourceImage.height - height);
        return {
          x: Math.max(0, Math.min(maxX, Math.round(centerX - width / 2))),
          y: Math.max(0, Math.min(maxY, Math.round(centerY - height / 2))),
          width,
          height,
        };
      });
    },
    [sourceImage]
  );

  const handleCenterCrop = useCallback(() => {
    if (!sourceImage) return;
    setCropRegion(computeCenteredCrop(sourceImage.width, sourceImage.height, cropSize));
    setEditingCrop(true);
  }, [sourceImage, cropSize]);

  const handleChangeCropOrigin = useCallback((x: number, y: number) => {
    setCropRegion((prev) => (prev ? { ...prev, x, y } : null));
  }, []);

  // Estimated tile count for current settings
  const estimatedTileCount = useMemo(() => {
    if (!sourceImage) return 0;
    const w = cropMode && cropRegion ? cropRegion.width : sourceImage.width;
    const h = cropMode && cropRegion ? cropRegion.height : sourceImage.height;
    return buildTilePlan(w, h, tileSize, overlap).length;
  }, [sourceImage, cropMode, cropRegion, tileSize, overlap]);

  // Execute tiled 4x upscale
  const handleStartUpscale = useCallback(async () => {
    const session = sessionRef.current;
    const outCanvas = outputCanvasRef.current;
    if (!session || !sourceImage || !outCanvas) return;

    const targetRegion: CropRegion =
      cropMode && cropRegion
        ? { ...cropRegion }
        : { x: 0, y: 0, width: sourceImage.width, height: sourceImage.height };

    const initialPlan = buildTilePlan(targetRegion.width, targetRegion.height, tileSize, overlap);
    const totalCount = initialPlan.length;

    setEngineError(null);
    setEditingCrop(false);
    setOutputRegion(targetRegion);
    setTiles(initialPlan);
    setTelemetry({
      completedTiles: 0,
      totalTiles: totalCount,
      elapsedMs: 0,
      avgMsPerTile: 0,
      etaMs: 0,
    });
    setStatusText(`Preparing tile 1 / ${totalCount} (0%)...`);
    setPhase('running');
    setHasOutput(false);

    const runStartMs = performance.now();
    const tileDurations: number[] = [];

    const controller = new AbortController();
    abortControllerRef.current = controller;

    stopElapsedTimer();
    elapsedTimerRef.current = window.setInterval(() => {
      setTelemetry((prev) => ({
        ...prev,
        elapsedMs: performance.now() - runStartMs,
      }));
    }, 250);

    // Yield to browser before running the first session.run() so 0% HUD & status paint immediately
    await new Promise<void>((resolve) =>
      requestAnimationFrame(() => setTimeout(resolve, 0))
    );

    if (controller.signal.aborted) {
      stopElapsedTimer();
      setStatusText(null);
      setPhase('cancelled');
      abortControllerRef.current = null;
      return;
    }

    try {
      const result = await runTiledUpscale({
        session,
        sourceCanvas: sourceImage.canvas,
        region: targetRegion,
        tileSize,
        overlap,
        outputCanvas: outCanvas,
        signal: controller.signal,
        onPlanReady: (plan) => {
          setTiles(plan);
          setTelemetry((prev) => ({
            ...prev,
            completedTiles: 0,
            totalTiles: plan.length,
          }));
        },
        onTileStart: (activeTile) => {
          setTiles((prev) =>
            prev.map((t) =>
              t.index === activeTile.index ? { ...t, status: 'active' } : t
            )
          );
          if (activeTile.index === 0) {
            setStatusText(`Preparing tile 1 / ${totalCount} (0%)...`);
          }
        },
        onTileComplete: (doneTile, tileDurationMs, completedCount, total) => {
          tileDurations.push(tileDurationMs);
          const avgMs =
            tileDurations.reduce((sum, d) => sum + d, 0) / tileDurations.length;
          const remaining = Math.max(0, total - completedCount);
          const pct = total > 0 ? Math.min(100, Math.round((completedCount / total) * 100)) : 0;

          setHasOutput(true);
          setOutputVersion((v) => v + 1);
          setTiles((prev) =>
            prev.map((t) =>
              t.index === doneTile.index ? { ...t, status: 'done' } : t
            )
          );
          setStatusText(
            completedCount < total
              ? `Processing tile ${completedCount + 1} / ${total} (${pct}%)...`
              : null
          );
          setTelemetry({
            completedTiles: completedCount,
            totalTiles: total,
            elapsedMs: performance.now() - runStartMs,
            avgMsPerTile: avgMs,
            etaMs: remaining * avgMs,
          });
        },
      });

      stopElapsedTimer();
      setStatusText(null);
      setTelemetry((prev) => ({
        ...prev,
        elapsedMs: performance.now() - runStartMs,
        etaMs: 0,
      }));
      setPhase(result.cancelled ? 'cancelled' : 'completed');
    } catch (err) {
      stopElapsedTimer();
      setStatusText(null);
      const classified = classifyEngineError(err);
      setEngineError(classified);
      setPhase('error');
    } finally {
      abortControllerRef.current = null;
    }
  }, [sourceImage, cropMode, cropRegion, tileSize, overlap, stopElapsedTimer]);

  const handleCancelUpscale = useCallback(() => {
    abortControllerRef.current?.abort();
  }, []);

  const handleQuickRecoverTile128 = useCallback(() => {
    setTileSize(128);
    setEngineError(null);
  }, []);

  // Export 4x canvas to PNG / WebP / JPEG
  const handleExportImage = useCallback(() => {
    const canvas = outputCanvasRef.current;
    if (!canvas || !sourceImage || !hasOutput) return;

    setIsExporting(true);
    const mime =
      exportFormat === 'png'
        ? 'image/png'
        : exportFormat === 'webp'
          ? 'image/webp'
          : 'image/jpeg';
    const ext = exportFormat === 'jpeg' ? 'jpg' : exportFormat;
    const isCroppedOutput =
      outputRegion &&
      (outputRegion.width !== sourceImage.width || outputRegion.height !== sourceImage.height);
    const filename = `${sourceImage.stem}${isCroppedOutput ? '_crop' : ''}.${ext}`;

    canvas.toBlob(
      (blob) => {
        setIsExporting(false);
        if (!blob) {
          setEngineError({
            code: 'inference',
            title: 'Export failed',
            message: 'Browser failed to encode the upscaled canvas.',
          });
          return;
        }
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      },
      mime,
      exportFormat === 'png' ? undefined : exportQuality
    );
  }, [sourceImage, hasOutput, exportFormat, exportQuality, outputRegion]);

  return (
    <div className="h-screen w-screen overflow-hidden flex bg-[#0d0d0f] text-[#f4f4f6]">
      <StudioSidebar
        modelMeta={modelMeta}
        isModelLoading={isModelLoading}
        isHydratingCache={isHydratingCache}
        downloadState={downloadState}
        cacheEnabled={cacheEnabled}
        hasCachedModel={hasCachedModel}
        webGpuSupported={webGpuSupported}
        webGpuNotice={webGpuNotice}
        isSessionReady={isSessionReady}
        notice={notice}
        onLoadRemoteModel={handleLoadRemoteModel}
        onCancelModelDownload={handleCancelModelDownload}
        onToggleCache={handleToggleCache}
        onClearCache={handleClearCache}
        sourceImage={sourceImage}
        tileSize={tileSize}
        overlap={overlap}
        cropMode={cropMode}
        cropSize={cropSize}
        cropRegion={cropRegion}
        estimatedTileCount={estimatedTileCount}
        onChangeTileSize={setTileSize}
        onChangeOverlap={setOverlap}
        onToggleCropMode={handleToggleCropMode}
        onChangeCropSize={handleChangeCropSize}
        onCenterCrop={handleCenterCrop}
        phase={phase}
        telemetry={telemetry}
        statusText={statusText}
        engineError={engineError}
        hasOutput={hasOutput}
        onStartUpscale={handleStartUpscale}
        onCancelUpscale={handleCancelUpscale}
        onDismissError={() => setEngineError(null)}
        onQuickRecoverTile128={handleQuickRecoverTile128}
        exportFormat={exportFormat}
        exportQuality={exportQuality}
        isExporting={isExporting}
        onChangeExportFormat={setExportFormat}
        onChangeExportQuality={setExportQuality}
        onExportImage={handleExportImage}
      />

      <ViewportStage
        sourceImage={sourceImage}
        isLoadingImage={isLoadingImage}
        outputCanvasRef={outputCanvasRef}
        outputVersion={outputVersion}
        hasOutput={hasOutput}
        hasModel={Boolean(modelMeta && isSessionReady)}
        phase={phase}
        tiles={tiles}
        telemetry={telemetry}
        statusText={statusText}
        cropMode={cropMode}
        cropRegion={cropRegion}
        outputRegion={outputRegion}
        editingCrop={editingCrop}
        onChangeCropOrigin={handleChangeCropOrigin}
        onSetEditingCrop={setEditingCrop}
        onCancelUpscale={handleCancelUpscale}
        onDropFile={handleSelectImageFile}
        onClearImage={handleClearImage}
        onSelectSample={handleSelectSample}
      />
    </div>
  );
}
