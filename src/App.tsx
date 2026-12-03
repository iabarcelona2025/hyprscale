import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type * as ort from 'onnxruntime-web/webgpu';
import {
  AlertTriangle,
  ArrowLeft,
  Download,
  Loader2,
  Play,
  SlidersHorizontal,
  Square,
} from 'lucide-react';
import { StudioSidebar } from './components/StudioSidebar';
import { ViewportStage } from './components/ViewportStage';
import { MobileBottomSheet, type MobileDrawerMode } from './components/MobileBottomSheet';
import { OnboardingTour } from './components/OnboardingTour';
import { OpticalLensBackdrop } from './components/OpticalLensBackdrop';
import { isInitialMobileViewport, useIsMobile } from './hooks/useIsMobile';
import {
  clearModelCache,
  getCachePreference,
  hasCachedModelEntry,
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
  buildExportFilename,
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
  progressPct: 0,
  tileProgressPct: 0,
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

const GPU_COMPILE_MS_STORAGE_KEY = 'hypr_scale_gpu_compile_ms';

function readStoredCompileMs(): number {
  try {
    const raw = localStorage.getItem(GPU_COMPILE_MS_STORAGE_KEY);
    if (!raw) return 2600;
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= 400 && parsed <= 20000) {
      return parsed;
    }
  } catch {
    // Ignore storage access errors
  }
  return 2600;
}

function saveStoredCompileMs(ms: number): void {
  try {
    const clamped = Math.round(Math.max(400, Math.min(20000, ms)));
    localStorage.setItem(GPU_COMPILE_MS_STORAGE_KEY, String(clamped));
  } catch {
    // Ignore storage access errors
  }
}

function yieldPaintFrame(): Promise<void> {
  return new Promise((resolve) => {
    requestAnimationFrame(() => {
      setTimeout(resolve, 0);
    });
  });
}

const MAX_HISTORY_ENTRIES = 20;

interface StudioSnapshot {
  sourceImage: SourceImageData | null;
  cropMode: boolean;
  cropSize: CropSize;
  cropRegion: CropRegion | null;
  editingCrop: boolean;
  tileSize: TileSize;
  overlap: TileOverlap;
  hasOutput: boolean;
  outputRegion: CropRegion | null;
  outputWasCropped: boolean;
  outputBitmap: HTMLCanvasElement | null;
  tiles: TileRect[];
  phase: InferencePhase;
  telemetry: InferenceTelemetry;
  exportFormat: ExportFormat;
  exportQuality: number;
}

function cloneCanvasBitmap(canvas: HTMLCanvasElement | null): HTMLCanvasElement | null {
  if (!canvas || canvas.width <= 0 || canvas.height <= 0) return null;
  const copy = document.createElement('canvas');
  copy.width = canvas.width;
  copy.height = canvas.height;
  const ctx = copy.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(canvas, 0, 0);
  return copy;
}

export default function App() {
  // ONNX session & raw model bytes refs
  const sessionRef = useRef<ort.InferenceSession | null>(null);
  const modelBytesRef = useRef<Uint8Array | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const downloadAbortRef = useRef<AbortController | null>(null);
  const outputCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const elapsedTimerRef = useRef<number | null>(null);
  const intraTileTimerRef = useRef<number | null>(null);
  const compileTimerRef = useRef<number | null>(null);
  const lastTileMsByAreaRef = useRef<Map<number, number>>(new Map());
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
  const [engineLoadPct, setEngineLoadPct] = useState<number>(0);
  const [notice, setNotice] = useState<string | null>(null);

  // Source image & crop state
  const [sourceImage, setSourceImage] = useState<SourceImageData | null>(null);
  const [isLoadingImage, setIsLoadingImage] = useState(false);
  const [cropMode, setCropMode] = useState(false);
  const [cropSize, setCropSize] = useState<CropSize>(256);
  const [cropRegion, setCropRegion] = useState<CropRegion | null>(null);
  const [editingCrop, setEditingCrop] = useState(false);

  // Responsive mobile layout state (< 768px)
  const isMobile = useIsMobile();
  const [mobileDrawer, setMobileDrawer] = useState<MobileDrawerMode>(null);

  // Inference settings & run state (default 128 px on mobile to prevent GPU/RAM OOM)
  const [tileSize, setTileSize] = useState<TileSize>(() =>
    isInitialMobileViewport() ? 128 : 192
  );
  const [overlap, setOverlap] = useState<TileOverlap>(16);
  const [phase, setPhase] = useState<InferencePhase>('idle');
  const [isCancelling, setIsCancelling] = useState(false);
  const [tiles, setTiles] = useState<TileRect[]>([]);
  const [telemetry, setTelemetry] = useState<InferenceTelemetry>(EMPTY_TELEMETRY);
  const [statusText, setStatusText] = useState<string | null>(null);
  const [engineError, setEngineError] = useState<EngineError | null>(null);
  const [hasOutput, setHasOutput] = useState(false);
  const [outputRegion, setOutputRegion] = useState<CropRegion | null>(null);
  const [outputWasCropped, setOutputWasCropped] = useState(false);
  const [outputVersion, setOutputVersion] = useState(0);

  // Export state
  const [exportFormat, setExportFormat] = useState<ExportFormat>('png');
  const [exportQuality, setExportQuality] = useState<number>(1);
  const [isExporting, setIsExporting] = useState(false);

  // Undo / Redo history stacks
  const [undoStack, setUndoStack] = useState<StudioSnapshot[]>([]);
  const [redoStack, setRedoStack] = useState<StudioSnapshot[]>([]);

  const latestStateRef = useRef({
    sourceImage,
    cropMode,
    cropSize,
    cropRegion,
    editingCrop,
    tileSize,
    overlap,
    hasOutput,
    outputRegion,
    outputWasCropped,
    tiles,
    phase,
    telemetry,
    exportFormat,
    exportQuality,
  });
  latestStateRef.current = {
    sourceImage,
    cropMode,
    cropSize,
    cropRegion,
    editingCrop,
    tileSize,
    overlap,
    hasOutput,
    outputRegion,
    outputWasCropped,
    tiles,
    phase,
    telemetry,
    exportFormat,
    exportQuality,
  };

  const captureSnapshot = useCallback((): StudioSnapshot => {
    const s = latestStateRef.current;
    return {
      sourceImage: s.sourceImage,
      cropMode: s.cropMode,
      cropSize: s.cropSize,
      cropRegion: s.cropRegion ? { ...s.cropRegion } : null,
      editingCrop: s.editingCrop,
      tileSize: s.tileSize,
      overlap: s.overlap,
      hasOutput: s.hasOutput,
      outputRegion: s.outputRegion ? { ...s.outputRegion } : null,
      outputWasCropped: s.outputWasCropped,
      outputBitmap: s.hasOutput ? cloneCanvasBitmap(outputCanvasRef.current) : null,
      tiles: s.tiles.map((t) => ({ ...t })),
      phase: s.phase === 'running' ? 'idle' : s.phase,
      telemetry: { ...s.telemetry },
      exportFormat: s.exportFormat,
      exportQuality: s.exportQuality,
    };
  }, []);

  const pushUndoSnapshot = useCallback((snapshot?: StudioSnapshot) => {
    const entry = snapshot ?? captureSnapshot();
    setUndoStack((prev) => [...prev.slice(-(MAX_HISTORY_ENTRIES - 1)), entry]);
    setRedoStack([]);
  }, [captureSnapshot]);

  const restoreSnapshot = useCallback((snapshot: StudioSnapshot) => {
    setSourceImage(snapshot.sourceImage);
    setCropMode(snapshot.cropMode);
    setCropSize(snapshot.cropSize);
    setCropRegion(snapshot.cropRegion ? { ...snapshot.cropRegion } : null);
    setEditingCrop(snapshot.editingCrop);
    setTileSize(snapshot.tileSize);
    setOverlap(snapshot.overlap);
    setHasOutput(snapshot.hasOutput);
    setOutputRegion(snapshot.outputRegion ? { ...snapshot.outputRegion } : null);
    setOutputWasCropped(snapshot.outputWasCropped);
    setTiles(snapshot.tiles.map((t) => ({ ...t })));
    setPhase(snapshot.phase);
    setTelemetry({ ...snapshot.telemetry });
    setStatusText(null);
    setEngineError(null);
    setExportFormat(snapshot.exportFormat);
    setExportQuality(snapshot.exportQuality);

    const outCanvas = outputCanvasRef.current;
    if (outCanvas) {
      if (snapshot.hasOutput && snapshot.outputBitmap) {
        outCanvas.width = snapshot.outputBitmap.width;
        outCanvas.height = snapshot.outputBitmap.height;
        const ctx = outCanvas.getContext('2d');
        ctx?.clearRect(0, 0, outCanvas.width, outCanvas.height);
        ctx?.drawImage(snapshot.outputBitmap, 0, 0);
      } else {
        const ctx = outCanvas.getContext('2d');
        ctx?.clearRect(0, 0, outCanvas.width, outCanvas.height);
        outCanvas.width = 0;
        outCanvas.height = 0;
      }
    }
    setOutputVersion((v) => v + 1);
  }, []);

  const undoStackRef = useRef<StudioSnapshot[]>(undoStack);
  const redoStackRef = useRef<StudioSnapshot[]>(redoStack);
  undoStackRef.current = undoStack;
  redoStackRef.current = redoStack;

  const handleUndo = useCallback(() => {
    if (latestStateRef.current.phase === 'running' || isLoadingImage) return;
    const prevUndo = undoStackRef.current;
    if (prevUndo.length === 0) return;
    const target = prevUndo[prevUndo.length - 1];
    const current = captureSnapshot();
    const nextUndo = prevUndo.slice(0, -1);
    const nextRedo = [...redoStackRef.current.slice(-(MAX_HISTORY_ENTRIES - 1)), current];
    undoStackRef.current = nextUndo;
    redoStackRef.current = nextRedo;
    setUndoStack(nextUndo);
    setRedoStack(nextRedo);
    restoreSnapshot(target);
  }, [captureSnapshot, restoreSnapshot, isLoadingImage]);

  const handleRedo = useCallback(() => {
    if (latestStateRef.current.phase === 'running' || isLoadingImage) return;
    const prevRedo = redoStackRef.current;
    if (prevRedo.length === 0) return;
    const target = prevRedo[prevRedo.length - 1];
    const current = captureSnapshot();
    const nextRedo = prevRedo.slice(0, -1);
    const nextUndo = [...undoStackRef.current.slice(-(MAX_HISTORY_ENTRIES - 1)), current];
    undoStackRef.current = nextUndo;
    redoStackRef.current = nextRedo;
    setRedoStack(nextRedo);
    setUndoStack(nextUndo);
    restoreSnapshot(target);
  }, [captureSnapshot, restoreSnapshot, isLoadingImage]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)
      ) {
        return;
      }
      const mod = e.metaKey || e.ctrlKey;
      if (!mod) return;
      const key = e.key.toLowerCase();
      if (key === 'z' && !e.shiftKey) {
        e.preventDefault();
        handleUndo();
      } else if ((key === 'z' && e.shiftKey) || key === 'y') {
        e.preventDefault();
        handleRedo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo]);

  const stopElapsedTimer = useCallback(() => {
    if (elapsedTimerRef.current !== null) {
      window.clearInterval(elapsedTimerRef.current);
      elapsedTimerRef.current = null;
    }
  }, []);

  const stopIntraTileTimer = useCallback(() => {
    if (intraTileTimerRef.current !== null) {
      window.clearInterval(intraTileTimerRef.current);
      intraTileTimerRef.current = null;
    }
  }, []);

  const stopCompileTimer = useCallback(() => {
    if (compileTimerRef.current !== null) {
      window.clearInterval(compileTimerRef.current);
      compileTimerRef.current = null;
    }
  }, []);

  // Dynamically update browser tab title during inference and restore when finished/cancelled
  useEffect(() => {
    if (phase === 'running') {
      document.title = `[${telemetry.progressPct}%] Upscaling...`;
    } else {
      document.title = originalTitleRef.current;
    }
  }, [phase, telemetry.progressPct]);

  useEffect(() => {
    const savedTitle = originalTitleRef.current;
    return () => {
      stopElapsedTimer();
      stopIntraTileTimer();
      stopCompileTimer();
      document.title = savedTitle;
    };
  }, [stopElapsedTimer, stopIntraTileTimer, stopCompileTimer]);

  const initializeSessionFromBytes = useCallback(
    async (bytes: Uint8Array, basePct: number) => {
      stopCompileTimer();
      setIsModelLoading(true);
      setEngineError(null);

      const safeBase = Math.max(0, Math.min(95, Math.round(basePct)));
      setEngineLoadPct((prev) => Math.max(prev, safeBase));

      try {
        if (sessionRef.current) {
          try {
            await sessionRef.current.release();
          } catch {
            // Ignore release errors on stale sessions
          }
          sessionRef.current = null;
        }

        const startPct = Math.min(96, safeBase + 2);
        const capPct = 98;
        setEngineLoadPct((prev) => Math.max(prev, startPct));

        // Paint the real pre-compile milestone before ONNX Runtime parses weights & compiles GPU shaders
        await yieldPaintFrame();

        const compileStartMs = performance.now();
        const expectedCompileMs = readStoredCompileMs();

        compileTimerRef.current = window.setInterval(() => {
          const elapsed = performance.now() - compileStartMs;
          const frac = 1 - Math.exp(-elapsed / (expectedCompileMs * 0.55));
          const next = Math.min(capPct, Math.round(startPct + frac * (capPct - startPct)));
          setEngineLoadPct((prev) => Math.max(prev, next));
        }, 80);

        const result = await createUpscalerSession(bytes);
        stopCompileTimer();

        const actualCompileMs = performance.now() - compileStartMs;
        saveStoredCompileMs(actualCompileMs);

        sessionRef.current = result.session;
        setEngineLoadPct(100);
        // Brief pause so the user visibly sees 100% complete before the overlay dismisses
        await new Promise<void>((resolve) => window.setTimeout(resolve, 140));
        setIsSessionReady(true);
      } catch (err) {
        stopCompileTimer();
        setIsSessionReady(false);
        setEngineLoadPct(0);
        setEngineError({
          code: 'init',
          title: 'Failed to initialize WebGPU session',
          message:
            err instanceof Error
              ? err.message
              : 'Could not create WebGPU ONNX Runtime session from the model file.',
        });
      } finally {
        stopCompileTimer();
        setIsModelLoading(false);
      }
    },
    [stopCompileTimer]
  );

  // Cache-first loader: check IndexedDB first, otherwise stream from Hugging Face, cache, and initialize
  const loadModelCacheFirst = useCallback(async () => {
    downloadAbortRef.current?.abort();
    stopCompileTimer();
    setEngineError(null);
    setNotice(null);
    setEngineLoadPct(0);

    // 1. Fast check if IndexedDB cache exists so the restore overlay appears BEFORE reading 141 MB
    const cacheExists = await hasCachedModelEntry();
    if (cacheExists) {
      setHasCachedModel(true);
      setIsHydratingCache(true);
      setEngineLoadPct(2);
      await yieldPaintFrame();

      const cached = await loadModelFromCache((loadedBytes, totalBytes) => {
        if (totalBytes > 0) {
          const pct = Math.min(64, Math.max(2, Math.round(2 + (loadedBytes / totalBytes) * 62)));
          setEngineLoadPct((prev) => Math.max(prev, pct));
        }
      });

      if (cached) {
        const bytes = new Uint8Array(cached.buffer);
        modelBytesRef.current = bytes;
        setModelMeta({
          name: cached.name,
          sizeBytes: cached.sizeBytes,
          lastModified: cached.lastModified,
          fromCache: true,
          source: 'cache',
        });
        setEngineLoadPct((prev) => Math.max(prev, 65));
        await yieldPaintFrame();
        await initializeSessionFromBytes(bytes, 65);
        setIsHydratingCache(false);
        return;
      }

      // Cache entry was incomplete or unreadable; clean up and fall back to remote download
      setIsHydratingCache(false);
      setHasCachedModel(false);
      setEngineLoadPct(0);
    }

    // 2. Cache miss: stream model from Hugging Face with real incremental byte progress (0% -> 80%)
    const controller = new AbortController();
    downloadAbortRef.current = controller;
    setDownloadState({ active: true, downloadedBytes: 0, totalBytes: null });

    try {
      const { buffer, sizeBytes } = await fetchModelWithProgress(
        DEFAULT_MODEL_URL,
        controller.signal,
        (downloadedBytes, totalBytes) => {
          setDownloadState({ active: true, downloadedBytes, totalBytes });
          if (totalBytes && totalBytes > 0) {
            const frac = Math.min(1, downloadedBytes / totalBytes);
            const mappedPct = Math.min(80, Math.round(frac * 80));
            setEngineLoadPct((prev) => Math.max(prev, mappedPct));
          }
        }
      );

      if (controller.signal.aborted) return;

      // Transition seamlessly into cache write + GPU compilation without flickering the overlay off
      setIsModelLoading(true);
      setDownloadState(EMPTY_DOWNLOAD_STATE);
      setEngineLoadPct((prev) => Math.max(prev, 80));
      await yieldPaintFrame();

      const bytes = new Uint8Array(buffer);
      modelBytesRef.current = bytes;

      let savedToCache = false;
      try {
        await saveModelToCache(
          {
            name: DEFAULT_MODEL_FILENAME,
            sizeBytes,
            lastModified: Date.now(),
            buffer,
            savedAt: Date.now(),
          },
          (writtenBytes, totalBytes) => {
            if (totalBytes > 0) {
              const pct = Math.min(88, Math.round(80 + (writtenBytes / totalBytes) * 8));
              setEngineLoadPct((prev) => Math.max(prev, pct));
            }
          }
        );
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

      setEngineLoadPct((prev) => Math.max(prev, 88));
      await initializeSessionFromBytes(bytes, 88);
    } catch (err) {
      setDownloadState(EMPTY_DOWNLOAD_STATE);
      setIsModelLoading(false);
      setEngineLoadPct(0);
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
  }, [initializeSessionFromBytes, stopCompileTimer]);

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
      setTileSize(isInitialMobileViewport() ? 128 : 192);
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
    stopCompileTimer();
    setDownloadState(EMPTY_DOWNLOAD_STATE);
    setIsModelLoading(false);
    setEngineLoadPct(0);
  }, [stopCompileTimer]);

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
      pushUndoSnapshot();
      setSourceImage(img);
      setCropRegion(computeCenteredCrop(img.width, img.height, cropSize));
      setHasOutput(false);
      setOutputRegion(null);
      setOutputWasCropped(false);
      setTiles([]);
      setPhase('idle');
      setTelemetry(EMPTY_TELEMETRY);
      setEngineError(null);
      setEditingCrop(cropMode);
    },
    [cropSize, cropMode, pushUndoSnapshot]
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
    pushUndoSnapshot();
    setSourceImage(null);
    setCropRegion(null);
    setHasOutput(false);
    setOutputRegion(null);
    setOutputWasCropped(false);
    setTiles([]);
    setPhase('idle');
    setTelemetry(EMPTY_TELEMETRY);
    setStatusText(null);
    setEngineError(null);
    setEditingCrop(false);

    const outCanvas = outputCanvasRef.current;
    if (outCanvas) {
      const ctx = outCanvas.getContext('2d');
      ctx?.clearRect(0, 0, outCanvas.width, outCanvas.height);
      outCanvas.width = 0;
      outCanvas.height = 0;
    }
    setOutputVersion((v) => v + 1);
  }, [pushUndoSnapshot]);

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

  // Crop mode & inference settings handlers (recorded in Undo/Redo history)
  const handleChangeTileSize = useCallback(
    (nextSize: TileSize) => {
      if (nextSize === tileSize) return;
      pushUndoSnapshot();
      setTileSize(nextSize);
    },
    [tileSize, pushUndoSnapshot]
  );

  const handleChangeOverlap = useCallback(
    (nextOverlap: TileOverlap) => {
      if (nextOverlap === overlap) return;
      pushUndoSnapshot();
      setOverlap(nextOverlap);
    },
    [overlap, pushUndoSnapshot]
  );

  const handleChangeExportFormat = useCallback(
    (nextFormat: ExportFormat) => {
      if (nextFormat === exportFormat) return;
      pushUndoSnapshot();
      setExportFormat(nextFormat);
    },
    [exportFormat, pushUndoSnapshot]
  );

  const handleToggleCropMode = useCallback(
    (enabled: boolean) => {
      pushUndoSnapshot();
      setCropMode(enabled);
      if (enabled && sourceImage) {
        setCropRegion((prev) => prev ?? computeCenteredCrop(sourceImage.width, sourceImage.height, cropSize));
        setEditingCrop(true);
      } else {
        setEditingCrop(false);
        const hasCroppedResult =
          outputWasCropped ||
          Boolean(
            outputRegion &&
              sourceImage &&
              (outputRegion.x !== 0 ||
                outputRegion.y !== 0 ||
                outputRegion.width !== sourceImage.width ||
                outputRegion.height !== sourceImage.height)
          );

        if (hasCroppedResult) {
          setHasOutput(false);
          setOutputRegion(null);
          setOutputWasCropped(false);
          setTiles([]);
          setPhase('idle');
          setStatusText(null);
          setTelemetry(EMPTY_TELEMETRY);
          setOutputVersion((v) => v + 1);

          const outCanvas = outputCanvasRef.current;
          if (outCanvas) {
            const ctx = outCanvas.getContext('2d');
            ctx?.clearRect(0, 0, outCanvas.width, outCanvas.height);
            outCanvas.width = 0;
            outCanvas.height = 0;
          }
        }
      }
    },
    [sourceImage, cropSize, outputWasCropped, outputRegion, pushUndoSnapshot]
  );

  const handleChangeCropSize = useCallback(
    (nextSize: CropSize) => {
      if (nextSize === cropSize) return;
      pushUndoSnapshot();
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
    [sourceImage, cropSize, pushUndoSnapshot]
  );

  const handleCenterCrop = useCallback(() => {
    if (!sourceImage) return;
    pushUndoSnapshot();
    setCropRegion(computeCenteredCrop(sourceImage.width, sourceImage.height, cropSize));
    setEditingCrop(true);
  }, [sourceImage, cropSize, pushUndoSnapshot]);

  const handleCropDragStart = useCallback(() => {
    pushUndoSnapshot();
  }, [pushUndoSnapshot]);

  const handleChangeCropOrigin = useCallback((x: number, y: number) => {
    setCropRegion((prev) => (prev ? { ...prev, x, y } : null));
  }, []);

  // Estimated tile count for current settings
  const estimatedTileCount = useMemo(() => {
    if (!sourceImage) return 0;
    const isQuickCrop = Boolean(cropMode && cropRegion);
    const w = isQuickCrop ? cropRegion!.width : sourceImage.width;
    const h = isQuickCrop ? cropRegion!.height : sourceImage.height;
    const effectiveTileSize = isQuickCrop ? Math.max(tileSize, w, h) : tileSize;
    const effectiveOverlap = isQuickCrop ? 0 : overlap;
    return buildTilePlan(w, h, effectiveTileSize, effectiveOverlap).length;
  }, [sourceImage, cropMode, cropRegion, tileSize, overlap]);

  // Execute tiled 4x upscale
  const handleStartUpscale = useCallback(async () => {
    const session = sessionRef.current;
    const outCanvas = outputCanvasRef.current;
    if (!session || !sourceImage || !outCanvas) return;

    const preUpscaleSnapshot = captureSnapshot();
    const isQuickCrop = Boolean(cropMode && cropRegion);
    const targetRegion: CropRegion = isQuickCrop
      ? { ...cropRegion! }
      : { x: 0, y: 0, width: sourceImage.width, height: sourceImage.height };

    const effectiveTileSize = isQuickCrop
      ? Math.max(tileSize, targetRegion.width, targetRegion.height)
      : tileSize;
    const effectiveOverlap = isQuickCrop ? 0 : overlap;

    const initialPlan = buildTilePlan(
      targetRegion.width,
      targetRegion.height,
      effectiveTileSize,
      effectiveOverlap
    );
    const totalCount = initialPlan.length;

    setEngineError(null);
    setEditingCrop(false);
    setOutputRegion(targetRegion);
    setOutputWasCropped(isQuickCrop);
    setTiles(initialPlan);
    setTelemetry({
      completedTiles: 0,
      totalTiles: totalCount,
      progressPct: 0,
      tileProgressPct: 0,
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
      setTelemetry((prev) => ({
        ...prev,
        completedTiles: 0,
        progressPct: 0,
        tileProgressPct: 0,
        elapsedMs: 0,
        avgMsPerTile: 0,
        etaMs: 0,
      }));
      setPhase('cancelled');
      abortControllerRef.current = null;
      return;
    }

    const estimateExpectedTileMs = (tile: TileRect): number => {
      if (tileDurations.length > 0) {
        return tileDurations.reduce((sum, d) => sum + d, 0) / tileDurations.length;
      }
      const pixelArea = tile.padW * tile.padH;
      const previousAreaMs = lastTileMsByAreaRef.current.get(pixelArea);
      if (previousAreaMs !== undefined && previousAreaMs > 0) {
        return previousAreaMs;
      }
      // Proportional fallback: ~4000ms for 128x128 (16,384 px), ~14000ms for 256x256 (65,536 px)
      const areaUnits = pixelArea / (128 * 128);
      return Math.max(2000, Math.round(1000 + areaUnits * 3250));
    };

    try {
      const result = await runTiledUpscale({
        session,
        sourceCanvas: sourceImage.canvas,
        region: targetRegion,
        tileSize: effectiveTileSize,
        overlap: effectiveOverlap,
        outputCanvas: outCanvas,
        signal: controller.signal,
        onPlanReady: (plan) => {
          setTiles(plan);
          setTelemetry((prev) => ({
            ...prev,
            completedTiles: 0,
            totalTiles: plan.length,
            progressPct: 0,
            tileProgressPct: 0,
          }));
        },
        onTileStart: (activeTile) => {
          stopIntraTileTimer();
          setTiles((prev) =>
            prev.map((t) =>
              t.index === activeTile.index ? { ...t, status: 'active' } : t
            )
          );
          const baseTotalPercent =
            totalCount > 0 ? Math.min(99, Math.round((activeTile.index / totalCount) * 100)) : 0;
          setTelemetry((prev) => ({
            ...prev,
            progressPct: Math.max(prev.progressPct, baseTotalPercent),
            tileProgressPct: 0,
          }));
          setStatusText(`Preparing tile ${activeTile.index + 1} / ${totalCount} (0%)...`);
        },
        onTileInferenceStart: (activeTile) => {
          stopIntraTileTimer();
          if (controller.signal.aborted) return;

          const tileStartMs = performance.now();
          const expectedTileMs = estimateExpectedTileMs(activeTile);

          setTelemetry((prev) => ({
            ...prev,
            tileProgressPct: 0,
          }));
          setStatusText(`Upscaling tile ${activeTile.index + 1} / ${totalCount} (0%)...`);

          intraTileTimerRef.current = window.setInterval(() => {
            if (controller.signal.aborted) {
              stopIntraTileTimer();
              return;
            }
            const tileElapsedMs = performance.now() - tileStartMs;
            const intraTileProgress = Math.min(
              0.95,
              1 - Math.exp(-tileElapsedMs / (expectedTileMs * 0.55))
            );
            const tilePercent = Math.round(intraTileProgress * 100);
            const totalPercent =
              totalCount > 0
                ? Math.min(99, Math.round(((activeTile.index + intraTileProgress) / totalCount) * 100))
                : 0;

            setTelemetry((prev) => ({
              ...prev,
              progressPct: Math.max(prev.progressPct, totalPercent),
              tileProgressPct: tilePercent,
            }));
            setStatusText(
              `Upscaling tile ${activeTile.index + 1} / ${totalCount} (${tilePercent}%)...`
            );
          }, 100);
        },
        onTileComplete: (doneTile, tileDurationMs, completedCount, total) => {
          stopIntraTileTimer();
          tileDurations.push(tileDurationMs);

          const pixelArea = doneTile.padW * doneTile.padH;
          const prevAreaMs = lastTileMsByAreaRef.current.get(pixelArea);
          lastTileMsByAreaRef.current.set(
            pixelArea,
            prevAreaMs !== undefined ? prevAreaMs * 0.4 + tileDurationMs * 0.6 : tileDurationMs
          );

          const avgMs =
            tileDurations.reduce((sum, d) => sum + d, 0) / tileDurations.length;
          const remaining = Math.max(0, total - completedCount);
          const totalPercent =
            total > 0 ? Math.min(100, Math.round((completedCount / total) * 100)) : 100;

          setHasOutput(true);
          setOutputVersion((v) => v + 1);
          setTiles((prev) =>
            prev.map((t) =>
              t.index === doneTile.index ? { ...t, status: 'done' } : t
            )
          );
          setStatusText(
            completedCount < total
              ? `Upscaling tile ${completedCount} / ${total} (100%)...`
              : null
          );
          setTelemetry({
            completedTiles: completedCount,
            totalTiles: total,
            progressPct: totalPercent,
            tileProgressPct: 100,
            elapsedMs: performance.now() - runStartMs,
            avgMsPerTile: avgMs,
            etaMs: remaining * avgMs,
          });
        },
      });

      stopIntraTileTimer();
      stopElapsedTimer();
      setStatusText(null);
      setTelemetry((prev) =>
        result.cancelled
          ? {
              ...prev,
              completedTiles: 0,
              progressPct: 0,
              tileProgressPct: 0,
              elapsedMs: 0,
              avgMsPerTile: 0,
              etaMs: 0,
            }
          : {
              ...prev,
              progressPct: 100,
              tileProgressPct: 100,
              elapsedMs: performance.now() - runStartMs,
              etaMs: 0,
            }
      );
      if (!result.cancelled) {
        pushUndoSnapshot(preUpscaleSnapshot);
      }
      setPhase(result.cancelled ? 'cancelled' : 'completed');
    } catch (err) {
      stopIntraTileTimer();
      stopElapsedTimer();
      setStatusText(null);
      const classified = classifyEngineError(err);
      setEngineError(classified);
      setPhase('error');
    } finally {
      stopIntraTileTimer();
      abortControllerRef.current = null;
    }
  }, [sourceImage, cropMode, cropRegion, tileSize, overlap, stopElapsedTimer, stopIntraTileTimer, captureSnapshot, pushUndoSnapshot]);

  const handleCancelUpscale = useCallback(() => {
    setIsCancelling(true);
    stopIntraTileTimer();
    abortControllerRef.current?.abort();
  }, [stopIntraTileTimer]);

  useEffect(() => {
    if (phase !== 'running') {
      setIsCancelling(false);
    }
  }, [phase]);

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
    const filename = buildExportFilename(sourceImage, exportFormat);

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
  }, [sourceImage, hasOutput, exportFormat, exportQuality]);

  const isRunning = phase === 'running';
  const isDownloading = downloadState.active;
  const isModelPreparing =
    (isDownloading || isHydratingCache || isModelLoading) &&
    !isSessionReady &&
    !engineError &&
    webGpuSupported !== false;
  const isFullUpscaleCompleted = Boolean(
    phase === 'completed' && hasOutput && !outputWasCropped && !cropMode
  );
  const canStartUpscale = Boolean(
    webGpuSupported !== false &&
      modelMeta &&
      isSessionReady &&
      sourceImage &&
      !isModelLoading &&
      !isDownloading &&
      !isRunning &&
      !isFullUpscaleCompleted
  );

  const openMobileDrawer = useCallback((mode: Exclude<MobileDrawerMode, null>) => {
    setMobileDrawer(mode);
  }, []);

  if (isMobile) {
    const modelStatusDotClass =
      webGpuSupported === false || engineError
        ? 'bg-[#e5484d]'
        : isDownloading || isModelLoading || isHydratingCache
          ? 'bg-[#e5a00d] animate-pulse'
          : isSessionReady
            ? 'bg-[#8cc71a]'
            : 'bg-[#71717a]';

    const modelStatusLabel =
      webGpuSupported === false
        ? 'WebGPU unavailable — tap to view details'
        : engineError
          ? 'Engine error — tap to view details'
          : isDownloading
            ? 'Downloading model — tap to view progress'
            : isModelLoading || isHydratingCache
              ? 'Loading model — tap to view status'
              : isSessionReady
                ? 'Model ready (WebGPU NCHW) — tap for settings'
                : 'Model not loaded — tap to load';

    return (
      <div className="h-[100dvh] w-screen overflow-hidden flex flex-col bg-[#0d0d0f] text-[#f4f4f6]">
        {/* Mobile Compact Top Bar */}
        <header className="relative overflow-hidden studio-brand-bar px-3 bg-[#121216] border-b border-[#26262c] flex items-center justify-between gap-2 shrink-0 select-none">
          <OpticalLensBackdrop />

          <div
            aria-label="HYPR SCALE"
            className="relative z-10 inline-flex items-baseline gap-[7px] text-[17.5px] leading-none whitespace-nowrap shrink-0"
            style={{ fontFamily: "'Montserrat', sans-serif" }}
          >
            {/* Subtle reflected shadow cast onto the slanted backdrop below */}
            <div
              aria-hidden="true"
              className="studio-brand-reflection pointer-events-none select-none absolute bottom-0 left-0 inline-flex items-baseline gap-[7px] leading-none whitespace-nowrap"
            >
              <span className="leading-none uppercase font-semibold italic tracking-[0.08em] text-[#8cc71a]">
                HYPR
              </span>
              <span className="isolate inline-flex items-baseline gap-[0.08em] leading-none uppercase not-italic text-[#d4d4d8]">
                <span className="relative inline-block z-[5] scale-letter-first text-[0.72em] leading-none" style={{ fontWeight: 300, fontVariationSettings: '"wght" 300' }}>S</span>
                <span className="relative inline-block z-[4] scale-letter-emerge text-[0.84em] leading-none" style={{ fontWeight: 318, fontVariationSettings: '"wght" 318', animationDelay: '240ms' }}>C</span>
                <span className="relative inline-block z-[3] scale-letter-emerge text-[0.96em] leading-none" style={{ fontWeight: 336, fontVariationSettings: '"wght" 336', animationDelay: '340ms' }}>A</span>
                <span className="relative inline-block z-[2] scale-letter-emerge text-[1.08em] leading-none" style={{ fontWeight: 354, fontVariationSettings: '"wght" 354', animationDelay: '440ms' }}>L</span>
                <span className="relative inline-block z-[1] scale-letter-emerge text-[1.22em] leading-none" style={{ fontWeight: 372, fontVariationSettings: '"wght" 372', animationDelay: '540ms' }}>E</span>
              </span>
            </div>

            <span className="relative z-10 leading-none uppercase font-semibold italic tracking-[0.08em] text-[#8cc71a] studio-brand-shadow-hypr">
              HYPR
            </span>
            <span
              aria-hidden="true"
              className="relative z-10 isolate inline-flex items-baseline gap-[0.08em] leading-none uppercase not-italic text-[#d4d4d8] studio-brand-shadow-scale"
            >
              <span className="relative inline-block z-[5] scale-letter-first text-[0.72em] leading-none" style={{ fontWeight: 300, fontVariationSettings: '"wght" 300' }}>S</span>
              <span className="relative inline-block z-[4] scale-letter-emerge text-[0.84em] leading-none" style={{ fontWeight: 318, fontVariationSettings: '"wght" 318', animationDelay: '240ms' }}>C</span>
              <span className="relative inline-block z-[3] scale-letter-emerge text-[0.96em] leading-none" style={{ fontWeight: 336, fontVariationSettings: '"wght" 336', animationDelay: '340ms' }}>A</span>
              <span className="relative inline-block z-[2] scale-letter-emerge text-[1.08em] leading-none" style={{ fontWeight: 354, fontVariationSettings: '"wght" 354', animationDelay: '440ms' }}>L</span>
              <span className="relative inline-block z-[1] scale-letter-emerge text-[1.22em] leading-none" style={{ fontWeight: 372, fontVariationSettings: '"wght" 372', animationDelay: '540ms' }}>E</span>
            </span>
          </div>

          <div className="relative z-10 flex items-center gap-2 shrink-0">
            <a
              href="https://hyprframe.com/#top"
              className="group inline-flex items-center gap-1 px-2.5 py-1.5 rounded-[4px] bg-[#131317]/75 backdrop-blur-sm border border-[#2a2a32] text-[11px] font-medium leading-none text-[#a1a1aa] active:text-[#f4f4f6] active:border-[rgba(140,199,26,0.45)] transition-colors whitespace-nowrap"
            >
              <ArrowLeft className="w-3 h-3 text-[#a1a1aa] group-active:text-[#8cc71a] shrink-0" />
              <span>Back to Web</span>
            </a>

            <button
              type="button"
              onClick={() => openMobileDrawer('settings')}
              aria-label={modelStatusLabel}
              title={modelStatusLabel}
              className="w-8 h-8 rounded-[4px] bg-[#131317]/75 backdrop-blur-sm border border-[#2a2a32] active:border-[#3c3c48] inline-flex items-center justify-center shrink-0"
            >
              <span className={`w-2.5 h-2.5 rounded-full ${modelStatusDotClass}`} />
            </button>
          </div>
        </header>

        {/* Compact Status Alert Strip on Mobile (WebGPU missing or Engine Error) */}
        {(webGpuSupported === false || engineError) && (
          <button
            type="button"
            onClick={() => openMobileDrawer('settings')}
            className={`w-full px-3 py-2 border-b text-left flex items-center justify-between gap-2 shrink-0 ${
              webGpuSupported === false
                ? 'bg-[#e5a00d]/10 border-[#e5a00d]/25 text-[#f5c451]'
                : 'bg-[#e5484d]/10 border-[#e5484d]/30 text-[#ff8a8e]'
            }`}
          >
            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium min-w-0">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">
                {webGpuSupported === false
                  ? 'WebGPU required to run HYPR SCALE'
                  : engineError?.title ?? 'Engine error'}
              </span>
            </span>
            <span className="text-[10.5px] font-mono underline shrink-0">Details</span>
          </button>
        )}

        {/* Primary Main Stage */}
        <div className="flex-1 min-h-0 flex flex-col relative">
          {/* Mobile Centered Model Loading Pop-up (< 768px only) */}
          {(() => {
            const showMobileLoadingBanner =
              (isDownloading || isHydratingCache || isModelLoading) && !isSessionReady;
            const mobilePct = isSessionReady ? 100 : engineLoadPct;
            const bannerText = isDownloading
              ? 'Loading AI model...'
              : 'Initializing AI engine...';

            return (
              <div
                role="status"
                aria-live="polite"
                aria-hidden={!showMobileLoadingBanner}
                className={`fixed inset-0 z-40 flex items-center justify-center p-5 pointer-events-none transition-[opacity,transform] duration-250 ease-out ${
                  showMobileLoadingBanner
                    ? 'opacity-100 scale-100'
                    : 'opacity-0 scale-95'
                }`}
              >
                <div className="w-full max-w-[340px] rounded-[12px] border border-[rgba(140,199,26,0.35)] bg-[rgba(22,22,27,0.95)] backdrop-blur-[10px] shadow-[0_18px_44px_rgba(0,0,0,0.72)] overflow-hidden">
                  <div className="px-4 py-3.5 flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <Loader2
                        className="w-4 h-4 text-[#8cc71a] animate-spin shrink-0"
                        aria-hidden="true"
                      />
                      <span className="text-[13px] font-medium text-[#f4f4f6] truncate">
                        {bannerText}
                      </span>
                    </div>

                    <span className="text-[13px] font-mono font-semibold tabular-nums text-[#8cc71a] shrink-0">
                      {mobilePct}%
                    </span>
                  </div>

                  {/* Bottom Edge Lime Progress Bar */}
                  <div className="w-full h-[3px] bg-[#26262c]/80 overflow-hidden">
                    <div
                      className="h-full w-full bg-[#8cc71a] origin-left transition-transform duration-150 ease-out"
                      style={{
                        transform: `scaleX(${Math.max(0.02, mobilePct / 100)})`,
                      }}
                    />
                  </div>
                </div>
              </div>
            );
          })()}

          <div
            className={`flex-1 min-h-0 flex flex-col transition-[filter,opacity] duration-300 ease-in-out ${
              isModelPreparing
                ? 'grayscale opacity-45 pointer-events-none'
                : 'grayscale-0 opacity-100'
            }`}
          >
            <ViewportStage
              isMobile
              sourceImage={sourceImage}
              isLoadingImage={isLoadingImage}
              outputCanvasRef={outputCanvasRef}
              outputVersion={outputVersion}
              hasOutput={hasOutput}
              hasModel={Boolean(modelMeta && isSessionReady)}
              phase={phase}
              isCancelling={isCancelling}
              tiles={tiles}
              telemetry={telemetry}
              statusText={statusText}
              cropMode={cropMode}
              cropRegion={cropRegion}
              outputRegion={outputRegion}
              editingCrop={editingCrop}
              onChangeCropOrigin={handleChangeCropOrigin}
              onCropDragStart={handleCropDragStart}
              onSetEditingCrop={setEditingCrop}
              onCancelUpscale={handleCancelUpscale}
              onDropFile={handleSelectImageFile}
              onClearImage={handleClearImage}
              onSelectSample={handleSelectSample}
              canUndo={undoStack.length > 0}
              canRedo={redoStack.length > 0}
              onUndo={handleUndo}
              onRedo={handleRedo}
            />
          </div>
        </div>

        {/* Sticky Bottom Action Bar */}
        <div
          className={`shrink-0 bg-[#131317] border-t border-[#24242b] px-3 pt-2.5 pb-[calc(0.625rem+env(safe-area-inset-bottom))] select-none transition-[filter,opacity] duration-300 ease-in-out ${
            isModelPreparing
              ? 'grayscale opacity-45 pointer-events-none'
              : 'grayscale-0 opacity-100'
          }`}
        >
          <div className="flex items-center gap-2">
            <button
              type="button"
              data-tour="mobile-settings"
              onClick={() => openMobileDrawer('settings')}
              aria-label="Open settings and model status"
              className="h-11 px-3 rounded-[4px] bg-[#1c1c22] active:bg-[#26262e] border border-[#2c2c35] text-[#e4e4ea] text-[12px] font-medium inline-flex items-center justify-center gap-1.5 transition-colors whitespace-nowrap shrink-0"
            >
              <SlidersHorizontal className="w-4 h-4 shrink-0 text-[#a1a1aa]" />
              <span>Settings</span>
            </button>

            {!isRunning ? (
              <button
                type="button"
                data-tour="upscale-action"
                disabled={!canStartUpscale}
                onClick={handleStartUpscale}
                className={`flex-1 h-11 px-4 rounded-[4px] font-semibold text-[13px] inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap ${
                  isFullUpscaleCompleted
                    ? 'bg-[#26262c] border border-[#32323c] text-[#7c7c88] cursor-not-allowed'
                    : 'bg-[#8cc71a] active:bg-[#7cb216] text-[#0d0d0f] disabled:opacity-35 disabled:cursor-not-allowed'
                }`}
              >
                <Play className="w-3.5 h-3.5 fill-current shrink-0" />
                <span>{cropMode ? 'Upscale Crop 4×' : 'Upscale 4×'}</span>
              </button>
            ) : (() => {
              const mobileProgressPct =
                telemetry.totalTiles > 0
                  ? Math.max(0, Math.min(100, telemetry.progressPct))
                  : 0;
              return (
                <button
                  type="button"
                  data-tour="upscale-action"
                  disabled={isCancelling}
                  onClick={handleCancelUpscale}
                  className={`relative flex-1 h-11 rounded-[4px] overflow-hidden border font-semibold text-[13px] transition-colors whitespace-nowrap ${
                    isCancelling
                      ? 'bg-[#241316] border-[#e5484d]/50 opacity-75 cursor-wait'
                      : 'bg-[#241316] border-[#e5484d]/60 active:border-[#e5484d]'
                  }`}
                >
                  <span
                    aria-hidden="true"
                    className={`pointer-events-none absolute inset-y-0 left-0 transition-[width,background-color] duration-[180ms] ease-linear ${
                      isCancelling ? 'bg-[#e5484d]/35' : 'bg-[#e5484d]/85'
                    }`}
                    style={{ width: `${mobileProgressPct}%` }}
                  />
                  {isCancelling ? (
                    <span className="relative z-10 inline-flex items-center justify-center gap-2 w-full h-full px-4 text-[#ff8a8e]">
                      <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                      <span>Cancelling...</span>
                    </span>
                  ) : (
                    <>
                      <span className="relative z-10 inline-flex items-center justify-center gap-2 w-full h-full px-4 text-[#ff8a8e]">
                        <Square className="w-3.5 h-3.5 fill-current shrink-0" />
                        <span>Cancel</span>
                      </span>
                      <span
                        aria-hidden="true"
                        style={{ clipPath: `inset(0 ${100 - mobileProgressPct}% 0 0)` }}
                        className="pointer-events-none absolute inset-0 z-20 inline-flex items-center justify-center gap-2 px-4 text-[#ffffff] transition-[clip-path] duration-[180ms] ease-linear"
                      >
                        <Square className="w-3.5 h-3.5 fill-current shrink-0" />
                        <span>Cancel</span>
                      </span>
                    </>
                  )}
                </button>
              );
            })()}

            <button
              type="button"
              data-tour="export"
              disabled={!hasOutput || isRunning || isExporting}
              onClick={() => openMobileDrawer('export')}
              aria-label="Open export options"
              className="h-11 px-3 rounded-[4px] bg-[#1c1c22] active:bg-[#26262e] border border-[#2c2c35] text-[#e4e4ea] text-[12px] font-medium inline-flex items-center justify-center gap-1.5 transition-colors whitespace-nowrap shrink-0 disabled:opacity-35 disabled:cursor-not-allowed"
            >
              <Download className="w-4 h-4 shrink-0 text-[#8cc71a]" />
              <span>Export</span>
            </button>
          </div>
        </div>

        {/* Slide-Up Mobile Settings / Export Drawer */}
        <MobileBottomSheet
          drawer={mobileDrawer}
          onClose={() => setMobileDrawer(null)}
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
          onChangeTileSize={handleChangeTileSize}
          onChangeOverlap={handleChangeOverlap}
          onToggleCropMode={handleToggleCropMode}
          onChangeCropSize={handleChangeCropSize}
          onCenterCrop={handleCenterCrop}
          phase={phase}
          telemetry={telemetry}
          statusText={statusText}
          engineError={engineError}
          hasOutput={hasOutput}
          onDismissError={() => setEngineError(null)}
          onQuickRecoverTile128={handleQuickRecoverTile128}
          exportFormat={exportFormat}
          exportQuality={exportQuality}
          isExporting={isExporting}
          onChangeExportFormat={handleChangeExportFormat}
          onChangeExportQuality={setExportQuality}
          onExportImage={handleExportImage}
        />

        <OnboardingTour
          isSessionReady={isSessionReady}
          hasError={Boolean(engineError) || webGpuSupported === false}
          isMobile
        />
      </div>
    );
  }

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
        onChangeTileSize={handleChangeTileSize}
        onChangeOverlap={handleChangeOverlap}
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
        isCancelling={isCancelling}
        isFullUpscaleCompleted={isFullUpscaleCompleted}
        onDismissError={() => setEngineError(null)}
        onQuickRecoverTile128={handleQuickRecoverTile128}
        exportFormat={exportFormat}
        exportQuality={exportQuality}
        isExporting={isExporting}
        onChangeExportFormat={handleChangeExportFormat}
        onChangeExportQuality={setExportQuality}
        onExportImage={handleExportImage}
      />

      <div className="relative flex-1 min-w-0 h-full flex">
        <div
          className={`flex-1 min-w-0 h-full flex transition-[filter,opacity] duration-300 ease-in-out ${
            isModelPreparing
              ? 'grayscale opacity-45 pointer-events-none'
              : 'grayscale-0 opacity-100'
          }`}
        >
          <ViewportStage
            sourceImage={sourceImage}
            isLoadingImage={isLoadingImage}
            outputCanvasRef={outputCanvasRef}
            outputVersion={outputVersion}
            hasOutput={hasOutput}
            hasModel={Boolean(modelMeta && isSessionReady)}
            phase={phase}
            isCancelling={isCancelling}
            tiles={tiles}
            telemetry={telemetry}
            statusText={statusText}
            cropMode={cropMode}
            cropRegion={cropRegion}
            outputRegion={outputRegion}
            editingCrop={editingCrop}
            onChangeCropOrigin={handleChangeCropOrigin}
            onCropDragStart={handleCropDragStart}
            onSetEditingCrop={setEditingCrop}
            onCancelUpscale={handleCancelUpscale}
            onDropFile={handleSelectImageFile}
            onClearImage={handleClearImage}
            onSelectSample={handleSelectSample}
            canUndo={undoStack.length > 0}
            canRedo={redoStack.length > 0}
            onUndo={handleUndo}
            onRedo={handleRedo}
          />
        </div>

        {/* Desktop Centered Model Initialization Overlay (Full-Color Above Dimmed Canvas) */}
        {isModelPreparing && (() => {
          const overlayPct = isSessionReady ? 100 : engineLoadPct;

          return (
            <div
              role="status"
              aria-live="polite"
              className="hidden md:flex absolute inset-0 z-30 items-center justify-center p-6 pointer-events-none"
            >
              <div className="bg-[#131317]/92 backdrop-blur-md border border-[#2a2a32] rounded-xl px-6 py-5 shadow-2xl max-w-sm w-full space-y-3.5">
                <div className="flex items-center justify-between gap-4">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Loader2 className="w-4 h-4 text-[#8cc71a] animate-spin shrink-0" />
                    <span className="text-[12px] font-mono font-semibold uppercase tracking-[0.1em] text-[#f4f4f6] truncate">
                      {isDownloading ? 'LOADING AI ENGINE' : 'RESTORING AI ENGINE'}
                    </span>
                  </div>
                  <span className="font-mono font-semibold text-sm sm:text-base tabular-nums text-[#8cc71a] shrink-0">
                    {overlayPct}%
                  </span>
                </div>

                <p className="text-[12.5px] leading-relaxed text-[#a1a1aa]">
                  {isDownloading
                    ? 'Downloading neural weights locally. Please wait — this only happens once.'
                    : 'Preparing cached model in GPU memory. Please wait a moment…'}
                </p>

                <div className="relative w-full h-[3px] bg-[#26262c] rounded-full overflow-hidden">
                  <div
                    className="h-full bg-[#8cc71a] rounded-full transition-[width] duration-150 ease-out"
                    style={{ width: `${overlayPct}%` }}
                  />
                </div>
              </div>
            </div>
          );
        })()}
      </div>

      <OnboardingTour
        isSessionReady={isSessionReady}
        hasError={Boolean(engineError) || webGpuSupported === false}
        isMobile={false}
      />
    </div>
  );
}
