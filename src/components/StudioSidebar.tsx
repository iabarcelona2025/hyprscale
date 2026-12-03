import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  CloudDownload,
  Cpu,
  Crop,
  Download,
  HardDrive,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  Square,
  Trash2,
  X,
} from 'lucide-react';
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
  TileSize,
} from '../types/upscaler';
import { buildExportFilename, formatBytesMb, formatDuration } from '../lib/samples';
import { SCALE_FACTOR } from '../lib/onnxEngine';
import { HoverTooltip, InfoTooltip } from './InfoTooltip';
import { OpticalLensBackdrop } from './OpticalLensBackdrop';

interface StudioSidebarProps {
  // Model state
  modelMeta: ModelMeta | null;
  isModelLoading: boolean;
  isHydratingCache: boolean;
  downloadState: ModelDownloadState;
  cacheEnabled: boolean;
  hasCachedModel: boolean;
  webGpuSupported: boolean | null;
  webGpuNotice: string | null;
  isSessionReady: boolean;
  notice: string | null;
  onLoadRemoteModel: () => void;
  onCancelModelDownload: () => void;
  onToggleCache: (enabled: boolean) => void;
  onClearCache: () => void;

  // Source image state (metadata only; upload lives in main viewport)
  sourceImage: SourceImageData | null;

  // Inference settings
  tileSize: TileSize;
  overlap: TileOverlap;
  cropMode: boolean;
  cropSize: CropSize;
  cropRegion: CropRegion | null;
  estimatedTileCount: number;
  onChangeTileSize: (size: TileSize) => void;
  onChangeOverlap: (overlap: TileOverlap) => void;
  onToggleCropMode: (enabled: boolean) => void;
  onChangeCropSize: (size: CropSize) => void;
  onCenterCrop: () => void;

  // Execution & telemetry
  phase: InferencePhase;
  telemetry: InferenceTelemetry;
  statusText: string | null;
  engineError: EngineError | null;
  hasOutput: boolean;
  onStartUpscale: () => void;
  onCancelUpscale: () => void;
  isCancelling: boolean;
  isFullUpscaleCompleted: boolean;
  onDismissError: () => void;
  onQuickRecoverTile128: () => void;

  // Export
  exportFormat: ExportFormat;
  exportQuality: number;
  isExporting: boolean;
  onChangeExportFormat: (format: ExportFormat) => void;
  onChangeExportQuality: (quality: number) => void;
  onExportImage: () => void;
}

const TILE_SIZES: TileSize[] = [128, 192, 256];
const OVERLAPS: TileOverlap[] = [8, 16, 24];
const CROP_SIZES: CropSize[] = [128, 256];

export const StudioSidebar: React.FC<StudioSidebarProps> = ({
  modelMeta,
  isModelLoading,
  isHydratingCache,
  downloadState,
  cacheEnabled,
  hasCachedModel,
  webGpuSupported,
  webGpuNotice,
  isSessionReady,
  notice,
  onLoadRemoteModel,
  onCancelModelDownload,
  onToggleCache,
  onClearCache,
  sourceImage,
  tileSize,
  overlap,
  cropMode,
  cropSize,
  cropRegion,
  estimatedTileCount,
  onChangeTileSize,
  onChangeOverlap,
  onToggleCropMode,
  onChangeCropSize,
  onCenterCrop,
  phase,
  telemetry,
  statusText,
  engineError,
  hasOutput,
  onStartUpscale,
  onCancelUpscale,
  isCancelling,
  isFullUpscaleCompleted,
  onDismissError,
  onQuickRecoverTile128,
  exportFormat,
  exportQuality,
  isExporting,
  onChangeExportFormat,
  onChangeExportQuality,
  onExportImage,
}) => {
  const [centerSpinCount, setCenterSpinCount] = useState(0);
  const isRunning = phase === 'running';
  const isDownloading = downloadState.active;
  const hasImage = Boolean(sourceImage);
  const isModelPreparing =
    (isDownloading || isHydratingCache || isModelLoading) &&
    !isSessionReady &&
    !engineError &&
    webGpuSupported !== false;
  const canStart = Boolean(
    webGpuSupported !== false &&
      modelMeta &&
      isSessionReady &&
      sourceImage &&
      !isModelLoading &&
      !isDownloading &&
      !isRunning &&
      !isFullUpscaleCompleted
  );

  const downloadPct =
    downloadState.totalBytes && downloadState.totalBytes > 0
      ? Math.min(100, Math.round((downloadState.downloadedBytes / downloadState.totalBytes) * 100))
      : null;

  const targetInputW = cropMode && cropRegion ? cropRegion.width : sourceImage?.width ?? 0;
  const targetInputH = cropMode && cropRegion ? cropRegion.height : sourceImage?.height ?? 0;
  const targetOutW = targetInputW * SCALE_FACTOR;
  const targetOutH = targetInputH * SCALE_FACTOR;

  const progressPct =
    telemetry.totalTiles > 0 ? Math.max(0, Math.min(100, telemetry.progressPct)) : 0;

  const [isHoveringCancel, setIsHoveringCancel] = useState(false);
  const runStartedAtRef = useRef<number>(0);

  useEffect(() => {
    if (isRunning) {
      runStartedAtRef.current = performance.now();
      setIsHoveringCancel(false);
    } else {
      setIsHoveringCancel(false);
    }
  }, [isRunning]);

  const showCancelRollover = isRunning && !isCancelling && isHoveringCancel;

  const exportFilename = buildExportFilename(sourceImage, exportFormat);

  return (
    <aside className="w-[320px] shrink-0 h-full bg-[#16161a] border-r border-[#26262c] flex flex-col select-none">
      {/* Studio Brand Header */}
      <div className="relative studio-brand-bar px-4 border-b border-[#26262c] bg-[#121216] flex items-center justify-center shrink-0 overflow-hidden">
        <OpticalLensBackdrop />
        <div
          aria-label="HYPR SCALE"
          className="relative z-10 inline-flex items-baseline gap-[8px] text-[22px] leading-none whitespace-nowrap"
          style={{ fontFamily: "'Montserrat', sans-serif" }}
        >
          {/* Subtle reflected shadow cast onto the mosaic tiles below */}
          <div
            aria-hidden="true"
            className="studio-brand-reflection pointer-events-none select-none absolute bottom-0 left-0 inline-flex items-baseline gap-[8px] leading-none whitespace-nowrap"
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
      </div>

      {/* Back to Web Bar (directly below logo divider) */}
      <div className="px-4 py-2 border-b border-[#26262c] shrink-0">
        <a
          href="https://hyprframe.com/#top"
          className="group inline-flex items-center gap-1.5 px-[10px] py-[5px] rounded-[4px] bg-[#16161b] border border-[#2a2a32] text-[12px] font-medium leading-none text-[#a1a1aa] hover:text-[#f4f4f6] focus-visible:text-[#f4f4f6] hover:border-[rgba(140,199,26,0.45)] focus-visible:border-[rgba(140,199,26,0.45)] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a] transition-colors duration-150"
        >
          <ArrowLeft className="w-3.5 h-3.5 text-[#a1a1aa] group-hover:text-[#8cc71a] group-focus-visible:text-[#8cc71a] transition-colors duration-150 shrink-0" />
          <span>Back to Web</span>
        </a>
      </div>

      {/* Scrollable Studio Control Rail */}
      <div className="flex-1 overflow-y-auto divide-y divide-[#26262c]">
        {/* 1. Model Status & Backend */}
        <section className="p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[12px] font-semibold text-[#f4f4f6] tracking-wide">
              Model Engine
            </h2>
            {webGpuSupported === false ? (
              <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-[11px] font-mono font-medium rounded-[3px] border whitespace-nowrap bg-[#e5a00d]/10 text-[#f5c451] border-[#e5a00d]/30">
                <AlertTriangle className="w-3 h-3 shrink-0" />
                WebGPU required
              </span>
            ) : isSessionReady ? (
              <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-[11px] font-mono font-medium rounded-[3px] border whitespace-nowrap bg-[#8cc71a]/12 text-[#8cc71a] border-[#8cc71a]/35">
                <Cpu className="w-3 h-3 shrink-0" />
                WebGPU · NCHW
              </span>
            ) : isDownloading ? (
              <span className="text-[11px] font-mono text-[#8cc71a]">Downloading</span>
            ) : (
              <span className="text-[11px] font-mono text-[#8e8e98]">No model</span>
            )}
          </div>

          {/* Primary Model Status / Hugging Face Auto-Download Panel */}
          {webGpuSupported === false ? (
            <div className="p-3 rounded-[4px] bg-[#e5a00d]/10 border border-[#e5a00d]/30 space-y-1.5">
              <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[#f5c451]">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>WebGPU Unavailable</span>
              </div>
              <p className="text-[11px] text-[#f5c451]/90 leading-relaxed">
                {webGpuNotice ??
                  'WebGPU is required to run HYPR SCALE. Please use a WebGPU-capable browser such as Chrome, Edge, Brave, or Safari 18+.'}
              </p>
            </div>
          ) : (
            <div
              className={`rounded-[4px] border bg-[#121216] transition-colors ${
                !isDownloading && !isModelLoading && !isHydratingCache && modelMeta
                  ? 'border-[rgba(140,199,26,0.25)] px-3 py-2.5'
                  : 'border-[#2e2e36] p-3 space-y-2.5'
              }`}
            >
              {isDownloading ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[12px] font-medium text-[#f4f4f6] inline-flex items-center gap-1.5 min-w-0">
                      <CloudDownload className="w-3.5 h-3.5 text-[#8cc71a] shrink-0" />
                      <span className="truncate">Downloading model...</span>
                    </span>
                    <button
                      type="button"
                      onClick={onCancelModelDownload}
                      className="inline-flex items-center gap-0.5 text-[11px] text-[#8e8e98] hover:text-[#ff8a8e] transition-colors shrink-0"
                    >
                      <X className="w-3 h-3" />
                      Cancel
                    </button>
                  </div>

                  <div className="w-full h-1.5 bg-[#26262c] rounded-[2px] overflow-hidden">
                    <div
                      className="h-full bg-[#8cc71a] transition-transform duration-150 origin-left"
                      style={{
                        width: '100%',
                        transform: `scaleX(${downloadPct !== null ? downloadPct / 100 : 0.25})`,
                      }}
                    />
                  </div>

                  <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-[#8e8e98]">
                    <span>
                      {formatBytesMb(downloadState.downloadedBytes)}
                      {downloadState.totalBytes
                        ? ` / ${formatBytesMb(downloadState.totalBytes)}`
                        : ' downloaded'}
                    </span>
                    <span className="text-[#8cc71a] font-medium">
                      {downloadPct !== null ? `${downloadPct}%` : 'Streaming'}
                    </span>
                  </div>
                </div>
              ) : isModelLoading || isHydratingCache ? (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-2 text-[12px] font-medium text-[#f4f4f6]">
                    <span className="w-3.5 h-3.5 rounded-full border-2 border-[#8cc71a] border-t-transparent animate-spin shrink-0" />
                    <span>
                      {isHydratingCache ? 'Restoring cached model...' : 'Initializing ONNX session...'}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#8e8e98]">
                    Compiling WebGPU NCHW execution graph
                  </p>
                </div>
              ) : modelMeta ? (
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-[#8cc71a] shrink-0" />
                  <span className="text-[13px] font-medium text-[#f4f4f6] leading-none">
                    Model ready
                  </span>
                </div>
              ) : (
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-[#8e8e98]">
                    <span className="font-mono text-[#c5c5cf] truncate">
                      4x-nomos2-hq-atd-fp32.onnx
                    </span>
                    <span className="font-mono shrink-0">~141 MB</span>
                  </div>
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={onLoadRemoteModel}
                    className="w-full h-8 px-3 rounded-[4px] bg-[#222229] hover:bg-[#2c2c35] border border-[#35353f] text-[#f4f4f6] text-[12px] font-medium inline-flex items-center justify-center gap-1.5 transition-colors disabled:opacity-40 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                  >
                    <CloudDownload className="w-3.5 h-3.5 text-[#8cc71a] shrink-0" />
                    Load Model
                  </button>
                </div>
              )}
            </div>
          )}

          {/* IndexedDB Cache Controls */}
          <div className="flex items-center justify-between gap-2 pt-0.5">
            <HoverTooltip content="Saves the 141 MB AI model inside your browser's local storage so future visits load instantly without re-downloading it.">
              <label className="inline-flex items-center gap-2 cursor-pointer text-[12px] text-[#c5c5cf]">
                <input
                  type="checkbox"
                  checked={cacheEnabled}
                  disabled={isRunning || isDownloading || webGpuSupported === false}
                  onChange={(e) => onToggleCache(e.target.checked)}
                  className="w-3.5 h-3.5 accent-[#8cc71a] rounded-[2px] bg-[#101014] border border-[#35353f]"
                />
                <span className="flex items-center gap-1.5">
                  <HardDrive className="w-3.5 h-3.5 text-[#8e8e98]" />
                  Cache in IndexedDB
                </span>
              </label>
            </HoverTooltip>

            {hasCachedModel && (
              <HoverTooltip content="Deletes the saved 141 MB model from your browser storage to free up space or force a fresh download on next reload.">
                <button
                  type="button"
                  disabled={isRunning || isDownloading}
                  onClick={onClearCache}
                  className="inline-flex items-center gap-1 text-[11px] text-[#8e8e98] hover:text-[#e5484d] transition-colors whitespace-nowrap disabled:opacity-40"
                >
                  <Trash2 className="w-3 h-3" />
                  Clear Cache
                </button>
              </HoverTooltip>
            )}
          </div>

          {notice && (
            <div className="p-2.5 rounded-[4px] bg-[#e5a00d]/10 border border-[#e5a00d]/30 text-[11px] text-[#f5c451] leading-relaxed">
              {notice}
            </div>
          )}
        </section>

        {/* Desaturated & Dimmed Controls While Model Is Preparing */}
        <div
          className={`divide-y divide-[#26262c] transition-[filter,opacity] duration-300 ease-in-out ${
            isModelPreparing
              ? 'grayscale opacity-45 pointer-events-none'
              : 'grayscale-0 opacity-100'
          }`}
        >
        {/* 2. Inference Settings */}
        <section
          aria-disabled={!hasImage}
          className={`p-4 space-y-3.5 transition-opacity duration-200 ${
            !hasImage ? 'opacity-45 pointer-events-none' : ''
          }`}
        >
          <div className="flex items-center justify-between">
            <h2 className="text-[12px] font-semibold text-[#f4f4f6] tracking-wide">
              Inference Settings
            </h2>
            {sourceImage && (
              <span className="text-[11px] font-mono tabular-nums text-[#8e8e98]">
                {estimatedTileCount} {estimatedTileCount === 1 ? 'tile' : 'tiles'}
              </span>
            )}
          </div>

          {/* Tile Size */}
          <div data-tour="tile-size" className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-[#8e8e98]">
              <span className="inline-flex items-center gap-[6px]">
                <Layers className="w-3 h-3 shrink-0" />
                <span>Tile Size</span>
                <InfoTooltip
                  label="Tile Size"
                  content="Controls the size of each square chunk processed by the AI. Larger tiles (256 px) can be faster on powerful GPUs; smaller tiles (128 px) use less VRAM and prevent out-of-memory errors."
                />
              </span>
              <span className="font-mono tabular-nums">
                {tileSize * SCALE_FACTOR} px out
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1 p-1 bg-[#101014] border border-[#26262c] rounded-[4px]">
              {TILE_SIZES.map((size) => (
                <button
                  key={size}
                  type="button"
                  disabled={isRunning || !hasImage}
                  onClick={() => onChangeTileSize(size)}
                  className={`py-1.5 text-[11px] font-mono tabular-nums rounded-[3px] transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a] ${
                    tileSize === size
                      ? 'bg-[#26262c] text-[#f4f4f6] font-medium'
                      : 'text-[#8e8e98] hover:text-[#e4e4ea]'
                  } disabled:opacity-40`}
                >
                  {size} px
                </button>
              ))}
            </div>
          </div>

          {/* Tile Overlap */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-[#8e8e98]">
              <span className="inline-flex items-center gap-[6px]">
                <span>Tile Overlap (Padding)</span>
                <InfoTooltip
                  label="Tile Overlap (Padding)"
                  content="Extra border pixels shared between adjacent tiles during inference and cropped before stitching. Higher values (16–24 px) eliminate visible grid seams at a slight speed cost."
                />
              </span>
              <span className="font-mono tabular-nums">{overlap * SCALE_FACTOR} px trim</span>
            </div>
            <div className="grid grid-cols-3 gap-1 p-1 bg-[#101014] border border-[#26262c] rounded-[4px]">
              {OVERLAPS.map((ov) => (
                <button
                  key={ov}
                  type="button"
                  disabled={isRunning || !hasImage}
                  onClick={() => onChangeOverlap(ov)}
                  className={`py-1.5 text-[11px] font-mono tabular-nums rounded-[3px] transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a] ${
                    overlap === ov
                      ? 'bg-[#26262c] text-[#f4f4f6] font-medium'
                      : 'text-[#8e8e98] hover:text-[#e4e4ea]'
                  } disabled:opacity-40`}
                >
                  {ov} px
                </button>
              ))}
            </div>
          </div>

          {/* Quick-Test Crop */}
          <div data-tour="quick-crop" className="space-y-2 pt-0.5">
            <div className="flex items-center justify-between">
              <label className="inline-flex items-center gap-2 cursor-pointer text-[12px] text-[#e4e4ea]">
                <input
                  type="checkbox"
                  checked={cropMode}
                  disabled={isRunning || !hasImage}
                  onChange={(e) => onToggleCropMode(e.target.checked)}
                  className="w-3.5 h-3.5 accent-[#8cc71a] rounded-[2px]"
                />
                <span className="inline-flex items-center gap-1.5">
                  <Crop className="w-3.5 h-3.5 text-[#8cc71a]" />
                  Sample
                </span>
              </label>
              {cropMode && sourceImage && (
                <button
                  type="button"
                  disabled={isRunning || !hasImage}
                  onClick={() => {
                    setCenterSpinCount((c) => c + 1);
                    onCenterCrop();
                  }}
                  aria-label="Center sample crop"
                  title="Center sample crop"
                  className="p-1 rounded-[3px] inline-flex items-center justify-center text-[#8e8e98] hover:text-[#f4f4f6] active:scale-90 transition-colors disabled:opacity-40"
                >
                  <RotateCcw
                    key={centerSpinCount}
                    className={`w-3.5 h-3.5 ${centerSpinCount > 0 ? 'animate-ccw-spin-once' : ''}`}
                  />
                </button>
              )}
            </div>

            {cropMode && (
              <div className="space-y-2 pl-5">
                <div className="grid grid-cols-2 gap-1 p-1 bg-[#101014] border border-[#26262c] rounded-[4px]">
                  {CROP_SIZES.map((sz) => (
                    <button
                      key={sz}
                      type="button"
                      disabled={isRunning || !hasImage}
                      onClick={() => onChangeCropSize(sz)}
                      className={`py-1 text-[11px] font-mono tabular-nums rounded-[3px] transition-colors whitespace-nowrap ${
                        cropSize === sz
                          ? 'bg-[#26262c] text-[#f4f4f6] font-medium'
                          : 'text-[#8e8e98] hover:text-[#e4e4ea]'
                      } disabled:opacity-40`}
                    >
                      {sz} × {sz}
                    </button>
                  ))}
                </div>
                {cropRegion && (
                  <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-[#8e8e98]">
                    <span>
                      Origin ({cropRegion.x}, {cropRegion.y})
                    </span>
                    <span className="text-[#8cc71a]">
                      → {targetOutW} × {targetOutH}
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        {/* 4. Action & Live Telemetry */}
        <section className="p-4 space-y-3">
          <div data-tour="upscale-action" className="flex items-center gap-2">
            {!isRunning ? (
              <button
                type="button"
                disabled={!canStart}
                onClick={onStartUpscale}
                className={`flex-1 h-10 px-4 rounded-[4px] font-semibold text-[13px] inline-flex items-center justify-center gap-2 transition-colors duration-150 whitespace-nowrap focus-visible:outline-none ${
                  isFullUpscaleCompleted
                    ? 'bg-[#26262c] border border-[#32323c] text-[#7c7c88] cursor-not-allowed'
                    : 'bg-[#8cc71a] hover:bg-[#9bd625] active:bg-[#7cb216] text-[#0d0d0f] disabled:opacity-35 disabled:cursor-not-allowed focus-visible:ring-2 focus-visible:ring-[#8cc71a] focus-visible:ring-offset-2 focus-visible:ring-offset-[#16161a]'
                }`}
              >
                <Play className="w-3.5 h-3.5 fill-current shrink-0" />
                {cropMode ? 'Upscale Crop 4×' : 'Upscale 4×'}
              </button>
            ) : (
              <button
                type="button"
                disabled={isCancelling}
                onClick={onCancelUpscale}
                onMouseEnter={() => {
                  if (!isCancelling) setIsHoveringCancel(true);
                }}
                onMouseMove={() => {
                  if (
                    !isCancelling &&
                    !isHoveringCancel &&
                    performance.now() - runStartedAtRef.current > 250
                  ) {
                    setIsHoveringCancel(true);
                  }
                }}
                onMouseLeave={() => setIsHoveringCancel(false)}
                onFocus={() => {
                  if (!isCancelling) setIsHoveringCancel(true);
                }}
                onBlur={() => setIsHoveringCancel(false)}
                aria-label={isCancelling ? 'Cancelling upscale' : 'Cancel upscale'}
                className={`relative flex-1 h-10 rounded-[4px] overflow-hidden border font-semibold text-[13px] transition-colors duration-150 whitespace-nowrap focus-visible:outline-none ${
                  isCancelling
                    ? 'bg-[#241316] border-[#e5484d]/50 opacity-75 cursor-wait'
                    : showCancelRollover
                      ? 'bg-[#261316] border-[#e5484d]/80 focus-visible:ring-2 focus-visible:ring-[#e5484d]'
                      : 'bg-[#1c1c22] border-[#8cc71a]/50 focus-visible:ring-2 focus-visible:ring-[#8cc71a]'
                }`}
              >
                {/* Live filling progress bar inside the Upscale 4x button (keeps advancing on rollover until clicked) */}
                <span
                  aria-hidden="true"
                  className={`pointer-events-none absolute inset-y-0 left-0 transition-[width,background-color] duration-[180ms] ease-linear ${
                    isCancelling
                      ? 'bg-[#e5484d]/35'
                      : showCancelRollover
                        ? 'bg-[#e5484d]'
                        : 'bg-[#8cc71a]'
                  }`}
                  style={{ width: `${progressPct}%` }}
                />

                {isCancelling ? (
                  <span className="relative z-10 inline-flex items-center justify-center gap-2 w-full h-full px-4 text-[#ff8a8e]">
                    <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                    <span>Cancelling...</span>
                  </span>
                ) : showCancelRollover ? (
                  <>
                    <span className="relative z-10 inline-flex items-center justify-center gap-2 w-full h-full px-4 text-[#ff8a8e]">
                      <Square className="w-3.5 h-3.5 fill-current shrink-0" />
                      <span>Cancel Upscale</span>
                    </span>
                    <span
                      aria-hidden="true"
                      style={{ clipPath: `inset(0 ${100 - progressPct}% 0 0)` }}
                      className="pointer-events-none absolute inset-0 z-20 inline-flex items-center justify-center gap-2 px-4 text-[#ffffff] transition-[clip-path] duration-[180ms] ease-linear"
                    >
                      <Square className="w-3.5 h-3.5 fill-current shrink-0" />
                      <span>Cancel Upscale</span>
                    </span>
                  </>
                ) : (
                  <>
                    <span className="relative z-10 inline-flex items-center justify-center gap-2 w-full h-full px-4 text-[#e4e4ea]">
                      <Play className="w-3.5 h-3.5 fill-current shrink-0 text-[#8cc71a]" />
                      <span>{cropMode ? 'Upscale Crop 4×' : 'Upscale 4×'}</span>
                    </span>
                    <span
                      aria-hidden="true"
                      style={{ clipPath: `inset(0 ${100 - progressPct}% 0 0)` }}
                      className="pointer-events-none absolute inset-0 z-20 inline-flex items-center justify-center gap-2 px-4 text-[#0d0d0f] transition-[clip-path] duration-[180ms] ease-linear"
                    >
                      <Play className="w-3.5 h-3.5 fill-current shrink-0 text-[#0d0d0f]" />
                      <span>{cropMode ? 'Upscale Crop 4×' : 'Upscale 4×'}</span>
                    </span>
                  </>
                )}
              </button>
            )}
          </div>

          {!modelMeta && (
            <p className="text-[11px] text-[#8e8e98]">
              {isDownloading
                ? 'Waiting for model download to complete...'
                : 'Click Load Model above to initialize.'}
            </p>
          )}

          {/* Live Progress & Telemetry Readout */}
          {(isRunning || phase === 'completed' || phase === 'cancelled') &&
            telemetry.totalTiles > 0 && (
              <div className="space-y-2.5 pt-1">
                <div className="flex items-center justify-between gap-2 text-[12px] font-mono tabular-nums">
                  <span className="text-[#f4f4f6] truncate">
                    {isRunning && statusText
                      ? statusText
                      : `Tile ${telemetry.completedTiles} / ${telemetry.totalTiles}`}
                  </span>
                  <span className="text-[#8cc71a] font-medium shrink-0">{progressPct}%</span>
                </div>

                <div className="grid grid-cols-3 gap-2 pt-0.5 text-[11px]">
                  <div>
                    <span className="text-[#8e8e98] block">Elapsed</span>
                    <span className="font-mono tabular-nums text-[#e4e4ea]">
                      {formatDuration(telemetry.elapsedMs)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#8e8e98] block">Estimated</span>
                    <span className="font-mono tabular-nums text-[#e4e4ea]">
                      {isRunning
                        ? telemetry.completedTiles > 0
                          ? formatDuration(telemetry.etaMs)
                          : 'Estimating'
                        : phase === 'completed'
                          ? 'Done'
                          : 'Stopped'}
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="text-[#8e8e98] block">Per Tile</span>
                    <span className="font-mono tabular-nums text-[#e4e4ea]">
                      {telemetry.avgMsPerTile > 0
                        ? `${Math.round(telemetry.avgMsPerTile)} ms`
                        : '—'}
                    </span>
                  </div>
                </div>
              </div>
            )}

          {/* Actionable Error & Recovery Box */}
          {engineError && (
            <div className="p-3 rounded-[4px] bg-[#e5484d]/10 border border-[#e5484d]/35 space-y-2">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[#ff8a8e]">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                  <span>{engineError.title}</span>
                </div>
                <button
                  type="button"
                  onClick={onDismissError}
                  className="text-[11px] text-[#8e8e98] hover:text-[#f4f4f6]"
                >
                  Dismiss
                </button>
              </div>
              <p className="text-[11px] text-[#e4c2c4] leading-relaxed">{engineError.message}</p>
              {engineError.suggestLowerTile && tileSize !== 128 && (
                <div className="flex flex-wrap gap-1.5 pt-1">
                  <button
                    type="button"
                    onClick={onQuickRecoverTile128}
                    className="px-2.5 py-1 text-[11px] font-medium rounded-[3px] bg-[#26262c] hover:bg-[#32323a] text-[#f4f4f6] transition-colors"
                  >
                    Use 128 px tiles
                  </button>
                </div>
              )}
            </div>
          )}
        </section>

        {/* 5. Export Controls */}
        <section
          data-tour="export"
          aria-disabled={!hasImage}
          className={`p-4 space-y-3 transition-opacity duration-200 ${
            !hasImage ? 'opacity-45 pointer-events-none' : ''
          }`}
        >
          <div className="flex items-center justify-between">
            <h2 className="text-[12px] font-semibold text-[#f4f4f6] tracking-wide">Export</h2>
            {hasOutput && (
              <span className="text-[11px] font-mono tabular-nums text-[#8e8e98]">
                {targetOutW} × {targetOutH}
              </span>
            )}
          </div>

          <div className="grid grid-cols-3 gap-1 p-[3px] bg-[#101014] border border-[#26262c] rounded-[4px]">
            {(['png', 'webp', 'jpeg'] as ExportFormat[]).map((fmt) => (
              <button
                key={fmt}
                type="button"
                disabled={!hasImage || isRunning || isExporting}
                onClick={() => onChangeExportFormat(fmt)}
                className={`py-[5px] text-[10px] font-mono uppercase rounded-[3px] transition-colors whitespace-nowrap ${
                  exportFormat === fmt
                    ? 'bg-[#26262c] text-[#f4f4f6] font-medium'
                    : 'text-[#8e8e98] hover:text-[#e4e4ea]'
                } disabled:opacity-40`}
              >
                {fmt}
              </button>
            ))}
          </div>

          {exportFormat !== 'png' ? (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[#8e8e98]">Compression Quality</span>
                <span className="font-mono tabular-nums text-[#f4f4f6]">
                  {Math.round(exportQuality * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.6}
                max={1}
                step={0.01}
                disabled={!hasImage || isRunning || isExporting}
                value={exportQuality}
                onChange={(e) => onChangeExportQuality(parseFloat(e.target.value))}
                className="w-full studio-slider"
              />
            </div>
          ) : (
            <p className="text-[11px] text-[#8e8e98]">Lossless 8-bit PNG encoding.</p>
          )}

          <button
            type="button"
            disabled={!hasImage || !hasOutput || isRunning || isExporting}
            onClick={onExportImage}
            className="w-full h-9 px-3 rounded-[4px] bg-[#222229] hover:bg-[#2c2c35] border border-[#32323c] text-[#f4f4f6] text-[12px] font-medium inline-flex items-center justify-center gap-2 transition-colors disabled:opacity-35 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
          >
            <Download className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">
              {isExporting ? 'Encoding...' : `Download ${exportFormat.toUpperCase()}`}
            </span>
          </button>

          {hasOutput && (
            <p
              className="text-[10px] font-mono text-[#8e8e98] truncate text-center"
              title={exportFilename}
            >
              {exportFilename}
            </p>
          )}
        </section>
        </div>
      </div>
    </aside>
  );
};
