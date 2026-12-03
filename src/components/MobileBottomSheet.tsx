import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  CloudDownload,
  Cpu,
  Crop,
  Download,
  HardDrive,
  Layers,
  RotateCcw,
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
import { InfoTooltip } from './InfoTooltip';

export type MobileDrawerMode = 'settings' | 'export' | null;

interface MobileBottomSheetProps {
  drawer: MobileDrawerMode;
  onClose: () => void;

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

  // Source & inference settings
  sourceImage: SourceImageData | null;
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

  // Telemetry & errors
  phase: InferencePhase;
  telemetry: InferenceTelemetry;
  statusText: string | null;
  engineError: EngineError | null;
  hasOutput: boolean;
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

export const MobileBottomSheet: React.FC<MobileBottomSheetProps> = ({
  drawer,
  onClose,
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
  onDismissError,
  onQuickRecoverTile128,
  exportFormat,
  exportQuality,
  isExporting,
  onChangeExportFormat,
  onChangeExportQuality,
  onExportImage,
}) => {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const closeTimerRef = useRef<number | null>(null);
  const open = drawer !== null;
  const isSettingsDrawer = drawer === 'settings';
  const isExportDrawer = drawer === 'export';

  const [dragOffset, setDragOffset] = useState(0);
  const [isDragging, setIsDragging] = useState(false);
  const [isClosing, setIsClosing] = useState(false);
  const [centerSpinCount, setCenterSpinCount] = useState(0);

  const headerDragRef = useRef<{
    active: boolean;
    pointerId: number | null;
    startY: number;
    lastY: number;
    lastTime: number;
    velocityY: number;
  }>({
    active: false,
    pointerId: null,
    startY: 0,
    lastY: 0,
    lastTime: 0,
    velocityY: 0,
  });

  const isRunning = phase === 'running';
  const isDownloading = downloadState.active;
  const hasImage = Boolean(sourceImage);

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

  const exportFilename = buildExportFilename(sourceImage, exportFormat);

  const finishDrag = useCallback(
    (finalOffset: number, velocityY: number) => {
      setIsDragging(false);
      const shouldClose = finalOffset > 90 || (finalOffset > 28 && velocityY > 0.55);
      if (shouldClose) {
        setIsClosing(true);
        if (closeTimerRef.current !== null) {
          window.clearTimeout(closeTimerRef.current);
        }
        closeTimerRef.current = window.setTimeout(() => {
          closeTimerRef.current = null;
          setDragOffset(0);
          setIsClosing(false);
          onClose();
        }, 220);
      } else {
        setDragOffset(0);
      }
    },
    [onClose]
  );

  // Reset drag state whenever the drawer opens, switches, or closes
  useEffect(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    setDragOffset(0);
    setIsDragging(false);
    setIsClosing(false);
    headerDragRef.current.active = false;
    headerDragRef.current.pointerId = null;
  }, [drawer]);

  useEffect(() => {
    return () => {
      if (closeTimerRef.current !== null) {
        window.clearTimeout(closeTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [open, onClose]);

  useEffect(() => {
    if (!open) return;
    const raf = requestAnimationFrame(() => {
      if (scrollContainerRef.current) {
        scrollContainerRef.current.scrollTop = 0;
      }
    });
    return () => cancelAnimationFrame(raf);
  }, [open, drawer]);

  // Allow pulling downward from the scrollable body ONLY when scrollTop === 0
  useEffect(() => {
    if (!open) return;
    const scrollEl = scrollContainerRef.current;
    if (!scrollEl) return;

    let tracking = false;
    let engaged = false;
    let startX = 0;
    let startY = 0;
    let lastY = 0;
    let lastTime = 0;
    let velocityY = 0;
    let currentOffset = 0;

    const handleTouchStart = (e: TouchEvent) => {
      if (e.touches.length !== 1 || scrollEl.scrollTop > 0) {
        tracking = false;
        engaged = false;
        return;
      }
      const target = e.target as HTMLElement | null;
      if (target && target.closest('input[type="range"]')) {
        tracking = false;
        engaged = false;
        return;
      }
      const touch = e.touches[0];
      tracking = true;
      engaged = false;
      startX = touch.clientX;
      startY = touch.clientY;
      lastY = touch.clientY;
      lastTime = performance.now();
      velocityY = 0;
      currentOffset = 0;
    };

    const handleTouchMove = (e: TouchEvent) => {
      if (!tracking || e.touches.length !== 1) return;
      const touch = e.touches[0];
      const now = performance.now();

      if (!engaged) {
        if (scrollEl.scrollTop > 0) {
          tracking = false;
          return;
        }
        const dx = Math.abs(touch.clientX - startX);
        const dy = touch.clientY - startY;

        // Scrolling down into drawer content or dragging horizontally -> let native scroll run
        if (dy < -4 || dx > Math.abs(dy) * 1.2) {
          tracking = false;
          return;
        }

        if (dy > 6) {
          engaged = true;
          startY = touch.clientY;
          lastY = touch.clientY;
          lastTime = now;
          setIsDragging(true);
        } else {
          return;
        }
      }

      // Actively pulling drawer downward from top -> block native overscroll / pull-to-refresh
      if (e.cancelable) {
        e.preventDefault();
      }

      const dt = Math.max(1, now - lastTime);
      velocityY = (touch.clientY - lastY) / dt;
      lastY = touch.clientY;
      lastTime = now;

      currentOffset = Math.max(0, touch.clientY - startY);
      setDragOffset(currentOffset);
    };

    const handleTouchEnd = () => {
      if (!tracking) return;
      const wasEngaged = engaged;
      tracking = false;
      engaged = false;
      if (wasEngaged) {
        finishDrag(currentOffset, velocityY);
      }
    };

    scrollEl.addEventListener('touchstart', handleTouchStart, { passive: true });
    scrollEl.addEventListener('touchmove', handleTouchMove, { passive: false });
    scrollEl.addEventListener('touchend', handleTouchEnd, { passive: true });
    scrollEl.addEventListener('touchcancel', handleTouchEnd, { passive: true });

    return () => {
      scrollEl.removeEventListener('touchstart', handleTouchStart);
      scrollEl.removeEventListener('touchmove', handleTouchMove);
      scrollEl.removeEventListener('touchend', handleTouchEnd);
      scrollEl.removeEventListener('touchcancel', handleTouchEnd);
    };
  }, [open, finishDrag]);

  const handleHeaderPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    const target = e.target as HTMLElement | null;
    if (target && target.closest('button')) return;

    const now = performance.now();
    headerDragRef.current = {
      active: true,
      pointerId: e.pointerId,
      startY: e.clientY,
      lastY: e.clientY,
      lastTime: now,
      velocityY: 0,
    };
    setIsDragging(true);
    setDragOffset(0);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handleHeaderPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = headerDragRef.current;
    if (!drag.active || drag.pointerId !== e.pointerId) return;

    const now = performance.now();
    const dt = Math.max(1, now - drag.lastTime);
    drag.velocityY = (e.clientY - drag.lastY) / dt;
    drag.lastY = e.clientY;
    drag.lastTime = now;

    const nextOffset = Math.max(0, e.clientY - drag.startY);
    setDragOffset(nextOffset);
  };

  const handleHeaderPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = headerDragRef.current;
    if (!drag.active || drag.pointerId !== e.pointerId) return;

    drag.active = false;
    drag.pointerId = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }

    const finalOffset = Math.max(0, e.clientY - drag.startY);
    finishDrag(finalOffset, drag.velocityY);
  };

  if (!open) return null;

  const backdropOpacity = isClosing ? 0 : Math.max(0.18, 1 - dragOffset / 340);

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col justify-end"
      role="dialog"
      aria-modal="true"
      aria-label={isExportDrawer ? 'Export drawer' : 'Settings drawer'}
    >
      {/* Dimmed Backdrop Overlay */}
      <div
        onClick={onClose}
        style={{
          opacity: backdropOpacity,
          transition: isDragging ? 'none' : 'opacity 220ms cubic-bezier(0.22, 1, 0.36, 1)',
        }}
        className="absolute inset-0 bg-black/65 backdrop-blur-sm"
      />

      {/* Slide-Up Sheet Container */}
      <div
        style={{
          transform: isClosing ? 'translateY(100%)' : `translateY(${dragOffset}px)`,
          transition: isDragging ? 'none' : 'transform 220ms cubic-bezier(0.22, 1, 0.36, 1)',
        }}
        className="relative z-10 w-full max-h-[82dvh] bg-[#16161a] border-t border-[#2c2c35] rounded-t-[16px] shadow-[0_-16px_48px_rgba(0,0,0,0.75)] flex flex-col pb-[env(safe-area-inset-bottom)] overflow-hidden select-none will-change-transform"
      >
        {/* Interactive Top Grab Handle & Header (touch-action: none prevents pull-to-refresh) */}
        <div
          onPointerDown={handleHeaderPointerDown}
          onPointerMove={handleHeaderPointerMove}
          onPointerUp={handleHeaderPointerUp}
          onPointerCancel={handleHeaderPointerUp}
          className="shrink-0 px-4 pb-2.5 border-b border-[#26262c] touch-none cursor-grab active:cursor-grabbing"
        >
          <div className="py-3 flex items-center justify-center">
            <div
              aria-hidden="true"
              className={`w-[40px] h-[4px] rounded-full transition-colors duration-150 ${
                isDragging ? 'bg-[#71717a]' : 'bg-[#3f3f46]'
              }`}
            />
          </div>
          <div className="flex items-center justify-between gap-3">
            <span className="text-[13px] font-semibold text-[#f4f4f6] tracking-wide">
              {isExportDrawer ? 'Export' : 'Settings'}
            </span>
            <button
              type="button"
              onClick={onClose}
              aria-label={isExportDrawer ? 'Close export drawer' : 'Close settings drawer'}
              className="w-8 h-8 -mr-1 rounded-[6px] text-[#8e8e98] hover:text-[#f4f4f6] active:bg-[#26262c] inline-flex items-center justify-center transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Scrollable Sheet Body */}
        <div
          ref={scrollContainerRef}
          className="flex-1 overflow-y-auto overscroll-contain divide-y divide-[#26262c]"
        >
          {isSettingsDrawer && (
            <>
          {/* 1. Model Engine & Cache */}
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
              ) : !isSessionReady && isDownloading ? (
                <span className="text-[11px] font-mono text-[#8cc71a]">Downloading</span>
              ) : null}
            </div>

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
                        className="inline-flex items-center gap-0.5 text-[11px] text-[#8e8e98] hover:text-[#ff8a8e] transition-colors shrink-0 py-1 px-1.5"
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
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-[#8cc71a] shrink-0" />
                      <span className="text-[13px] font-medium text-[#f4f4f6] leading-none">
                        Model ready
                      </span>
                    </div>
                    {isSessionReady && (
                      <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-[11px] font-mono font-medium rounded-[3px] border ml-auto shrink-0 whitespace-nowrap bg-[#8cc71a]/12 text-[#8cc71a] border-[#8cc71a]/35">
                        <Cpu className="w-3 h-3 shrink-0" />
                        WebGPU · NCHW
                      </span>
                    )}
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
                      className="w-full h-10 px-3 rounded-[4px] bg-[#222229] active:bg-[#2c2c35] border border-[#35353f] text-[#f4f4f6] text-[12px] font-medium inline-flex items-center justify-center gap-1.5 transition-colors disabled:opacity-40"
                    >
                      <CloudDownload className="w-3.5 h-3.5 text-[#8cc71a] shrink-0" />
                      Load Model
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* IndexedDB Cache Controls with Tap-Friendly Tooltips */}
            <div className="flex items-center justify-between gap-2 pt-0.5">
              <div className="inline-flex items-center gap-1.5">
                <label className="inline-flex items-center gap-2 cursor-pointer text-[12px] text-[#c5c5cf] py-1">
                  <input
                    type="checkbox"
                    checked={cacheEnabled}
                    disabled={isRunning || isDownloading || webGpuSupported === false}
                    onChange={(e) => onToggleCache(e.target.checked)}
                    className="w-4 h-4 accent-[#c4b5fd] rounded-[2px] bg-[#101014] border border-[#35353f]"
                  />
                  <span className="flex items-center gap-1.5">
                    <HardDrive className="w-3.5 h-3.5 text-[#8e8e98]" />
                    Cache in IndexedDB
                  </span>
                </label>
                <InfoTooltip
                  label="Cache in IndexedDB"
                  content="Saves the 141 MB AI model inside your browser's local storage so future visits load instantly without re-downloading it."
                />
              </div>

              {hasCachedModel && (
                <div className="inline-flex items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    disabled={isRunning || isDownloading}
                    onClick={onClearCache}
                    className="inline-flex items-center gap-1 text-[11px] text-[#8e8e98] active:text-[#e5484d] transition-colors whitespace-nowrap py-1 disabled:opacity-40"
                  >
                    <Trash2 className="w-3 h-3" />
                    Clear Cache
                  </button>
                  <InfoTooltip
                    label="Clear Cache"
                    content="Deletes the saved 141 MB model from your browser storage to free up space or force a fresh download on next reload."
                  />
                </div>
              )}
            </div>

            {notice && (
              <div className="p-2.5 rounded-[4px] bg-[#e5a00d]/10 border border-[#e5a00d]/30 text-[11px] text-[#f5c451] leading-relaxed">
                {notice}
              </div>
            )}
          </section>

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
            <div className="space-y-1.5">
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
                    className={`py-2 text-[12px] font-mono tabular-nums rounded-[3px] transition-colors whitespace-nowrap ${
                      tileSize === size
                        ? 'bg-[#26262c] text-[#f4f4f6] font-medium'
                        : 'text-[#8e8e98]'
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
                    className={`py-2 text-[12px] font-mono tabular-nums rounded-[3px] transition-colors whitespace-nowrap ${
                      overlap === ov
                        ? 'bg-[#26262c] text-[#f4f4f6] font-medium'
                        : 'text-[#8e8e98]'
                    } disabled:opacity-40`}
                  >
                    {ov} px
                  </button>
                ))}
              </div>
            </div>

            {/* Quick-Test Crop */}
            <div className="space-y-2 pt-0.5">
              <div className="flex items-center justify-between">
                <div className="inline-flex items-center gap-1.5">
                  <span className="inline-flex items-center gap-1.5 text-[12px] text-[#e4e4ea]">
                    <Crop className="w-3.5 h-3.5 text-[#c4b5fd]" />
                    Sample
                  </span>
                  <InfoTooltip label="Sample" content="Choose a crop size, drag the crop box over the details you want to test, then run Upscale Crop 4×. Select Full image to upscale the whole image." />
                </div>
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
                    className="p-1.5 rounded-[3px] inline-flex items-center justify-center text-[#8e8e98] active:text-[#f4f4f6] active:scale-90 transition-colors disabled:opacity-40"
                  >
                    <RotateCcw
                      key={centerSpinCount}
                      className={`w-3.5 h-3.5 ${centerSpinCount > 0 ? 'animate-ccw-spin-once' : ''}`}
                    />
                  </button>
                )}
              </div>

              <div className="space-y-2">
                <div className="grid grid-cols-3 gap-1 p-1 bg-[#101014] border border-[#26262c] rounded-[4px]">
                  <button
                    type="button"
                    disabled={isRunning || !hasImage}
                    aria-pressed={!cropMode}
                    onClick={() => { if (cropMode) onToggleCropMode(false); }}
                    className="py-1.5 text-[11px] whitespace-nowrap rounded-[3px] text-[#8e8e98] aria-pressed:bg-[#26262c] aria-pressed:text-[#f4f4f6] disabled:opacity-40"
                  >
                    Full image
                  </button>
                  {CROP_SIZES.map((sz) => (
                    <button
                      key={sz}
                      type="button"
                      disabled={isRunning || !hasImage}
                      aria-pressed={cropMode && cropSize === sz}
                      onClick={() => onChangeCropSize(sz)}
                      className={`py-1.5 text-[11px] font-mono tabular-nums rounded-[3px] transition-colors whitespace-nowrap ${
                        cropMode && cropSize === sz
                          ? 'bg-[#26262c] text-[#f4f4f6] font-medium'
                          : 'text-[#8e8e98]'
                      } disabled:opacity-40`}
                    >
                      {sz} × {sz}
                    </button>
                  ))}
                </div>
                {cropMode && cropRegion && (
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
            </div>
          </section>

          {/* 3. Live Telemetry / Error Box (when active) */}
          {((isRunning || phase === 'completed' || phase === 'cancelled') &&
            telemetry.totalTiles > 0) ||
          engineError ? (
            <section className="p-4 space-y-3">
              {(isRunning || phase === 'completed' || phase === 'cancelled') &&
                telemetry.totalTiles > 0 && (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2 text-[12px] font-mono tabular-nums">
                      <span className="text-[#f4f4f6] truncate">
                        {isRunning && statusText
                          ? statusText
                          : `Tile ${telemetry.completedTiles} / ${telemetry.totalTiles}`}
                      </span>
                      <span className="text-[#8cc71a] font-medium shrink-0">{progressPct}%</span>
                    </div>

                    <div className="w-full h-1.5 bg-[#26262c] rounded-[2px] overflow-hidden">
                      <div
                        className={`h-full transition-[width] duration-[180ms] ease-linear ${
                          phase === 'cancelled' ? 'bg-[#e5a00d]' : 'bg-[#8cc71a]'
                        }`}
                        style={{ width: `${progressPct}%` }}
                      />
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
                      className="text-[11px] text-[#8e8e98] active:text-[#f4f4f6]"
                    >
                      Dismiss
                    </button>
                  </div>
                  <p className="text-[11px] text-[#e4c2c4] leading-relaxed">
                    {engineError.message}
                  </p>
                  {engineError.suggestLowerTile && tileSize !== 128 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      <button
                        type="button"
                        onClick={onQuickRecoverTile128}
                        className="px-3 py-1.5 text-[11px] font-medium rounded-[3px] bg-[#26262c] active:bg-[#32323a] text-[#f4f4f6] transition-colors"
                      >
                        Use 128 px tiles
                      </button>
                    </div>
                  )}
                </div>
              )}
            </section>
          ) : null}
            </>
          )}

          {/* Dedicated Export Drawer Body */}
          {isExportDrawer && (
          <section
            aria-disabled={!hasImage}
            className={`p-4 space-y-3 transition-opacity duration-200 ${
              !hasImage ? 'opacity-45 pointer-events-none' : ''
            }`}
          >
            <div className="flex items-center justify-between">
              <h2 className="text-[12px] font-semibold text-[#f4f4f6] tracking-wide">Format &amp; Output</h2>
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
                  className={`py-2 text-[11px] font-mono uppercase rounded-[3px] transition-colors whitespace-nowrap ${
                    exportFormat === fmt
                      ? 'bg-[#26262c] text-[#f4f4f6] font-medium'
                      : 'text-[#8e8e98]'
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
              className="w-full h-11 px-4 rounded-[4px] bg-[#222229] active:bg-[#2c2c35] border border-[#32323c] text-[#f4f4f6] text-[13px] font-medium inline-flex items-center justify-center gap-2 transition-colors disabled:opacity-35 disabled:cursor-not-allowed"
            >
              <Download className="w-4 h-4 shrink-0 text-[#8cc71a]" />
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
          )}
        </div>
      </div>
    </div>
  );
};
