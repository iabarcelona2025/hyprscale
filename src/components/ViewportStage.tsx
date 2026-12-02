import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ChevronsLeftRight,
  Crop,
  Grid,
  Image as ImageIcon,
  Maximize,
  Maximize2,
  Redo2,
  Trash2,
  Undo2,
  Upload,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  BeforeScaleMode,
  CropRegion,
  InferencePhase,
  InferenceTelemetry,
  SourceImageData,
  TileRect,
} from '../types/upscaler';
import { BUILTIN_SAMPLES } from '../lib/samples';
import { SCALE_FACTOR } from '../lib/onnxEngine';

function formatHudSeconds(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return '0s';
  const totalSecs = Math.floor(ms / 1000);
  if (totalSecs < 60) {
    return `${totalSecs}s`;
  }
  const mins = Math.floor(totalSecs / 60);
  const secs = totalSecs % 60;
  return `${mins}m ${secs.toString().padStart(2, '0')}s`;
}

function lerpChannel(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function getComparatorBadgeStyle(rawWeight: number): React.CSSProperties {
  const w = Math.max(0, Math.min(1, rawWeight));
  const textR = lerpChannel(142, 140, w);
  const textG = lerpChannel(142, 199, w);
  const textB = lerpChannel(152, 26, w);

  const borderR = lerpChannel(38, 140, w);
  const borderG = lerpChannel(38, 199, w);
  const borderB = lerpChannel(44, 26, w);
  const borderA = +(0.95 + (0.58 - 0.95) * w).toFixed(3);

  const bgR = lerpChannel(13, 20, w);
  const bgG = lerpChannel(13, 26, w);
  const bgB = lerpChannel(15, 14, w);
  const bgA = +(0.8 + 0.08 * w).toFixed(3);

  const glowA = +(0.22 * w).toFixed(3);

  return {
    color: `rgb(${textR}, ${textG}, ${textB})`,
    borderColor: `rgba(${borderR}, ${borderG}, ${borderB}, ${borderA})`,
    backgroundColor: `rgba(${bgR}, ${bgG}, ${bgB}, ${bgA})`,
    boxShadow: w > 0.01 ? `0 0 ${Math.round(12 * w)}px rgba(140, 199, 26, ${glowA})` : 'none',
  };
}

interface ViewportStageProps {
  sourceImage: SourceImageData | null;
  isLoadingImage: boolean;
  outputCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  outputVersion: number;
  hasOutput: boolean;
  hasModel: boolean;
  phase: InferencePhase;
  isCancelling?: boolean;
  tiles: TileRect[];
  telemetry: InferenceTelemetry;
  statusText: string | null;
  cropMode: boolean;
  cropRegion: CropRegion | null;
  outputRegion: CropRegion | null;
  editingCrop: boolean;
  onChangeCropOrigin: (x: number, y: number) => void;
  onCropDragStart?: () => void;
  onSetEditingCrop: (editing: boolean) => void;
  onCancelUpscale: () => void;
  onDropFile: (file: File) => void;
  onClearImage: () => void;
  onSelectSample: (sampleId: string) => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  isMobile?: boolean;
}

const ZOOM_PRESETS = [
  { id: 'fit', label: 'Fit' },
  { id: '1', label: '100%' },
  { id: '2', label: '200%' },
  { id: '4', label: '400%' },
] as const;

export const ViewportStage: React.FC<ViewportStageProps> = ({
  sourceImage,
  isLoadingImage,
  outputCanvasRef,
  outputVersion,
  hasOutput,
  hasModel,
  phase,
  isCancelling = false,
  tiles,
  telemetry,
  statusText,
  cropMode,
  cropRegion,
  outputRegion,
  editingCrop,
  onChangeCropOrigin,
  onCropDragStart,
  onSetEditingCrop,
  onDropFile,
  onClearImage,
  onSelectSample,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  isMobile = false,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const beforeCanvasRef = useRef<HTMLCanvasElement>(null);
  const stageFileInputRef = useRef<HTMLInputElement>(null);

  const [zoom, setZoom] = useState<number>(1);
  const [isFitMode, setIsFitMode] = useState<boolean>(true);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [splitPercent, setSplitPercent] = useState<number>(50);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);
  const [beforeScaleMode, setBeforeScaleMode] = useState<BeforeScaleMode>('bicubic');
  const [showTileGrid, setShowTileGrid] = useState<boolean>(true);
  const [isDraggingStage, setIsDraggingStage] = useState<boolean>(false);
  const [stageDragOver, setStageDragOver] = useState<boolean>(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState<boolean>(false);

  const prevPhaseRef = useRef<InferencePhase>(phase);
  useEffect(() => {
    const prevPhase = prevPhaseRef.current;
    prevPhaseRef.current = phase;
    if (prevPhase !== 'running' && phase === 'running') {
      setShowTileGrid(true);
    } else if (prevPhase === 'running' && phase === 'completed') {
      setShowTileGrid((current) => (current ? false : current));
    }
  }, [phase]);

  useEffect(() => {
    if (!confirmClearOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setConfirmClearOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [confirmClearOpen]);

  const dragStateRef = useRef<{
    type: 'pan' | 'split' | 'crop' | null;
    startClientX: number;
    startClientY: number;
    startPanX: number;
    startPanY: number;
    startCropX: number;
    startCropY: number;
  }>({
    type: null,
    startClientX: 0,
    startClientY: 0,
    startPanX: 0,
    startPanY: 0,
    startCropX: 0,
    startCropY: 0,
  });

  const activeTouchPointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStateRef = useRef<{
    startDist: number;
    startZoom: number;
    startPanX: number;
    startPanY: number;
    startMidX: number;
    startMidY: number;
  } | null>(null);

  const stageFrameRef = useRef<HTMLDivElement>(null);

  const isRunning = phase === 'running';
  const isRenderLocked = isRunning;
  const isResultReady = Boolean(!isRunning && phase === 'completed' && hasOutput && outputRegion);
  const showOutputStage = Boolean((isRunning || isResultReady) && outputRegion && !editingCrop);
  const canCompare = Boolean(isResultReady && !editingCrop);

  // Stage coordinate space:
  // - Output / active-render mode: exact 4x output pixel dimensions (e.g. 2048x2048 or 1024x1024 for crop)
  // - Source / Crop-Editor mode: original source pixel dimensions (for crisp 1:1 crop picking)
  const stageW = showOutputStage
    ? outputRegion!.width * SCALE_FACTOR
    : sourceImage?.width ?? 0;
  const stageH = showOutputStage
    ? outputRegion!.height * SCALE_FACTOR
    : sourceImage?.height ?? 0;

  const computeFitZoom = useCallback(
    (w: number, h: number): number => {
      const container = containerRef.current;
      if (!container || w <= 0 || h <= 0) return 1;
      const padding = isMobile ? 24 : 56;
      const availW = Math.max(120, container.clientWidth - padding);
      const availH = Math.max(120, container.clientHeight - padding);
      return Math.min(availW / w, availH / h, 4);
    },
    [isMobile]
  );

  const applyFit = useCallback(() => {
    if (stageW <= 0 || stageH <= 0) return;
    const fitZ = computeFitZoom(stageW, stageH);
    setZoom(fitZ);
    setPan({ x: 0, y: 0 });
    setIsFitMode(true);
  }, [computeFitZoom, stageW, stageH]);

  // Auto-fit when image or stage mode changes
  useEffect(() => {
    if (stageW > 0 && stageH > 0) {
      applyFit();
    }
  }, [stageW, stageH, sourceImage?.id, showOutputStage, applyFit]);

  // Desktop & Mobile: snap & hold centered fit while upscaling is active and cancel in-flight drags/touches
  useEffect(() => {
    if (!isRenderLocked) return;
    dragStateRef.current.type = null;
    activeTouchPointersRef.current.clear();
    pinchStateRef.current = null;
    setIsDraggingStage(false);
    setIsDraggingSplit(false);
    if (stageW > 0 && stageH > 0) {
      applyFit();
    }
  }, [isRenderLocked, stageW, stageH, applyFit]);

  // Also reset pan/zoom to fit whenever Quick-Test Crop is turned off
  const prevCropModeRef = useRef<boolean>(cropMode);
  useEffect(() => {
    if (prevCropModeRef.current && !cropMode && stageW > 0 && stageH > 0) {
      applyFit();
    }
    prevCropModeRef.current = cropMode;
  }, [cropMode, stageW, stageH, applyFit]);

  // Refit on container or window resize when in Fit mode (or while locked during active rendering)
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const handleResize = () => {
      if (stageW <= 0 || stageH <= 0) return;
      if (isFitMode || isRenderLocked) {
        setZoom(computeFitZoom(stageW, stageH));
        if (isMobile || isRenderLocked) {
          setPan({ x: 0, y: 0 });
        }
      }
    };

    window.addEventListener('resize', handleResize);

    if (typeof ResizeObserver === 'undefined') {
      return () => window.removeEventListener('resize', handleResize);
    }

    const observer = new ResizeObserver(() => {
      handleResize();
    });
    observer.observe(container);

    return () => {
      window.removeEventListener('resize', handleResize);
      observer.disconnect();
    };
  }, [isFitMode, isMobile, isRenderLocked, stageW, stageH, computeFitZoom]);

  // Render the Before canvas cleanly (full source in source mode, or exact cropped region in comparator mode)
  useEffect(() => {
    const canvas = beforeCanvasRef.current;
    if (!canvas || !sourceImage) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (showOutputStage && outputRegion) {
      // Draw the source region at its native source pixel resolution;
      // CSS width/height scales it to exact 4x stageW/stageH with either bicubic (auto) or nearest (pixelated)
      // OR draw directly onto 4x canvas using imageSmoothingEnabled for consistent cross-browser Nearest vs Bicubic!
      canvas.width = outputRegion.width * SCALE_FACTOR;
      canvas.height = outputRegion.height * SCALE_FACTOR;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.imageSmoothingEnabled = beforeScaleMode === 'bicubic';
      if (beforeScaleMode === 'bicubic') {
        ctx.imageSmoothingQuality = 'high';
      }
      ctx.drawImage(
        sourceImage.canvas,
        outputRegion.x,
        outputRegion.y,
        outputRegion.width,
        outputRegion.height,
        0,
        0,
        canvas.width,
        canvas.height
      );
    } else {
      canvas.width = sourceImage.width;
      canvas.height = sourceImage.height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(sourceImage.canvas, 0, 0);
    }
  }, [sourceImage, showOutputStage, outputRegion, beforeScaleMode]);

  // Wheel zoom around cursor
  const handleWheel = (e: React.WheelEvent) => {
    if (!sourceImage) return;
    e.preventDefault();
    if (isRenderLocked) return;
    const container = containerRef.current;
    if (!container) return;

    const rect = container.getBoundingClientRect();
    const cursorX = e.clientX - rect.left - rect.width / 2;
    const cursorY = e.clientY - rect.top - rect.height / 2;

    const zoomFactor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const nextZoom = Math.max(0.1, Math.min(8, zoom * zoomFactor));
    const ratio = nextZoom / zoom;

    setZoom(nextZoom);
    setIsFitMode(false);
    setPan((prev) => ({
      x: cursorX - (cursorX - prev.x) * ratio,
      y: cursorY - (cursorY - prev.y) * ratio,
    }));
  };

  // Pointer handlers for Pan / Pinch-Zoom (Mobile) / Split Divider / Crop Box
  const handleStagePointerDown = (e: React.PointerEvent) => {
    if (!sourceImage || isRenderLocked || (e.pointerType === 'mouse' && e.button !== 0)) {
      return;
    }

    if (isMobile && e.pointerType === 'touch') {
      activeTouchPointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);

      if (activeTouchPointersRef.current.size === 2) {
        const container = containerRef.current;
        if (container) {
          const pts = Array.from(activeTouchPointersRef.current.values());
          const dx = pts[1].x - pts[0].x;
          const dy = pts[1].y - pts[0].y;
          const rect = container.getBoundingClientRect();
          const midX = (pts[0].x + pts[1].x) / 2 - rect.left - rect.width / 2;
          const midY = (pts[0].y + pts[1].y) / 2 - rect.top - rect.height / 2;
          pinchStateRef.current = {
            startDist: Math.max(1, Math.hypot(dx, dy)),
            startZoom: zoom,
            startPanX: pan.x,
            startPanY: pan.y,
            startMidX: midX,
            startMidY: midY,
          };
          dragStateRef.current.type = null;
          setIsDraggingStage(false);
        }
        return;
      }

      if (activeTouchPointersRef.current.size > 2) {
        return;
      }
    }

    dragStateRef.current = {
      type: 'pan',
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPanX: pan.x,
      startPanY: pan.y,
      startCropX: 0,
      startCropY: 0,
    };
    setIsDraggingStage(true);
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handleSplitPointerDown = (e: React.PointerEvent) => {
    e.stopPropagation();
    if (!canCompare || isRenderLocked || (e.pointerType === 'mouse' && e.button !== 0)) {
      return;
    }
    dragStateRef.current = {
      type: 'split',
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPanX: pan.x,
      startPanY: pan.y,
      startCropX: 0,
      startCropY: 0,
    };
    setIsDraggingSplit(true);
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handleCropPointerDown = (e: React.PointerEvent) => {
    e.stopPropagation();
    if (!cropRegion || isRunning || (e.pointerType === 'mouse' && e.button !== 0)) return;
    onCropDragStart?.();
    dragStateRef.current = {
      type: 'crop',
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPanX: pan.x,
      startPanY: pan.y,
      startCropX: cropRegion.x,
      startCropY: cropRegion.y,
    };
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (isRenderLocked) return;

    if (isMobile && e.pointerType === 'touch' && activeTouchPointersRef.current.has(e.pointerId)) {
      activeTouchPointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activeTouchPointersRef.current.size === 2 && pinchStateRef.current) {
        const container = containerRef.current;
        if (!container) return;
        const pts = Array.from(activeTouchPointersRef.current.values());
        const curDist = Math.max(1, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        const rect = container.getBoundingClientRect();
        const curMidX = (pts[0].x + pts[1].x) / 2 - rect.left - rect.width / 2;
        const curMidY = (pts[0].y + pts[1].y) / 2 - rect.top - rect.height / 2;

        const pinch = pinchStateRef.current;
        const nextZoom = Math.max(0.1, Math.min(8, pinch.startZoom * (curDist / pinch.startDist)));
        const ratio = nextZoom / pinch.startZoom;

        setZoom(nextZoom);
        setIsFitMode(false);
        setPan({
          x: curMidX - (pinch.startMidX - pinch.startPanX) * ratio,
          y: curMidY - (pinch.startMidY - pinch.startPanY) * ratio,
        });
        return;
      }
    }

    const drag = dragStateRef.current;
    if (!drag.type) return;

    if (drag.type === 'pan') {
      const dx = e.clientX - drag.startClientX;
      const dy = e.clientY - drag.startClientY;
      if (isMobile) setIsFitMode(false);
      setPan({ x: drag.startPanX + dx, y: drag.startPanY + dy });
      return;
    }

    if (drag.type === 'split') {
      if (!canCompare) return;
      const frame = stageFrameRef.current;
      if (!frame) return;
      const rect = frame.getBoundingClientRect();
      const pct = ((e.clientX - rect.left) / rect.width) * 100;
      setSplitPercent(Math.max(0, Math.min(100, pct)));
      return;
    }

    if (drag.type === 'crop' && sourceImage && cropRegion) {
      const dxSrc = (e.clientX - drag.startClientX) / zoom;
      const dySrc = (e.clientY - drag.startClientY) / zoom;
      const maxX = Math.max(0, sourceImage.width - cropRegion.width);
      const maxY = Math.max(0, sourceImage.height - cropRegion.height);
      const nextX = Math.max(0, Math.min(maxX, Math.round(drag.startCropX + dxSrc)));
      const nextY = Math.max(0, Math.min(maxY, Math.round(drag.startCropY + dySrc)));
      onChangeCropOrigin(nextX, nextY);
    }
  };

  const handlePointerUp = (e: React.PointerEvent) => {
    if (e.pointerType === 'touch') {
      activeTouchPointersRef.current.delete(e.pointerId);
      if (activeTouchPointersRef.current.size < 2) {
        pinchStateRef.current = null;
      }
    }
    dragStateRef.current.type = null;
    setIsDraggingStage(false);
    setIsDraggingSplit(false);
  };

  const handleZoomPreset = (presetId: (typeof ZOOM_PRESETS)[number]['id']) => {
    if (isRenderLocked) return;
    if (presetId === 'fit') {
      applyFit();
      return;
    }
    const numeric = parseFloat(presetId);
    setZoom(numeric);
    setIsFitMode(false);
    setPan({ x: 0, y: 0 });
  };

  const handleStepZoom = (direction: 'in' | 'out') => {
    if (isRenderLocked) return;
    const next = Math.max(0.1, Math.min(8, direction === 'in' ? zoom * 1.25 : zoom / 1.25));
    setZoom(next);
    setIsFitMode(false);
  };

  const handleDropOnStage = (e: React.DragEvent) => {
    e.preventDefault();
    setStageDragOver(false);
    if (isRunning) return;
    const file = e.dataTransfer.files?.[0];
    if (file) onDropFile(file);
  };

  const zoomPercentLabel = `${Math.round(zoom * 100)}%`;

  // Keep outputVersion referenced cleanly to ensure React tracks live canvas paints
  void outputVersion;

  return (
    <main className="flex-1 min-w-0 h-full flex flex-col bg-[#0d0d0f]">
      {/* Persistent hidden image picker used by empty state & top toolbar Change Image */}
      <input
        ref={stageFileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onDropFile(file);
          e.target.value = '';
        }}
      />

      {/* Top Inspection Toolbar (Desktop only) */}
      {!isMobile && (
      <header className="h-[48px] px-4 bg-[#16161a] border-b border-[#26262c] flex items-center justify-between gap-4 shrink-0 overflow-x-auto">
        {/* Left Controls: Comparator Scaling, Source Resolution & Image Actions */}
        <div className="flex items-center gap-3 shrink-0">
          {canCompare ? (
            <>
              <div className="flex items-center gap-2">
                <span className="text-[11px] text-[#8e8e98] whitespace-nowrap">Before:</span>
                <div className="flex items-center gap-0.5 p-0.5 bg-[#101014] border border-[#26262c] rounded-[4px]">
                  <button
                    type="button"
                    onClick={() => setBeforeScaleMode('bicubic')}
                    className={`px-2 py-1 text-[11px] font-medium rounded-[3px] transition-colors whitespace-nowrap ${
                      beforeScaleMode === 'bicubic'
                        ? 'bg-[#26262c] text-[#f4f4f6]'
                        : 'text-[#8e8e98] hover:text-[#e4e4ea]'
                    }`}
                  >
                    Bicubic
                  </button>
                  <button
                    type="button"
                    onClick={() => setBeforeScaleMode('nearest')}
                    className={`px-2 py-1 text-[11px] font-medium rounded-[3px] transition-colors whitespace-nowrap ${
                      beforeScaleMode === 'nearest'
                        ? 'bg-[#26262c] text-[#f4f4f6]'
                        : 'text-[#8e8e98] hover:text-[#e4e4ea]'
                    }`}
                  >
                    Nearest
                  </button>
                </div>
              </div>

              {cropMode && !isRunning && (
                <>
                  <div className="h-4 w-px bg-[#26262c]" aria-hidden="true" />
                  <button
                    type="button"
                    onClick={() => onSetEditingCrop(true)}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium text-[#8cc71a] bg-[#8cc71a]/10 border border-[#8cc71a]/30 rounded-[4px] hover:bg-[#8cc71a]/15 transition-colors whitespace-nowrap"
                  >
                    <Crop className="w-3 h-3" />
                    Adjust Crop
                  </button>
                </>
              )}
            </>
          ) : (
            <div className="flex items-center gap-2 text-[12px] text-[#8e8e98]">
              {sourceImage ? (
                cropMode && !isRunning ? (
                  <>
                    <Crop className="w-3.5 h-3.5 text-[#8cc71a]" />
                    <span className="text-[#f4f4f6] font-medium whitespace-nowrap">
                      Drag reticle to position test crop
                    </span>
                    {isResultReady && (
                      <button
                        type="button"
                        onClick={() => onSetEditingCrop(false)}
                        className="ml-1 px-2.5 py-1 text-[11px] font-medium text-[#f4f4f6] bg-[#26262c] rounded-[3px] hover:bg-[#32323c] whitespace-nowrap"
                      >
                        Return to Output
                      </button>
                    )}
                  </>
                ) : (
                  <span
                    className="text-[12px] font-medium text-[#e4e4ea] max-w-[160px] truncate"
                    title={sourceImage.name}
                  >
                    {sourceImage.name}
                  </span>
                )
              ) : (
                <span className="whitespace-nowrap">
                  {isLoadingImage ? 'Decoding image...' : 'Viewport idle'}
                </span>
              )}
            </div>
          )}

          {sourceImage ? (
            <>
              <div className="h-4 w-px bg-[#26262c]" aria-hidden="true" />

              <span className="text-[11px] font-mono tabular-nums text-[#8e8e98] whitespace-nowrap">
                {sourceImage.width} × {sourceImage.height} →{' '}
                <span className="text-[#8cc71a]">
                  {sourceImage.width * SCALE_FACTOR} × {sourceImage.height * SCALE_FACTOR}
                </span>
              </span>

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  data-tour="upload-fallback"
                  disabled={isRunning || isLoadingImage}
                  onClick={() => stageFileInputRef.current?.click()}
                  className="h-7 px-2.5 rounded-[4px] bg-[#1f1f26] border border-[#32323a] hover:border-[#8cc71a] text-[#e4e4e7] text-[11px] font-medium inline-flex items-center gap-1.5 transition-colors whitespace-nowrap disabled:opacity-40 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                >
                  <Upload className="w-3 h-3 shrink-0" />
                  Change Image
                </button>
                <button
                  type="button"
                  disabled={isRunning || isLoadingImage}
                  onClick={() => setConfirmClearOpen(true)}
                  aria-label="Clear loaded image"
                  title="Clear loaded image"
                  className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] hover:border-[#e5484d]/50 text-[#8e8e98] hover:text-[#ff8a8e] inline-flex items-center justify-center transition-colors disabled:opacity-40 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#e5484d]"
                >
                  <Trash2 className="w-3.5 h-3.5 shrink-0" />
                </button>
                <div className="h-4 w-px bg-[#26262c] mx-0.5" aria-hidden="true" />
                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    disabled={!canUndo || isRunning || isLoadingImage}
                    onClick={onUndo}
                    aria-label="Undo"
                    title="Undo (Ctrl+Z)"
                    className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] text-[#c5c5cf] hover:text-[#f4f4f6] hover:border-[#3a3a46] inline-flex items-center justify-center transition-colors disabled:opacity-35 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                  >
                    <Undo2 className="w-3.5 h-3.5 shrink-0" />
                  </button>
                  <button
                    type="button"
                    disabled={!canRedo || isRunning || isLoadingImage}
                    onClick={onRedo}
                    aria-label="Redo"
                    title="Redo (Ctrl+Shift+Z)"
                    className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] text-[#c5c5cf] hover:text-[#f4f4f6] hover:border-[#3a3a46] inline-flex items-center justify-center transition-colors disabled:opacity-35 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                  >
                    <Redo2 className="w-3.5 h-3.5 shrink-0" />
                  </button>
                </div>
              </div>
            </>
          ) : (
            <>
              <div className="h-4 w-px bg-[#26262c]" aria-hidden="true" />
              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  disabled={!canUndo || isRunning || isLoadingImage}
                  onClick={onUndo}
                  aria-label="Undo"
                  title="Undo (Ctrl+Z)"
                  className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] text-[#c5c5cf] hover:text-[#f4f4f6] hover:border-[#3a3a46] inline-flex items-center justify-center transition-colors disabled:opacity-35 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                >
                  <Undo2 className="w-3.5 h-3.5 shrink-0" />
                </button>
                <button
                  type="button"
                  disabled={!canRedo || isRunning || isLoadingImage}
                  onClick={onRedo}
                  aria-label="Redo"
                  title="Redo (Ctrl+Shift+Z)"
                  className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] text-[#c5c5cf] hover:text-[#f4f4f6] hover:border-[#3a3a46] inline-flex items-center justify-center transition-colors disabled:opacity-35 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                >
                  <Redo2 className="w-3.5 h-3.5 shrink-0" />
                </button>
              </div>
            </>
          )}
        </div>

        {/* Right Controls: Tile Grid & Zoom Presets */}
        <div className="flex items-center gap-2 shrink-0">
          {showOutputStage && tiles.length > 0 && (
            <button
              type="button"
              onClick={() => setShowTileGrid((v) => !v)}
              aria-label="Toggle live tile grid overlay"
              title="Toggle live tile grid overlay"
              className={`w-7 h-7 inline-flex items-center justify-center rounded-[4px] border transition-colors ${
                showTileGrid
                  ? 'bg-[#26262c] text-[#f4f4f6] border-[#383844]'
                  : 'bg-transparent text-[#8e8e98] border-[#26262c] hover:text-[#e4e4ea]'
              }`}
            >
              <Grid className="w-3.5 h-3.5" />
            </button>
          )}

          <div className="flex items-center gap-0.5 p-0.5 bg-[#101014] border border-[#26262c] rounded-[4px]">
            {ZOOM_PRESETS.map((preset) => {
              const active =
                preset.id === 'fit'
                  ? isFitMode
                  : !isFitMode && Math.abs(zoom - parseFloat(preset.id)) < 0.02;
              const isFitPreset = preset.id === 'fit';
              return (
                <button
                  key={preset.id}
                  type="button"
                  disabled={!sourceImage || isRenderLocked}
                  onClick={() => handleZoomPreset(preset.id)}
                  aria-label={isFitPreset ? 'Fit to screen' : `Zoom ${preset.label}`}
                  title={isFitPreset ? 'Fit to screen' : `Zoom ${preset.label}`}
                  className={`px-2 py-1 text-[11px] font-mono tabular-nums rounded-[3px] inline-flex items-center justify-center transition-colors whitespace-nowrap disabled:opacity-35 ${
                    active
                      ? 'bg-[#26262c] text-[#f4f4f6]'
                      : 'text-[#8e8e98] hover:text-[#e4e4ea]'
                  }`}
                >
                  {isFitPreset ? <Maximize className="w-3.5 h-3.5" /> : preset.label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!sourceImage || isRenderLocked}
              onClick={() => handleStepZoom('out')}
              aria-label="Zoom out"
              className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] text-[#c5c5cf] hover:text-[#f4f4f6] hover:border-[#3a3a46] inline-flex items-center justify-center disabled:opacity-35"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="w-[46px] text-center text-[11px] font-mono tabular-nums text-[#d4d4dc]">
              {sourceImage ? zoomPercentLabel : '—'}
            </span>
            <button
              type="button"
              disabled={!sourceImage || isRenderLocked}
              onClick={() => handleStepZoom('in')}
              aria-label="Zoom in"
              className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] text-[#c5c5cf] hover:text-[#f4f4f6] hover:border-[#3a3a46] inline-flex items-center justify-center disabled:opacity-35"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </header>
      )}

      {/* Mobile Compact Loaded-Image / History Top Bar */}
      {isMobile && (sourceImage || canUndo || canRedo) && (
        <div className="px-3 py-2 bg-[#16161a]/95 border-b border-[#26262c] flex items-center justify-between gap-2 shrink-0">
          {sourceImage ? (
            <span className="text-[11px] font-mono tabular-nums text-[#8e8e98] truncate">
              {sourceImage.width}×{sourceImage.height} →{' '}
              <span className="text-[#8cc71a] font-medium">
                {sourceImage.width * SCALE_FACTOR}×{sourceImage.height * SCALE_FACTOR}
              </span>
            </span>
          ) : (
            <span className="text-[11px] text-[#8e8e98] truncate">Canvas empty</span>
          )}
          <div className="flex items-center gap-1.5 shrink-0">
            {sourceImage && (
              <>
                <button
                  type="button"
                  data-tour="upload-fallback"
                  disabled={isRunning || isLoadingImage}
                  onClick={() => stageFileInputRef.current?.click()}
                  className="h-7 px-2.5 rounded-[4px] bg-[#1f1f26] border border-[#32323a] active:border-[#8cc71a] text-[#e4e4e7] text-[11px] font-medium inline-flex items-center gap-1 transition-colors whitespace-nowrap disabled:opacity-40"
                >
                  <Upload className="w-3 h-3 shrink-0" />
                  Change
                </button>
                <button
                  type="button"
                  disabled={isRunning || isLoadingImage}
                  onClick={() => setConfirmClearOpen(true)}
                  aria-label="Clear loaded image"
                  title="Clear loaded image"
                  className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] active:border-[#e5484d]/50 text-[#8e8e98] active:text-[#ff8a8e] inline-flex items-center justify-center transition-colors disabled:opacity-40"
                >
                  <Trash2 className="w-3.5 h-3.5 shrink-0" />
                </button>
              </>
            )}
            <button
              type="button"
              disabled={!canUndo || isRunning || isLoadingImage}
              onClick={onUndo}
              aria-label="Undo"
              title="Undo"
              className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] text-[#c5c5cf] active:text-[#f4f4f6] inline-flex items-center justify-center transition-colors disabled:opacity-35"
            >
              <Undo2 className="w-3.5 h-3.5 shrink-0" />
            </button>
            <button
              type="button"
              disabled={!canRedo || isRunning || isLoadingImage}
              onClick={onRedo}
              aria-label="Redo"
              title="Redo"
              className="w-7 h-7 rounded-[4px] border border-[#26262c] bg-[#101014] text-[#c5c5cf] active:text-[#f4f4f6] inline-flex items-center justify-center transition-colors disabled:opacity-35"
            >
              <Redo2 className="w-3.5 h-3.5 shrink-0" />
            </button>
          </div>
        </div>
      )}

      {/* Interactive Canvas Stage */}
      <div
        ref={containerRef}
        onWheel={handleWheel}
        onPointerDown={handleStagePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={(e) => {
          if (isRenderLocked) {
            e.preventDefault();
            e.stopPropagation();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!isRunning) setStageDragOver(true);
        }}
        onDragLeave={() => setStageDragOver(false)}
        onDrop={handleDropOnStage}
        className={`flex-1 min-h-0 relative overflow-hidden studio-stage-bg select-none ${
          sourceImage
            ? isRenderLocked
              ? 'cursor-default touch-none'
              : isDraggingStage
                ? 'cursor-grabbing touch-none'
                : 'cursor-grab touch-none'
            : 'cursor-default'
        }`}
      >
        {/* Drag-over veil */}
        {stageDragOver && (
          <div className="absolute inset-4 z-40 rounded-[6px] border-2 border-dashed border-[#8cc71a] bg-[#0d0d0f]/80 flex items-center justify-center pointer-events-none">
            <p className="text-[14px] font-medium text-[#8cc71a]">
              Drop source image to load
            </p>
          </div>
        )}

        {/* Empty State */}
        {!sourceImage ? (
          isMobile ? (
            <div className="w-full h-full overflow-y-auto overscroll-contain flex items-center justify-center p-4">
              <div className="w-full max-w-[420px] my-auto bg-[#16161a] border border-[#26262c] rounded-[8px] p-4 space-y-4">
                <div className="space-y-1">
                  <div className="flex items-center gap-1.5 text-[#8cc71a]">
                    <Maximize2 className="w-3.5 h-3.5" />
                    <span className="text-[11px] font-mono">4× Super-Resolution Stage</span>
                  </div>
                  <h1 className="text-[17px] font-semibold text-[#f4f4f6] tracking-tight leading-snug">
                    Load an image to inspect &amp; upscale
                  </h1>
                  <p className="text-[12px] text-[#8e8e98] leading-relaxed">
                    Select a PNG, JPEG, or WebP from your device or try a built-in sample below.
                  </p>
                </div>

                {/* Touch-Friendly Highlighted Dropzone Card */}
                <div
                  data-tour="upload"
                  role="button"
                  tabIndex={0}
                  aria-label="Select image from device"
                  onClick={() => stageFileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      stageFileInputRef.current?.click();
                    }
                  }}
                  className="rounded-[6px] border border-dashed border-[rgba(140,199,26,0.32)] bg-[#131317] bg-[linear-gradient(135deg,rgba(140,199,26,0.04)_0%,rgba(140,199,26,0.04)_100%)] p-3.5 space-y-3 active:border-[rgba(140,199,26,0.65)] transition-colors"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="w-9 h-9 rounded-[4px] bg-[rgba(140,199,26,0.08)] border border-[rgba(140,199,26,0.22)] flex items-center justify-center shrink-0">
                      <ImageIcon className="w-4 h-4 text-[#8cc71a]" />
                    </div>
                    <div className="min-w-0">
                      <p className="text-[12px] font-medium text-[#f4f4f6] truncate">
                        PNG, JPG, or WebP
                      </p>
                      <p className="text-[11px] text-[#8e8e98] truncate">
                        Processed 100% locally in WebGPU
                      </p>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      stageFileInputRef.current?.click();
                    }}
                    className="w-full h-11 px-4 rounded-[4px] bg-[rgba(140,199,26,0.12)] border border-[rgba(140,199,26,0.4)] active:border-[#8cc71a] active:bg-[rgba(140,199,26,0.2)] text-[#ffffff] text-[13px] font-semibold inline-flex items-center justify-center gap-2 transition-colors"
                  >
                    <Upload className="w-4 h-4 shrink-0 text-[#8cc71a]" />
                    Select Image
                  </button>
                </div>

                {/* Built-in Samples (Compact 3-Column Grid) */}
                <div className="space-y-2">
                  <p className="text-[11px] font-medium text-[#8e8e98]">Built-in samples</p>
                  <div className="grid grid-cols-3 gap-2">
                    {BUILTIN_SAMPLES.map((sample) => (
                      <button
                        key={sample.id}
                        type="button"
                        onClick={() => onSelectSample(sample.id)}
                        className="group text-left rounded-[4px] border border-[#26262c] bg-[#121216] active:border-[#8cc71a]/70 overflow-hidden transition-colors"
                      >
                        <div className="aspect-[4/3] w-full bg-[#0d0d0f] overflow-hidden">
                          <img
                            src={sample.url}
                            alt={sample.label}
                            referrerPolicy="no-referrer"
                            className="w-full h-full object-cover"
                          />
                        </div>
                        <div className="p-1.5 space-y-0.5">
                          <p className="text-[11px] font-medium text-[#f4f4f6] truncate">
                            {sample.label}
                          </p>
                          <p className="text-[9.5px] font-mono text-[#8e8e98] truncate">
                            {sample.targetWidth}×{sample.targetHeight}
                          </p>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                <p className="pt-1 border-t border-[#26262c] text-[9.5px] text-[#8e8e98] text-center truncate">
                  Model: 4xNomos2_hq_atd by helaman (CC-BY-4.0) · WebGPU local
                </p>
              </div>
            </div>
          ) : (
          <div className="w-full h-full flex items-center justify-center p-8">
            <div className="max-w-lg w-full bg-[#16161a] border border-[#26262c] rounded-[6px] p-6 space-y-5">
              <div className="space-y-1.5">
                <div className="flex items-center gap-2 text-[#8cc71a]">
                  <Maximize2 className="w-4 h-4" />
                  <span className="text-[12px] font-mono">4× Super-Resolution Stage</span>
                </div>
                <h1 className="text-[20px] font-semibold text-[#f4f4f6] tracking-tight">
                  Load an image to inspect &amp; upscale
                </h1>
                <p className="text-[13px] text-[#8e8e98] leading-relaxed">
                  Drop any PNG, JPEG, or WebP file directly onto the stage—or pick one of the
                  high-detail studio samples below.{' '}
                  {!hasModel &&
                    'The 4× upscaling model downloads and caches automatically in the left sidebar.'}
                </p>
              </div>

              {/* Clickable Dropzone & Explicit Upload Button */}
              <div
                data-tour="upload"
                role="button"
                tabIndex={0}
                aria-label="Upload image from PC"
                onClick={() => stageFileInputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    stageFileInputRef.current?.click();
                  }
                }}
                className={`rounded-[5px] border border-dashed bg-[#131317] px-4 py-4 flex items-center justify-between gap-4 cursor-pointer transition-all duration-150 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a] ${
                  stageDragOver
                    ? 'border-[rgba(140,199,26,0.65)] bg-[linear-gradient(135deg,rgba(140,199,26,0.08)_0%,rgba(140,199,26,0.08)_100%)] shadow-[0_0_24px_rgba(140,199,26,0.08)]'
                    : 'border-[rgba(140,199,26,0.28)] bg-[linear-gradient(135deg,rgba(140,199,26,0.04)_0%,rgba(140,199,26,0.04)_100%)] hover:border-[rgba(140,199,26,0.65)] hover:bg-[linear-gradient(135deg,rgba(140,199,26,0.08)_0%,rgba(140,199,26,0.08)_100%)] hover:shadow-[0_0_24px_rgba(140,199,26,0.08)]'
                }`}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div className="w-9 h-9 rounded-[4px] bg-[rgba(140,199,26,0.08)] border border-[rgba(140,199,26,0.22)] flex items-center justify-center shrink-0">
                    <ImageIcon className="w-4 h-4 text-[#8cc71a]" />
                  </div>
                  <div className="min-w-0">
                    <p className="text-[12px] font-medium text-[#f4f4f6] truncate">
                      Drag &amp; drop PNG, JPG, or WebP
                    </p>
                    <p className="text-[11px] text-[#8e8e98] truncate">
                      Or select an image directly from your computer
                    </p>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    stageFileInputRef.current?.click();
                  }}
                  className="h-8 px-3 rounded-[4px] bg-[rgba(140,199,26,0.10)] border border-[rgba(140,199,26,0.35)] hover:border-[#8cc71a] hover:bg-[rgba(140,199,26,0.18)] text-[#ffffff] text-[12px] font-medium inline-flex items-center gap-1.5 transition-colors duration-150 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                >
                  <Upload className="w-3.5 h-3.5 shrink-0" />
                  Upload
                </button>
              </div>

              <div className="grid grid-cols-3 gap-3">
                {BUILTIN_SAMPLES.map((sample) => (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => onSelectSample(sample.id)}
                    className="group text-left rounded-[4px] border border-[#26262c] bg-[#121216] hover:border-[#8cc71a]/70 overflow-hidden transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                  >
                    <div className="aspect-[4/3] w-full bg-[#0d0d0f] overflow-hidden">
                      <img
                        src={sample.url}
                        alt={sample.label}
                        referrerPolicy="no-referrer"
                        className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-200"
                      />
                    </div>
                    <div className="p-2 space-y-0.5">
                      <p className="text-[12px] font-medium text-[#f4f4f6] truncate">
                        {sample.label}
                      </p>
                      <p className="text-[10px] font-mono text-[#8e8e98] truncate">
                        {sample.targetWidth} × {sample.targetHeight}
                      </p>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </div>
          )
        ) : (
          /* Zoom & Pan Transform Layer */
          <div className="w-full h-full flex items-center justify-center">
            <div
              ref={stageFrameRef}
              style={{
                width: `${stageW}px`,
                height: `${stageH}px`,
                transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
                transformOrigin: 'center center',
              }}
              className="relative shrink-0 shadow-[0_0_0_1px_#26262c] bg-[#0d0d0f]"
            >
              {/* Layer 1: Before / Source Canvas */}
              <canvas
                ref={beforeCanvasRef}
                style={{
                  imageRendering:
                    canCompare && beforeScaleMode === 'nearest' ? 'pixelated' : 'auto',
                }}
                className="absolute inset-0 w-full h-full block opacity-100"
              />

              {/* Layer 2: After 4x Output Canvas (mounted persistently so inference writes directly to it) */}
              <canvas
                ref={outputCanvasRef}
                style={{
                  clipPath: canCompare ? `inset(0 0 0 ${splitPercent}%)` : undefined,
                  transition: isDraggingSplit
                    ? 'opacity 200ms'
                    : 'opacity 200ms, clip-path 180ms ease-out',
                  imageRendering: zoom >= 2 ? 'pixelated' : 'auto',
                }}
                className={`absolute inset-0 w-full h-full block ${
                  !canCompare ? 'opacity-0 pointer-events-none' : 'opacity-100'
                }`}
              />

              {/* Layer 3: Live Tile Progress Overlay */}
              {showOutputStage && showTileGrid && tiles.length > 0 && (!canCompare || splitPercent < 99.5) && (
                <>
                  <svg
                    viewBox={`0 0 ${stageW} ${stageH}`}
                    className="absolute inset-0 w-full h-full pointer-events-none"
                  >
                    {tiles.map((tile) => {
                      if (tile.status === 'active') return null;
                      const x = tile.coreX * SCALE_FACTOR;
                      const y = tile.coreY * SCALE_FACTOR;
                      const w = tile.coreW * SCALE_FACTOR;
                      const h = tile.coreH * SCALE_FACTOR;

                      if (tile.status === 'pending') {
                        return (
                          <rect
                            key={tile.index}
                            x={x}
                            y={y}
                            width={w}
                            height={h}
                            fill="rgba(13, 13, 15, 0.35)"
                            stroke="rgba(255, 255, 255, 0.14)"
                            strokeWidth={Math.max(1, 1 / zoom)}
                            strokeDasharray={`${Math.max(6, 6 / zoom)} ${Math.max(4, 4 / zoom)}`}
                          />
                        );
                      }

                      return (
                        <rect
                          key={tile.index}
                          x={x}
                          y={y}
                          width={w}
                          height={h}
                          fill="none"
                          stroke="rgba(255, 255, 255, 0.14)"
                          strokeWidth={Math.max(1, 1 / zoom)}
                        />
                      );
                    })}
                  </svg>

                  {tiles
                    .filter((tile) => tile.status === 'active')
                    .map((tile) => {
                      const x = tile.coreX * SCALE_FACTOR;
                      const y = tile.coreY * SCALE_FACTOR;
                      const w = tile.coreW * SCALE_FACTOR;
                      const h = tile.coreH * SCALE_FACTOR;
                      const invZoom = 1 / Math.max(zoom, 0.05);
                      const borderPx = Math.max(1.75, 1.75 * invZoom);
                      const innerGlowPx = Math.max(12, 12 * invZoom);
                      const outerGlowPx = Math.max(10, 10 * invZoom);

                      return (
                        <div
                          key={`active-tile-${tile.index}`}
                          className="tile-active-breathe absolute pointer-events-none box-border"
                          style={{
                            left: `${x}px`,
                            top: `${y}px`,
                            width: `${w}px`,
                            height: `${h}px`,
                            backgroundColor: 'rgba(249, 115, 22, 0.22)',
                            border: `${borderPx}px solid #f97316`,
                            boxShadow: `inset 0 0 ${innerGlowPx}px rgba(249, 115, 22, 0.25), 0 0 ${outerGlowPx}px rgba(249, 115, 22, 0.35)`,
                          }}
                        />
                      );
                    })}
                </>
              )}

              {/* Layer 4: Draggable Quick-Test Crop Reticle (Source / Crop-Editor Mode) */}
              {!showOutputStage && cropMode && cropRegion && (
                <div className="absolute inset-0 overflow-hidden pointer-events-none">
                  <div
                    role="slider"
                    aria-label="Draggable Sample crop region"
                    aria-valuetext={`${cropRegion.width} by ${cropRegion.height} at x ${cropRegion.x}, y ${cropRegion.y}`}
                    onPointerDown={handleCropPointerDown}
                    style={{
                      left: `${cropRegion.x}px`,
                      top: `${cropRegion.y}px`,
                      width: `${cropRegion.width}px`,
                      height: `${cropRegion.height}px`,
                      boxShadow: '0 0 0 9999px rgba(13, 13, 15, 0.62)',
                      borderWidth: `${Math.max(1.5, 1.5 / zoom)}px`,
                    }}
                    className="absolute border-[#8cc71a] cursor-move pointer-events-auto touch-none"
                  >
                    {/* Center crosshair */}
                    <div
                      style={{ transform: `scale(${1 / zoom})` }}
                      className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 w-3 h-3 pointer-events-none"
                    >
                      <div className="absolute left-1/2 top-0 bottom-0 w-px bg-[#8cc71a]/75 -translate-x-1/2" />
                      <div className="absolute top-1/2 left-0 right-0 h-px bg-[#8cc71a]/75 -translate-y-1/2" />
                    </div>

                    {/* Floating coordinate label (counter-scaled to remain crisp) */}
                    <div
                      style={{
                        transform: `scale(${1 / zoom})`,
                        transformOrigin: 'top left',
                      }}
                      className="absolute -top-6 left-0 px-1.5 py-0.5 rounded-[2px] bg-[#8cc71a] text-[#0d0d0f] font-mono text-[10px] font-semibold tabular-nums whitespace-nowrap pointer-events-none"
                    >
                      {cropRegion.width}×{cropRegion.height} @ ({cropRegion.x}, {cropRegion.y})
                    </div>
                  </div>
                </div>
              )}

              {/* Layer 5: Split-Screen Vertical Divider (only visible once upscaling completes) */}
              {canCompare && (
                <div
                  onPointerDown={handleSplitPointerDown}
                  style={{
                    left: `${splitPercent}%`,
                    transition: isDraggingSplit ? 'none' : 'left 180ms ease-out',
                  }}
                  className={`comparator-reveal absolute top-0 bottom-0 -translate-x-1/2 cursor-ew-resize z-20 flex items-center justify-center touch-none ${
                    isMobile ? 'w-11' : 'w-6'
                  }`}
                >
                  {/* Crisp 1px vertical hairline (counter-scaled width for hairline sharpness) */}
                  <div
                    style={{ width: `${Math.max(1.5, 1.5 / zoom)}px` }}
                    className="h-full bg-[#8cc71a] shadow-[0_0_8px_rgba(0,0,0,0.85)]"
                  />
                  {/* Tactile grip handle counter-scaled to stay constant UI size */}
                  <div
                    style={{ transform: `scale(${1 / zoom})` }}
                    className={`absolute rounded-[4px] bg-[#16161a] border border-[#8cc71a] text-[#8cc71a] shadow-lg flex items-center justify-center touch-none ${
                      isMobile ? 'w-9 h-10' : 'w-7 h-9'
                    }`}
                  >
                    <ChevronsLeftRight className={isMobile ? 'w-4 h-4' : 'w-3.5 h-3.5'} />
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Prominent Floating Upscaling Progress HUD (Top-Center) */}
        {isRunning && (
          <div
            role="status"
            aria-live="polite"
            onPointerDown={(e) => e.stopPropagation()}
            className={`absolute left-1/2 -translate-x-1/2 z-30 bg-[#16161a]/95 backdrop-blur-md border border-[#35353f] rounded-[6px] shadow-[0_14px_36px_rgba(0,0,0,0.7)] space-y-2.5 ${
              isMobile
                ? 'top-2.5 w-auto min-w-[260px] max-w-[calc(100%-20px)] px-3.5 py-2.5'
                : 'top-3 w-auto min-w-[300px] max-w-[min(380px,calc(100%-32px))] px-4 py-3'
            }`}
          >
            {(() => {
              const hudPct = Math.max(0, Math.min(100, telemetry.progressPct));
              const tilePct = Math.max(0, Math.min(100, telemetry.tileProgressPct));
              const barWidthPct = hudPct > 0 ? hudPct : 2.5;
              const tileLabel = `${Math.min(
                telemetry.totalTiles || 1,
                telemetry.completedTiles + 1
              )} / ${telemetry.totalTiles || 1} (${tilePct}%)...`;
              const primaryLabel = isCancelling
                ? statusText
                  ? /\bUpscaling\b/i.test(statusText)
                    ? statusText.replace(/\bUpscaling\b/i, 'Cancelling')
                    : 'Cancelling...'
                  : `Cancelling tile ${tileLabel}`
                : statusText ?? `Upscaling tile ${tileLabel}`;

              return (
                <>
                  <div className="flex items-center gap-3 min-w-0">
                    <span
                      className={`leading-none font-mono font-bold tabular-nums text-[#8cc71a] shrink-0 ${
                        isMobile ? 'text-[20px]' : 'text-[24px]'
                      }`}
                    >
                      {hudPct}%
                    </span>
                    <div className="min-w-0 space-y-0.5">
                      <p
                        className={`text-[12px] font-mono font-medium tabular-nums whitespace-nowrap truncate ${
                          isCancelling ? 'text-[#ff8a8e]' : 'text-[#f4f4f6]'
                        }`}
                      >
                        {primaryLabel}
                      </p>
                      <div className="flex items-center gap-1.5 text-[10.5px] font-mono tabular-nums text-[#8e8e98] whitespace-nowrap">
                        <span>Elapsed {formatHudSeconds(telemetry.elapsedMs)}</span>
                        <span aria-hidden="true">·</span>
                        <span>
                          Estimated{' '}
                          {telemetry.completedTiles > 0
                            ? formatHudSeconds(telemetry.etaMs)
                            : 'Estimating...'}
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="w-full h-1.5 bg-[#26262c] rounded-[2px] overflow-hidden">
                    <div
                      className="h-full bg-[#8cc71a] transition-[width] duration-[180ms] ease-linear"
                      style={{ width: `${barWidthPct}%` }}
                    />
                  </div>
                </>
              );
            })()}
          </div>
        )}

        {/* Interactive Floating Before / After Toggle Buttons (Viewport-anchored, only visible once upscaling completes) */}
        {sourceImage && canCompare && (() => {
          const beforeWeight = Math.max(0, Math.min(1, splitPercent / 100));
          const afterWeight = 1 - beforeWeight;
          const isFullBefore = splitPercent >= 99.5;
          const isFullAfter = splitPercent <= 0.5;

          return (
            <>
              <button
                type="button"
                onPointerDown={(e) => e.stopPropagation()}
                onClick={() => setSplitPercent(isFullBefore ? 50 : 100)}
                aria-pressed={isFullBefore}
                aria-label={isFullBefore ? 'Return to split comparison' : 'Show original Before image'}
                title={isFullBefore ? 'Click to return to split comparison' : 'Show original Before image'}
                style={getComparatorBadgeStyle(beforeWeight)}
                className="comparator-reveal absolute top-3 left-3 z-20 px-2.5 py-1 rounded-[4px] border text-[11px] font-mono cursor-pointer select-none transition-[transform,filter] duration-150 hover:brightness-115 active:scale-[0.97] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
              >
                Before
              </button>
              <button
                type="button"
                onPointerDown={(e) => e.stopPropagation()}
                onClick={() => setSplitPercent(isFullAfter ? 50 : 0)}
                aria-pressed={isFullAfter}
                aria-label={isFullAfter ? 'Return to split comparison' : 'Show 4× upscaled After image'}
                title={isFullAfter ? 'Click to return to split comparison' : 'Show 4× upscaled After image'}
                style={getComparatorBadgeStyle(afterWeight)}
                className="comparator-reveal absolute top-3 right-3 z-20 px-2.5 py-1 rounded-[4px] border text-[11px] font-mono cursor-pointer select-none transition-[transform,filter] duration-150 hover:brightness-115 active:scale-[0.97] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
              >
                After
              </button>
            </>
          );
        })()}
        {/* Mobile Floating Comparator Controls (Bottom of Stage) */}
        {isMobile && sourceImage && canCompare && (
          <div
            onPointerDown={(e) => e.stopPropagation()}
            className="absolute bottom-2.5 left-1/2 -translate-x-1/2 z-20 max-w-[calc(100%-16px)] flex items-center gap-1.5 px-1.5 py-1 rounded-[6px] bg-[#16161a]/92 backdrop-blur-md border border-[#2c2c35] shadow-[0_8px_24px_rgba(0,0,0,0.65)] overflow-x-auto"
          >

            <button
              type="button"
              onClick={() =>
                setBeforeScaleMode((m) => (m === 'bicubic' ? 'nearest' : 'bicubic'))
              }
              className="px-2 py-1 text-[10.5px] font-mono rounded-[4px] bg-[#101014] border border-[#26262c] text-[#c5c5cf] whitespace-nowrap shrink-0"
            >
              {beforeScaleMode === 'bicubic' ? 'Bicubic' : 'Nearest'}
            </button>

            <button
              type="button"
              onClick={applyFit}
              aria-label="Fit to screen"
              title="Fit to screen"
              className="w-7 h-7 inline-flex items-center justify-center rounded-[4px] bg-[#101014] border border-[#26262c] text-[#c5c5cf] shrink-0"
            >
              <Maximize className="w-3.5 h-3.5" />
            </button>

            {cropMode && (
              <button
                type="button"
                onClick={() => onSetEditingCrop(true)}
                className="px-2 py-1 text-[10.5px] font-medium rounded-[4px] bg-[#8cc71a]/12 border border-[#8cc71a]/35 text-[#8cc71a] inline-flex items-center gap-1 whitespace-nowrap shrink-0"
              >
                <Crop className="w-3 h-3" />
                Crop
              </button>
            )}
          </div>
        )}

        {/* Mobile Floating Crop Reticle Hint */}
        {isMobile && sourceImage && cropMode && !showOutputStage && !isRunning && (
          <div
            onPointerDown={(e) => e.stopPropagation()}
            className="absolute bottom-2.5 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2 px-3 py-1.5 rounded-[6px] bg-[#16161a]/92 backdrop-blur-md border border-[#2c2c35] shadow-[0_8px_24px_rgba(0,0,0,0.65)]"
          >
            <Crop className="w-3.5 h-3.5 text-[#8cc71a] shrink-0" />
            <span className="text-[11px] text-[#f4f4f6] whitespace-nowrap">
              Drag box to position crop
            </span>
            {isResultReady && (
              <button
                type="button"
                onClick={() => onSetEditingCrop(false)}
                className="px-2 py-0.5 text-[10.5px] font-medium rounded-[3px] bg-[#26262c] text-[#f4f4f6] whitespace-nowrap"
              >
                Output
              </button>
            )}
          </div>
        )}
      </div>

      {/* Studio Attribution Footer (Desktop only) */}
      {!isMobile && (
      <footer className="h-[28px] px-4 bg-[#16161a] border-t border-[#26262c] flex items-center justify-between gap-4 text-[9.5px] text-[#8e8e98] shrink-0">
        <span className="truncate">
          Model: 4xNomos2_hq_atd by helaman (CC-BY-4.0) · 100% local in-browser processing
        </span>
        {sourceImage && (
          <span className="font-mono tabular-nums text-[#8e8e98] whitespace-nowrap shrink-0">
            {showOutputStage && outputRegion
              ? `Output ${outputRegion.width * SCALE_FACTOR} × ${outputRegion.height * SCALE_FACTOR} px`
              : `Source ${sourceImage.width} × ${sourceImage.height} px`}
          </span>
        )}
      </footer>
      )}
      {/* Clear Canvas Confirmation Dialog */}
      {confirmClearOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="clear-canvas-dialog-title"
          onClick={() => setConfirmClearOpen(false)}
          className="fixed inset-0 z-[110] flex items-center justify-center p-4 bg-[rgba(8,8,10,0.72)] backdrop-blur-[2px] select-none"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="tour-card-enter w-full max-w-[360px] rounded-[10px] bg-[#24252c] border border-[#3e414d] shadow-[0_20px_50px_rgba(0,0,0,0.65)] p-5 space-y-4"
          >
            <div className="flex items-start gap-3">
              <div className="w-9 h-9 rounded-[7px] bg-[#e5484d]/12 border border-[#e5484d]/30 flex items-center justify-center shrink-0 mt-0.5">
                <AlertTriangle className="w-4 h-4 text-[#ff8a8e]" />
              </div>
              <div className="space-y-1.5 min-w-0">
                <h3
                  id="clear-canvas-dialog-title"
                  className="text-[14.5px] font-semibold text-[#f4f4f6] leading-snug"
                >
                  Clear image from canvas?
                </h3>
                <p className="text-[12.5px] leading-relaxed text-[#cfd2dc]">
                  This will remove the current image and any upscaled output from the canvas. Are
                  you sure you want to continue?
                </p>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setConfirmClearOpen(false)}
                className="h-8 px-3.5 rounded-[5px] bg-transparent hover:bg-[#32343e] border border-[#454854] text-[12px] font-medium text-[#d4d6de] hover:text-[#f4f4f6] transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => {
                  setConfirmClearOpen(false);
                  onClearImage();
                }}
                className="h-8 px-3.5 rounded-[5px] bg-[#e5484d] hover:bg-[#f0565b] active:bg-[#cc3d42] text-[#ffffff] text-[12px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#e5484d] focus-visible:ring-offset-1 focus-visible:ring-offset-[#24252c]"
              >
                Clear Image
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
};
