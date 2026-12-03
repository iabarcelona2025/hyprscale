import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Cpu,
  Crop,
  Download,
  Image as ImageIcon,
  Layers,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  X,
} from 'lucide-react';

export const TOUR_STORAGE_KEY = 'hypr_scale_tour_completed_v1';

interface OnboardingTourProps {
  guideRequest: number;
  isSessionReady: boolean;
  hasError: boolean;
  isMobile: boolean;
}

type Placement = 'right' | 'left' | 'bottom' | 'top';

interface TourStepConfig {
  id: string;
  targetSelector: string;
  fallbackSelector?: string;
  preferredPlacement: Placement;
  title: string;
  description: string;
  exampleLabel?: string;
  exampleText?: string;
  showSplitPreview?: boolean;
  icon: React.ReactNode;
}

interface SpotlightRect {
  top: number;
  left: number;
  width: number;
  height: number;
}

interface PositionedCard {
  left: number;
  top: number;
  placement: Placement;
  arrowOffset: number; // px along the facing edge of the card
}

const SPOTLIGHT_PAD = 6;
const CARD_GAP = 16;
const VIEWPORT_MARGIN = 12;

function hasCompletedTourFlag(): boolean {
  try {
    return window.localStorage.getItem(TOUR_STORAGE_KEY) === 'true';
  } catch {
    return true;
  }
}

function persistTourCompleted(): void {
  try {
    window.localStorage.setItem(TOUR_STORAGE_KEY, 'true');
  } catch {
    // Ignore storage quota or private-mode restrictions
  }
}

function findTargetElement(selector: string, fallbackSelector?: string): HTMLElement | null {
  const primary = document.querySelector<HTMLElement>(selector);
  if (primary) {
    const rect = primary.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) return primary;
  }
  if (fallbackSelector) {
    const fallback = document.querySelector<HTMLElement>(fallbackSelector);
    if (fallback) {
      const rect = fallback.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) return fallback;
    }
  }
  return null;
}

function computeCardPosition(
  spot: SpotlightRect,
  cardW: number,
  cardH: number,
  preferred: Placement,
  vw: number,
  vh: number
): PositionedCard {
  const spaceRight = vw - (spot.left + spot.width) - CARD_GAP - VIEWPORT_MARGIN;
  const spaceLeft = spot.left - CARD_GAP - VIEWPORT_MARGIN;
  const spaceBottom = vh - (spot.top + spot.height) - CARD_GAP - VIEWPORT_MARGIN;
  const spaceTop = spot.top - CARD_GAP - VIEWPORT_MARGIN;

  const fits: Record<Placement, boolean> = {
    right: spaceRight >= cardW,
    left: spaceLeft >= cardW,
    bottom: spaceBottom >= cardH,
    top: spaceTop >= cardH,
  };

  const order: Placement[] =
    preferred === 'right'
      ? ['right', 'bottom', 'top', 'left']
      : preferred === 'top'
        ? ['top', 'bottom', 'right', 'left']
        : preferred === 'left'
          ? ['left', 'right', 'bottom', 'top']
          : ['bottom', 'top', 'right', 'left'];

  let placement: Placement = order.find((p) => fits[p]) ?? preferred;
  if (!fits[placement]) {
    // Pick whichever side has the largest available space relative to required dimension
    const scores: Array<{ p: Placement; ratio: number }> = [
      { p: 'right', ratio: spaceRight / cardW },
      { p: 'left', ratio: spaceLeft / cardW },
      { p: 'bottom', ratio: spaceBottom / cardH },
      { p: 'top', ratio: spaceTop / cardH },
    ];
    scores.sort((a, b) => b.ratio - a.ratio);
    placement = scores[0].p;
  }

  const targetCenterX = spot.left + spot.width / 2;
  const targetCenterY = spot.top + spot.height / 2;

  let left = 0;
  let top = 0;

  if (placement === 'right') {
    left = spot.left + spot.width + CARD_GAP;
    top = targetCenterY - cardH / 2;
  } else if (placement === 'left') {
    left = spot.left - cardW - CARD_GAP;
    top = targetCenterY - cardH / 2;
  } else if (placement === 'bottom') {
    left = targetCenterX - cardW / 2;
    top = spot.top + spot.height + CARD_GAP;
  } else {
    left = targetCenterX - cardW / 2;
    top = spot.top - cardH - CARD_GAP;
  }

  // Strictly clamp inside viewport
  left = Math.max(VIEWPORT_MARGIN, Math.min(vw - cardW - VIEWPORT_MARGIN, left));
  top = Math.max(VIEWPORT_MARGIN, Math.min(vh - cardH - VIEWPORT_MARGIN, top));

  // Position arrow along the facing edge pointing directly at the spotlight center
  const arrowOffset =
    placement === 'right' || placement === 'left'
      ? Math.max(28, Math.min(cardH - 28, targetCenterY - top))
      : Math.max(28, Math.min(cardW - 28, targetCenterX - left));

  return { left, top, placement, arrowOffset };
}

export const OnboardingTour: React.FC<OnboardingTourProps> = ({
  guideRequest,
  isSessionReady,
  hasError,
  isMobile,
}) => {
  const [isOpen, setIsOpen] = useState(false);
  // stepIndex: 0 = Centered Welcome Dialog, 1..steps.length = Targeted feature steps
  const [stepIndex, setStepIndex] = useState(0);
  const [spotlight, setSpotlight] = useState<SpotlightRect | null>(null);
  const [cardPos, setCardPos] = useState<PositionedCard | null>(null);

  const hasTriggeredRef = useRef(false);
  const lastGuideRequest = useRef(guideRequest);
  const manualGuide = useRef(false);
  const cardRef = useRef<HTMLDivElement>(null);

  const steps = useMemo<TourStepConfig[]>(() => {
    if (isMobile) {
      return [
        {
          id: 'upload',
          targetSelector: '[data-tour="upload"]',
          fallbackSelector: '[data-tour="upload-fallback"]',
          preferredPlacement: 'top',
          title: 'Input & Demo Images',
          description: 'Drop any photo or click a built-in demo to begin.',
          exampleLabel: 'Tip',
          exampleText: 'Best results on clean renders, product shots, or sharp photography.',
          icon: <ImageIcon className="w-4 h-4 text-[#8cc71a]" />,
        },
        {
          id: 'mobile-settings',
          targetSelector: '[data-tour="mobile-settings"]',
          preferredPlacement: 'top',
          title: 'Sample & Tile Size',
          description:
            'Preview real 4× sharpness in seconds before processing the full image, and tune Tile Size to balance GPU memory and speed.',
          exampleLabel: 'Example',
          exampleText:
            'Test a 128×128 or 256×256 crop first, then select Full image to restore the full canvas. Keep 128px tiles on mobile for GPU stability.',
          icon: <SlidersHorizontal className="w-4 h-4 text-[#8cc71a]" />,
        },
        {
          id: 'upscale-action',
          targetSelector: '[data-tour="upscale-action"]',
          preferredPlacement: 'top',
          title: 'Upscale & Live Split Comparator',
          description:
            'Run 4× enhancement and drag the split slider to inspect pixel-accurate fidelity.',
          showSplitPreview: true,
          icon: <Sparkles className="w-4 h-4 text-[#8cc71a]" />,
        },
        {
          id: 'export',
          targetSelector: '[data-tour="export"]',
          preferredPlacement: 'top',
          title: 'Master Export',
          description: 'Save your 4× result at full resolution.',
          exampleLabel: 'Example',
          exampleText:
            'Choose Lossless 8-bit PNG for archives, or 100% WebP/JPEG for lightweight sharing.',
          icon: <Download className="w-4 h-4 text-[#8cc71a]" />,
        },
      ];
    }

    return [
      {
        id: 'upload',
        targetSelector: '[data-tour="upload"]',
        fallbackSelector: '[data-tour="upload-fallback"]',
        preferredPlacement: 'bottom',
        title: 'Input & Demo Images',
        description: 'Drop any photo or click a built-in demo to begin.',
        exampleLabel: 'Tip',
        exampleText: 'Best results on clean renders, product shots, or sharp photography.',
        icon: <ImageIcon className="w-4 h-4 text-[#8cc71a]" />,
      },
      {
        id: 'quick-crop',
        targetSelector: '[data-tour="quick-crop"]',
        fallbackSelector: '[data-tour="mobile-settings"]',
        preferredPlacement: 'right',
        title: 'Sample',
        description: 'Preview real 4× sharpness in seconds before processing the entire image.',
        exampleLabel: 'Example',
        exampleText:
          'Test a 128×128 or 256×256 detail crop first, then select Full image to restore the full canvas.',
        icon: <Crop className="w-4 h-4 text-[#8cc71a]" />,
      },
      {
        id: 'tile-size',
        targetSelector: '[data-tour="tile-size"]',
        fallbackSelector: '[data-tour="mobile-settings"]',
        preferredPlacement: 'right',
        title: 'Tile Size & GPU Stability',
        description: 'Balances GPU memory and speed.',
        exampleLabel: 'Example',
        exampleText:
          'Use 128px on mobile or laptops for stability, or 256px on dedicated GPUs for faster passes.',
        icon: <Cpu className="w-4 h-4 text-[#8cc71a]" />,
      },
      {
        id: 'upscale-action',
        targetSelector: '[data-tour="upscale-action"]',
        preferredPlacement: 'right',
        title: 'Upscale & Live Split Comparator',
        description:
          'Run 4× enhancement and drag the split slider to inspect pixel-accurate fidelity.',
        showSplitPreview: true,
        icon: <Sparkles className="w-4 h-4 text-[#8cc71a]" />,
      },
      {
        id: 'export',
        targetSelector: '[data-tour="export"]',
        preferredPlacement: 'right',
        title: 'Master Export',
        description: 'Save your 4× result at full resolution.',
        exampleLabel: 'Example',
        exampleText:
          'Choose Lossless 8-bit PNG for archives, or 100% WebP/JPEG for lightweight sharing.',
        icon: <Download className="w-4 h-4 text-[#8cc71a]" />,
      },
    ];
  }, [isMobile]);

  const finishTour = useCallback(() => {
    persistTourCompleted();
    setIsOpen(false);
  }, []);

  useEffect(() => {
    if (lastGuideRequest.current === guideRequest) return;
    lastGuideRequest.current = guideRequest;
    manualGuide.current = true;
    hasTriggeredRef.current = true;
    setStepIndex(0);
    setIsOpen(true);
  }, [guideRequest]);

  // Trigger automatically once on first visit, 400ms after model is fully ready with no errors
  useEffect(() => {
    if (hasTriggeredRef.current || !isSessionReady || hasError) return;
    if (hasCompletedTourFlag()) {
      hasTriggeredRef.current = true;
      return;
    }

    const timer = window.setTimeout(() => {
      if (!hasTriggeredRef.current && !hasCompletedTourFlag()) {
        hasTriggeredRef.current = true;
        setStepIndex(0);
        setIsOpen(true);
      }
    }, 400);

    return () => window.clearTimeout(timer);
  }, [isSessionReady, hasError]);

  // Close tour if an unexpected error occurs while open
  useEffect(() => {
    if (hasError && isOpen && !manualGuide.current) {
      setIsOpen(false);
    }
  }, [hasError, isOpen]);

  // Clamp stepIndex if viewport resizes across mobile/desktop breakpoint while open
  useEffect(() => {
    if (stepIndex > steps.length) {
      setStepIndex(steps.length);
    }
  }, [stepIndex, steps.length]);

  // Escape key closes and persists completion immediately
  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        finishTour();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, finishTour]);

  const activeStep = stepIndex >= 1 ? steps[stepIndex - 1] ?? null : null;

  const measureAndPosition = useCallback(() => {
    if (!isOpen || !activeStep) {
      setSpotlight(null);
      setCardPos(null);
      return;
    }

    const targetEl = findTargetElement(activeStep.targetSelector, activeStep.fallbackSelector);
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const cardW = cardRef.current?.offsetWidth || (isMobile ? Math.min(332, vw - 24) : 344);
    const cardH = cardRef.current?.offsetHeight || 256;

    if (!targetEl) {
      setSpotlight(null);
      setCardPos({
        left: Math.max(VIEWPORT_MARGIN, (vw - cardW) / 2),
        top: Math.max(VIEWPORT_MARGIN, (vh - cardH) / 2),
        placement: 'bottom',
        arrowOffset: cardW / 2,
      });
      return;
    }

    const rect = targetEl.getBoundingClientRect();
    const spot: SpotlightRect = {
      top: Math.max(4, rect.top - SPOTLIGHT_PAD),
      left: Math.max(4, rect.left - SPOTLIGHT_PAD),
      width: Math.min(vw - 8, rect.width + SPOTLIGHT_PAD * 2),
      height: Math.min(vh - 8, rect.height + SPOTLIGHT_PAD * 2),
    };

    setSpotlight(spot);
    setCardPos(computeCardPosition(spot, cardW, cardH, activeStep.preferredPlacement, vw, vh));
  }, [isOpen, activeStep, isMobile]);

  // Scroll target smoothly into view on step change, then measure immediately and after layout settles
  useLayoutEffect(() => {
    if (!isOpen || !activeStep) {
      setSpotlight(null);
      setCardPos(null);
      return;
    }

    const targetEl = findTargetElement(activeStep.targetSelector, activeStep.fallbackSelector);
    if (targetEl) {
      targetEl.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'nearest' });
    }

    measureAndPosition();
    const rafId = window.requestAnimationFrame(measureAndPosition);
    const settleId = window.setTimeout(measureAndPosition, 240);

    const handleUpdate = () => measureAndPosition();
    window.addEventListener('resize', handleUpdate);
    window.addEventListener('scroll', handleUpdate, { capture: true, passive: true });

    return () => {
      window.cancelAnimationFrame(rafId);
      window.clearTimeout(settleId);
      window.removeEventListener('resize', handleUpdate);
      window.removeEventListener('scroll', handleUpdate, { capture: true });
    };
  }, [isOpen, activeStep, measureAndPosition]);

  if (!isOpen) return null;

  const isWelcome = stepIndex === 0;
  const totalSteps = steps.length;
  const isLastStep = stepIndex === totalSteps;

  // Render animated directional SVG arrow attached to the card edge pointing straight toward the spotlight
  const renderDirectionalArrow = () => {
    if (!spotlight || !cardPos) return null;

    const { placement, arrowOffset } = cardPos;
    let wrapperStyle: React.CSSProperties;
    let nudgeVars: React.CSSProperties;
    let rotationDeg = 0;

    if (placement === 'right') {
      // Card is to the right of target -> arrow on card's LEFT edge pointing LEFT
      wrapperStyle = { left: '-14px', top: `${arrowOffset}px`, transform: 'translateY(-50%)' };
      nudgeVars = { '--tour-nudge-x': '-4px', '--tour-nudge-y': '0px' } as React.CSSProperties;
      rotationDeg = 180;
    } else if (placement === 'left') {
      // Card is to the left of target -> arrow on card's RIGHT edge pointing RIGHT
      wrapperStyle = { right: '-14px', top: `${arrowOffset}px`, transform: 'translateY(-50%)' };
      nudgeVars = { '--tour-nudge-x': '4px', '--tour-nudge-y': '0px' } as React.CSSProperties;
      rotationDeg = 0;
    } else if (placement === 'bottom') {
      // Card is below target -> arrow on card's TOP edge pointing UP
      wrapperStyle = { top: '-14px', left: `${arrowOffset}px`, transform: 'translateX(-50%)' };
      nudgeVars = { '--tour-nudge-x': '0px', '--tour-nudge-y': '-4px' } as React.CSSProperties;
      rotationDeg = -90;
    } else {
      // Card is above target -> arrow on card's BOTTOM edge pointing DOWN
      wrapperStyle = { bottom: '-14px', left: `${arrowOffset}px`, transform: 'translateX(-50%)' };
      nudgeVars = { '--tour-nudge-x': '0px', '--tour-nudge-y': '4px' } as React.CSSProperties;
      rotationDeg = 90;
    }

    return (
      <div
        aria-hidden="true"
        style={wrapperStyle}
        className="absolute pointer-events-none z-20"
      >
        <div style={nudgeVars} className="tour-arrow-pulse">
          <svg
            width="16"
            height="16"
            viewBox="0 0 16 16"
            fill="none"
            style={{ transform: `rotate(${rotationDeg}deg)` }}
            className="drop-shadow-[0_2px_6px_rgba(140,199,26,0.5)]"
          >
            <path
              d="M3 2.5L13.5 8L3 13.5L5.6 8L3 2.5Z"
              fill="#8cc71a"
              stroke="#1f2026"
              strokeWidth="1"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      </div>
    );
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={isWelcome ? 'Welcome to HYPR SCALE' : activeStep?.title ?? 'HYPR SCALE Tour'}
      className="fixed inset-0 z-[100] select-none"
    >
      {/* Dim Backdrop (Welcome or Fallback without target) */}
      {(isWelcome || !spotlight) && (
        <div className="fixed inset-0 bg-[rgba(8,8,10,0.72)] backdrop-blur-[2px] transition-opacity duration-250" />
      )}

      {/* Animated Spotlight Cutout + Lime Glow Ring */}
      {!isWelcome && spotlight && (
        <>
          {/* Click-blocking transparent shield */}
          <div className="fixed inset-0 bg-transparent" />
          <div
            aria-hidden="true"
            style={{
              top: `${spotlight.top}px`,
              left: `${spotlight.left}px`,
              width: `${spotlight.width}px`,
              height: `${spotlight.height}px`,
            }}
            className="fixed rounded-[8px] border border-[#8cc71a]/90 tour-spotlight-ring pointer-events-none transition-[top,left,width,height] duration-300 ease-in-out motion-reduce:transition-none"
          />
        </>
      )}

      {/* Step 0: Centered Welcome Dialog */}
      {isWelcome ? (
        <div className="fixed inset-0 flex items-center justify-center p-4">
          <div
            key="welcome"
            className="tour-card-enter relative w-full max-w-[420px] rounded-[12px] bg-[#282930] bg-[linear-gradient(180deg,#2d2f38_0%,#26272e_100%)] border border-[#454854] shadow-[0_20px_50px_rgba(0,0,0,0.65)] p-6 space-y-5"
          >
            <button
              type="button"
              onClick={finishTour}
              aria-label="Close onboarding tour"
              className="absolute top-3.5 right-3.5 w-7 h-7 rounded-[6px] text-[#9ea1ae] hover:text-[#f4f4f6] hover:bg-[#353742] inline-flex items-center justify-center transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
            >
              <X className="w-4 h-4" />
            </button>

            <div className="space-y-2.5 pr-6">
              <div className="inline-flex items-center gap-2 text-[11px] font-mono font-semibold uppercase tracking-[0.12em] text-[#8cc71a]">
                <span className="w-2 h-2 rounded-full bg-[#8cc71a] shadow-[0_0_8px_rgba(140,199,26,0.75)]" />
                Quick Studio Guide
              </div>
              <h2 className="text-[20px] font-semibold text-[#f4f4f6] tracking-tight leading-snug">
                Welcome to HYPR SCALE
              </h2>
              <p className="text-[13px] leading-relaxed text-[#d4d6de]">
                4× restorative AI super-resolution running 100% locally in your browser via
                WebGPU—zero server uploads, zero AI hallucinations, full privacy.
              </p>
            </div>

            {/* Compact 3-Pill Highlight Strip */}
            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-[7px] bg-[#1f2026] border border-[#3a3d48] px-2.5 py-2 flex items-center justify-center gap-1.5 text-[11.5px] font-medium text-[#e4e6ed] whitespace-nowrap">
                <Layers className="w-3.5 h-3.5 text-[#8cc71a] shrink-0" />
                <span>4× Fidelity</span>
              </div>
              <div className="rounded-[7px] bg-[#1f2026] border border-[#3a3d48] px-2.5 py-2 flex items-center justify-center gap-1.5 text-[11.5px] font-medium text-[#e4e6ed] whitespace-nowrap">
                <Cpu className="w-3.5 h-3.5 text-[#8cc71a] shrink-0" />
                <span>100% Local</span>
              </div>
              <div className="rounded-[7px] bg-[#1f2026] border border-[#3a3d48] px-2.5 py-2 flex items-center justify-center gap-1.5 text-[11.5px] font-medium text-[#e4e6ed] whitespace-nowrap">
                <ShieldCheck className="w-3.5 h-3.5 text-[#8cc71a] shrink-0" />
                <span>Zero Uploads</span>
              </div>
            </div>

            {/* Welcome Footer Buttons */}
            <div className="pt-1 flex items-center justify-between gap-3">
              <button
                type="button"
                onClick={finishTour}
                className="h-9 px-4 rounded-[6px] bg-transparent hover:bg-[#343640] border border-[#454854] text-[12.5px] font-medium text-[#d4d6de] hover:text-[#f4f4f6] transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
              >
                Skip
              </button>
              <button
                type="button"
                onClick={() => setStepIndex(1)}
                className="h-9 px-5 rounded-[6px] bg-[#8cc71a] hover:bg-[#9bd625] active:bg-[#7cb216] text-[#0d0d0f] text-[12.5px] font-semibold inline-flex items-center gap-1.5 transition-colors shadow-[0_4px_14px_rgba(140,199,26,0.28)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#8cc71a] focus-visible:ring-offset-2 focus-visible:ring-offset-[#282930]"
              >
                <span>Continue</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      ) : (
        activeStep && (
          <div
            ref={cardRef}
            style={
              cardPos
                ? {
                    left: `${cardPos.left}px`,
                    top: `${cardPos.top}px`,
                    width: isMobile ? `${Math.min(332, window.innerWidth - 24)}px` : '344px',
                  }
                : {
                    left: '50%',
                    top: '50%',
                    transform: 'translate(-50%, -50%)',
                    width: isMobile ? `${Math.min(332, window.innerWidth - 24)}px` : '344px',
                  }
            }
            className="tour-card-enter fixed z-[105] rounded-[12px] bg-[#282930] bg-[linear-gradient(180deg,#2d2f38_0%,#26272e_100%)] border border-[#454854] shadow-[0_20px_50px_rgba(0,0,0,0.65)] p-4.5 space-y-3.5 transition-[left,top] duration-250 ease-in-out motion-reduce:transition-none"
          >
            {renderDirectionalArrow()}

            {/* Header Row: Step Counter + Skip */}
            <div className="flex items-center justify-between gap-2">
              <div className="inline-flex items-center gap-2 min-w-0">
                <span className="w-7 h-7 rounded-[6px] bg-[#1f2026] border border-[#3a3d48] inline-flex items-center justify-center shrink-0">
                  {activeStep.icon}
                </span>
                <div className="min-w-0">
                  <span className="block text-[10.5px] font-mono font-medium text-[#9ea1ae] leading-none mb-0.5">
                    STEP {stepIndex} / {totalSteps}
                  </span>
                  <h3 className="text-[14.5px] font-semibold text-[#f4f4f6] leading-tight truncate">
                    {activeStep.title}
                  </h3>
                </div>
              </div>

              <button
                type="button"
                onClick={finishTour}
                className="text-[11.5px] font-medium text-[#9ea1ae] hover:text-[#f4f4f6] px-2 py-1 rounded-[4px] hover:bg-[#353742] transition-colors shrink-0 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
              >
                Skip
              </button>
            </div>

            {/* Body Description */}
            <p className="text-[12.5px] leading-relaxed text-[#d4d6de]">
              {activeStep.description}
            </p>

            {/* Concrete Example / Tip Callout Box */}
            {activeStep.exampleText && (
              <div className="rounded-[8px] bg-[#1f2026] border border-[#3a3d48] px-3 py-2.5 text-[11.5px] leading-relaxed text-[#cfd2dc]">
                <span className="font-mono font-semibold text-[#8cc71a] mr-1.5">
                  {activeStep.exampleLabel ?? 'Tip'}:
                </span>
                <span>{activeStep.exampleText}</span>
              </div>
            )}

            {/* Animated Mini Split Comparator Preview (Step 4) */}
            {activeStep.showSplitPreview && (
              <div className="rounded-[8px] bg-[#1b1c22] border border-[#3a3d48] p-2 space-y-1.5">
                <div className="relative h-11 rounded-[5px] overflow-hidden border border-[#2f313b] bg-[#121216]">
                  {/* Left: Softer Before Preview Pattern */}
                  <div
                    className="absolute inset-0 opacity-65"
                    style={{
                      backgroundImage:
                        'repeating-linear-gradient(45deg, #25262e 0px, #25262e 6px, #191a20 6px, #191a20 12px)',
                      filter: 'blur(1.4px)',
                    }}
                  />
                  {/* Right: Crisp 4x After Preview Pattern */}
                  <div
                    className="tour-split-after absolute inset-0"
                    style={{
                      backgroundImage:
                        'repeating-linear-gradient(45deg, rgba(140,199,26,0.22) 0px, rgba(140,199,26,0.22) 3px, #1e2128 3px, #1e2128 6px)',
                    }}
                  />
                  {/* Sweeping Lime Split Divider */}
                  <div className="tour-split-line absolute top-0 bottom-0 -translate-x-1/2 w-[1.5px] bg-[#8cc71a] shadow-[0_0_8px_rgba(140,199,26,0.75)] flex items-center justify-center">
                    <span className="w-3.5 h-5 rounded-[3px] bg-[#16161a] border border-[#8cc71a] inline-flex items-center justify-center text-[8px] font-mono text-[#8cc71a]">
                      ↔
                    </span>
                  </div>

                  {/* Synchronized Before / After Mini Badges */}
                  <span className="tour-before-badge absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded-[3px] bg-[#0d0d0f]/85 border text-[9.5px] font-mono leading-none">
                    Before
                  </span>
                  <span className="tour-after-badge absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded-[3px] bg-[#0d0d0f]/85 border text-[9.5px] font-mono leading-none">
                    After
                  </span>
                </div>
                <p className="text-[10.5px] text-[#9ea1ae] text-center">
                  Badges illuminate dynamically as you drag the split divider
                </p>
              </div>
            )}

            {/* Footer Controls: Progress Dots + Back / Next / Start Upscaling */}
            <div className="pt-1 flex items-center justify-between gap-2">
              {/* Clickable Progress Dots */}
              <div className="flex items-center gap-1.5" aria-label="Tour progress">
                {steps.map((s, idx) => {
                  const targetStep = idx + 1;
                  const isCurrent = targetStep === stepIndex;
                  const isDone = targetStep < stepIndex;
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setStepIndex(targetStep)}
                      aria-label={`Go to step ${targetStep}: ${s.title}`}
                      className={`h-1.5 rounded-full transition-all duration-200 ${
                        isCurrent
                          ? 'w-4 bg-[#8cc71a]'
                          : isDone
                            ? 'w-1.5 bg-[#8cc71a]/55 hover:bg-[#8cc71a]/80'
                            : 'w-1.5 bg-[#4b4e5c] hover:bg-[#6c7082]'
                      }`}
                    />
                  );
                })}
              </div>

              <div className="flex items-center gap-1.5">
                {stepIndex > 1 && (
                  <button
                    type="button"
                    onClick={() => setStepIndex((prev) => Math.max(1, prev - 1))}
                    className="h-8 px-2.5 rounded-[6px] bg-transparent hover:bg-[#353742] border border-[#454854] text-[12px] font-medium text-[#d4d6de] hover:text-[#f4f4f6] inline-flex items-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a]"
                  >
                    <ArrowLeft className="w-3 h-3" />
                    <span>Back</span>
                  </button>
                )}

                {!isLastStep ? (
                  <button
                    type="button"
                    onClick={() => setStepIndex((prev) => Math.min(totalSteps, prev + 1))}
                    className="h-8 px-3.5 rounded-[6px] bg-[#8cc71a] hover:bg-[#9bd625] active:bg-[#7cb216] text-[#0d0d0f] text-[12px] font-semibold inline-flex items-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#8cc71a] focus-visible:ring-offset-1 focus-visible:ring-offset-[#282930]"
                  >
                    <span>Next</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={finishTour}
                    className="h-8 px-3.5 rounded-[6px] bg-[#8cc71a] hover:bg-[#9bd625] active:bg-[#7cb216] text-[#0d0d0f] text-[12px] font-semibold inline-flex items-center gap-1.5 transition-colors shadow-[0_4px_12px_rgba(140,199,26,0.28)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#8cc71a] focus-visible:ring-offset-1 focus-visible:ring-offset-[#282930]"
                  >
                    <Check className="w-3.5 h-3.5 stroke-[2.5]" />
                    <span>Start Upscaling</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        )
      )}
    </div>
  );
};
