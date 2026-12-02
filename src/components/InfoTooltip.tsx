import React, { useCallback, useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Info } from 'lucide-react';

interface TooltipCoords {
  top: number;
  left: number;
  placement: 'top' | 'bottom';
}

interface HoverTooltipProps {
  content: string;
  children: React.ReactNode;
  wrapperClassName?: string;
  toggleOnClick?: boolean;
}

export const HoverTooltip: React.FC<HoverTooltipProps> = ({
  content,
  children,
  wrapperClassName = 'inline-flex',
  toggleOnClick = false,
}) => {
  const triggerRef = useRef<HTMLDivElement>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);
  const lastTouchTimeRef = useRef<number>(0);
  const tooltipId = useId();
  const [open, setOpen] = useState(false);
  const [visible, setVisible] = useState(false);
  const [coords, setCoords] = useState<TooltipCoords | null>(null);

  const updatePosition = useCallback(() => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const tooltipWidth = 240;
    const margin = 12;

    const centeredLeft = rect.left + rect.width / 2 - tooltipWidth / 2;
    const clampedLeft = Math.max(
      margin,
      Math.min(centeredLeft, window.innerWidth - tooltipWidth - margin)
    );

    const preferTop = rect.top > 130;
    setCoords({
      left: clampedLeft,
      top: preferTop ? rect.top - 8 : rect.bottom + 8,
      placement: preferTop ? 'top' : 'bottom',
    });
  }, []);

  const handleOpen = useCallback(() => {
    updatePosition();
    setOpen(true);
  }, [updatePosition]);

  const handleClose = useCallback(() => {
    setVisible(false);
    setOpen(false);
  }, []);

  const handleToggle = useCallback(() => {
    if (open) {
      handleClose();
    } else {
      handleOpen();
    }
  }, [open, handleClose, handleOpen]);

  useEffect(() => {
    if (!open) return;
    const raf = requestAnimationFrame(() => setVisible(true));
    const handleScrollOrResize = () => updatePosition();
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') handleClose();
    };
    const handlePointerDownOutside = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (triggerRef.current?.contains(target)) return;
      if (tooltipRef.current?.contains(target)) return;
      handleClose();
    };

    window.addEventListener('scroll', handleScrollOrResize, true);
    window.addEventListener('resize', handleScrollOrResize);
    window.addEventListener('keydown', handleKeyDown);
    document.addEventListener('pointerdown', handlePointerDownOutside, true);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('scroll', handleScrollOrResize, true);
      window.removeEventListener('resize', handleScrollOrResize);
      window.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('pointerdown', handlePointerDownOutside, true);
    };
  }, [open, updatePosition, handleClose]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === 'touch') {
      lastTouchTimeRef.current = Date.now();
    }
  };

  const handleMouseEnter = () => {
    // Ignore synthetic mouseenter fired immediately after a touch tap
    if (Date.now() - lastTouchTimeRef.current < 500) return;
    handleOpen();
  };

  const handleMouseLeave = () => {
    if (Date.now() - lastTouchTimeRef.current < 500) return;
    handleClose();
  };

  const handleFocus = () => {
    if (Date.now() - lastTouchTimeRef.current < 500) return;
    handleOpen();
  };

  const handleBlur = () => {
    if (Date.now() - lastTouchTimeRef.current < 500) return;
    handleClose();
  };

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!toggleOnClick) return;
    e.stopPropagation();
    handleToggle();
  };

  return (
    <>
      <div
        ref={triggerRef}
        aria-describedby={open ? tooltipId : undefined}
        onPointerDown={handlePointerDown}
        onMouseEnter={handleMouseEnter}
        onMouseLeave={handleMouseLeave}
        onFocus={handleFocus}
        onBlur={handleBlur}
        onClick={handleClick}
        className={wrapperClassName}
      >
        {children}
      </div>

      {open &&
        coords &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={tooltipRef}
            id={tooltipId}
            role="tooltip"
            style={{
              position: 'fixed',
              left: `${coords.left}px`,
              top: `${coords.top}px`,
              transform:
                coords.placement === 'top'
                  ? visible
                    ? 'translateY(-100%)'
                    : 'translateY(calc(-100% + 4px))'
                  : visible
                    ? 'translateY(0)'
                    : 'translateY(-4px)',
            }}
            className={`z-[9999] max-w-[240px] px-[10px] py-[8px] rounded-[4px] bg-[#1c1c22] border border-[#32323a] shadow-[0_10px_28px_rgba(0,0,0,0.65)] font-sans text-[10px] leading-[1.45] text-[#e4e4e7] pointer-events-none transition-[opacity,transform] duration-150 ease-out ${
              visible ? 'opacity-100' : 'opacity-0'
            }`}
          >
            {content}
          </div>,
          document.body
        )}
    </>
  );
};

interface InfoTooltipProps {
  label: string;
  content: string;
}

export const InfoTooltip: React.FC<InfoTooltipProps> = ({ label, content }) => {
  return (
    <HoverTooltip content={content} toggleOnClick>
      <button
        type="button"
        aria-label={`Info about ${label}`}
        className="inline-flex items-center justify-center w-[15px] h-[15px] rounded-full text-[#71717a] hover:text-[#8cc71a] focus-visible:text-[#8cc71a] transition-colors duration-150 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#8cc71a] shrink-0"
      >
        <Info className="w-[15px] h-[15px]" strokeWidth={1.75} aria-hidden="true" />
      </button>
    </HoverTooltip>
  );
};
