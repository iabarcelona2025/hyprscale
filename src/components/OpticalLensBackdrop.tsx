import { useEffect, useRef } from 'react';

// Reference geometry from the approved HYPRSCALE preview. It scales to the
// existing brand-bar box without participating in layout.
const WIDTH = 334;
const HEIGHT = 67;
const SLANT = Math.tan((12.5 * Math.PI) / 180);
const BASE_COLOR = '#0f0f0f';
const TONES = [17, 22, 28, 34, 41, 25] as const;
const WIDTH_RANGES = [[8, 13], [15, 22], [24, 34], [10, 16], [18, 28]] as const;
const ROWS = 7;
// Preserve the original background cue relative to the letter entrance.
const START_DELAY_MS = 820;
const SETTLED_MS = 1570;

const clamp = (x: number) => Math.min(1, Math.max(0, x));
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const snap = (x: number) => Math.round(x / 7) * 7;
function smooth(x: number) {
  const t = clamp(x);
  return t * t * (3 - 2 * t);
}

function makeStrips() {
  let seed = 0x48595052;
  const random = () => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const strips = [];
  let x = -Math.max(48, HEIGHT * SLANT * 2.5 + 32);
  let previousTone = -1;
  let index = 0;
  while (x < WIDTH + HEIGHT * SLANT + 60) {
    const [min, max] = WIDTH_RANGES[index++ % WIDTH_RANGES.length];
    const width = mix(min, max, random());
    let toneIndex = Math.floor(random() * TONES.length);
    if (toneIndex === previousTone) {
      toneIndex = (toneIndex + 1 + Math.floor(random() * (TONES.length - 1))) % TONES.length;
    }
    previousTone = toneIndex;
    const center = x + width / 2;
    const distance = clamp(Math.abs(center - WIDTH / 2 - HEIGHT * SLANT / 2) / (WIDTH / 2));
    // Keep the approved strip rhythm, which consumes two former timing samples.
    random();
    random();
    strips.push({ start: x, width, center, distance, tone: TONES[toneIndex] });
    x += width;
  }
  return strips;
}
const strips = makeStrips();

function color(tone: number, alpha = 1, tint = 1) {
  // A single, subtly violet fill. No separated channels, glow, or blur.
  return `rgba(${Math.round(tone + 4 * tint)},${tone},${Math.round(tone + 10 * tint)},${alpha})`;
}

function paint(ctx: CanvasRenderingContext2D, width: number, height: number, elapsed: number) {
  ctx.setTransform(width / WIDTH, 0, 0, height / HEIGHT, 0, 0);
  ctx.fillStyle = BASE_COLOR;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);
  if (elapsed < 45) return;
  if (elapsed >= SETTLED_MS) {
    for (const { start, width: stripWidth, tone } of strips) {
      const end = start + stripWidth + 0.12;
      ctx.fillStyle = color(tone);
      ctx.beginPath();
      ctx.moveTo(start, 0);
      ctx.lineTo(end, 0);
      ctx.lineTo(end - HEIGHT * SLANT, HEIGHT);
      ctx.lineTo(start - HEIGHT * SLANT, HEIGHT);
      ctx.closePath();
      ctx.fill();
    }
    return;
  }

  const step = HEIGHT / ROWS;
  for (const strip of strips) {
    const columnStart = 45 + strip.distance * 675;
    for (let row = 0; row < ROWS; row++) {
      const targetY = (row + 0.5) * step;
      const offsetY = targetY - HEIGHT / 2;
      const p = clamp((elapsed - columnStart - Math.abs(offsetY) * 5) / 705);
      if (p === 0) continue;

      const travel = smooth((p - 0.07) / 0.8);
      const detail = smooth((p - 0.25) / 0.66);
      const release = smooth((p - 0.2) / 0.65);
      const targetX = strip.center - targetY * SLANT;
      const originX = WIDTH / 2 + (targetX - WIDTH / 2) * 0.19;
      const originY = HEIGHT / 2 + offsetY * 0.43;
      const x = mix(snap(originX), targetX, travel);
      const y = mix(snap(originY), targetY, travel);
      // Start coarser near the center, then refine as each pixel travels outward.
      const grain = mix(10.5, 4, strip.distance) + (row % 3 === 0 ? 1 : 0);
      const pixel = grain * mix(1, 0.68, travel);
      const w = mix(pixel, strip.width + 0.12, detail);
      const h = mix(pixel, step + 0.35, detail);
      const shear = SLANT * release * h / 2;

      // Neutral squares acquire the lilac tint as they become strips.
      const tone = Math.round(mix(Math.max(32, strip.tone + 11), strip.tone, detail));
      ctx.fillStyle = color(tone, clamp(p * 6), detail);
      ctx.beginPath();
      ctx.moveTo(x - w / 2 + shear, y - h / 2);
      ctx.lineTo(x + w / 2 + shear, y - h / 2);
      ctx.lineTo(x + w / 2 - shear, y + h / 2);
      ctx.lineTo(x - w / 2 - shear, y + h / 2);
      ctx.closePath();
      ctx.fill();
    }
  }
}

export function OpticalLensBackdrop() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d', { alpha: false });
    if (!canvas || !ctx) return;

    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let elapsed = motion.matches ? SETTLED_MS : 0;
    let timer: number | undefined;
    let raf: number | undefined;

    function repaint() {
      if (!canvas || !ctx) return;
      const { width, height } = canvas.getBoundingClientRect();
      if (width <= 0 || height <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 3);
      const w = Math.max(1, Math.round(width * dpr));
      const h = Math.max(1, Math.round(height * dpr));
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      paint(ctx, w, h, elapsed);
    }

    function stop() {
      if (timer !== undefined) window.clearTimeout(timer);
      if (raf !== undefined) window.cancelAnimationFrame(raf);
      timer = raf = undefined;
    }

    repaint();
    if (!motion.matches) {
      timer = window.setTimeout(() => {
        timer = undefined;
        const start = performance.now();
        function tick(now: number) {
          raf = undefined;
          elapsed = Math.min(SETTLED_MS, now - start);
          repaint();
          if (elapsed < SETTLED_MS) raf = window.requestAnimationFrame(tick);
        }
        raf = window.requestAnimationFrame(tick);
      }, START_DELAY_MS);
    }

    const onReducedMotion = () => {
      if (!motion.matches) return;
      stop();
      elapsed = SETTLED_MS;
      repaint();
    };
    motion.addEventListener('change', onReducedMotion);
    window.addEventListener('resize', repaint);
    const observer = typeof ResizeObserver === 'undefined' ? undefined : new ResizeObserver(repaint);
    observer?.observe(canvas);
    return () => {
      stop();
      observer?.disconnect();
      window.removeEventListener('resize', repaint);
      motion.removeEventListener('change', onReducedMotion);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="absolute inset-0 w-full h-full pointer-events-none z-0"
    />
  );
}
