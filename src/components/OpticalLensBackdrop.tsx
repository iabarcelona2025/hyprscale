import React, { useEffect, useRef } from 'react';

// Base background behind unrisen bars (#0f0f13)
const BG_R = 15;
const BG_G = 15;
const BG_B = 19;

// Subtle cool dark studio gray shades for slanted strips
const STRIP_PALETTE: ReadonlyArray<readonly [number, number, number]> = [
  [16, 16, 20], // #101014
  [20, 20, 26], // #14141a
  [25, 25, 33], // #191921
  [31, 32, 41], // #1f2029
  [37, 38, 49], // #252631
  [22, 23, 30], // #16171e
];

// Matches Montserrat Italic (~12.5 deg rightward lean)
const SLANT_ANGLE_RAD = (12.5 * Math.PI) / 180;
const SLANT_TAN = Math.tan(SLANT_ANGLE_RAD);

// Subtle flat optical parameters (radial RGB chromatic aberration & edge softness, no convex distortion)
const CHROMATIC_EDGE_PX = 2.8;

// Wait until the SCALE wordmark entrance (ends at 1000ms) is nearly finished before rising bars
const BACKGROUND_START_DELAY_MS = 820;

interface SlantedStrip {
  start: number;
  end: number;
  r: number;
  g: number;
  b: number;
  delayMs: number;
  durationMs: number;
}

interface OpticalCache {
  cssW: number;
  cssH: number;
  w: number;
  h: number;
  dpr: number;
  sMin: number;
  sR: Float32Array;
  sG: Float32Array;
  sB: Float32Array;
  yR: Float32Array;
  yG: Float32Array;
  yB: Float32Array;
  radialDist: Float32Array;
  edgeSoftness: Float32Array;
  chromaWeight: Float32Array;
  vignette: Float32Array;
  strips: SlantedStrip[];
  stripLut: Int16Array;
  lutScale: number;
  imageData: ImageData;
  totalAnimMs: number;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const denom = edge1 - edge0;
  if (denom <= 1e-5) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / denom, 0, 1);
  return t * t * (3 - 2 * t);
}

function easeOutCubic(t: number): number {
  const inv = 1 - clamp(t, 0, 1);
  return 1 - inv * inv * inv;
}

/**
 * Deterministic PRNG (Mulberry32) so the slanted strip rhythm stays consistent across mounts & resizes.
 */
function createSeededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generates a full-width sequence of slanted grayscale strips with generous left/right bleed
 * so the italic slant and barrel warp never expose empty triangular corners.
 */
function generateStrips(cssW: number, cssH: number): {
  strips: SlantedStrip[];
  sMin: number;
  sMax: number;
  totalAnimMs: number;
} {
  const rand = createSeededRandom(0x48595052); // "HYPR"
  const bleed = Math.max(48, cssH * SLANT_TAN * 2.5 + 32);
  const sMin = -bleed;
  const sMax = cssW + cssH * SLANT_TAN + bleed;

  // Balanced mix of narrow, medium, and wide widths (8px..34px)
  const widthBuckets: ReadonlyArray<readonly [number, number]> = [
    [8, 13],
    [15, 22],
    [24, 34],
    [10, 16],
    [18, 28],
  ];

  const strips: SlantedStrip[] = [];
  let cursor = sMin;
  let prevPaletteIdx = -1;
  let bucketIdx = 0;
  while (cursor < sMax) {
    const [minW, maxW] = widthBuckets[bucketIdx % widthBuckets.length];
    bucketIdx += 1;

    const width = minW + rand() * (maxW - minW);

    // Ensure adjacent strips always have distinct shades
    let paletteIdx = Math.floor(rand() * STRIP_PALETTE.length);
    if (paletteIdx === prevPaletteIdx) {
      paletteIdx = (paletteIdx + 1 + Math.floor(rand() * (STRIP_PALETTE.length - 1))) % STRIP_PALETTE.length;
    }
    prevPaletteIdx = paletteIdx;

    const [r, g, b] = STRIP_PALETTE[paletteIdx];

    // Normalized horizontal position across the visible bar for organic staggered wave
    const centerPos = clamp((cursor + width * 0.5) / Math.max(cssW, 1), 0, 1);
    const waveDelay = centerPos * 260;
    const jitterDelay = rand() * 210;
    const delayMs = waveDelay + jitterDelay;
    const durationMs = 480 + rand() * 260;

    strips.push({
      start: cursor,
      end: cursor + width,
      r,
      g,
      b,
      delayMs,
      durationMs,
    });

    cursor += width;
  }

  // Keep the existing stagger timings, assigning the earliest to the center.
  // At mid-height, the slanted coordinates are shifted by half the bar's slant.
  const center = (cssW + cssH * SLANT_TAN) / 2;
  const distanceFromCenter = (strip: SlantedStrip) => Math.abs((strip.start + strip.end) / 2 - center);
  const delays = strips.map((strip) => strip.delayMs).sort((a, b) => a - b);
  const centerOut = [...strips].sort((a, b) => distanceFromCenter(a) - distanceFromCenter(b));
  let totalAnimMs = 0;
  centerOut.forEach((strip, index) => {
    strip.delayMs = delays[index];
    totalAnimMs = Math.max(totalAnimMs, strip.delayMs + strip.durationMs);
  });

  return { strips, sMin, sMax: cursor, totalAnimMs };
}

/**
 * Fast O(W*H) separable box blur over an RGB Float32Array buffer for final settled optical edge softness.
 */
function boxBlurRGB(
  src: Float32Array,
  w: number,
  h: number,
  radius: number
): Float32Array {
  const tmp = new Float32Array(src.length);
  const dst = new Float32Array(src.length);
  const windowSize = radius * 2 + 1;

  for (let y = 0; y < h; y++) {
    const rowBase = y * w;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;

    for (let dx = -radius; dx <= radius; dx++) {
      const sx = clamp(dx, 0, w - 1);
      const idx = (rowBase + sx) * 3;
      sumR += src[idx];
      sumG += src[idx + 1];
      sumB += src[idx + 2];
    }

    for (let x = 0; x < w; x++) {
      const outIdx = (rowBase + x) * 3;
      tmp[outIdx] = sumR / windowSize;
      tmp[outIdx + 1] = sumG / windowSize;
      tmp[outIdx + 2] = sumB / windowSize;

      const removeX = clamp(x - radius, 0, w - 1);
      const addX = clamp(x + radius + 1, 0, w - 1);
      const rIdx = (rowBase + removeX) * 3;
      const aIdx = (rowBase + addX) * 3;

      sumR += src[aIdx] - src[rIdx];
      sumG += src[aIdx + 1] - src[rIdx + 1];
      sumB += src[aIdx + 2] - src[rIdx + 2];
    }
  }

  for (let x = 0; x < w; x++) {
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;

    for (let dy = -radius; dy <= radius; dy++) {
      const sy = clamp(dy, 0, h - 1);
      const idx = (sy * w + x) * 3;
      sumR += tmp[idx];
      sumG += tmp[idx + 1];
      sumB += tmp[idx + 2];
    }

    for (let y = 0; y < h; y++) {
      const outIdx = (y * w + x) * 3;
      dst[outIdx] = sumR / windowSize;
      dst[outIdx + 1] = sumG / windowSize;
      dst[outIdx + 2] = sumB / windowSize;

      const removeY = clamp(y - radius, 0, h - 1);
      const addY = clamp(y + radius + 1, 0, h - 1);
      const rIdx = (removeY * w + x) * 3;
      const aIdx = (addY * w + x) * 3;

      sumR += tmp[aIdx] - tmp[rIdx];
      sumG += tmp[aIdx + 1] - tmp[rIdx + 1];
      sumB += tmp[aIdx + 2] - tmp[rIdx + 2];
    }
  }

  return dst;
}

function buildOpticalCache(
  canvas: HTMLCanvasElement,
  cssW: number,
  cssH: number
): OpticalCache | null {
  if (cssW <= 0 || cssH <= 0) return null;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(cssW * dpr));
  const h = Math.max(1, Math.round(cssH * dpr));

  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const total = w * h;
  const sR = new Float32Array(total);
  const sG = new Float32Array(total);
  const sB = new Float32Array(total);
  const yR = new Float32Array(total);
  const yG = new Float32Array(total);
  const yB = new Float32Array(total);
  const radialDist = new Float32Array(total);
  const edgeSoftness = new Float32Array(total);
  const chromaWeight = new Float32Array(total);
  const vignette = new Float32Array(total);

  const halfW = cssW * 0.5;
  const halfH = cssH * 0.5;

  for (let py = 0; py < h; py++) {
    const cssY = (py + 0.5) / dpr;
    const dy = cssY - halfH;
    const ny = dy / halfH;
    const ny2 = ny * ny;
    const rowOffset = py * w;

    for (let px = 0; px < w; px++) {
      const cssX = (px + 0.5) / dpr;
      const dx = cssX - halfW;
      const nx = dx / halfW;

      const r2 = nx * nx + ny2;
      const r = Math.sqrt(r2);
      const idx = rowOffset + px;

      // Flat geometry (no convex warp) with subtle radial RGB chromatic separation toward edges
      const chromaShift = nx * Math.abs(nx) * CHROMATIC_EDGE_PX;
      const baseS = cssX + cssY * SLANT_TAN;

      sR[idx] = baseS + chromaShift;
      sG[idx] = baseS;
      sB[idx] = baseS - chromaShift;

      yR[idx] = cssY;
      yG[idx] = cssY;
      yB[idx] = cssY;

      radialDist[idx] = r;
      // Tack-sharp at center, smoothly softening toward outer optical edges
      edgeSoftness[idx] = 0.65 + 2.4 * r2;
      // Radial RGB edge diffraction emphasis (0 at center)
      chromaWeight[idx] = Math.min(r2, 1.4) * 1.15;
      // Gentle vignette so edges blend into dark studio chrome
      vignette[idx] = 1 - 0.3 * smoothstep(0.45, 1.42, r);
    }
  }

  const { strips, sMin, sMax, totalAnimMs } = generateStrips(cssW, cssH);

  // Build O(1) bucket LUT mapping slanted coordinate s -> strip index
  const lutScale = 1; // 1 CSS px resolution
  const lutLen = Math.max(1, Math.ceil((sMax - sMin) * lutScale) + 2);
  const stripLut = new Int16Array(lutLen);
  let stripIdx = 0;

  for (let i = 0; i < lutLen; i++) {
    const s = sMin + i / lutScale;
    while (stripIdx < strips.length - 1 && s >= strips[stripIdx].end) {
      stripIdx += 1;
    }
    stripLut[i] = stripIdx;
  }

  return {
    cssW,
    cssH,
    w,
    h,
    dpr,
    sMin,
    sR,
    sG,
    sB,
    yR,
    yG,
    yB,
    radialDist,
    edgeSoftness,
    chromaWeight,
    vignette,
    strips,
    stripLut,
    lutScale,
    imageData: ctx.createImageData(w, h),
    totalAnimMs,
  };
}

/**
 * Samples a single channel of the slanted rising rectangles at warped (s, y) with analytical
 * anti-aliasing and radial optical softness.
 */
function sampleStripChannel(
  s: number,
  y: number,
  softness: number,
  channel: 0 | 1 | 2,
  bgVal: number,
  cssH: number,
  sMin: number,
  lutScale: number,
  stripLut: Int16Array,
  strips: SlantedStrip[],
  stripTopYs: Float32Array
): number {
  const lutIdx = clamp(Math.floor((s - sMin) * lutScale), 0, stripLut.length - 1);
  let idx = stripLut[lutIdx];
  const lastIdx = strips.length - 1;

  // Fine-adjust index in case of sub-pixel boundary crossing
  if (s < strips[idx].start && idx > 0) idx -= 1;
  else if (s >= strips[idx].end && idx < lastIdx) idx += 1;

  const strip = strips[idx];
  const baseShade = channel === 0 ? strip.r : channel === 1 ? strip.g : strip.b;

  // Subtle vertical shading along each bar for architectural depth
  const verticalLift = 1 + 0.09 * (1 - clamp(y / Math.max(cssH, 1), 0, 1));
  const topY = stripTopYs[idx];
  const riseAlpha = smoothstep(topY - softness, topY + softness, y);
  // A wider glint and a temporary lift make the center-out rise easier to see.
  const risingHighlight =
    topY > -2 && topY < cssH + 2
      ? Math.exp(-Math.pow((y - topY) / Math.max(5, softness * 1.5), 2)) * 26
        + riseAlpha * 18 * smoothstep(-2, cssH * 0.4, topY)
      : 0;

  let val = bgVal + (baseShade * verticalLift - bgVal) * riseAlpha + risingHighlight;

  // Smoothly blend across left/right strip edges with analytical radial softness
  const distLeft = s - strip.start;
  if (distLeft < softness && idx > 0) {
    const prev = strips[idx - 1];
    const prevShade = channel === 0 ? prev.r : channel === 1 ? prev.g : prev.b;
    const prevTopY = stripTopYs[idx - 1];
    const prevRise = smoothstep(prevTopY - softness, prevTopY + softness, y);
    const prevVal = bgVal + (prevShade * verticalLift - bgVal) * prevRise;
    const mix = smoothstep(-softness, softness, distLeft);
    val = prevVal + (val - prevVal) * mix;
  } else {
    const distRight = strip.end - s;
    if (distRight < softness && idx < lastIdx) {
      const next = strips[idx + 1];
      const nextShade = channel === 0 ? next.r : channel === 1 ? next.g : next.b;
      const nextTopY = stripTopYs[idx + 1];
      const nextRise = smoothstep(nextTopY - softness, nextTopY + softness, y);
      const nextVal = bgVal + (nextShade * verticalLift - bgVal) * nextRise;
      const mix = smoothstep(-softness, softness, distRight);
      val = nextVal + (val - nextVal) * mix;
    }
  }

  return val;
}

function renderFrame(
  ctx: CanvasRenderingContext2D,
  cache: OpticalCache,
  elapsedMs: number,
  applyFinalBlur: boolean
): void {
  const {
    w,
    h,
    dpr,
    cssH,
    sMin,
    sR,
    sG,
    sB,
    yR,
    yG,
    yB,
    radialDist,
    edgeSoftness,
    chromaWeight,
    vignette,
    strips,
    stripLut,
    lutScale,
    imageData,
  } = cache;

  // Compute each strip's current rising top-edge Y coordinate
  const stripTopYs = new Float32Array(strips.length);
  const hiddenY = cssH + 8;
  const settledY = -8;
  const travel = hiddenY - settledY;

  for (let i = 0; i < strips.length; i++) {
    const strip = strips[i];
    if (elapsedMs >= strip.delayMs + strip.durationMs) {
      stripTopYs[i] = settledY;
    } else if (elapsedMs <= strip.delayMs) {
      stripTopYs[i] = hiddenY;
    } else {
      const p = easeOutCubic((elapsedMs - strip.delayMs) / strip.durationMs);
      stripTopYs[i] = hiddenY - travel * p;
    }
  }

  const total = w * h;
  const data = imageData.data;
  const sharpRgb = applyFinalBlur ? new Float32Array(total * 3) : null;

  for (let i = 0; i < total; i++) {
    const soft = edgeSoftness[i];

    let rVal = sampleStripChannel(
      sR[i],
      yR[i],
      soft,
      0,
      BG_R,
      cssH,
      sMin,
      lutScale,
      stripLut,
      strips,
      stripTopYs
    );
    let gVal = sampleStripChannel(
      sG[i],
      yG[i],
      soft,
      1,
      BG_G,
      cssH,
      sMin,
      lutScale,
      stripLut,
      strips,
      stripTopYs
    );
    let bVal = sampleStripChannel(
      sB[i],
      yB[i],
      soft,
      2,
      BG_B,
      cssH,
      sMin,
      lutScale,
      stripLut,
      strips,
      stripTopYs
    );

    // Preserve authentic radial RGB chromatic aberration emphasis near outer edges
    const cw = chromaWeight[i];
    const rDiff = rVal - gVal;
    const bDiff = bVal - gVal;
    rVal += rDiff * cw;
    bVal += bDiff * cw;
    gVal -= (rDiff + bDiff) * 0.12 * cw;

    if (sharpRgb) {
      const rgbIdx = i * 3;
      sharpRgb[rgbIdx] = rVal;
      sharpRgb[rgbIdx + 1] = gVal;
      sharpRgb[rgbIdx + 2] = bVal;
    } else {
      const vig = vignette[i];
      const outIdx = i * 4;
      data[outIdx] = clamp(Math.round(rVal * vig), 0, 255);
      data[outIdx + 1] = clamp(Math.round(gVal * vig), 0, 255);
      data[outIdx + 2] = clamp(Math.round(bVal * vig), 0, 255);
      data[outIdx + 3] = 255;
    }
  }

  if (sharpRgb) {
    // One-time subtle 2D optical defocus pass once bars finish rising
    const blurRadius = Math.max(1, Math.round(1.75 * dpr));
    const blurredRgb = boxBlurRGB(sharpRgb, w, h, blurRadius);

    for (let i = 0; i < total; i++) {
      const r = radialDist[i];
      const blurMix = smoothstep(0.36, 1.25, r) * 0.72;
      const invBlur = 1 - blurMix;
      const vig = vignette[i];

      const rgbIdx = i * 3;
      const outIdx = i * 4;

      data[outIdx] = clamp(
        Math.round((sharpRgb[rgbIdx] * invBlur + blurredRgb[rgbIdx] * blurMix) * vig),
        0,
        255
      );
      data[outIdx + 1] = clamp(
        Math.round((sharpRgb[rgbIdx + 1] * invBlur + blurredRgb[rgbIdx + 1] * blurMix) * vig),
        0,
        255
      );
      data[outIdx + 2] = clamp(
        Math.round((sharpRgb[rgbIdx + 2] * invBlur + blurredRgb[rgbIdx + 2] * blurMix) * vig),
        0,
        255
      );
      data[outIdx + 3] = 255;
    }
  }

  ctx.putImageData(imageData, 0, 0);
}

export const OpticalLensBackdrop: React.FC = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let cache: OpticalCache | null = null;
    let rafId: number | null = null;
    let delayTimerId: number | null = null;
    let animStartTime = 0;
    let animStarted = false;
    let settled = prefersReducedMotion;

    const stopLoop = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    };

    const clearDelayTimer = () => {
      if (delayTimerId !== null) {
        window.clearTimeout(delayTimerId);
        delayTimerId = null;
      }
    };

    const tick = (now: number) => {
      rafId = null;
      if (!cache) return;
      const elapsed = now - animStartTime;
      const isDone = elapsed >= cache.totalAnimMs + 30;

      if (isDone) {
        settled = true;
        renderFrame(ctx, cache, cache.totalAnimMs + 100, true);
        return;
      }

      renderFrame(ctx, cache, elapsed, false);
      rafId = requestAnimationFrame(tick);
    };

    const rebuildAndDraw = (width: number, height: number) => {
      if (width <= 0 || height <= 0) return;
      if (
        cache &&
        Math.abs(cache.cssW - width) < 0.5 &&
        Math.abs(cache.cssH - height) < 0.5
      ) {
        return;
      }

      cache = buildOpticalCache(canvas, width, height);
      if (!cache) return;

      if (settled) {
        stopLoop();
        renderFrame(ctx, cache, cache.totalAnimMs + 100, true);
      } else if (animStarted) {
        stopLoop();
        rafId = requestAnimationFrame(tick);
      } else {
        // Render clean dark optical backdrop while waiting for SCALE animation to nearly finish
        renderFrame(ctx, cache, -1, false);
      }
    };

    const rect = canvas.getBoundingClientRect();
    rebuildAndDraw(rect.width, rect.height);

    if (!settled) {
      delayTimerId = window.setTimeout(() => {
        delayTimerId = null;
        animStarted = true;
        animStartTime = performance.now();
        if (cache) {
          stopLoop();
          rafId = requestAnimationFrame(tick);
        }
      }, BACKGROUND_START_DELAY_MS);
    }

    if (typeof ResizeObserver === 'undefined') {
      return () => {
        clearDelayTimer();
        stopLoop();
      };
    }

    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width, height } = entry.contentRect;
      rebuildAndDraw(width, height);
    });

    observer.observe(canvas);

    return () => {
      clearDelayTimer();
      stopLoop();
      observer.disconnect();
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="absolute inset-0 w-full h-full pointer-events-none z-0"
    />
  );
};
