import React, { useEffect, useRef } from 'react';

const DARK_R = 18; // #121216
const DARK_G = 18;
const DARK_B = 22;

const LIGHT_R = 27; // #1b1b22
const LIGHT_G = 27;
const LIGHT_B = 34;

const TILE_SIZE_CSS = 10;
const BARREL_K = 0.32;
const CHROMATIC_DELTA = 0.045;
const CENTER_MAGNIFICATION = 1.16;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Analytically anti-aliased & radially softenable checkerboard sampler in [0, 1].
 * Centering offset (+0.5) aligns a tile symmetrically behind the wordmark center.
 */
function sampleChecker(u: number, v: number, edgeWidth: number): number {
  const tx = u / TILE_SIZE_CSS + 0.5;
  const ty = v / TILE_SIZE_CSS + 0.5;

  const wx = clamp(Math.sin(Math.PI * tx) / edgeWidth, -1, 1);
  const wy = clamp(Math.sin(Math.PI * ty) / edgeWidth, -1, 1);

  const sx = wx * (1.5 - 0.5 * wx * wx);
  const sy = wy * (1.5 - 0.5 * wy * wy);

  return 0.5 + 0.5 * sx * sy;
}

/**
 * Fast O(W*H) separable box blur over an RGB Float32Array buffer (radius in pixels).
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

  // Horizontal pass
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

  // Vertical pass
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

function renderOpticalLensGrid(
  canvas: HTMLCanvasElement,
  cssW: number,
  cssH: number
): void {
  if (cssW <= 0 || cssH <= 0) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(cssW * dpr));
  const h = Math.max(1, Math.round(cssH * dpr));

  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const sharpRgb = new Float32Array(w * h * 3);
  const radialDist = new Float32Array(w * h);

  const halfW = cssW * 0.5;
  const halfH = cssH * 0.5;
  const invCenterZoom = 1 / CENTER_MAGNIFICATION;

  const kR = BARREL_K + CHROMATIC_DELTA;
  const kG = BARREL_K;
  const kB = BARREL_K - CHROMATIC_DELTA;

  for (let py = 0; py < h; py++) {
    const cssY = (py + 0.5) / dpr;
    const dy = cssY - halfH;
    const ny = dy / halfH; // [-1, 1]
    const ny2 = ny * ny;
    const rowOffset = py * w;

    for (let px = 0; px < w; px++) {
      const cssX = (px + 0.5) / dpr;
      const dx = cssX - halfW;
      const nx = dx / halfW; // [-1, 1]

      const r2 = nx * nx + ny2;
      const r = Math.sqrt(r2);
      const pixelIndex = rowOffset + px;
      radialDist[pixelIndex] = r;

      // Convex / barrel distortion per RGB channel for authentic radial chromatic aberration
      const factorR = (1 + kR * r2) * invCenterZoom;
      const factorG = (1 + kG * r2) * invCenterZoom;
      const factorB = (1 + kB * r2) * invCenterZoom;

      // Analytically soften grid step transition radially to avoid edge Moiré and begin defocus
      const edgeSoftness = 0.22 + 0.36 * r2;

      const sR = sampleChecker(dx * factorR, dy * factorR, edgeSoftness);
      const sG = sampleChecker(dx * factorG, dy * factorG, edgeSoftness);
      const sB = sampleChecker(dx * factorB, dy * factorB, edgeSoftness);

      let rVal = DARK_R + (LIGHT_R - DARK_R) * sR;
      let gVal = DARK_G + (LIGHT_G - DARK_G) * sG;
      let bVal = DARK_B + (LIGHT_B - DARK_B) * sB;

      // Subtle optical edge diffraction emphasis (strictly 0 at center where sR === sG === sB)
      const edgeChromaWeight = Math.min(r2, 1.4) * 11.5;
      const rDiff = sR - sG;
      const bDiff = sB - sG;

      rVal += rDiff * edgeChromaWeight;
      bVal += bDiff * edgeChromaWeight;
      gVal -= (rDiff + bDiff) * 0.12 * edgeChromaWeight;

      const rgbIdx = pixelIndex * 3;
      sharpRgb[rgbIdx] = rVal;
      sharpRgb[rgbIdx + 1] = gVal;
      sharpRgb[rgbIdx + 2] = bVal;
    }
  }

  // Soft 2D optical defocus pass for radial edge blur
  const blurRadius = Math.max(1, Math.round(2 * dpr));
  const blurredRgb = boxBlurRGB(sharpRgb, w, h, blurRadius);

  const imageData = ctx.createImageData(w, h);
  const data = imageData.data;

  for (let i = 0, total = w * h; i < total; i++) {
    const r = radialDist[i];

    // Keep the center sharp and smoothly introduce lens defocus toward edges and corners
    const blurMix = smoothstep(0.32, 1.25, r) * 0.82;
    const invBlur = 1 - blurMix;

    // Gentle optical vignette so far edges blend seamlessly into the dark sidebar
    const vignette = 1 - 0.32 * smoothstep(0.45, 1.42, r);

    const rgbIdx = i * 3;
    const outIdx = i * 4;

    data[outIdx] = clamp(
      Math.round((sharpRgb[rgbIdx] * invBlur + blurredRgb[rgbIdx] * blurMix) * vignette),
      0,
      255
    );
    data[outIdx + 1] = clamp(
      Math.round((sharpRgb[rgbIdx + 1] * invBlur + blurredRgb[rgbIdx + 1] * blurMix) * vignette),
      0,
      255
    );
    data[outIdx + 2] = clamp(
      Math.round((sharpRgb[rgbIdx + 2] * invBlur + blurredRgb[rgbIdx + 2] * blurMix) * vignette),
      0,
      255
    );
    data[outIdx + 3] = 255;
  }

  ctx.putImageData(imageData, 0, 0);
}

export const OpticalLensBackdrop: React.FC = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const drawCurrentSize = () => {
      const rect = canvas.getBoundingClientRect();
      renderOpticalLensGrid(canvas, rect.width, rect.height);
    };

    drawCurrentSize();

    if (typeof ResizeObserver === 'undefined') return;

    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width, height } = entry.contentRect;
      renderOpticalLensGrid(canvas, width, height);
    });

    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="absolute inset-0 w-full h-full pointer-events-none z-0"
    />
  );
};
