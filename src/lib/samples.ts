import type { ExportFormat, SamplePreset, SourceImageData } from '../types/upscaler';

export const BUILTIN_SAMPLES: SamplePreset[] = [
  {
    id: 'watch',
    label: 'Caliber 2824',
    detailNote: '512 × 512 · Metal & micro-type',
    targetWidth: 512,
    targetHeight: 512,
    url: './src/assets/images/sample_watch_movement_1796172989158.jpg',
  },
  {
    id: 'facade',
    label: 'Zurich Facade',
    detailNote: '512 × 384 · Stone & signage',
    targetWidth: 512,
    targetHeight: 384,
    url: './src/assets/images/sample_swiss_facade_1796172989498.jpg',
  },
  {
    id: 'fern',
    label: 'Woodland Fern',
    detailNote: '512 × 384 · Organic & dew',
    targetWidth: 512,
    targetHeight: 384,
    url: './src/assets/images/sample_botanical_fern_1796172991390.jpg',
  },
  {
    id: 'portrait',
    label: 'Portrait',
    detailNote: '384 × 512 · Skin & hair',
    targetWidth: 384,
    targetHeight: 512,
    url: './src/assets/images/sample_portrait.jpg',
  },
];

export function stripExtension(filename: string): string {
  const leaf = filename.split(/[\\/]/).pop()?.trim() ?? '';
  if (!leaf) return '';
  const idx = leaf.lastIndexOf('.');
  if (idx === 0) return '';
  return idx > 0 ? leaf.slice(0, idx) : leaf;
}

export function getExportExtension(format: ExportFormat): 'png' | 'webp' | 'jpg' {
  switch (format) {
    case 'png':
      return 'png';
    case 'webp':
      return 'webp';
    case 'jpeg':
      return 'jpg';
  }
}

export function buildExportFilename(
  sourceImage: Pick<SourceImageData, 'name' | 'stem'> | null,
  format: ExportFormat
): string {
  const rawBase = sourceImage
    ? stripExtension(sourceImage.name || sourceImage.stem || '') || sourceImage.stem.trim()
    : '';
  const baseName = rawBase || 'image';
  const ext = getExportExtension(format);
  return `${baseName}_4xupscld.${ext}`;
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode image file.'));
    img.src = src;
  });
}

export async function loadFileToSourceImage(file: File): Promise<SourceImageData> {
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadHtmlImage(objectUrl);
    const canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Canvas 2D context unavailable.');
    }
    ctx.drawImage(img, 0, 0);

    return {
      id: `${file.name}-${file.lastModified}-${Date.now()}`,
      name: file.name,
      stem: stripExtension(file.name),
      width: img.naturalWidth,
      height: img.naturalHeight,
      canvas,
      previewUrl: canvas.toDataURL('image/png'),
      isSample: false,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export async function loadSampleToSourceImage(sample: SamplePreset): Promise<SourceImageData> {
  const img = await loadHtmlImage(sample.url);
  const canvas = document.createElement('canvas');
  canvas.width = sample.targetWidth;
  canvas.height = sample.targetHeight;

  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Canvas 2D context unavailable.');
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, sample.targetWidth, sample.targetHeight);

  return {
    id: `sample-${sample.id}-${Date.now()}`,
    name: `${sample.id}_sample.png`,
    stem: `${sample.id}_sample`,
    width: sample.targetWidth,
    height: sample.targetHeight,
    canvas,
    previewUrl: canvas.toDataURL('image/png'),
    isSample: true,
  };
}

export function formatBytesMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return '0.0s';
  const totalSeconds = ms / 1000;
  if (totalSeconds < 60) {
    return `${totalSeconds.toFixed(1)}s`;
  }
  const mins = Math.floor(totalSeconds / 60);
  const secs = Math.floor(totalSeconds % 60);
  return `${mins}m ${secs.toString().padStart(2, '0')}s`;
}
