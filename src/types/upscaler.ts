export type TileSize = 128 | 192 | 256;

export type TileOverlap = 8 | 16 | 24;

export type CropSize = 128 | 256;

export type BeforeScaleMode = 'bicubic' | 'nearest';

export type ViewMode = 'split' | 'after' | 'before';

export type ExportFormat = 'png' | 'webp' | 'jpeg';

export type InferencePhase = 'idle' | 'running' | 'completed' | 'cancelled' | 'error';

export type TileStatus = 'pending' | 'active' | 'done';

export interface TileRect {
  index: number;
  row: number;
  col: number;
  coreX: number;
  coreY: number;
  coreW: number;
  coreH: number;
  padX: number;
  padY: number;
  padW: number;
  padH: number;
  cropLeft: number;
  cropTop: number;
  status: TileStatus;
}

export interface CropRegion {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ModelMeta {
  name: string;
  sizeBytes: number;
  lastModified: number;
  fromCache: boolean;
  source: 'cache' | 'remote' | 'local';
}

export interface ModelDownloadState {
  active: boolean;
  downloadedBytes: number;
  totalBytes: number | null;
}

export interface InferenceTelemetry {
  completedTiles: number;
  totalTiles: number;
  progressPct: number;
  tileProgressPct: number;
  elapsedMs: number;
  avgMsPerTile: number;
  etaMs: number;
}

export interface EngineError {
  code: 'validation' | 'oom' | 'device-lost' | 'init' | 'inference' | 'cache' | 'download';
  title: string;
  message: string;
  suggestLowerTile?: boolean;
}

export interface SourceImageData {
  id: string;
  name: string;
  stem: string;
  width: number;
  height: number;
  canvas: HTMLCanvasElement;
  previewUrl: string;
  isSample: boolean;
}

export interface SamplePreset {
  id: string;
  label: string;
  detailNote: string;
  targetWidth: number;
  targetHeight: number;
  url: string;
}
