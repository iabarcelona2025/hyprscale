export const DEFAULT_MODEL_URL =
  'https://huggingface.co/iabarcelona2025/nomos2-onnx/resolve/main/4x-nomos2-hq-atd-fp32.onnx';

export const DEFAULT_MODEL_FILENAME = '4x-nomos2-hq-atd-fp32.onnx';

// Real byte size fallback (~141 MB) used only when CDN CORS strips Content-Length
export const EXPECTED_MODEL_SIZE_BYTES = 147_849_216;

export interface FetchModelResult {
  buffer: ArrayBuffer;
  sizeBytes: number;
}

export type DownloadProgressCallback = (downloadedBytes: number, totalBytes: number | null) => void;

/**
 * Streams a remote ONNX model via fetch() with real incremental byte progress reporting
 * and memory-efficient contiguous ArrayBuffer assembly.
 */
export async function fetchModelWithProgress(
  url: string,
  signal: AbortSignal,
  onProgress: DownloadProgressCallback
): Promise<FetchModelResult> {
  const response = await fetch(url, {
    signal,
    mode: 'cors',
    credentials: 'omit',
  });

  if (!response.ok) {
    throw new Error(`HTTP ${response.status} ${response.statusText || 'Download failed'}`);
  }

  const contentLengthHeader = response.headers.get('content-length');
  const parsedLength = contentLengthHeader ? parseInt(contentLengthHeader, 10) : NaN;
  const exactTotalBytes = Number.isFinite(parsedLength) && parsedLength > 0 ? parsedLength : null;
  const fallbackTotalBytes = exactTotalBytes ?? EXPECTED_MODEL_SIZE_BYTES;

  onProgress(0, fallbackTotalBytes);

  if (!response.body) {
    const buffer = await response.arrayBuffer();
    onProgress(buffer.byteLength, exactTotalBytes ?? buffer.byteLength);
    return { buffer, sizeBytes: buffer.byteLength };
  }

  const reader = response.body.getReader();
  let receivedBytes = 0;
  let lastProgressEmit = 0;

  // Pre-allocate exact buffer when Content-Length is known to avoid peak RAM duplication
  let preallocated: Uint8Array | null = exactTotalBytes ? new Uint8Array(exactTotalBytes) : null;
  const overflowChunks: Uint8Array[] = [];

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;

      if (preallocated) {
        if (receivedBytes + value.byteLength <= preallocated.byteLength) {
          preallocated.set(value, receivedBytes);
        } else {
          // Content-Length was smaller than actual stream; switch cleanly to chunk assembly
          if (receivedBytes > 0) {
            overflowChunks.push(preallocated.subarray(0, receivedBytes));
          }
          preallocated = null;
          overflowChunks.push(value);
        }
      } else {
        overflowChunks.push(value);
      }

      receivedBytes += value.byteLength;

      const now = performance.now();
      if (now - lastProgressEmit >= 40) {
        lastProgressEmit = now;
        const reportedTotal = exactTotalBytes
          ? Math.max(exactTotalBytes, receivedBytes)
          : Math.max(fallbackTotalBytes, Math.ceil(receivedBytes * 1.02));
        onProgress(receivedBytes, reportedTotal);
      }
    }
  } finally {
    reader.releaseLock();
  }

  onProgress(receivedBytes, receivedBytes);

  if (preallocated) {
    if (receivedBytes === preallocated.byteLength) {
      return {
        buffer: preallocated.buffer as ArrayBuffer,
        sizeBytes: receivedBytes,
      };
    }
    const trimmed = preallocated.slice(0, receivedBytes);
    return {
      buffer: trimmed.buffer,
      sizeBytes: receivedBytes,
    };
  }

  const assembled = new Uint8Array(receivedBytes);
  let offset = 0;
  for (const chunk of overflowChunks) {
    assembled.set(chunk, offset);
    offset += chunk.byteLength;
  }

  return {
    buffer: assembled.buffer,
    sizeBytes: receivedBytes,
  };
}
