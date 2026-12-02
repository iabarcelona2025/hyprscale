const DB_NAME = 'nomos4x-studio-cache';
const DB_VERSION = 1;
const STORE_NAME = 'models';
const MODEL_KEY = 'primary-onnx-model';
const CHUNK_PREFIX = 'primary-onnx-model:chunk:';
const CACHE_PREF_KEY = 'nomos4x:cache-enabled';
const CHUNK_SIZE_BYTES = 4 * 1024 * 1024; // 4 MB chunks for real byte-level cache progress

export interface CachedModelRecord {
  name: string;
  sizeBytes: number;
  lastModified: number;
  buffer: ArrayBuffer;
  savedAt: number;
}

interface ChunkedModelManifest {
  format: 'chunked-v1';
  name: string;
  sizeBytes: number;
  lastModified: number;
  savedAt: number;
  chunkSize: number;
  chunkCount: number;
}

export type CacheProgressCallback = (processedBytes: number, totalBytes: number) => void;

function openCacheDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is unavailable in this browser context.'));
      return;
    }

    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('Failed to open IndexedDB cache.'));
  });
}

function yieldFrame(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

function isChunkedManifest(val: unknown): val is ChunkedModelManifest {
  return (
    typeof val === 'object' &&
    val !== null &&
    (val as ChunkedModelManifest).format === 'chunked-v1' &&
    typeof (val as ChunkedModelManifest).chunkCount === 'number' &&
    typeof (val as ChunkedModelManifest).sizeBytes === 'number'
  );
}

export function getCachePreference(): boolean {
  try {
    const val = localStorage.getItem(CACHE_PREF_KEY);
    return val === null ? true : val === 'true';
  } catch {
    return true;
  }
}

export function setCachePreference(enabled: boolean): void {
  try {
    localStorage.setItem(CACHE_PREF_KEY, enabled ? 'true' : 'false');
  } catch {
    // Ignore storage privacy restrictions
  }
}

export async function hasCachedModelEntry(): Promise<boolean> {
  try {
    const db = await openCacheDb();
    try {
      return await new Promise<boolean>((resolve) => {
        const tx = db.transaction(STORE_NAME, 'readonly');
        const store = tx.objectStore(STORE_NAME);
        const req = store.getKey(MODEL_KEY);
        req.onsuccess = () => resolve(req.result !== undefined);
        req.onerror = () => resolve(false);
      });
    } finally {
      db.close();
    }
  } catch {
    return false;
  }
}

function putEntry(db: IDBDatabase, key: string, value: unknown): Promise<void> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    const req = store.put(value, key);
    req.onerror = () => reject(req.error ?? new Error('Failed to write cache entry to IndexedDB.'));
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed while caching model.'));
    tx.onabort = () =>
      reject(tx.error ?? new Error('IndexedDB cache write aborted (storage quota may be full).'));
  });
}

function getEntry<T>(db: IDBDatabase, key: string): Promise<T | undefined> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const store = tx.objectStore(STORE_NAME);
    const req = store.get(key);
    req.onsuccess = () => resolve(req.result as T | undefined);
    req.onerror = () => reject(req.error ?? new Error('Failed to read cache entry from IndexedDB.'));
  });
}

export async function saveModelToCache(
  record: CachedModelRecord,
  onProgress?: CacheProgressCallback
): Promise<void> {
  const db = await openCacheDb();
  try {
    const totalBytes = record.buffer.byteLength;
    const chunkCount = Math.max(1, Math.ceil(totalBytes / CHUNK_SIZE_BYTES));

    onProgress?.(0, totalBytes);

    let writtenBytes = 0;
    for (let i = 0; i < chunkCount; i++) {
      const start = i * CHUNK_SIZE_BYTES;
      const end = Math.min(totalBytes, start + CHUNK_SIZE_BYTES);
      const chunkBuffer = record.buffer.slice(start, end);
      await putEntry(db, `${CHUNK_PREFIX}${i}`, chunkBuffer);
      writtenBytes = end;
      onProgress?.(writtenBytes, totalBytes);
      await yieldFrame();
    }

    const manifest: ChunkedModelManifest = {
      format: 'chunked-v1',
      name: record.name,
      sizeBytes: totalBytes,
      lastModified: record.lastModified,
      savedAt: record.savedAt,
      chunkSize: CHUNK_SIZE_BYTES,
      chunkCount,
    };

    await putEntry(db, MODEL_KEY, manifest);
    onProgress?.(totalBytes, totalBytes);
  } finally {
    db.close();
  }
}

export async function loadModelFromCache(
  onProgress?: CacheProgressCallback
): Promise<CachedModelRecord | null> {
  try {
    const db = await openCacheDb();
    try {
      const raw = await getEntry<ChunkedModelManifest | CachedModelRecord>(db, MODEL_KEY);
      if (!raw) return null;

      // Chunked v1 format: real byte-by-byte progress as each 4 MB chunk is restored
      if (isChunkedManifest(raw)) {
        const totalBytes = raw.sizeBytes;
        const assembled = new Uint8Array(totalBytes);
        onProgress?.(0, totalBytes);

        let offset = 0;
        let lastYield = performance.now();

        for (let i = 0; i < raw.chunkCount; i++) {
          const chunk = await getEntry<ArrayBuffer>(db, `${CHUNK_PREFIX}${i}`);
          if (!(chunk instanceof ArrayBuffer)) {
            return null;
          }
          const view = new Uint8Array(chunk);
          if (offset + view.byteLength > totalBytes) {
            return null;
          }
          assembled.set(view, offset);
          offset += view.byteLength;
          onProgress?.(offset, totalBytes);

          const now = performance.now();
          if (now - lastYield >= 24) {
            lastYield = now;
            await yieldFrame();
          }
        }

        if (offset !== totalBytes) {
          return null;
        }

        return {
          name: raw.name,
          sizeBytes: totalBytes,
          lastModified: raw.lastModified,
          buffer: assembled.buffer,
          savedAt: raw.savedAt,
        };
      }

      // Legacy monolithic ArrayBuffer entry: restore cleanly and upgrade asynchronously
      if (raw.buffer instanceof ArrayBuffer) {
        const totalBytes = raw.buffer.byteLength;
        onProgress?.(totalBytes, totalBytes);

        // Silently migrate legacy entry to chunked format in background so future loads stream real progress
        const legacyRecord: CachedModelRecord = {
          name: raw.name,
          sizeBytes: raw.sizeBytes || totalBytes,
          lastModified: raw.lastModified,
          buffer: raw.buffer.slice(0),
          savedAt: raw.savedAt,
        };
        void saveModelToCache(legacyRecord).catch(() => {});

        return raw;
      }

      return null;
    } finally {
      db.close();
    }
  } catch {
    return null;
  }
}

export async function clearModelCache(): Promise<void> {
  const db = await openCacheDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.clear();
      req.onerror = () => reject(req.error ?? new Error('Failed to clear IndexedDB model cache.'));
      tx.oncomplete = () => resolve();
      tx.onerror = () =>
        reject(tx.error ?? new Error('Failed to complete cache clear transaction.'));
    });
  } finally {
    db.close();
  }
}
