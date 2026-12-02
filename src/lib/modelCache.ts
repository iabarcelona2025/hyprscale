const DB_NAME = 'nomos4x-studio-cache';
const DB_VERSION = 1;
const STORE_NAME = 'models';
const MODEL_KEY = 'primary-onnx-model';
const CACHE_PREF_KEY = 'nomos4x:cache-enabled';

export interface CachedModelRecord {
  name: string;
  sizeBytes: number;
  lastModified: number;
  buffer: ArrayBuffer;
  savedAt: number;
}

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

export async function saveModelToCache(record: CachedModelRecord): Promise<void> {
  const db = await openCacheDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.put(record, MODEL_KEY);
      req.onerror = () => reject(req.error ?? new Error('Failed to write model to IndexedDB.'));
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed while caching model.'));
      tx.onabort = () => reject(tx.error ?? new Error('IndexedDB cache write aborted (storage quota may be full).'));
    });
  } finally {
    db.close();
  }
}

export async function loadModelFromCache(): Promise<CachedModelRecord | null> {
  try {
    const db = await openCacheDb();
    try {
      return await new Promise<CachedModelRecord | null>((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readonly');
        const store = tx.objectStore(STORE_NAME);
        const req = store.get(MODEL_KEY);
        req.onsuccess = () => {
          const result = req.result as CachedModelRecord | undefined;
          resolve(result && result.buffer instanceof ArrayBuffer ? result : null);
        };
        req.onerror = () => reject(req.error ?? new Error('Failed to read cached model.'));
      });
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
      const req = store.delete(MODEL_KEY);
      req.onerror = () => reject(req.error ?? new Error('Failed to clear IndexedDB model cache.'));
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to complete cache clear transaction.'));
    });
  } finally {
    db.close();
  }
}
