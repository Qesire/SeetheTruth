const table = 'records';

function open() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('SeetheTruthPaperEvidence', 1);
    request.onupgradeneeded = () => {
      const store = request.result.createObjectStore(table, { keyPath: ['paperId', 'digest'] });
      store.createIndex('paperId', 'paperId');
    };
    request.onerror = () => reject(request.error);
    request.onsuccess = () => resolve(request.result);
  });
}

async function transaction(mode, operation) {
  const db = await open();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(table, mode);
      const request = operation(tx.objectStore(table));
      tx.oncomplete = () => resolve(request.result);
      tx.onabort = () => reject(tx.error ?? request.error);
    });
  } finally {
    db.close();
  }
}

export async function listEvidence(paperId) {
  const db = await open();
  try {
    return await new Promise((resolve, reject) => {
      const records = [];
      const tx = db.transaction(table);
      const request = tx.objectStore(table).index('paperId').openCursor(paperId);
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) return;
        const { digest, kind, savedAt, packet } = cursor.value;
        records.push({ digest, kind, savedAt, name: packet.name });
        cursor.continue();
      };
      tx.oncomplete = () => resolve(records.sort((first, second) => second.savedAt - first.savedAt));
      tx.onabort = () => reject(tx.error ?? request.error);
    });
  } finally {
    db.close();
  }
}

export function getEvidence(paperId, digest) {
  return transaction('readonly', store => store.get([paperId, digest]));
}

export function saveEvidence(packet, digest, kind) {
  const { paperId } = packet;
  return transaction('readwrite', store => store.put({ paperId, digest, kind, packet, savedAt: Date.now() }));
}

export function removeEvidence(paperId, digest) {
  return transaction('readwrite', store => store.delete([paperId, digest]));
}
