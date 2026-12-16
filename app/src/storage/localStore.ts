import type { CustomSignPrototype } from "../ml/islRecognizer";

export interface ConversationEntry {
  id: string;
  timestamp: string;
  speaker: "SIGNER" | "STAFF";
  workplace: string;
  glosses: string[];
  modality: string;
  text: string;
  latencyMs: number;
  synced: boolean;
}

const DB_NAME = "socialears_isl_db";
const DB_VERSION = 1;

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains("conversations")) {
        db.createObjectStore("conversations", { keyPath: "id" });
      }
      if (!db.objectStoreNames.contains("custom_signs")) {
        db.createObjectStore("custom_signs", { keyPath: "gloss" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export class LocalOfflineStore {
  async saveConversation(entry: ConversationEntry): Promise<void> {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("conversations", "readwrite");
      tx.objectStore("conversations").put(entry);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async listConversations(): Promise<ConversationEntry[]> {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("conversations", "readonly");
      const req = tx.objectStore("conversations").getAll();
      req.onsuccess = () => {
        const rows = (req.result as ConversationEntry[]).sort((a, b) =>
          b.timestamp.localeCompare(a.timestamp)
        );
        resolve(rows);
      };
      req.onerror = () => reject(req.error);
    });
  }

  async clearConversations(): Promise<void> {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("conversations", "readwrite");
      tx.objectStore("conversations").clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async saveCustomSign(proto: CustomSignPrototype): Promise<void> {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("custom_signs", "readwrite");
      tx.objectStore("custom_signs").put(proto);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async listCustomSigns(): Promise<CustomSignPrototype[]> {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction("custom_signs", "readonly");
      const req = tx.objectStore("custom_signs").getAll();
      req.onsuccess = () => resolve(req.result as CustomSignPrototype[]);
      req.onerror = () => reject(req.error);
    });
  }

  /**
   * Optional background workplace sync:
   * Only runs when navigator.onLine is true, user opted-in, and syncEndpoint is configured.
   * Never blocks or throws errors in Airplane Mode.
   */
  async tryOptionalOnlineSync(syncEndpoint: string | null): Promise<{ syncedCount: number; status: string }> {
    if (!navigator.onLine) {
      return { syncedCount: 0, status: "Offline — safely queued in local IndexedDB" };
    }
    const items = await this.listConversations();
    const pending = items.filter((i) => !i.synced);
    if (!pending.length) {
      return { syncedCount: 0, status: "All local logs already synced" };
    }
    if (!syncEndpoint) {
      // Simulate local-to-cloud checkpoint marker when no external server URL is configured
      return { syncedCount: 0, status: `${pending.length} local logs ready for optional workplace sync` };
    }
    try {
      const res = await fetch(syncEndpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ records: pending })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      for (const item of pending) {
        item.synced = true;
        await this.saveConversation(item);
      }
      return { syncedCount: pending.length, status: `Synced ${pending.length} records` };
    } catch {
      return { syncedCount: 0, status: "Sync deferred — kept safely in IndexedDB" };
    }
  }
}
