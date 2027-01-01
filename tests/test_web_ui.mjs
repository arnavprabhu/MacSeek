import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const HTML_PATH = path.resolve(__dirname, "../web/index.html");

function extractScript(html) {
  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
  assert.ok(scripts.length > 0, "Expected <script> block in web/index.html");
  return scripts[scripts.length - 1];
}

// Lightweight DOM shim with mutation tracking for testing web/index.html in Node.
class MockNode {
  constructor(nodeType, tagName = null) {
    this.nodeType = nodeType;
    this.tagName = tagName ? tagName.toUpperCase() : null;
    this.parentNode = null;
    this.childNodes = [];
    this.listeners = new Map();
  }
  get children() {
    return this.childNodes.filter((n) => n.nodeType === 1);
  }
  get firstChild() {
    return this.childNodes[0] || null;
  }
  appendChild(node) {
    if (node.nodeType === 11) {
      const moved = [...node.childNodes];
      for (const c of moved) this.appendChild(c);
      return node;
    }
    if (node.parentNode) {
      const idx = node.parentNode.childNodes.indexOf(node);
      if (idx >= 0) node.parentNode.childNodes.splice(idx, 1);
    }
    node.parentNode = this;
    this.childNodes.push(node);
    return node;
  }
  insertBefore(node, refNode) {
    if (!refNode) return this.appendChild(node);
    if (node.nodeType === 11) {
      const moved = [...node.childNodes];
      for (const c of moved) this.insertBefore(c, refNode);
      return node;
    }
    if (node.parentNode) {
      const oldIdx = node.parentNode.childNodes.indexOf(node);
      if (oldIdx >= 0) node.parentNode.childNodes.splice(oldIdx, 1);
    }
    const idx = this.childNodes.indexOf(refNode);
    if (idx < 0) throw new Error("NotFoundError: reference node is not a child");
    node.parentNode = this;
    this.childNodes.splice(idx, 0, node);
    return node;
  }
  append(...nodes) {
    for (const n of nodes) this.appendChild(n);
  }
  replaceChildren(...nodes) {
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    for (const n of nodes) this.appendChild(n);
  }
  remove() {
    if (!this.parentNode) return;
    const idx = this.parentNode.childNodes.indexOf(this);
    if (idx >= 0) this.parentNode.childNodes.splice(idx, 1);
    this.parentNode = null;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.currentTarget = this;
    const fns = this.listeners.get(ev.type) || [];
    for (const fn of fns) fn(ev);
  }
}

class MockText extends MockNode {
  constructor(data) {
    super(3);
    this.data = String(data);
    this.appendDataCount = 0;
  }
  appendData(s) {
    this.data += String(s);
    this.appendDataCount++;
  }
  get textContent() {
    return this.data;
  }
  set textContent(v) {
    this.data = String(v);
  }
}

class MockFragment extends MockNode {
  constructor() {
    super(11);
  }
}

const VOID_HTML_TAGS = new Set([
  "area", "base", "br", "col", "embed", "hr", "img", "input",
  "link", "meta", "param", "source", "track", "wbr",
]);

function parseTopLevelHtml(html) {
  const s = String(html);
  if (!s) return [];
  const nodes = [];
  let i = 0;
  while (i < s.length) {
    if (s[i] !== "<") {
      const next = s.indexOf("<", i);
      const end = next === -1 ? s.length : next;
      nodes.push(new MockText(s.slice(i, end)));
      i = end;
      continue;
    }
    const openMatch = s.slice(i).match(/^<([a-zA-Z][a-zA-Z0-9-]*)(\s[^>]*)?>/);
    if (!openMatch) {
      nodes.push(new MockText(s.slice(i)));
      break;
    }
    const tag = openMatch[1].toLowerCase();
    const attrStr = openMatch[2] || "";
    const openEnd = i + openMatch[0].length;
    let blockEnd = openEnd;
    if (!VOID_HTML_TAGS.has(tag) && !openMatch[0].endsWith("/>")) {
      let depth = 1;
      const tagRe = new RegExp(`<(/?)(${tag})(?=[\\s/>])[^>]*>`, "gi");
      tagRe.lastIndex = openEnd;
      let m;
      while ((m = tagRe.exec(s)) !== null) {
        if (m[1] === "/") depth--;
        else if (!m[0].endsWith("/>")) depth++;
        if (depth === 0) {
          blockEnd = tagRe.lastIndex;
          break;
        }
      }
      if (depth !== 0) blockEnd = s.length;
    }
    const raw = s.slice(i, blockEnd);
    const el = new MockElement(tag);
    el._rawOuterHTML = raw;
    const clsMatch = attrStr.match(/\bclass="([^"]*)"/);
    if (clsMatch) el.className = clsMatch[1];
    nodes.push(el);
    i = blockEnd;
  }
  return nodes;
}

class MockElement extends MockNode {
  constructor(tagName) {
    super(1, tagName);
    this.id = "";
    this.className = "";
    this.dataset = {};
    this.attributes = new Map();
    this.style = {};
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 1000;
    this.clientHeight = 1000;
    this._open = false;
    this._rawInnerHTML = null;
    this._rawOuterHTML = null;
    this.innerHTMLWrites = 0;
    this.isConnected = true;
    this._ownerDocument = null;
    this.showModalCalls = 0;
    this.closeCalls = 0;
    this.classList = {
      add: (...classes) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        for (const cls of classes) set.add(cls);
        this.className = [...set].join(" ");
      },
      toggle: (cls, force) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        const has = set.has(cls);
        const add = force === undefined ? !has : Boolean(force);
        if (add) set.add(cls);
        else set.delete(cls);
        this.className = [...set].join(" ");
      },
      remove: (...classes) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        for (const cls of classes) set.delete(cls);
        this.className = [...set].join(" ");
      },
      contains: (cls) => this.className.split(/\s+/).includes(cls),
    };
  }
  get open() {
    return this._open;
  }
  set open(v) {
    this._open = Boolean(v);
  }
  setAttribute(k, v) {
    this.attributes.set(k, String(v));
    if (k === "id") this.id = String(v);
    if (k === "class") this.className = String(v);
    if (k.startsWith("data-")) this.dataset[k.slice(5)] = String(v);
  }
  getAttribute(k) {
    return this.attributes.get(k) ?? null;
  }
  removeAttribute(k) {
    this.attributes.delete(k);
    if (k === "id") this.id = "";
    if (k === "class") this.className = "";
    if (k.startsWith("data-")) delete this.dataset[k.slice(5)];
  }
  get innerHTML() {
    if (this._rawOuterHTML !== null && this.childNodes.length === 0) {
      const gt = this._rawOuterHTML.indexOf(">");
      const close = this._rawOuterHTML.lastIndexOf("</");
      return gt >= 0 && close > gt ? this._rawOuterHTML.slice(gt + 1, close) : "";
    }
    if (this._rawInnerHTML !== null && this.childNodes.length === 0) {
      return this._rawInnerHTML;
    }
    return this.childNodes
      .map((n) => (n.nodeType === 3 ? n.data : n.outerHTML))
      .join("");
  }
  set innerHTML(html) {
    this.innerHTMLWrites++;
    this._rawOuterHTML = null;
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    const s = String(html);
    this._rawInnerHTML = s;
    for (const node of parseTopLevelHtml(s)) this.appendChild(node);
  }
  get outerHTML() {
    if (this._rawOuterHTML !== null) return this._rawOuterHTML;
    const tag = this.tagName.toLowerCase();
    const attrs = [];
    if (this.className) attrs.push(`class="${this.className}"`);
    for (const [k, v] of Object.entries(this.dataset)) {
      attrs.push(`data-${k}="${v}"`);
    }
    if (tag === "details" && this._open) attrs.push("open");
    if (this.style.width) attrs.push(`style="width:${this.style.width}"`);
    const attrStr = attrs.length ? " " + attrs.join(" ") : "";
    return `<${tag}${attrStr}>${this.innerHTML}</${tag}>`;
  }
  get textContent() {
    if (this._rawOuterHTML !== null && this.childNodes.length === 0) {
      return this._rawOuterHTML.replace(/<[^>]+>/g, "");
    }
    if (this._rawInnerHTML !== null && this.childNodes.length === 0) {
      return this._rawInnerHTML.replace(/<[^>]+>/g, "");
    }
    return this.childNodes.map((n) => n.textContent).join("");
  }
  set textContent(v) {
    this._rawInnerHTML = null;
    this._rawOuterHTML = null;
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    const s = String(v);
    if (s) this.appendChild(new MockText(s));
  }
  focus() {
    if (this._ownerDocument) this._ownerDocument.activeElement = this;
  }
  showModal() {
    this.showModalCalls++;
    this._open = true;
    this.attributes.set("open", "");
  }
  close() {
    this.closeCalls++;
    this._open = false;
    this.attributes.delete("open");
    this.dispatchEvent({ type: "close" });
  }
  contains(node) {
    for (let cur = node; cur; cur = cur.parentNode) {
      if (cur === this) return true;
    }
    return false;
  }
  click() {
    this.dispatchEvent({ type: "click", preventDefault() {} });
  }
  requestSubmit() {
    this.dispatchEvent({ type: "submit", preventDefault() {} });
  }
  matches(sel) {
    if (sel.startsWith(".")) return this.classList.contains(sel.slice(1));
    if (sel.startsWith("#")) return this.id === sel.slice(1);
    return this.tagName.toLowerCase() === sel.toLowerCase();
  }
  querySelector(sel) {
    for (const c of this.children) {
      if (c.matches(sel)) return c;
      const found = c.querySelector(sel);
      if (found) return found;
    }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    for (const c of this.children) {
      if (c.matches(sel)) out.push(c);
      out.push(...c.querySelectorAll(sel));
    }
    return out;
  }
}

function makeMockIndexedDB(opts = {}) {
  const stores = new Map();
  const pendingOpenResolvers = [];
  const txLog = [];
  let putError = opts.putError || null;
  let openError = opts.openError || null;
  let maxPutBytes = opts.maxPutBytes || 0;
  const deferOpen = Boolean(opts.deferOpen);
  if (opts.initialData !== undefined || opts.initialEntries !== undefined) {
    const m = new Map();
    if (opts.initialData !== undefined) m.set("active", opts.initialData);
    if (opts.initialEntries) {
      for (const [k, v] of Object.entries(opts.initialEntries)) m.set(k, v);
    }
    stores.set("transcripts", m);
  }
  const api = {
    stores,
    txLog,
    getPutStats() {
      const puts = [];
      const deletes = [];
      let totalPutBytes = 0;
      for (const t of txLog) {
        for (const p of t.puts) { puts.push(p); totalPutBytes += p.bytes; }
        for (const d of t.deletes) deletes.push(d);
      }
      return { txCount: txLog.length, putCount: puts.length, puts, deletes, totalPutBytes };
    },
    resetPutStats() { txLog.length = 0; },
    setPutError(err) { putError = err; },
    setMaxPutBytes(n) { maxPutBytes = n; },
    setOpenError(err) { openError = err; },
    flushOpen() {
      while (pendingOpenResolvers.length) pendingOpenResolvers.shift()();
    },
    indexedDB: {
      open() {
        const req = { result: null, error: null, onupgradeneeded: null, onsuccess: null, onerror: null, onblocked: null };
        const complete = () => {
          if (openError) {
            req.error = openError;
            if (req.onerror) req.onerror();
            return;
          }
          const db = {
            objectStoreNames: { contains: (n) => stores.has(n) },
            createObjectStore: (n) => { if (!stores.has(n)) stores.set(n, new Map()); },
            transaction: (storeName, mode = "readonly") => {
              const map = stores.get(storeName) || new Map();
              stores.set(storeName, map);
              const isWrite = mode === "readwrite";
              const staged = isWrite ? new Map(map) : null;
              const txRecord = isWrite ? { puts: [], deletes: [], totalPutBytes: 0 } : null;
              let pendingOps = 0;
              let failed = false;
              let finalized = false;
              const tx = { oncomplete: null, onerror: null, onabort: null, error: null };
              const finalizeIfDone = () => {
                if (finalized || failed || pendingOps > 0) return;
                finalized = true;
                if (isWrite) {
                  if (maxPutBytes > 0) {
                    let totalBytes = 0;
                    for (const v of staged.values()) totalBytes += JSON.stringify(v).length;
                    if (totalBytes > maxPutBytes) {
                      const qErr = new Error("QuotaExceededError");
                      qErr.name = "QuotaExceededError";
                      tx.error = qErr;
                      failed = true;
                      if (tx.onerror) tx.onerror();
                      else if (tx.onabort) tx.onabort();
                      return;
                    }
                  }
                  map.clear();
                  for (const [k, v] of staged.entries()) map.set(k, v);
                  txLog.push(txRecord);
                }
                if (tx.oncomplete) tx.oncomplete();
              };
              const scheduleOp = (fn) => {
                pendingOps++;
                queueMicrotask(() => {
                  try {
                    if (!failed) fn();
                  } finally {
                    pendingOps--;
                    finalizeIfDone();
                  }
                });
              };
              tx.objectStore = () => ({
                get: (key) => {
                  const greq = { result: undefined, error: null, onsuccess: null, onerror: null };
                  scheduleOp(() => {
                    const src = staged || map;
                    const raw = src.get(key);
                    greq.result = raw !== undefined ? JSON.parse(JSON.stringify(raw)) : undefined;
                    if (greq.onsuccess) greq.onsuccess();
                  });
                  return greq;
                },
                getAllKeys: () => {
                  const kreq = { result: [], error: null, onsuccess: null, onerror: null };
                  scheduleOp(() => {
                    const src = staged || map;
                    kreq.result = Array.from(src.keys());
                    if (kreq.onsuccess) kreq.onsuccess();
                  });
                  return kreq;
                },
                put: (val, key) => {
                  const preq = { result: key, error: null, onsuccess: null, onerror: null };
                  scheduleOp(() => {
                    if (putError) {
                      failed = true;
                      preq.error = putError;
                      tx.error = putError;
                      if (preq.onerror) preq.onerror();
                      else if (tx.onerror) tx.onerror();
                      return;
                    }
                    const serialized = JSON.stringify(val);
                    const bytes = Buffer.byteLength(serialized, "utf8");
                    txRecord.puts.push({ key, bytes });
                    txRecord.totalPutBytes += bytes;
                    staged.set(key, JSON.parse(serialized));
                    if (preq.onsuccess) preq.onsuccess();
                  });
                  return preq;
                },
                delete: (key) => {
                  const dreq = { result: undefined, error: null, onsuccess: null, onerror: null };
                  scheduleOp(() => {
                    staged.delete(key);
                    txRecord.deletes.push(key);
                    if (dreq.onsuccess) dreq.onsuccess();
                  });
                  return dreq;
                },
              });
              return tx;
            },
          };
          req.result = db;
          if (!stores.has("transcripts") && req.onupgradeneeded) req.onupgradeneeded();
          if (req.onsuccess) req.onsuccess();
        };
        if (deferOpen) pendingOpenResolvers.push(complete);
        else queueMicrotask(complete);
        return req;
      },
    },
  };
  return api;
}

function readMockV3Tree(idb) {
  const map = idb.stores.get("transcripts");
  if (!map) return null;
  const manifest = map.get("active");
  if (!manifest || manifest.version !== 3) return manifest || null;
  const nodes = {};
  for (const id of manifest.nodeIds) {
    const rec = map.get("node:" + id);
    if (!rec) continue;
    const node = JSON.parse(JSON.stringify(rec));
    if (Array.isArray(node.images)) {
      node.images = node.images.map(({ blobId, ...meta }) => {
        const blob = blobId ? map.get("blob:" + blobId) : null;
        return Object.assign({}, meta, blob ? { dataUrl: blob.data } : {});
      });
    }
    if (Array.isArray(node.attachments)) {
      node.attachments = node.attachments.map(({ blobId, ...meta }) => {
        const blob = blobId ? map.get("blob:" + blobId) : null;
        return Object.assign({}, meta, blob ? { text: blob.data } : {});
      });
    }
    nodes[id] = node;
  }
  return { version: 2, nodes, rootIds: manifest.rootIds, activeLeafId: manifest.activeLeafId };
}

function createHarness(initialMsgs = [], opts = {}) {
  const byId = new Map();
  const makeEl = (id, tag = "div") => {
    const el = new MockElement(tag);
    el.id = id;
    byId.set(id, el);
    return el;
  };
  for (const id of [
    "chat", "log", "fields", "f-stop", "f-budget", "system", "tools-json", "tools-bar", "tools-status",
    "tools-format", "tools-clear", "tools-err", "composer-err",
    "schema-box", "schema-name", "schema-body", "schema-status", "schema-format",
    "resetdefaults", "greedy",
    "togglesettings", "main", "composer", "input", "attach-text", "text-file-input",
    "text-attach-notice", "text-attach-notice-text", "text-attach-notice-close",
    "text-attachments-bar", "text-attachments-list",
    "budget-bar", "budget-text", "budget-rem", "budget-fill", "budget-track",
    "attach", "file-input", "send", "hint-left",
    "attach-err", "attach-err-msg", "attach-err-close", "attach-tray", "tray-budget", "tray-tiles",
    "zoom-modal", "zoom-caption", "zoom-close", "zoom-img", "zoom-fallback",
    "newchat", "dot", "phase", "model", "ctx", "ctxmax", "lastspeed",
    "sidebar-tabs", "tab-btn-settings", "tab-btn-engine", "tab-settings", "tab-engine",
    "e-phase", "e-prefill", "e-decode", "e-ctx", "e-kv", "e-req", "e-vision", "e-spec", "e-storage",
    "e-hit-rate", "e-hit-prog", "e-hit-bar", "e-hits-misses", "e-evictions", "e-prefetch",
    "e-residency", "e-arena", "e-slots", "e-ssd-read", "e-io-stall",
    "e-spec-status", "e-spec-steps", "e-spec-drafts", "e-spec-acc",
    "e-pressure", "e-engram", "e-memory", "e-quant",
    "d-engram-cache", "d-engram-src", "d-engram-fetch", "d-q-rgu", "d-q-rd",
    "d-q-she", "d-dense", "d-ram", "d-comp",
    "storage-bar", "storage-text", "export-json", "storage-warn", "storage-warn-text",
    "warn-trim", "warn-export", "warn-dismiss", "sidebar-export-json",
    "sidebar-export-md", "sidebar-import-json", "import-json-input",
    "storage-import-notice", "storage-import-notice-text", "storage-import-notice-close",
    "storage-import-confirm", "storage-import-confirm-text",
    "storage-import-confirm-ok", "storage-import-confirm-cancel",
    "f-api-key", "api-key-err", "api-base", "api-curl", "seg-format",
    "f-temperature", "f-top_p", "f-top_k", "f-min_p", "f-presence_penalty",
    "f-frequency_penalty", "f-repetition_penalty", "f-repeat_last_n",
    "f-max_tokens", "f-seed",
  ]) {
    makeEl(id, id === "input" || id === "system" || id === "tools-json" || id === "schema-body" ? "textarea" : id === "composer" ? "form" : id === "zoom-modal" ? "dialog" : id === "zoom-close" || id.startsWith("tab-btn-") ? "button" : "div");
  }
  for (const el of byId.values()) el._ownerDocument = null;
  const tabSettingsBtn = byId.get("tab-btn-settings");
  tabSettingsBtn.setAttribute("role", "tab");
  tabSettingsBtn.dataset.tab = "settings";
  tabSettingsBtn.setAttribute("aria-selected", "true");
  tabSettingsBtn.setAttribute("tabindex", "0");
  const tabEngineBtn = byId.get("tab-btn-engine");
  tabEngineBtn.setAttribute("role", "tab");
  tabEngineBtn.dataset.tab = "engine";
  tabEngineBtn.setAttribute("aria-selected", "false");
  tabEngineBtn.setAttribute("tabindex", "-1");
  byId.get("sidebar-tabs").append(tabSettingsBtn, tabEngineBtn);
  byId.get("tab-engine").hidden = true;
  byId.get("storage-bar").hidden = true;
  byId.get("storage-bar").appendChild(byId.get("export-json"));
  byId.get("storage-warn").hidden = true;
  byId.get("storage-warn").append(byId.get("storage-warn-text"), byId.get("warn-trim"), byId.get("warn-export"), byId.get("warn-dismiss"));
  byId.get("storage-import-notice").hidden = true;
  byId.get("storage-import-notice").append(byId.get("storage-import-notice-text"), byId.get("storage-import-notice-close"));
  byId.get("storage-import-confirm").hidden = true;
  byId.get("storage-import-confirm").append(byId.get("storage-import-confirm-text"), byId.get("storage-import-confirm-ok"), byId.get("storage-import-confirm-cancel"));
  byId.get("tab-engine").append(byId.get("sidebar-import-json"), byId.get("storage-import-notice"), byId.get("storage-import-confirm"));
  byId.get("api-key-err").hidden = true;
  for (const id of ["api-base", "api-curl"]) {
    byId.get(id).appendChild(new MockElement("code"));
  }
  const segFormatBtns = ["text", "json_object", "json_schema"].map((v) => {
    const b = new MockElement("button");
    b.dataset.v = v;
    return b;
  });
  byId.get("seg-format").append(...segFormatBtns);

  const storage = new Map();
  if (Array.isArray(initialMsgs) ? initialMsgs.length : initialMsgs) {
    storage.set("macseek.chat", JSON.stringify(initialMsgs));
  }
  if (opts.prefs !== undefined) {
    storage.set("macseek.prefs", typeof opts.prefs === "string" ? opts.prefs : JSON.stringify(opts.prefs));
  }

  const rafQueue = [];
  let nextRafId = 1;
  let nowMs = 0;
  const timers = new Map();
  let nextTimerId = 1;
  let intervalCalls = 0;
  const docListeners = new Map();

  const skipLink = new MockElement("a");
  skipLink.className = "skip-link";
  skipLink.setAttribute("href", "#input");

  const document = {
    hidden: Boolean(opts.hidden),
    get visibilityState() { return this.hidden ? "hidden" : "visible"; },
    set visibilityState(v) { this.hidden = (v === "hidden"); },
    documentElement: new MockElement("html"),
    body: new MockElement("body"),
    activeElement: null,
    execCommand: () => false,
    createElement: (tag) => {
      const el = new MockElement(tag);
      el._ownerDocument = document;
      return el;
    },
    createTextNode: (data) => new MockText(data),
    createDocumentFragment: () => new MockFragment(),
    querySelector: (sel) => {
      if (sel === ".skip-link") return skipLink;
      if (sel.startsWith("#")) {
        const parts = sel.trim().split(/\s+/);
        let cur = byId.get(parts[0].slice(1)) || null;
        for (let i = 1; i < parts.length && cur; i++) cur = cur.querySelector(parts[i]);
        return cur;
      }
      return null;
    },
    querySelectorAll: (sel) => {
      if (sel === "#sidebar-tabs button[role='tab']" || sel === "#sidebar-tabs button") {
        return [byId.get("tab-btn-settings"), byId.get("tab-btn-engine")];
      }
      if (sel === "#seg-format button") {
        return segFormatBtns;
      }
      if (sel === "button.api") {
        return [byId.get("api-base"), byId.get("api-curl")];
      }
      return [];
    },
    addEventListener: (type, fn) => {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchEvent: (ev) => {
      for (const fn of docListeners.get(ev.type) || []) fn(ev);
    },
  };

  document.body._ownerDocument = document;
  skipLink._ownerDocument = document;
  document.activeElement = document.body;
  for (const el of byId.values()) el._ownerDocument = document;
  byId.get("zoom-modal").append(byId.get("zoom-close"), byId.get("zoom-img"), byId.get("zoom-fallback"));
  byId.get("zoom-fallback").hidden = true;

  let fetchImpl = opts.fetch || (async () => ({
    ok: true,
    json: async () => ({
      phase: "idle", model: "test", context_used: 0, context_max: 4096, requests: 0, last: {},
    }),
  }));

  const copied = [];
  const downloads = [];
  const blobUrls = new Map();
  let nextBlobId = 1;
  let clipboardImpl = async (t) => copied.push(t);
  const origCreateEl = document.createElement;
  document.createElement = (tag) => {
    const el = origCreateEl(tag);
    if (String(tag).toLowerCase() === "a") {
      const origClick = el.click.bind(el);
      el.click = () => {
        if (el.download && el.href && blobUrls.has(el.href)) {
          downloads.push({ download: el.download, blob: blobUrls.get(el.href) });
        }
        origClick();
      };
    }
    return el;
  };
  const context = vm.createContext({
    document,
    location: { origin: "http://127.0.0.1:8080" },
    innerHeight: opts.innerHeight ?? 900,
    Blob,
    URL: opts.URL || {
      createObjectURL: (blob) => {
        const u = `blob:mock/${nextBlobId++}`;
        blobUrls.set(u, blob);
        return u;
      },
      revokeObjectURL: (u) => { blobUrls.delete(u); },
    },
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: (k) => storage.delete(k),
    },
    indexedDB: opts.indexedDB,
    navigator: {
      clipboard: { writeText: (t) => clipboardImpl(t) },
    },
    matchMedia: opts.matchMedia || ((q) => ({ matches: Boolean(opts.mobile && String(q).includes("max-width: 860px")), addEventListener: () => {} })),
    requestAnimationFrame: (cb) => {
      const id = nextRafId++;
      rafQueue.push({ id, cb, cancelled: false });
      return id;
    },
    cancelAnimationFrame: (id) => {
      const entry = rafQueue.find((r) => r.id === id);
      if (entry) entry.cancelled = true;
    },
    setInterval: () => {
      intervalCalls++;
      return 1;
    },
    clearInterval: () => {},
    setTimeout: (fn, ms = 0) => {
      const id = nextTimerId++;
      const delay = Math.max(0, Number(ms) || 0);
      timers.set(id, { id, fn, ms: delay, fireAt: nowMs + delay });
      return id;
    },
    clearTimeout: (id) => {
      timers.delete(id);
    },
    performance,
    atob,
    AbortController,
    TextDecoder,
    TextEncoder: "TextEncoder" in opts ? opts.TextEncoder : TextEncoder,
    Blob: opts.Blob || Blob,
    FileReader: opts.FileReader || class MockFileReader {
      readAsDataURL(file) {
        this.result = (file && file.dataUrl) || `data:${(file && file.type) || "application/octet-stream"};base64,AA==`;
        queueMicrotask(() => { if (this.onload) this.onload(); });
      }
    },
    Image: opts.Image || class MockImage {
      set src(url) {
        this._src = url;
        this.naturalWidth = 64;
        this.naturalHeight = 64;
        queueMicrotask(() => {
          if (String(url).startsWith("data:image/")) {
            if (this.onload) this.onload();
          } else if (this.onerror) {
            this.onerror(new Error("invalid image"));
          }
        });
      }
      get src() { return this._src || ""; }
    },
    fetch: (...args) => fetchImpl(...args),
    console,
  });

  const html = fs.readFileSync(HTML_PATH, "utf8");
  const script = extractScript(html);
  // Expose internal state helpers for testing without modifying web/index.html.
  const instrumented = `${script}\n;const __initPropsInFlight = propsInFlight; globalThis.__test = { getMsgs: () => getActivePath(), setMsgs: (m) => { tree = loadTree(m).tree; }, getTree: () => tree, addNode, loadTree, sanitizeMeta, sanitizeNodeData, buildCleanTreeData, serializeTree, invalidateNodeBytes, stripAttachmentTextFromTreeData, deleteSubtree, markPathToRoot, buildBody, updateCurl, scheduleCurlUpdate, isCurlVisible, getCurlDirty: () => curlDirty, getCurlTimer: () => curlTimer, setSettingsOpen, findInlineEditor, getStaged: () => staged, setStaged: (s) => { staged = s; }, getAttachments: () => attachments, setServerProps: (p) => { serverProps = p; }, getServerProps: () => serverProps, getLastStatsModel: () => lastStatsModel, getContextMax: () => contextMax, getServerReachability: () => serverReachability, currentModel, isVisionLoaded, clearInitProps: () => { if (propsInFlight === __initPropsInFlight) { propsInFlight = null; propsSeq++; } }, applyVisionProps, getBudgetState: () => budgetState, computeDraftKey, addTextFiles, addImageFiles, parseHeicDims, isImageFile, resolveAllowedImageMime, normalizeImageDataUrl, validateStagedForSend, scheduleBudget, runBudget, renderBudget, autosize, renderToolsStatus, updateSchemaUI, toolCallsHtml, isOverflow, serializeUserMessage, getVisionEnabled: () => visionEnabled, getVisionLimits: () => visionLimits, getStorageState: () => storageState, getPersistQueue: () => persistQueue, save, prefs, renderFields, getBusy: () => busy, setBusy, findNextUserTurnIndex, trimOldestTurn, toolDrafts, md, esc, metaHtml, errHtml, render, renderSoon, renderTray, renderTelemetryStats, openZoom, closeZoom, setSidebarTab, loadProps, refreshStats, safeImageUrl, safeImageFor, SAFE_IMAGE_DATA_URL_RE, patchActiveMessage, finalizeActiveMessage, appendMessage, generate, apiFetch, restoreFocus, clearTextNotice, setAttachError, renderStorageBar, enterStorageFallback, exportTranscript, exportMarkdown, formatTranscriptMarkdown, parseAndValidateImportedTree, importTranscriptFile };`;
  vm.runInContext(instrumented, context);

  return {
    log: byId.get("log"),
    byId,
    document,
    vmJSON: vm.runInContext("JSON", context),
    copied,
    downloads,
    setClipboard: (fn) => { clipboardImpl = fn; },
    storage,
    api: context.__test,
    setFetch: (fn) => {
      fetchImpl = fn;
      context.__test.clearInitProps();
    },
    flushRaf: () => {
      const batch = rafQueue.splice(0);
      for (const item of batch) {
        if (!item.cancelled) item.cb();
      }
    },
    flushTimers: () => {
      const entries = [...timers.entries()];
      timers.clear();
      for (const [, t] of entries) t.fn();
    },
    advanceTimersBy: async (deltaMs) => {
      const target = nowMs + deltaMs;
      while (true) {
        let next = null;
        for (const t of timers.values()) {
          if (t.fireAt <= target && (!next || t.fireAt < next.fireAt || (t.fireAt === next.fireAt && t.id < next.id))) {
            next = t;
          }
        }
        if (!next) break;
        nowMs = next.fireAt;
        timers.delete(next.id);
        next.fn();
        await new Promise((r) => setImmediate(r));
      }
      nowMs = target;
    },
    getTimers: () => [...timers.values()].map(({ id, ms, fireAt }) => ({ id, ms, fireAt })),
    getIntervalCount: () => intervalCalls,
    setHidden: (hidden) => {
      document.hidden = Boolean(hidden);
      document.dispatchEvent({ type: "visibilitychange" });
    },
    pendingTimerCount: () => timers.size,
    pendingRafCount: () => rafQueue.filter((r) => !r.cancelled).length,
  };
}

function makeSseResponse(chunks) {
  const enc = new TextEncoder();
  let idx = 0;
  return {
    ok: true,
    body: {
      getReader() {
        return {
          async read() {
            if (idx >= chunks.length) return { value: undefined, done: true };
            return { value: enc.encode(chunks[idx++]), done: false };
          },
        };
      },
    },
  };
}

test("streaming frames mutate only the active .msg node and never replace #log.innerHTML", async () => {
  const history = [];
  for (let i = 0; i < 10; i++) {
    history.push({ role: "user", content: `Prompt ${i}` });
    history.push({ role: "assistant", content: `Answer **${i}**`, reasoning: `Thought ${i}` });
  }
  const h = createHarness(history);
  const initialNodes = [...h.log.children];
  assert.equal(initialNodes.length, 20);
  const initialLogInnerHTMLWrites = h.log.innerHTMLWrites;

  // Submit a new prompt and stream reasoning + content deltas.
  const sseChunks = [
    `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Step 1: " } }] })}\n\n`,
    `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "analyze." } }] })}\n\n`,
    `data: ${JSON.stringify({ choices: [{ delta: { content: "Hello " } }] })}\n\n`,
    `data: ${JSON.stringify({ choices: [{ delta: { content: "**world**" } }] })}\n\n`,
    `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }], timings: { prompt_n: 50, cache_n: 40, prompt_per_second: 120.5, predicted_n: 4, predicted_per_second: 32.1 } })}\n\n`,
    `data: [DONE]\n\n`,
  ];

  // Controlled reader so we can flush rAF between chunks.
  const enc = new TextEncoder();
  let step = 0;
  let releaseNext = null;
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return {
        ok: true,
        body: {
          getReader() {
            return {
              read() {
                return new Promise((resolve) => {
                  releaseNext = () => {
                    if (step >= sseChunks.length) resolve({ value: undefined, done: true });
                    else resolve({ value: enc.encode(sseChunks[step++]), done: false });
                  };
                });
              },
            };
          },
        },
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  h.byId.get("input").value = "New question";
  h.byId.get("composer").requestSubmit();

  // User + live assistant placeholder appended without touching historical nodes.
  assert.equal(h.log.children.length, 22);
  const userNode = h.log.children[20];
  const activeNode = h.log.children[21];
  for (let i = 0; i < 20; i++) {
    assert.strictEqual(h.log.children[i], initialNodes[i], `Historical node ${i} must keep object identity`);
  }
  assert.equal(h.log.innerHTMLWrites, initialLogInnerHTMLWrites, "#log.innerHTML must NOT be written on append");

  // Stream each chunk and flush rAF.
  for (let c = 0; c <= sseChunks.length; c++) {
    await new Promise((r) => setImmediate(r));
    if (releaseNext) {
      const fn = releaseNext;
      releaseNext = null;
      fn();
    }
    await new Promise((r) => setImmediate(r));
    h.flushRaf();
    assert.equal(h.log.innerHTMLWrites, initialLogInnerHTMLWrites, "#log.innerHTML must NOT be written during streaming");
    assert.strictEqual(h.log.children[20], userNode, "Appended user node must keep identity");
    assert.strictEqual(h.log.children[21], activeNode, "Active assistant node must keep identity");
    for (let i = 0; i < 20; i++) {
      assert.strictEqual(h.log.children[i], initialNodes[i], `Historical node ${i} must keep identity on frame ${c}`);
    }
  }

  // Finalized active message has reasoning, content, meta, tools, and no cursor.
  const think = activeNode.querySelector("details");
  assert.ok(think, "Active node should have <details class='think'>");
  assert.equal(think.open, false, "Untouched thinking panel should auto-collapse on first content token");
  assert.equal(think.querySelector(".tbody").textContent, "Step 1: analyze.");
  assert.equal(think.querySelector("summary").textContent, "THINKING · 16 CH");
  assert.equal(activeNode.querySelector(".slot-content").innerHTML, "<p>Hello <b>world</b></p>");
  assert.equal(activeNode.querySelector(".slot-cursor").innerHTML, "");
  assert.ok(activeNode.querySelector(".slot-meta").innerHTML.includes("PROMPT <b>50</b> (40 CACHED)"));
  assert.ok(activeNode.querySelector(".slot-tools").innerHTML.includes('data-act="copy" data-i="21"'));
});

test("manual user toggle on <details class='think'> prevents auto-collapse on first content token", () => {
  const h = createHarness();
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "" });
  h.api.appendMessage(a, 0, true);

  // First reasoning delta opens panel by default.
  a.reasoning += "Initial thought";
  h.api.patchActiveMessage();
  const activeNode = h.log.children[0];
  const details = activeNode.querySelector("details");
  assert.ok(details);
  assert.equal(details.open, true);
  const tbodyTextNode = details.querySelector(".tbody").firstChild;

  // User manually closes then re-opens the panel before content arrives.
  details.open = false;
  details.dispatchEvent({ type: "toggle" });
  details.open = true;
  details.dispatchEvent({ type: "toggle" });

  // More reasoning appends via appendData without recreating <details> or Text node.
  a.reasoning += " continued";
  h.api.patchActiveMessage();
  assert.strictEqual(activeNode.querySelector("details"), details);
  assert.strictEqual(details.querySelector(".tbody").firstChild, tbodyTextNode);
  assert.equal(tbodyTextNode.textContent, "Initial thought continued");
  assert.equal(details.querySelector("summary").textContent, "THINKING · 25 CH");

  // First content token arrives: panel must stay open because user manually toggled it.
  a.content += "Final answer";
  h.api.patchActiveMessage();
  assert.equal(details.open, true, "Manually toggled thinking panel must stay open when content arrives");

  // Finalization also respects manual toggle.
  h.api.finalizeActiveMessage();
  assert.equal(details.open, true, "Manually toggled thinking panel must stay open after finalization");
});

test("prefill progress updates label and bar in place and clears on first token", () => {
  const h = createHarness();
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "" });
  h.api.appendMessage(a, 0, true);
  const activeNode = h.log.children[0];

  a.progress = "512 / 2,048";
  a.progressPct = 25;
  h.api.patchActiveMessage();
  const bar = activeNode.querySelector(".progress").firstChild;
  const label = activeNode.querySelector(".slot-progress").querySelector("b");
  assert.equal(label.textContent, "512 / 2,048");
  assert.equal(bar.style.width, "25%");

  // Second poll updates the same DOM elements in place.
  a.progress = "1,536 / 2,048";
  a.progressPct = 75;
  h.api.patchActiveMessage();
  assert.strictEqual(activeNode.querySelector(".progress").firstChild, bar);
  assert.strictEqual(activeNode.querySelector(".slot-progress").querySelector("b"), label);
  assert.equal(label.textContent, "1,536 / 2,048");
  assert.equal(bar.style.width, "75%");

  // First token clears progress.
  delete a.progress;
  delete a.progressPct;
  a.content = "Hi";
  h.api.patchActiveMessage();
  assert.equal(activeNode.querySelector(".slot-progress").innerHTML, "");
});

test("transcript actions (copy, inline edit, subtree del, #newchat, Alt+Shift+N) keep data-i and .who .n aligned", async () => {
  const h = createHarness([
    { role: "user", content: "First" },
    { role: "assistant", content: "Second" },
    { role: "user", content: "Third" },
    { role: "assistant", content: "Fourth" },
  ]);

  // COPY
  const copyBtn = { dataset: { act: "copy", i: "1" }, textContent: "COPY", closest: () => copyBtn };
  h.log.dispatchEvent({ type: "click", target: copyBtn });
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(h.copied, ["Second"]);

  // Inline EDIT on user index 2 does not overwrite #input draft
  h.byId.get("input").value = "Keep draft";
  const thirdId = h.log.children[2].dataset.id;
  const editBtn = { dataset: { act: "edit", id: thirdId, i: "2" }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  assert.equal(h.byId.get("input").value, "Keep draft");
  const inlineTa = h.api.findInlineEditor(thirdId);
  assert.ok(inlineTa, "Expected inline editor textarea");
  inlineTa.value = "Third edited";
  const saveEditBtn = { dataset: { act: "save-edit", id: thirdId }, closest: () => saveEditBtn };
  h.log.dispatchEvent({ type: "click", target: saveEditBtn });
  assert.equal(h.log.children.length, 3);
  assert.equal(h.api.getMsgs()[2].content, "Third edited");

  // DEL index 1 deletes subtree rooted at index 1, leaving only node 0
  const delBtn = { dataset: { act: "del", id: h.log.children[1].dataset.id, i: "1" }, closest: () => delBtn };
  h.log.dispatchEvent({ type: "click", target: delBtn });
  assert.equal(h.log.children.length, 1);
  assert.deepEqual(h.log.children.map((n) => n.dataset.i), ["0"]);
  assert.deepEqual(h.log.children.map((n) => n.querySelector(".who").innerHTML), [
    '<span class="n">01</span><span>USER</span>',
  ]);

  // Alt+Shift+N -> first press arms #newchat two-step confirmation, second press clears and renders .empty
  // #input is focused by default and throughout chatting, so the shortcut must still work from #input.
  h.byId.get("input").focus();
  h.document.dispatchEvent({ type: "keydown", altKey: true, shiftKey: true, key: "N", code: "KeyN", preventDefault() {} });
  assert.equal(h.byId.get("newchat").dataset.confirm, "true");
  assert.equal(h.api.getMsgs().length, 1);
  h.document.dispatchEvent({ type: "keydown", altKey: true, shiftKey: true, key: "N", code: "KeyN", preventDefault() {} });
  assert.equal(h.api.getMsgs().length, 0);
  assert.ok(h.log.innerHTML.includes('class="empty"'));
});

test("regen and Escape abort keep DOM aligned and finalize active message", async () => {
  const h = createHarness([
    { role: "user", content: "Question 1" },
    { role: "assistant", content: "Old answer" },
  ]);

  let abortSignal = null;
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      abortSignal = opts.signal;
      return new Promise((_, reject) => {
        abortSignal.addEventListener("abort", () => {
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        });
      });
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  // Trigger REGEN on index 1
  const regenBtn = { dataset: { act: "regen", i: "1" }, closest: () => regenBtn };
  h.log.dispatchEvent({ type: "click", target: regenBtn });
  assert.equal(h.api.getBusy(), true);
  assert.equal(h.log.children.length, 2);
  assert.equal(h.log.children[0].dataset.i, "0");
  assert.equal(h.log.children[1].dataset.i, "1");
  assert.ok(h.log.children[1].querySelector(".slot-cursor").innerHTML.includes('class="cursor"'));

  // Press Escape to abort
  h.document.dispatchEvent({ type: "keydown", key: "Escape" });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(h.api.getBusy(), false);
  assert.equal(h.log.children[1].querySelector(".slot-cursor").innerHTML, "");
  assert.ok(h.log.children[1].querySelector(".slot-meta").innerHTML.includes("FINISH <b>STOPPED</b>"));
  assert.ok(h.log.children[1].querySelector(".slot-tools").innerHTML.includes('data-act="regen" data-i="1"'));
});

test("completed message HTML matches baseline msgHtml across all Markdown and metadata elements", () => {
  const richContent = [
    "# Heading One",
    "## Heading Two",
    "Paragraph with `inline` and **bold** and *italic* and [link](https://example.com).",
    "",
    "- bullet one",
    "- bullet two",
    "",
    "1. ordered one",
    "2. ordered two",
    "",
    "> quoted line",
    "",
    "| Col A | Col B |",
    "| --- | --- |",
    "| 1 | 2 |",
    "",
    "```js",
    "const x = a < b && c > d;",
    "```",
    "",
    "---",
  ].join("\n");

  const msgs = [
    { role: "user", content: "Hello <world>\nLine 2" },
    {
      role: "assistant",
      reasoning: "Check <tags> & quotes",
      content: richContent,
      error: "timeout <500>",
      meta: {
        ttft: 1230,
        finish: "length",
        t: { prompt_n: 100, cache_n: 20, prompt_per_second: 500.2, predicted_n: 42, predicted_per_second: 18.75 },
      },
    },
  ];
  const h = createHarness(msgs);

  // User message
  const uNode = h.log.children[0];
  const uId = uNode.dataset.id;
  assert.equal(uNode.tagName, "ARTICLE");
  assert.equal(uNode.className, "msg user");
  assert.equal(uNode.dataset.i, "0");
  assert.equal(uNode.getAttribute("aria-label"), "User message 1");
  assert.equal(
    uNode.querySelector(".body").innerHTML,
    `<p>Hello &lt;world&gt;<br>Line 2</p><div class="tools"><div class="tool-group"><button type="button" data-act="copy" data-i="0" data-id="${uId}" aria-label="Copy user message 1">COPY</button><button type="button" data-act="edit" data-i="0" data-id="${uId}" aria-label="Edit user message 1">EDIT</button><button type="button" data-act="del" data-i="0" data-id="${uId}" aria-label="Delete user message 1">DELETE</button></div></div>`
  );

  // Assistant message slots match baseline md(), esc(), metaHtml(), and tools output.
  const aNode = h.log.children[1];
  const aId = aNode.dataset.id;
  assert.equal(aNode.tagName, "ARTICLE");
  assert.equal(aNode.className, "msg assistant");
  assert.equal(aNode.dataset.i, "1");
  assert.equal(aNode.getAttribute("aria-label"), "Model message 2");
  assert.equal(aNode.querySelector(".slot-think").querySelector("summary").textContent, "THINKING · 21 CH");
  assert.equal(aNode.querySelector(".slot-think").querySelector(".tbody").textContent, "Check <tags> & quotes");
  assert.equal(aNode.querySelector(".slot-content").innerHTML, h.api.md(richContent));
  assert.equal(
    aNode.querySelector(".slot-err").innerHTML,
    '<div class="err" role="alert"><div class="err-msg">ERROR · timeout &lt;500&gt;</div><div class="err-acts"><button type="button" class="primary" data-act="continue" data-i="1">CONTINUE</button><button type="button" data-act="retry" data-i="1">RETRY AS BRANCH</button><button type="button" data-act="dismiss" data-i="1">DISMISS</button></div></div>'
  );
  assert.equal(aNode.querySelector(".slot-cursor").innerHTML, "");
  assert.equal(aNode.querySelector(".slot-meta").innerHTML, h.api.metaHtml(msgs[1].meta));
  assert.equal(
    aNode.querySelector(".slot-tools").innerHTML,
    `<div class="tools"><div class="tool-group"><button type="button" class="primary" data-act="continue" data-i="1" data-id="${aId}" aria-label="Continue model message 2">CONTINUE</button><button type="button" data-act="copy" data-i="1" data-id="${aId}" aria-label="Copy model message 2">COPY</button><button type="button" data-act="edit" data-i="1" data-id="${aId}" aria-label="Edit model message 2">EDIT</button><button type="button" data-act="regen" data-i="1" data-id="${aId}" aria-label="Regenerate model message 2">REGEN</button><button type="button" data-act="del" data-i="1" data-id="${aId}" aria-label="Delete model message 2">DELETE</button></div></div>`
  );
});

test("streamed tool_calls patch .slot-tool-calls and #newchat clears toolDrafts", () => {
  const h = createHarness();
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "Plan tool" });
  h.api.appendMessage(a, 0, true);
  const activeNode = h.log.children[0];

  a.tool_calls = [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"SF"}' } }];
  h.api.patchActiveMessage();
  assert.equal(activeNode.querySelector("details").open, false, "Thinking panel should auto-collapse on tool_calls");
  assert.ok(activeNode.querySelector(".slot-tool-calls").innerHTML.includes("TOOL CALL · get_weather"));
  assert.ok(!activeNode.querySelector(".slot-tool-calls").innerHTML.includes("tc-form"), "Live card omits result form");

  h.api.finalizeActiveMessage();
  assert.ok(activeNode.querySelector(".slot-tool-calls").innerHTML.includes("tc-form"), "Finalized card renders result form");

  // Populate draft and clear chat via two-step #newchat
  h.api.toolDrafts[`${a.id}:call_1`] = '{"temp":72}';
  h.byId.get("newchat").click();
  assert.equal(h.api.toolDrafts[`${a.id}:call_1`], '{"temp":72}');
  h.byId.get("newchat").click();
  assert.equal(Object.keys(h.api.toolDrafts).length, 0);
});

test("API key input sends Bearer auth header across /props, /v1/stats, /v1/models, and /v1/chat/completions and handles 401", async () => {
  const h = createHarness();
  const seen = [];

  // 401 before key is set -> shows AUTH REQUIRED rather than OFFLINE.
  h.setFetch(async (url, opts) => {
    seen.push({ url: String(url), auth: opts?.headers?.Authorization || null });
    return { ok: false, status: 401, text: async () => "unauthorized", json: async () => ({}) };
  });
  await h.api.loadProps();
  await h.api.refreshStats();
  assert.equal(h.byId.get("phase").textContent, "AUTH REQUIRED");
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes("Authorization: Bearer $MACSEEK_API_KEY"));

  // Set API key in Settings and verify Bearer header is sent on all API routes.
  seen.length = 0;
  const keyInput = h.byId.get("f-api-key");
  keyInput.value = "my-secret-token";
  keyInput.dispatchEvent({ type: "input", target: keyInput });

  h.setFetch(async (url, opts) => {
    seen.push({ url: String(url), auth: opts?.headers?.Authorization || null });
    if (String(url).endsWith("/props")) {
      return { ok: true, status: 200, json: async () => ({ model: "deepseek-v4.1-flash", n_ctx: 4096 }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ phase: "idle", model: "deepseek-v4.1-flash", context_used: 0, context_max: 4096, requests: 1, last: {} }),
    };
  });

  await h.api.loadProps();
  await h.api.refreshStats();
  await h.api.apiFetch("/v1/models");
  h.byId.get("input").value = "hello";
  h.byId.get("composer").requestSubmit();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(h.byId.get("phase").textContent, "IDLE");
  for (const path of ["/props", "/v1/stats", "/v1/models", "/v1/chat/completions"]) {
    const match = seen.find((s) => s.url.endsWith(path));
    assert.ok(match, `Expected fetch to ${path}`);
    assert.equal(match.auth, "Bearer my-secret-token", `Expected Bearer auth on ${path}`);
  }
});

test("memory pressure banner trusts backend pressure flag and formats pressure_reasons with adaptive binary units", async () => {
  const h = createHarness();
  const MIB = 1048576;
  const GIB = 1073741824;
  const alertEl = h.byId.get("e-pressure");

  const setStats = (memory) => {
    h.setFetch(async () => ({
      ok: true,
      json: async () => ({
        phase: "decode",
        decode_tok_s: 12.5,
        model: "deepseek-v4.1-flash",
        context_used: 512,
        context_max: 200000,
        requests: 2,
        last: {},
        memory: {
          total: 64 * GIB,
          available: 14 * GIB,
          wired: 40 * GIB,
          compressed: 2 * GIB,
          swap_used: 2 * GIB,
          swap_total: 4 * GIB,
          self_footprint: 44 * GIB,
          ...memory,
        },
      }),
    }));
  };

  // Pre-existing OS swap (swap_used > 0, swap_delta == 0, pressure == false) must NOT trigger banner.
  setStats({ pressure: false, pressure_reasons: [], swap_delta: 0, compressed_delta: 0 });
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, true, "Pre-existing OS swap with swap_delta=0 must not trigger MEMORY PRESSURE");

  // Sub-threshold swap growth (4 MiB, pressure == false) must NOT trigger banner.
  setStats({ pressure: false, pressure_reasons: [], swap_delta: 4 * MIB, compressed_delta: 0 });
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, true, "Sub-threshold swap growth with pressure=false must hide #e-pressure");

  // Swap-only pressure formats swap delta with adaptive binary units.
  setStats({
    swap_used: 2.25 * GIB,
    pressure: true,
    pressure_reasons: ["swap"],
    swap_delta: 256 * MIB,
    compressed_delta: 0,
  });
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, false, "Swap pressure must display MEMORY PRESSURE banner");
  assert.equal(alertEl.textContent, "MEMORY PRESSURE · SWAP +256.0 MIB");

  // Compressed-only pressure with 2 MiB swap noise displays compressed growth and never blames swap or shows +0.00 GIB.
  setStats({
    compressed: 3.5 * GIB,
    pressure: true,
    pressure_reasons: ["compressed"],
    swap_delta: 2 * MIB,
    compressed_delta: 1.5 * GIB,
  });
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, false, "Compressed pressure must display MEMORY PRESSURE banner");
  assert.equal(alertEl.textContent, "MEMORY PRESSURE · COMP +1.50 GIB");
  assert.ok(!alertEl.textContent.includes("SWAP"), "Sub-threshold swap noise must not be blamed");
  assert.ok(!alertEl.textContent.includes("+0.00 GIB"), "Banner must never display +0.00 GIB");

  // Combined swap + compressed pressure formats both in deterministic order (swap, compressed) joined by middle dot.
  setStats({
    pressure: true,
    pressure_reasons: ["compressed", "swap"],
    swap_delta: 256 * MIB,
    compressed_delta: 1.5 * GIB,
  });
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, false, "Combined pressure must display MEMORY PRESSURE banner");
  assert.equal(alertEl.textContent, "MEMORY PRESSURE · SWAP +256.0 MIB · COMP +1.50 GIB");

  // Model-only pressure displays plain MEMORY PRESSURE without fabricated or zero-rounded delta values.
  setStats({
    pressure: true,
    pressure_reasons: ["model"],
    swap_delta: 2 * MIB,
    compressed_delta: 64 * MIB,
  });
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, false, "Model-only pressure must display MEMORY PRESSURE banner");
  assert.equal(alertEl.textContent, "MEMORY PRESSURE");

  // Legacy server payload omitting pressure_reasons while pressure=true falls back safely to MEMORY PRESSURE.
  setStats({
    pressure: true,
    swap_delta: 2 * MIB,
    compressed_delta: 0,
  });
  await h.api.refreshStats();
  assert.equal(alertEl.hidden, false, "Legacy payload with pressure=true must display MEMORY PRESSURE banner");
  assert.equal(alertEl.textContent, "MEMORY PRESSURE");
});

test("loadProps renders both BackendCapabilities and Engram/quant telemetry", async () => {
  const h = createHarness();
  h.setFetch(async () => ({
    ok: true,
    json: async () => ({
      model: "deepseek-v4.1-flash",
      n_ctx: 200000,
      default_max_tokens: 4096,
      modalities: { vision: true },
      vision_loaded: true,
      vision_limits: { max_images_per_request: 4 },
      speculation: { enabled: true, spec_k: 4 },
      quant_profile: {
        routed_gate_up: ["IQ1_S", "IQ2_XXS"],
        routed_down: ["IQ2_S"],
        shared: ["Q6_K"],
        token_embd: "Q6_K",
        engram: "IQ4_NL",
      },
      engram: {
        external: true,
        filename: "engram.gguf",
        type: "IQ4_NL",
        cache_bytes: 512 * 1048576,
        mode: "exact",
        threads: 16,
      },
      dense_weights: {
        bytes: 6 * 1073741824,
        locked: true,
        token_embd_resident: false,
      },
    }),
  }));
  await h.api.loadProps();
  assert.equal(h.byId.get("e-vision").textContent, "ON · MAX 4 IMG");
  assert.equal(h.byId.get("e-spec").textContent, "ON · K=4");
  assert.equal(h.byId.get("e-quant").textContent, "IQ1_S+ / IQ4_NL · EXT");
  assert.equal(h.byId.get("d-engram-cache").textContent, "512 MIB · EXACT · 16T");
  assert.equal(h.byId.get("d-dense").textContent, "6.00 GIB · WIRED (MLOCK)");
});

test("sidebar tabs support roving-tabindex ArrowLeft/ArrowRight/Home/End navigation", () => {
  const h = createHarness();
  const tabList = h.byId.get("sidebar-tabs");
  const settingsBtn = h.byId.get("tab-btn-settings");
  const engineBtn = h.byId.get("tab-btn-engine");
  const settingsPanel = h.byId.get("tab-settings");
  const enginePanel = h.byId.get("tab-engine");
  const focused = [];
  settingsBtn.focus = () => focused.push("settings");
  engineBtn.focus = () => focused.push("engine");

  assert.equal(settingsBtn.getAttribute("aria-selected"), "true");
  assert.equal(settingsBtn.getAttribute("tabindex"), "0");
  assert.equal(engineBtn.getAttribute("aria-selected"), "false");
  assert.equal(engineBtn.getAttribute("tabindex"), "-1");
  assert.equal(settingsPanel.hidden, false);
  assert.equal(enginePanel.hidden, true);

  tabList.dispatchEvent({ type: "keydown", key: "ArrowRight", target: settingsBtn, preventDefault() {} });
  assert.equal(engineBtn.getAttribute("aria-selected"), "true");
  assert.equal(engineBtn.getAttribute("tabindex"), "0");
  assert.equal(settingsBtn.getAttribute("aria-selected"), "false");
  assert.equal(settingsBtn.getAttribute("tabindex"), "-1");
  assert.equal(settingsPanel.hidden, true);
  assert.equal(enginePanel.hidden, false);

  tabList.dispatchEvent({ type: "keydown", key: "ArrowLeft", target: engineBtn, preventDefault() {} });
  assert.equal(settingsBtn.getAttribute("aria-selected"), "true");
  assert.equal(settingsBtn.getAttribute("tabindex"), "0");

  tabList.dispatchEvent({ type: "keydown", key: "End", target: settingsBtn, preventDefault() {} });
  assert.equal(engineBtn.getAttribute("aria-selected"), "true");

  tabList.dispatchEvent({ type: "keydown", key: "Home", target: engineBtn, preventDefault() {} });
  assert.equal(settingsBtn.getAttribute("aria-selected"), "true");
  assert.deepEqual(focused, ["engine", "settings", "engine", "settings"]);
});

test("refreshStats renders live telemetry and handles empty EchoBackend payload cleanly", async () => {
  const h = createHarness();
  h.setFetch(async () => ({
    ok: true,
    json: async () => ({
      model: "deepseek-v4.1-flash",
      phase: "decode",
      generated: 42,
      decode_tok_s: 14.25,
      context_used: 1200,
      context_max: 204800,
      requests: 3,
      last: { prompt_n: 1000, cache_n: 800, prompt_ms: 500, predicted_n: 42, predicted_ms: 2947 },
      cache: { hits: 90, misses: 10, hit_rate: 0.9, evictions: 4, prefetch_issued: 20, prefetch_used: 15 },
      arena: { bytes: 32 * 1073741824, slots: 1000, pinned: 250, resident: true },
      io: { bytes_read: 512 * 1048576, stream_bytes: 0, stall_ms: 12.4 },
      spec: { enabled: true, active: true, k: 4, steps: 10, drafts_accepted: 18, drafts_proposed: 30 },
    }),
  }));
  await h.api.refreshStats();
  assert.equal(h.byId.get("phase").textContent, "DECODE 14.3 TOK/S");
  assert.equal(h.byId.get("ctx").textContent, "1,200");
  assert.equal(h.byId.get("ctxmax").textContent, "204,800");
  assert.equal(h.byId.get("e-ctx").textContent, "1,200 / 204,800");
  assert.equal(h.byId.get("e-kv").textContent, "80.0% REUSED");
  assert.equal(h.byId.get("e-hit-rate").textContent, "90.0%");
  assert.equal(h.byId.get("e-hit-bar").style.width, "90.0%");
  assert.equal(h.byId.get("e-residency").textContent, "RESIDENT");
  assert.equal(h.byId.get("e-arena").textContent, "32.0 GIB");
  assert.equal(h.byId.get("e-spec-status").textContent, "ACTIVE · K=4");
  assert.equal(h.byId.get("e-spec-acc").textContent, "60.0%");

  // EchoBackend empty {} payload must render dashes without going OFFLINE
  h.setFetch(async () => ({ ok: true, json: async () => ({}) }));
  await h.api.refreshStats();
  assert.equal(h.byId.get("phase").textContent, "IDLE");
  assert.equal(h.byId.get("dot").className, "dot");
  assert.equal(h.byId.get("ctx").textContent, "—");
  assert.equal(h.byId.get("ctxmax").textContent, "—");
  assert.equal(h.byId.get("e-hit-rate").textContent, "—");
  assert.equal(h.byId.get("e-residency").textContent, "—");
  assert.equal(h.byId.get("e-spec-status").textContent, "—");
});

test("draft typing and runBudget update composer #budget-text without mutating header #ctx or #ctxmax", async () => {
  const h = createHarness();
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 32768, tokenize: true }) };
    }
    if (String(url).endsWith("/v1/stats")) {
      return {
        ok: true,
        json: async () => ({
          model: "ds41",
          phase: "idle",
          context_used: 12345,
          context_max: 32768,
          requests: 2,
          last: {},
        }),
      };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      return { ok: true, json: async () => ({ count: 42, context_max: 32768, remaining: 32726 }) };
    }
    return { ok: true, json: async () => ({}) };
  });

  await h.api.loadProps();
  await h.api.refreshStats();
  assert.equal(h.byId.get("ctx").textContent, "12,345");
  assert.equal(h.byId.get("ctxmax").textContent, "32,768");
  assert.equal(h.byId.get("e-ctx").textContent, "12,345 / 32,768");

  const budgetBefore = h.byId.get("budget-text").textContent;
  const input = h.byId.get("input");
  input.value = "Draft message that should only affect the composer budget bar";
  input.dispatchEvent({ type: "input" });
  await h.api.runBudget();

  assert.notEqual(h.byId.get("budget-text").textContent, budgetBefore);
  assert.ok(h.byId.get("budget-text").textContent.includes("PROMPT 42"));
  assert.equal(h.byId.get("ctx").textContent, "12,345");
  assert.equal(h.byId.get("ctxmax").textContent, "32,768");
});

test("retry and trim-retry truncate from index i onward to preserve turn order on non-final errors", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "", error: "prompt of 20 tokens exceeds context limit (16 tokens)", errorOverflow: true },
    { role: "user", content: "Turn 3" },
    { role: "assistant", content: "Reply 3" },
  ], { indexedDB: idb.indexedDB });

  const sentBodies = [];
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBodies.push(JSON.parse(opts.body));
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Retried" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  // Clicking RETRY on non-final error at index 3 must truncate [3, 4, 5] -> keeps [0, 1, 2] + new assistant at 3.
  const retryBtn = { dataset: { act: "retry", i: "3" }, disabled: false, closest: () => retryBtn };
  h.log.dispatchEvent({ type: "click", target: retryBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(sentBodies.length, 1);
  assert.deepEqual(sentBodies[0].messages.map((m) => [m.role, m.content]), [
    ["user", "Turn 1"],
    ["assistant", "Reply 1"],
    ["user", "Turn 2"],
  ]);
  assert.deepEqual(Array.from(h.api.getMsgs(), (m) => [m.role, m.content]), [
    ["user", "Turn 1"],
    ["assistant", "Reply 1"],
    ["user", "Turn 2"],
    ["assistant", "Retried"],
  ]);

  // Now test TRIM OLDEST on a non-final overflow error at index 3: must truncate [3, 4, 5] AND trim [0, 1].
  h.api.setMsgs([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "", error: "prompt exceeds context limit", errorOverflow: true },
    { role: "user", content: "Turn 3" },
    { role: "assistant", content: "Reply 3" },
  ]);
  h.api.render();
  const trimBtn = { dataset: { act: "trim-retry", i: "3" }, disabled: false, closest: () => trimBtn };
  h.log.dispatchEvent({ type: "click", target: trimBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(sentBodies.length, 2);
  assert.deepEqual(sentBodies[1].messages.map((m) => [m.role, m.content]), [
    ["user", "Turn 2"],
  ]);
  assert.deepEqual(Array.from(h.api.getMsgs(), (m) => [m.role, m.content]), [
    ["user", "Turn 2"],
    ["assistant", "Retried"],
  ]);
});

test("storage-bar stays hidden when IndexedDB is healthy and reveals on fallback/quota errors", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([{ role: "user", content: "Hello" }], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(h.api.getStorageState().mode, "idb");
  assert.equal(h.byId.get("storage-bar").hidden, true, "#storage-bar must stay hidden when IndexedDB is healthy");
  assert.equal(h.byId.get("storage-warn").hidden, true, "#storage-warn must stay hidden when IndexedDB is healthy");
  assert.match(h.byId.get("e-storage").textContent, /^IDB · /);

  // Trigger a QuotaExceededError on write -> reveals #storage-warn
  const qErr = new Error("QuotaExceededError: disk full");
  qErr.name = "QuotaExceededError";
  idb.setPutError(qErr);
  await h.api.save();

  assert.equal(h.api.getStorageState().mode, "fallback");
  assert.equal(h.byId.get("storage-warn").hidden, false);
  assert.equal(h.byId.get("storage-bar").hidden, true);
  assert.ok(h.byId.get("storage-warn-text").textContent.includes("QUOTA EXCEEDED"));
  assert.match(h.byId.get("e-storage").textContent, /^MEM · /);

  // Dismissing #storage-warn reveals slim #storage-bar in fallback mode
  h.byId.get("warn-dismiss").click();
  assert.equal(h.byId.get("storage-warn").hidden, true);
  assert.equal(h.byId.get("storage-bar").hidden, false);
  assert.ok(h.byId.get("storage-text").textContent.includes("IN-MEMORY ONLY"));

  // Recovering IndexedDB hides both #storage-warn and #storage-bar again
  idb.setPutError(null);
  await h.api.save();
  assert.equal(h.api.getStorageState().mode, "idb");
  assert.equal(h.byId.get("storage-bar").hidden, true);
  assert.equal(h.byId.get("storage-warn").hidden, true);
});

test("legacy localStorage macseek.chat is removed once persisted to IndexedDB even when transcriptDirty triggers during initStorage", async () => {
  const idb = makeMockIndexedDB({ deferOpen: true });
  const h = createHarness([{ role: "user", content: "Legacy turn" }], { indexedDB: idb.indexedDB });

  // Legacy data is loaded synchronously, still present in localStorage while IndexedDB open is pending.
  assert.equal(h.api.getMsgs().length, 1);
  assert.equal(h.storage.has("macseek.chat"), true);

  // Mutate transcript and call save() BEFORE initStorage() finishes idbOpen -> sets transcriptDirty = true.
  h.api.addNode(h.api.getTree().activeLeafId, { role: "assistant", content: "Edited during init" });
  const savePromise = h.api.save();
  assert.equal(h.storage.has("macseek.chat"), true, "Must not delete legacy chat before IndexedDB write succeeds");

  // Now let IndexedDB open and complete pending transactions.
  idb.flushOpen();
  await savePromise;
  await new Promise((r) => setImmediate(r));
  await h.api.getPersistQueue();

  assert.equal(h.storage.has("macseek.chat"), false, "Legacy macseek.chat must be removed after IndexedDB persistence");
  const manifest = idb.stores.get("transcripts").get("active");
  assert.equal(manifest.version, 3);
  const persisted = readMockV3Tree(idb);
  const persistedNodes = Object.values(persisted.nodes);
  assert.deepEqual(persistedNodes.map((n) => [n.role, n.content]), [
    ["user", "Legacy turn"],
    ["assistant", "Edited during init"],
  ]);
});

test("error responses parse JSON error.message, promote finish_reason=error, and new CSS uses theme variables", async () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const sbarBlock = html.slice(html.indexOf("/* ---------- storage bar ---------- */"), html.indexOf("/* ---------- transcript ---------- */"));
  assert.ok(sbarBlock.includes("var(--paper)") && sbarBlock.includes("var(--ink)"));
  assert.doesNotMatch(sbarBlock, /#[0-9a-fA-F]{3,8}|rgb\(/, "Storage bar CSS must use theme variables, not hardcoded colors");

  const idb = makeMockIndexedDB();
  const h = createHarness([{ role: "user", content: "hi" }], { indexedDB: idb.indexedDB });

  // HTTP 400 JSON error.message parsing
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return {
        ok: false,
        status: 400,
        text: async () => JSON.stringify({ error: { message: "prompt of 20 tokens exceeds context limit (16 tokens)" } }),
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  await h.api.generate();
  const errMsg = h.api.getMsgs()[1];
  assert.equal(errMsg.error, "prompt of 20 tokens exceeds context limit (16 tokens)");
  assert.equal(errMsg.errorOverflow, true);
  assert.ok(h.log.children[1].querySelector(".slot-err").innerHTML.includes('data-act="trim-retry"'));

  // Dismiss removes empty failed assistant message
  const dismissBtn = { dataset: { act: "dismiss", i: "1" }, disabled: false, closest: () => dismissBtn };
  h.log.dispatchEvent({ type: "click", target: dismissBtn });
  assert.equal(h.api.getMsgs().length, 1);

  // SSE finish_reason === "error" promotes into visible error state
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "error" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h.api.generate();
  assert.equal(h.api.getMsgs()[1].error, "Generation failed (backend returned error)");

  // Dismiss failed message before testing mid-stream SSE error frames
  h.log.dispatchEvent({ type: "click", target: dismissBtn });
  assert.equal(h.api.getMsgs().length, 1);

  // HTTP 400 with structured error.code === "context_length_exceeded" and non-regex message text
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return {
        ok: false,
        status: 400,
        text: async () => JSON.stringify({ error: { message: "Input rejected by backend", type: "invalid_request_error", code: "context_length_exceeded" } }),
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h.api.generate();
  const codeErrMsg = h.api.getMsgs()[1];
  assert.equal(codeErrMsg.error, "Input rejected by backend");
  assert.equal(codeErrMsg.errorOverflow, true);
  assert.ok(h.log.children[1].querySelector(".slot-err").innerHTML.includes('data-act="trim-retry"'));
  assert.ok(h.log.children[1].querySelector(".slot-err").innerHTML.includes("TRIM OLDEST"));

  h.log.dispatchEvent({ type: "click", target: dismissBtn });
  assert.equal(h.api.getMsgs().length, 1);

  // Mid-stream SSE j.error frame (no choices array) with structured code and non-regex message text
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { role: "assistant", content: "" } }] })}\n\n`,
        `data: ${JSON.stringify({ error: { message: "Prefill rejected", type: "invalid_request_error", code: "context_length_exceeded" } })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h.api.generate();
  const sseOverflowMsg = h.api.getMsgs()[1];
  assert.equal(sseOverflowMsg.error, "Prefill rejected");
  assert.equal(sseOverflowMsg.errorOverflow, true);
  const sseOverflowHtml = h.log.children[1].querySelector(".slot-err").innerHTML;
  assert.ok(sseOverflowHtml.includes("ERROR · Prefill rejected"));
  assert.ok(sseOverflowHtml.includes('data-act="trim-retry"'));
  assert.ok(sseOverflowHtml.includes("TRIM OLDEST"));

  // Continue on a node with stale errorOverflow clears errorOverflow when subsequent stream succeeds
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Recovered" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h.api.generate({ continueNode: sseOverflowMsg });
  assert.equal(sseOverflowMsg.error, undefined);
  assert.equal(sseOverflowMsg.errorOverflow, undefined);
  assert.equal(sseOverflowMsg.content, "Recovered");

  // Mid-stream SSE j.error after partial reasoning and content preserves partial output above error banner
  const h2 = createHarness([{ role: "user", content: "explain" }]);
  h2.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Thinking step 1" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Partial reply" } }] })}\n\n`,
        `data: ${JSON.stringify({ error: { message: "Vision span slice failed", type: "server_error" } })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h2.api.generate();
  const partialMsg = h2.api.getMsgs()[1];
  assert.equal(partialMsg.reasoning, "Thinking step 1");
  assert.equal(partialMsg.content, "Partial reply");
  assert.equal(partialMsg.error, "Vision span slice failed");
  assert.equal(partialMsg.errorOverflow, false);
  const partialErrHtml = h2.log.children[1].querySelector(".slot-err").innerHTML;
  assert.ok(partialErrHtml.includes("ERROR · Vision span slice failed"));
  assert.ok(partialErrHtml.includes('data-act="retry"'));
  assert.ok(partialErrHtml.includes('data-act="dismiss"'));
  assert.equal(partialErrHtml.includes('data-act="trim-retry"'), false);

  // Mid-stream SSE j.error edge cases: plain string and object missing message
  const h3 = createHarness([{ role: "user", content: "edge 1" }]);
  h3.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ error: "plain string backend failure" })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h3.api.generate();
  assert.equal(h3.api.getMsgs()[1].error, "plain string backend failure");
  assert.equal(h3.api.getMsgs()[1].errorOverflow, false);

  const h4 = createHarness([{ role: "user", content: "edge 2" }]);
  h4.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ error: { code: "context_length_exceeded" } })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h4.api.generate();
  assert.equal(h4.api.getMsgs()[1].error, "Generation failed (backend returned error)");
  assert.equal(h4.api.getMsgs()[1].errorOverflow, true);
});

test("CONTINUE preserves thinking_mode and prior reasoning and routes post-think continuations into content", async () => {
  // 1) Empty-content thinking continuation (!content && reasoning):
  //    Prompt already closed </think>, so both delta.content and fallback delta.reasoning_content route into a.content.
  const h1 = createHarness([
    { role: "user", content: "Solve puzzle" },
    { role: "assistant", content: "", reasoning: "Step 1...", meta: { finish: "length" } },
  ]);
  h1.api.prefs.mode = "thinking";
  let sentBody1 = null;
  h1.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBody1 = JSON.parse(opts.body);
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Fallback " } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Answer: 42" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id: "call_1_0", type: "function", function: { name: "verify", arguments: "{\"n\":42}" } }] } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "tool_calls" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  const a1 = h1.api.getMsgs()[1];
  await h1.api.generate({ continueNode: a1 });
  assert.equal(sentBody1.chat_template_kwargs.thinking_mode, "thinking");
  assert.equal(sentBody1.chat_template_kwargs.add_generation_prompt, false);
  assert.equal(sentBody1.messages[1].wo_eos, true);
  assert.equal(sentBody1.messages[1].reasoning_content, "Step 1...");
  assert.equal(a1.reasoning, "Step 1...");
  assert.equal(a1.content, "Fallback Answer: 42");
  assert.equal(a1.tool_calls.length, 1);
  assert.equal(a1.tool_calls[0].function.name, "verify");
  assert.equal(a1.meta.finish, "tool_calls");

  // 2) Post-think continuation (content non-empty && reasoning present)
  const h2 = createHarness([
    { role: "user", content: "Write essay" },
    { role: "assistant", reasoning: "Outline done", content: "Part 1", meta: { finish: "length" } },
  ]);
  h2.api.prefs.mode = "thinking";
  let sentBody2 = null;
  h2.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBody2 = JSON.parse(opts.body);
      return makeSseResponse([
        // Server in thinking_mode="thinking" may emit continued answer tokens on reasoning_content or content
        `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: " Part 2" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: " Part 3" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  const a2 = h2.api.getMsgs()[1];
  await h2.api.generate({ continueNode: a2 });
  assert.equal(sentBody2.chat_template_kwargs.thinking_mode, "thinking");
  assert.equal(sentBody2.chat_template_kwargs.add_generation_prompt, false);
  assert.equal(sentBody2.messages[1].wo_eos, true);
  assert.equal(sentBody2.messages[1].reasoning_content, "Outline done");
  assert.equal(sentBody2.messages[1].content, "Part 1");
  assert.equal(a2.reasoning, "Outline done");
  assert.equal(a2.content, "Part 1 Part 2 Part 3");
});

test("malicious node IDs from localStorage are sanitized and escaped without querySelector injection", () => {
  const badId = 'n1" onclick="alert(1)';
  const rawTree = {
    version: 2,
    nodes: {
      [badId]: { id: badId, parentId: null, role: "user", content: "Hello", children: ["a1"], lastChildId: "a1" },
      a1: { id: "a1", parentId: badId, role: "assistant", content: "Hi", children: [], lastChildId: null },
    },
    rootIds: [badId],
    activeLeafId: "a1",
  };
  const h = createHarness(rawTree);
  const path = h.api.getMsgs();
  assert.equal(path.length, 2);
  assert.notEqual(path[0].id, badId, "Unsafe node ID should be remapped on load");
  assert.match(path[0].id, /^[A-Za-z0-9_-]+$/);
  assert.equal(path[1].parentId, path[0].id);

  // Even if an ID with quotes/special chars is forced in memory, HTML attributes are escaped and editor lookup succeeds.
  const injectedId = 'x" data-evil="1';
  const node = path[0];
  const oldId = node.id;
  delete h.api.getTree().nodes[oldId];
  node.id = injectedId;
  h.api.getTree().nodes[injectedId] = node;
  h.api.getTree().rootIds[0] = injectedId;
  path[1].parentId = injectedId;
  h.api.render();
  const bodyHtml = h.log.children[0].querySelector(".body").innerHTML;
  assert.ok(!bodyHtml.includes('data-evil="1"'), "Special characters in m.id must be HTML-escaped");
  assert.ok(bodyHtml.includes(h.api.esc(injectedId)));

  const editBtn = { dataset: { act: "edit", id: injectedId }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  const ta = h.api.findInlineEditor(injectedId);
  assert.ok(ta, "Safe inline editor lookup must handle special characters without selector injection");
});

test("sanitizeNodeData and loadTree preserve tool_calls and tool_call_id fields and CSS uses theme variables", () => {
  const rawMsgs = [
    { role: "user", content: "Weather in SF?" },
    {
      role: "assistant",
      reasoning: "Need weather tool",
      content: "",
      tool_calls: [{ id: "call_wx", type: "function", function: { name: "get_weather", arguments: '{"city":"SF"}' } }],
    },
    { role: "tool", tool_call_id: "call_wx", content: '{"temp":68}' },
    { role: "assistant", content: "It is 68F in SF." },
  ];
  const h = createHarness(rawMsgs);
  const path = h.api.getMsgs();
  assert.equal(path.length, 4);
  assert.equal(path[1].tool_calls.length, 1);
  assert.equal(path[1].tool_calls[0].id, "call_wx");
  assert.equal(path[1].tool_calls[0].function.name, "get_weather");
  assert.equal(path[2].role, "tool");
  assert.equal(path[2].tool_call_id, "call_wx");
  assert.equal(path[2].content, '{"temp":68}');

  // Round-trip v2 tree storage
  const reloaded = h.api.loadTree(JSON.parse(h.storage.get("macseek.chat")));
  const nodes = Object.values(reloaded.tree.nodes);
  assert.equal(nodes.length, 4);
  assert.ok(nodes.some((n) => n.role === "assistant" && Array.isArray(n.tool_calls) && n.tool_calls[0].id === "call_wx"));
  assert.ok(nodes.some((n) => n.role === "tool" && n.tool_call_id === "call_wx"));

  // Check CSS theme variables (no hardcoded hex literals outside :root blocks)
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
  assert.ok(styleMatch, "Expected <style> block");
  const withoutThemeVars = styleMatch[1]
    .replace(/:root(?:\[data-theme="[^"]+"\])?\s*\{[^}]*\}/g, "")
    .replace(/@media\s*\(prefers-color-scheme:\s*dark\)\s*\{[\s\S]*?\}\s*\}/g, "");
  assert.equal(withoutThemeVars.match(/#[0-9a-fA-F]{3,8}\b/g), null);
});

test("vision props load from /props without overwriting #hint-left or rerendering tray on refreshStats", async () => {
  const imgA = { id: 1, name: "a.png", type: "image/png", bytes: 100, width: 1000, height: 1000, dataUrl: "data:image/png;base64,AAAA" };
  const imgB = { id: 2, name: "b.png", type: "image/png", bytes: 200, width: 2000, height: 1000, dataUrl: "data:image/png;base64,BBBB" };
  const h = createHarness([{ role: "user", content: "Look", images: [imgA] }]);

  // Load /props with vision_loaded=false -> #attach disabled, #hint-left stays READY.
  h.byId.get("hint-left").textContent = "READY";
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return {
        ok: true,
        json: async () => ({
          model: "ds41",
          n_ctx: 8192,
          max_body_bytes: 12345678,
          vision_loaded: false,
          modalities: { vision: false },
        }),
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
  });
  await h.api.loadProps();
  assert.equal(h.api.getVisionEnabled(), false);
  assert.equal(h.api.getVisionLimits().max_body_bytes, 12345678);
  assert.equal(h.byId.get("attach").disabled, true);
  assert.equal(h.byId.get("e-vision").textContent, "OFF");
  assert.equal(h.byId.get("hint-left").textContent, "READY");

  // Load /props with vision_loaded=true and custom vision_limits.
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return {
        ok: true,
        json: async () => ({
          model: "ds41",
          n_ctx: 8192,
          max_body_bytes: 50000000,
          vision_loaded: true,
          modalities: { vision: true },
          vision_limits: {
            max_images_per_request: 2,
            max_image_edge: 4096,
            max_image_pixels: 4000000,
            max_request_pixels: 5000000,
            max_image_bytes: 1000000,
          },
        }),
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
  });
  await h.api.loadProps();
  assert.equal(h.api.getVisionEnabled(), true);
  assert.equal(h.api.getVisionLimits().max_images_per_request, 2);
  assert.equal(h.api.getVisionLimits().max_body_bytes, 50000000);
  assert.equal(h.byId.get("attach").disabled, false);

  // Stage an image: #tray-budget shows history + staged (1 + 1 = 2 IMG, 1.0 + 2.0 = 3.0 MP).
  h.api.setStaged([imgB]);
  h.api.renderTray();
  assert.equal(h.byId.get("tray-budget").textContent, "2 / 2 IMG · 3.0 / 5.0 MP (1 CHAT + 1 STAGED)");
  const writesBefore = h.byId.get("tray-tiles").innerHTMLWrites;

  // Stage a second image exceeding max_images_per_request (1 hist + 2 staged = 3 > 2), then dismiss error banner.
  const imgC = { id: 3, name: "c.png", type: "image/png", bytes: 100, width: 1000, height: 1000, dataUrl: "data:image/png;base64,CCCC" };
  h.api.setStaged([imgB, imgC]);
  h.api.renderTray();
  assert.equal(h.byId.get("send").disabled, true);
  assert.equal(h.byId.get("attach-err").classList.contains("show"), true);
  h.byId.get("attach-err-close").click();
  assert.equal(h.byId.get("attach-err").classList.contains("show"), false);

  const tilesWritesAfterStage = h.byId.get("tray-tiles").innerHTMLWrites;
  assert.ok(tilesWritesAfterStage > writesBefore);

  // Polling refreshStats() must NOT rewrite #tray-tiles or re-open the dismissed error banner.
  await h.api.refreshStats();
  await h.api.refreshStats();
  assert.equal(h.byId.get("tray-tiles").innerHTMLWrites, tilesWritesAfterStage);
  assert.equal(h.byId.get("attach-err").classList.contains("show"), false);
});

test("image dataUrl validation rejects non-raster/malformed data URLs and escapes attribute values", () => {
  const xssUrl = 'data:image/png;base64,AA" onload="alert(1)';
  const badUrl = "javascript:alert(1)";
  const validUrl = "data:image/png;base64,iVBORw0KGgo=";
  const h = createHarness([
    {
      role: "user",
      content: "Check",
      images: [
        { id: 1, name: "bad.png", bytes: 10, width: 10, height: 10, dataUrl: badUrl },
        { id: 2, name: 'x"y.png', bytes: 20, width: 10, height: 10, dataUrl: xssUrl },
        { id: 3, name: 'ok"name.png', bytes: 30, width: 10, height: 10, dataUrl: validUrl },
      ],
    },
  ]);

  assert.equal(h.api.safeImageUrl(badUrl), "");
  assert.equal(h.api.safeImageUrl("https://evil.example/x.png"), "");
  assert.equal(h.api.safeImageUrl(xssUrl), "");
  assert.equal(h.api.safeImageUrl(validUrl), validUrl);

  const bodyHtml = h.log.children[0].querySelector(".body").innerHTML;
  assert.ok(!bodyHtml.includes("javascript:"), "Non-data:image URL must be omitted");
  assert.ok(!bodyHtml.includes("onload="), "Malformed base64 dataUrl must be rejected");
  assert.ok(bodyHtml.includes(validUrl), "Valid raster dataUrl must be preserved");
  assert.ok(bodyHtml.includes("ok&quot;name.png"), "Image name attributes must be HTML-escaped");

  // Tray tiles also reject malformed dataUrl and escape names.
  h.api.setStaged([
    { id: 4, name: 't"x.png', bytes: 10, width: 8, height: 8, dataUrl: xssUrl },
    { id: 5, name: "good.png", bytes: 10, width: 8, height: 8, dataUrl: validUrl },
  ]);
  h.api.renderTray();
  const trayHtml = h.byId.get("tray-tiles").innerHTML;
  assert.ok(!trayHtml.includes("onload="));
  assert.ok(trayHtml.includes(validUrl));
  assert.ok(trayHtml.includes("t&quot;x.png"));

  // CSS contains no hardcoded light-mode hexes from pre-theme PR #17.
  const html = fs.readFileSync(HTML_PATH, "utf8");
  assert.ok(!html.includes("#f5f5f5"));
  assert.ok(!html.includes("#fafafa"));
});

test("drop_thinking defaults to true and includes past reasoning_content when explicitly false", () => {
  const h = createHarness([
    { role: "user", content: "First question" },
    { role: "assistant", reasoning: "Deep thought 1", content: "Answer 1" },
    { role: "user", content: "Follow-up" },
  ]);

  assert.equal(h.api.prefs.drop_thinking, true);
  const bodyDefault = h.api.buildBody();
  assert.equal(bodyDefault.chat_template_kwargs.drop_thinking, true);
  assert.equal(bodyDefault.messages[1].reasoning_content, undefined);

  h.api.prefs.drop_thinking = false;
  const bodyKeep = h.api.buildBody();
  assert.equal(bodyKeep.chat_template_kwargs.drop_thinking, false);
  assert.equal(bodyKeep.messages[1].reasoning_content, "Deep thought 1");
});

test("RESET DEFAULTS only resets sampling parameters and preserves system, mode, theme, schema, and tools", () => {
  const h = createHarness();
  h.api.prefs.temperature = 1.3;
  h.api.prefs.top_p = 0.5;
  h.api.prefs.stop = "END";
  h.api.prefs.ignore_eos = true;
  h.api.prefs.system = "Be concise.";
  h.api.prefs.mode = "chat";
  h.api.prefs.effort = "none";
  h.api.prefs.theme = "dark";
  h.api.prefs.output_format = "json_schema";
  h.api.prefs.schema_name = "answer";
  h.api.prefs.schema_body = '{"type":"object","properties":{"a":{"type":"string"}}}';
  h.api.prefs.tools = '[{"type":"function","function":{"name":"ping"}}]';

  h.byId.get("resetdefaults").click();

  assert.equal(h.api.prefs.temperature, 0.6);
  assert.equal(h.api.prefs.top_p, 0.95);
  assert.equal(h.api.prefs.stop, "");
  assert.equal(h.api.prefs.ignore_eos, false);
  assert.equal(h.api.prefs.system, "Be concise.");
  assert.equal(h.api.prefs.mode, "chat");
  assert.equal(h.api.prefs.effort, "none");
  assert.equal(h.api.prefs.theme, "dark");
  assert.equal(h.api.prefs.output_format, "json_schema");
  assert.equal(h.api.prefs.schema_name, "answer");
  assert.equal(h.api.prefs.schema_body, '{"type":"object","properties":{"a":{"type":"string"}}}');
  assert.equal(h.api.prefs.tools, '[{"type":"function","function":{"name":"ping"}}]');
});

test("updateCurl is debounced on #input typing and flushes on timer or blur", () => {
  const h = createHarness();
  const initialCurl = h.byId.get("api-curl").querySelector("code").textContent;
  assert.ok(initialCurl.includes('"content":"hi"'));

  const input = h.byId.get("input");
  input.value = "Draft typing";
  input.dispatchEvent({ type: "input" });
  // Not synchronously re-serialized on every keystroke.
  assert.equal(h.byId.get("api-curl").querySelector("code").textContent, initialCurl);
  assert.ok(h.pendingTimerCount() >= 1);

  h.flushTimers();
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes("Draft typing"));

  input.value = "Blur update";
  input.dispatchEvent({ type: "input" });
  assert.ok(!h.byId.get("api-curl").querySelector("code").textContent.includes("Blur update"));
  input.dispatchEvent({ type: "blur" });
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes("Blur update"));
});

test("web/index.html uses CSS theme variables rather than hardcoded hex colors outside :root", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
  assert.ok(styleMatch, "Expected <style> block");
  // Strip :root theme variable blocks and check for leftover hex literals.
  const withoutThemeVars = styleMatch[1]
    .replace(/:root(?:\[data-theme="[^"]+"\])?\s*\{[^}]*\}/g, "")
    .replace(/@media\s*\(prefers-color-scheme:\s*dark\)\s*\{[\s\S]*?\}\s*\}/g, "");
  assert.equal(withoutThemeVars.match(/#[0-9a-fA-F]{3,8}\b/g), null);
});

test("copy and copy-code work while busy and fall back to execCommand when clipboard rejects", async () => {
  const h = createHarness([
    { role: "user", content: "Show code" },
    { role: "assistant", content: "```js\nconst a = 1;\n```" },
  ]);

  // Trigger a pending request so busy === true
  let abortSignal = null;
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      abortSignal = opts.signal;
      return new Promise((_, reject) => {
        abortSignal.addEventListener("abort", () => {
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        });
      });
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  h.byId.get("input").value = "Follow up";
  h.byId.get("composer").requestSubmit();
  assert.equal(h.api.getBusy(), true);

  // Message COPY works while streaming
  const copyBtn = { dataset: { act: "copy", i: "1" }, textContent: "COPY", closest: () => copyBtn };
  h.log.dispatchEvent({ type: "click", target: copyBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(copyBtn.textContent, "COPIED");
  assert.deepEqual(h.copied, ["```js\nconst a = 1;\n```"]);

  // Code-block COPY works while streaming
  const preEl = { querySelector: (sel) => (sel === "code" ? { textContent: "const a = 1;" } : null) };
  const codeCopyBtn = {
    dataset: { act: "copy-code" },
    textContent: "COPY",
    closest: (sel) => (sel === "button[data-act]" ? codeCopyBtn : sel === "pre" ? preEl : null),
  };
  h.log.dispatchEvent({ type: "click", target: codeCopyBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(codeCopyBtn.textContent, "COPIED");
  assert.equal(h.copied[1], "const a = 1;");

  // Existing message tools exempt data-act="copy" from disabled when busy
  h.api.render();
  const assistantId = h.log.children[1].dataset.id;
  const assistantTools = h.log.children[1].querySelector(".slot-tools").innerHTML;
  assert.ok(assistantTools.includes(`data-act="copy" data-i="1" data-id="${assistantId}" aria-label="Copy model message 2">COPY</button>`));
  assert.ok(assistantTools.includes(`data-act="regen" data-i="1" data-id="${assistantId}" aria-label="Regenerate model message 2" disabled>REGEN</button>`));

  // Clipboard API failure falls back to document.execCommand("copy")
  let execCopied = null;
  h.setClipboard(async () => { throw new Error("insecure context"); });
  const origCreate = h.document.createElement;
  h.document.createElement = (tag) => {
    const el = origCreate(tag);
    el.select = () => {};
    el.setSelectionRange = () => {};
    return el;
  };
  h.document.execCommand = (cmd) => {
    if (cmd === "copy") {
      const ta = h.document.body.children[h.document.body.children.length - 1];
      execCopied = ta ? ta.value : null;
      return true;
    }
    return false;
  };
  const fallbackBtn = { dataset: { act: "copy", i: "0" }, textContent: "COPY", closest: () => fallbackBtn };
  h.log.dispatchEvent({ type: "click", target: fallbackBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(fallbackBtn.textContent, "COPIED");
  assert.equal(execCopied, "Show code");
  assert.equal(h.document.body.children.length, 0);

  // Clean up pending request
  h.document.dispatchEvent({ type: "keydown", key: "Escape" });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
});

test("unified #chat drop router handles text drops, image drops, mixed drops, and vision-disabled errors", async () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  assert.ok(html.includes(">DROP FILES OR IMAGES TO ATTACH</div>"), "Drop overlay should advertise both files and images");

  const h = createHarness();
  const enc = new TextEncoder();
  const makeTextFile = (name, content, type = "text/plain") => {
    const bytes = enc.encode(content);
    return { name, type, size: bytes.length, arrayBuffer: async () => bytes.buffer };
  };
  const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00]);
  const makeImgFile = (name) => ({
    name,
    type: "image/png",
    size: pngBytes.length,
    arrayBuffer: async () => pngBytes.buffer,
    dataUrl: "data:image/png;base64,iVBORw0KGgo=",
  });
  const flushAsync = async () => {
    for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r));
  };

  // #composer should not own a separate drop listener now that #chat handles drops once.
  assert.equal((h.byId.get("composer").listeners.get("drop") || []).length, 0);

  // 1. Text drop on #chat attaches text file without triggering image attach error.
  h.api.setServerProps({ capabilities: { vision_loaded: true }, vision_loaded: true });
  h.api.applyVisionProps({ modalities: { vision: true }, vision_loaded: true });
  const chatEl = h.byId.get("chat");
  chatEl.dispatchEvent({ type: "dragenter", preventDefault() {}, dataTransfer: { types: ["Files"] } });
  assert.equal(chatEl.classList.contains("dragover"), true);

  let prevented = false;
  chatEl.dispatchEvent({
    type: "drop",
    preventDefault() { prevented = true; },
    dataTransfer: { types: ["Files"], files: [makeTextFile("readme.txt", "hello world")] },
  });
  await flushAsync();
  assert.equal(prevented, true);
  assert.equal(chatEl.classList.contains("dragover"), false);
  assert.equal(h.api.getAttachments().length, 1);
  assert.equal(h.api.getAttachments()[0].name, "readme.txt");
  assert.ok(h.byId.get("text-attachments-list").innerHTML.includes("readme.txt"));
  assert.equal(h.byId.get("attach-err-msg").textContent, "");

  // 2. Image-only drop on #chat stages image when vision_loaded is true and never reports binary notice.
  chatEl.dispatchEvent({
    type: "drop",
    preventDefault() {},
    dataTransfer: { types: ["Files"], files: [makeImgFile("shot.png")] },
  });
  await flushAsync();
  assert.equal(h.api.getStaged().length, 1);
  assert.equal(h.api.getStaged()[0].name, "shot.png");
  assert.equal(h.byId.get("text-attach-notice").classList.contains("visible"), false);
  assert.equal(h.byId.get("attach-err-msg").textContent, "");

  // 3. Mixed image + text drop on #chat attaches both without discarding either.
  chatEl.dispatchEvent({
    type: "drop",
    preventDefault() {},
    dataTransfer: {
      types: ["Files"],
      files: [makeImgFile("diagram.png"), makeTextFile("notes.md", "# Notes")],
    },
  });
  await flushAsync();
  assert.equal(h.api.getStaged().length, 2);
  assert.equal(h.api.getStaged()[1].name, "diagram.png");
  assert.equal(h.api.getAttachments().length, 2);
  assert.equal(h.api.getAttachments()[1].name, "notes.md");
  assert.equal(h.byId.get("attach-err-msg").textContent, "");

  // 4. When vision_loaded=false, dropped images route to addImageFiles for the vision-disabled notice (not binary error),
  //    while text files in the same drop still attach.
  h.api.setServerProps({ capabilities: { vision_loaded: false }, vision_loaded: false });
  h.api.applyVisionProps({ modalities: { vision: false }, vision_loaded: false });
  chatEl.dispatchEvent({
    type: "drop",
    preventDefault() {},
    dataTransfer: {
      types: ["Files"],
      files: [makeImgFile("blocked.png"), makeTextFile("extra.js", "export const x = 1;")],
    },
  });
  await flushAsync();
  assert.equal(h.api.getStaged().length, 2, "Blocked image must not be staged when vision is disabled");
  assert.equal(h.api.getAttachments().length, 3, "Text file in mixed drop must still attach when vision is disabled");
  assert.equal(h.api.getAttachments()[2].name, "extra.js");
  assert.ok(h.byId.get("attach-err-msg").textContent.includes("VISION DISABLED"));
  assert.equal(h.byId.get("text-attach-notice").classList.contains("visible"), false);

  // 5. Click-to-attach image via addTextFiles(fromDrop: false) still shows image-specific notice (not binary error).
  await h.api.addTextFiles([makeImgFile("picked.png")], { fromDrop: false });
  assert.equal(h.byId.get("text-attach-notice").classList.contains("visible"), true);
  const notice = h.byId.get("text-attach-notice-text").textContent;
  assert.ok(notice.includes("image file"), `Expected image-specific notice, got: ${notice}`);
  assert.ok(!notice.includes("is binary (not supported)"));

  // 6. Drop while busy clears .dragover state and does not attach files.
  h.api.setStaged([]);
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return { ok: true, body: { getReader: () => ({ read: () => new Promise(() => {}) }) } };
    }
    return { ok: true, json: async () => ({ count: 2, context_max: 4096 }) };
  });
  h.byId.get("input").value = "hold busy";
  h.byId.get("composer").requestSubmit();
  await flushAsync();
  assert.equal(h.api.getBusy(), true);
  const prevAttCount = h.api.getAttachments().length;
  const prevStagedCount = h.api.getStaged().length;
  chatEl.classList.add("dragover");
  chatEl.dispatchEvent({
    type: "drop",
    preventDefault() {},
    dataTransfer: { types: ["Files"], files: [makeTextFile("ignored.txt", "nope"), makeImgFile("ignored.png")] },
  });
  await flushAsync();
  assert.equal(chatEl.classList.contains("dragover"), false);
  assert.equal(h.api.getAttachments().length, prevAttCount);
  assert.equal(h.api.getStaged().length, prevStagedCount);
  h.document.dispatchEvent({ type: "keydown", key: "Escape" });
  await flushAsync();
});

test("save() handles IndexedDB QuotaExceededError by stripping raw attachment text and surfacing warning", async () => {
  const idb = makeMockIndexedDB({ maxPutBytes: 1000 });
  const h = createHarness([], { indexedDB: idb.indexedDB });
  const bigText = "x".repeat(5000);
  h.api.addNode(null, {
    role: "user",
    content: "Review file",
    attachments: [{ name: "big.txt", size: 5000, text: bigText, tokens: 1250, exact: true }],
  });

  await h.api.save();
  assert.equal(h.api.getStorageState().mode, "idb");
  const storedTree = readMockV3Tree(idb);
  const storedNodes = Object.values(storedTree.nodes);
  assert.equal(storedNodes.length, 1);
  assert.equal(storedNodes[0].attachments[0].name, "big.txt");
  assert.equal(storedNodes[0].attachments[0].text, undefined);
  assert.equal(storedNodes[0].attachments[0].textOmitted, true);
  assert.equal(h.byId.get("text-attach-notice").classList.contains("visible"), true);
  assert.ok(h.byId.get("text-attach-notice-text").textContent.includes("STORAGE QUOTA EXCEEDED"));

  // Serializing a reloaded message with textOmitted must not throw (both 2-arg and object forms).
  const serialized = h.api.serializeUserMessage(storedNodes[0].content, storedNodes[0].attachments);
  assert.ok(serialized.includes("big.txt"));
  const serializedObj = h.api.serializeUserMessage(storedNodes[0]);
  assert.equal(serializedObj.role, "user");
  assert.ok(serializedObj.content.includes("big.txt"));
});

test("submit awaits /v1/tokenize with Bearer auth so rapid Enter within 250ms cannot bypass overflow blocking", async () => {
  const h = createHarness();
  let chatCalls = 0;
  let tokenizeCalls = 0;
  let tokenizeAuth = null;

  const keyInput = h.byId.get("f-api-key");
  keyInput.value = "tok-bearer-key";
  keyInput.dispatchEvent({ type: "input", target: keyInput });

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 100, tokenize: true }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      tokenizeCalls++;
      tokenizeAuth = opts?.headers?.Authorization || null;
      const body = JSON.parse(opts.body);
      const totalChars = (body.messages || []).reduce((s, m) => s + String(m.content || "").length, 0);
      return { ok: true, json: async () => ({ count: totalChars, context_max: 100, remaining: Math.max(0, 100 - totalChars) }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 100, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));
  const tokBefore = tokenizeCalls;

  // User types a 150-char overflowing prompt and immediately presses Enter before the 250ms debounce fires.
  h.byId.get("input").value = "a".repeat(150);
  h.byId.get("input").dispatchEvent({ type: "input" });
  h.byId.get("composer").requestSubmit();

  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.ok(tokenizeCalls > tokBefore, "Submit must flush /v1/tokenize check before sending");
  assert.equal(tokenizeAuth, "Bearer tok-bearer-key", "/v1/tokenize must include Bearer auth header");
  assert.equal(h.api.isOverflow(), true);
  assert.equal(chatCalls, 0, "Overflowing prompt must NOT be sent to /v1/chat/completions");
  assert.equal(h.api.getMsgs().length, 0);
  assert.equal(h.byId.get("send").disabled, true);
  assert.equal(h.byId.get("budget-bar").classList.contains("overflow"), true);

  // Dark-mode CSS hygiene: composer/budget/attachment styles must use CSS theme variables, not hardcoded #ececec.
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)[1];
  const afterRoot = styleBlock.slice(styleBlock.indexOf("* { box-sizing"));
  assert.ok(!afterRoot.includes("#ececec"), "Hardcoded #ececec should not appear outside :root theme variables");
});

test("vision_encoding phase, live vision stats, and zero decode_tok_s render accurately across header, Engine tab, and progress slot", async () => {
  const h = createHarness();

  // 1. vision_encoding phase -> busy dot, VISION ENCODING in header & Engine tab, ENCODING in #e-vision.
  h.setFetch(async () => ({
    ok: true,
    json: async () => ({
      model: "deepseek-v4.1-flash",
      phase: "vision_encoding",
      prefill_done: 0,
      prefill_total: 0,
      generated: 0,
      decode_tok_s: 0.0,
      context_used: 0,
      context_max: 200000,
      requests: 1,
      last: {},
      vision: {
        loaded: true,
        proj_dim: 5120,
        max_image_tokens: 1024,
        last_images: 0,
        last_tokens: 0,
        last_encode_ms: 0,
        total_images: 0,
        total_encode_ms: 0,
      },
    }),
  }));
  await h.api.refreshStats();
  assert.equal(h.byId.get("dot").className, "dot busy");
  assert.equal(h.byId.get("phase").textContent, "VISION ENCODING");
  assert.equal(h.byId.get("e-phase").textContent, "VISION ENCODING");
  assert.equal(h.byId.get("e-vision").textContent, "ENCODING");

  // 2. Post-encode prefill with 0 / 2,000 tokens -> header shows PREFILL 0%, #e-prefill shows 0 / 2,000, #e-vision shows last encode stats.
  h.setFetch(async () => ({
    ok: true,
    json: async () => ({
      model: "deepseek-v4.1-flash",
      phase: "prefill",
      prefill_done: 0,
      prefill_total: 2000,
      generated: 0,
      decode_tok_s: 0.0,
      context_used: 0,
      context_max: 200000,
      requests: 1,
      last: { prompt_n: 2000, cache_n: 0, prompt_ms: 0, predicted_n: 0, predicted_ms: 0 },
      vision: {
        loaded: true,
        proj_dim: 5120,
        max_image_tokens: 1024,
        last_images: 2,
        last_tokens: 516,
        last_encode_ms: 142.4,
        total_images: 2,
        total_encode_ms: 142.4,
      },
    }),
  }));
  await h.api.refreshStats();
  assert.equal(h.byId.get("dot").className, "dot busy");
  assert.equal(h.byId.get("phase").textContent, "PREFILL 0%");
  assert.equal(h.byId.get("e-phase").textContent, "PREFILL");
  assert.equal(h.byId.get("e-prefill").textContent, "0 / 2,000");
  assert.equal(h.byId.get("e-vision").textContent, "2 IMG · 516 TOK · 142 MS");

  // 3. Early decode poll at token 1 (decode_tok_s === 0) -> omits 0.0 TOK/S in header & Engine tab, #lastspeed stays "—".
  h.setFetch(async () => ({
    ok: true,
    json: async () => ({
      model: "deepseek-v4.1-flash",
      phase: "decode",
      prefill_done: 2000,
      prefill_total: 2000,
      generated: 1,
      decode_tok_s: 0.0,
      context_used: 2000,
      context_max: 200000,
      requests: 1,
      last: { prompt_n: 2000, cache_n: 0, prompt_ms: 4000, predicted_n: 1, predicted_ms: 0 },
      vision: { loaded: false, proj_dim: 0, max_image_tokens: 0, last_images: 0, last_tokens: 0, last_encode_ms: 0, total_images: 0, total_encode_ms: 0 },
    }),
  }));
  await h.api.refreshStats();
  assert.equal(h.byId.get("dot").className, "dot busy");
  assert.equal(h.byId.get("phase").textContent, "DECODE");
  assert.equal(h.byId.get("e-decode").textContent, "1 TOK");
  assert.equal(h.byId.get("lastspeed").textContent, "—");
  assert.equal(h.byId.get("e-vision").textContent, "OFF");

  // 4. Chat message progress slot transitions in place from vision_encoding -> prefill -> cleared.
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "" });
  h.api.appendMessage(a, 0, true);
  const activeNode = h.log.children[0];

  a.progressKind = "vision_encoding";
  a.progress = "VISION ENCODING";
  a.progressPct = null;
  h.api.patchActiveMessage();
  const progEl = activeNode.querySelector(".progress");
  const slotEl = activeNode.querySelector(".slot-progress");
  assert.equal(slotEl.querySelector(".meta").textContent, "VISION ENCODING");
  assert.equal(progEl.classList.contains("indet"), true);
  assert.equal(progEl.getAttribute("aria-label"), "Vision encoding");
  assert.equal(progEl.getAttribute("aria-valuenow"), null);

  a.progressKind = "prefill";
  a.progress = "0 / 2,000";
  a.progressPct = 0;
  h.api.patchActiveMessage();
  assert.strictEqual(activeNode.querySelector(".progress"), progEl, "Progress element must update in place");
  assert.equal(slotEl.querySelector(".meta").textContent, "PREFILL 0 / 2,000");
  assert.equal(progEl.classList.contains("indet"), false);
  assert.equal(progEl.getAttribute("aria-label"), "Prefill progress");
  assert.equal(progEl.getAttribute("aria-valuenow"), "0");
  assert.equal(progEl.firstChild.style.width, "0%");

  delete a.progress;
  delete a.progressPct;
  delete a.progressKind;
  a.content = "Done";
  h.api.patchActiveMessage();
  assert.equal(slotEl.innerHTML, "");
});

test("progressKind is excluded from WeakMap byte cache and persisted tree, and s.vision.loaded drift triggers /props reload", async () => {
  const h = createHarness([
    { role: "user", content: "Describe image" },
    { role: "assistant", content: "Working" },
  ]);
  const a = h.api.getMsgs()[1];

  // Baseline byte count without transient progress fields
  h.api.invalidateNodeBytes(a);
  const baseSer = h.api.serializeTree();
  assert.equal(baseSer.bytes, Buffer.byteLength(JSON.stringify(baseSer.data), "utf8"));

  // Attach transient progressKind/progress/progressPct and re-measure: must NOT change cached bytes or appear in clean tree
  a.progressKind = "vision_encoding";
  a.progress = "VISION ENCODING";
  a.progressPct = null;
  h.api.invalidateNodeBytes(a);
  const withTransient = h.api.serializeTree();
  assert.equal(withTransient.bytes, baseSer.bytes);
  assert.equal("progressKind" in withTransient.data.nodes[a.id], false);
  assert.equal("progress" in withTransient.data.nodes[a.id], false);
  assert.equal("progressPct" in withTransient.data.nodes[a.id], false);

  // s.vision.loaded drift in /v1/stats triggers loadProps() reload
  await new Promise((r) => setImmediate(r));
  h.api.clearInitProps();
  h.api.setServerProps({
    model: "deepseek-v4.1-flash",
    n_ctx: 32768,
    vision_loaded: false,
    modalities: { vision: false },
    speculation: { enabled: false, spec_k: 0 },
  });
  let propsCalls = 0;
  h.setFetch(async (url) => {
    const u = String(url);
    if (u.endsWith("/props")) {
      propsCalls++;
      return {
        ok: true,
        status: 200,
        json: async () => ({
          model: "deepseek-v4.1-flash",
          n_ctx: 32768,
          vision_loaded: true,
          modalities: { vision: true },
          speculation: { enabled: false, spec_k: 0 },
        }),
      };
    }
    if (u.endsWith("/v1/stats")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          model: "deepseek-v4.1-flash",
          phase: "idle",
          context_used: 0,
          context_max: 32768,
          requests: 1,
          last: { prompt_n: 10, cache_n: 0, prompt_ms: 20, predicted_n: 2, predicted_ms: 0.05 },
          spec: { enabled: false, k: 0 },
          vision: { loaded: true, proj_dim: 5120, max_image_tokens: 1024, last_images: 0, last_tokens: 0, last_encode_ms: 0, total_images: 0, total_encode_ms: 0 },
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  });
  await h.api.refreshStats();
  await new Promise((r) => setImmediate(r));
  assert.equal(propsCalls, 1, "vision.loaded drift in /v1/stats must trigger /props refresh");
  assert.equal(h.byId.get("lastspeed").textContent, "—", "sub-ms predicted_ms (< 1ms) must not spike #lastspeed");
  assert.equal(h.byId.get("e-decode").textContent, "2 TOK", "sub-ms predicted_ms (< 1ms) must omit tok/s in #e-decode");
  assert.equal(
    fs.readFileSync(HTML_PATH, "utf8").includes("setInterval("),
    false,
    "web/index.html must not reintroduce duplicate setInterval polling"
  );
});

test("503-to-200 startup recovery retries /props automatically and updates model, vision, telemetry, and max_tokens", async () => {
  const h = createHarness();
  await new Promise((r) => setImmediate(r));
  h.api.setServerProps(null);

  let mode = "503";
  let propsCalls = 0;
  h.setFetch(async (url) => {
    const u = String(url);
    if (u.endsWith("/props")) {
      propsCalls++;
      if (mode === "503") return { ok: false, status: 503, json: async () => ({}) };
      return {
        ok: true,
        status: 200,
        json: async () => ({
          model: "startup-model-v1",
          n_ctx: 16384,
          default_max_tokens: 2048,
          modalities: { vision: false },
          vision_loaded: false,
          speculation: { enabled: true, spec_k: 4 },
          quant_profile: { routed_gate_up: ["IQ1_S"], routed_down: ["IQ2_S"], shared: ["Q6_K"], token_embd: "Q6_K", engram: "IQ4_NL" },
          engram: { external: false, type: "IQ4_NL", cache_bytes: 256 * 1048576, mode: "exact", threads: 8 },
          dense_weights: { bytes: 4 * 1073741824, locked: true, token_embd_resident: true },
        }),
      };
    }
    if (mode === "503") return { ok: false, status: 503, json: async () => ({}) };
    return {
      ok: true,
      status: 200,
      json: async () => ({
        phase: "idle",
        model: "startup-model-v1",
        context_used: 0,
        context_max: 16384,
        requests: 0,
        last: {},
        spec: { enabled: true, active: false, k: 4 },
      }),
    };
  });

  await h.api.loadProps();
  await h.api.refreshStats();
  assert.equal(propsCalls, 1);
  assert.equal(h.api.getServerReachability(), "offline");
  assert.equal(h.byId.get("phase").textContent, "OFFLINE");
  assert.equal(h.byId.get("e-phase").textContent, "—");

  // Server finishes loading and returns 200.
  mode = "200";
  await h.api.refreshStats();
  await new Promise((r) => setImmediate(r));

  assert.equal(propsCalls, 2);
  assert.equal(h.api.getServerReachability(), "online");
  assert.equal(h.api.currentModel(), "startup-model-v1");
  assert.equal(h.api.prefs.max_tokens, 2048);
  assert.equal(h.byId.get("attach").disabled, true);
  assert.equal(h.byId.get("e-vision").textContent, "OFF");
  assert.equal(h.byId.get("e-spec").textContent, "ON · K=4");
  assert.equal(h.byId.get("e-quant").textContent, "IQ1_S / IQ4_NL");
  assert.equal(h.byId.get("d-q-rgu").textContent, "IQ1_S");
  assert.equal(h.byId.get("d-dense").textContent, "4.00 GIB · WIRED (MLOCK) · EMBD");
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes('"model":"startup-model-v1"'));
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes('"max_tokens":2048'));

  // Steady-state polling must NOT re-fetch /props.
  await h.api.refreshStats();
  await h.api.refreshStats();
  assert.equal(propsCalls, 2);
});

function makeFullStatsPayload(overrides = {}) {
  const GIB = 1073741824;
  return Object.assign({
    phase: "decode",
    model: "model-alpha",
    generated: 48,
    decode_tok_s: 16.5,
    context_used: 1200,
    context_max: 8192,
    requests: 7,
    last: { prompt_n: 1000, cache_n: 800, prompt_ms: 400, predicted_n: 48, predicted_ms: 2400 },
    cache: { hits: 180, misses: 20, hit_rate: 0.9, evictions: 5, prefetch_issued: 40, prefetch_used: 30 },
    arena: { bytes: 16 * GIB, slots: 1024, pinned: 256, resident: true },
    io: { bytes_read: 256 * 1048576, stream_bytes: 128 * 1048576, stall_ms: 14 },
    spec: { enabled: false, active: false, k: 0, steps: 12, drafts_accepted: 18, drafts_proposed: 30 },
    engram: { unique: 100, hit_rate: 0.85, bytes_read: 2400000, requests: 10, fetch_ms: 12.5, reads: 32 },
    memory: {
      total: 64 * GIB,
      available: 12 * GIB,
      wired: 38 * GIB,
      compressed: 3 * GIB,
      swap_used: 1 * GIB,
      self_footprint: 42 * GIB,
      pressure: true,
      pressure_reasons: ["swap"],
      swap_delta: 0.5 * GIB,
      compressed_delta: 0,
    },
  }, overrides);
}

function assertLiveTelemetryReset(h, oldModel) {
  // Header nodes
  assert.equal(h.byId.get("model").textContent, "—");
  assert.equal(h.byId.get("model").title, "");
  assert.equal(h.byId.get("ctx").textContent, "—");
  assert.equal(h.byId.get("ctxmax").textContent, "—");
  assert.equal(h.byId.get("lastspeed").textContent, "—");
  // Section 01: runtime
  assert.equal(h.byId.get("e-phase").textContent, "—");
  assert.equal(h.byId.get("e-prefill").textContent, "—");
  assert.equal(h.byId.get("e-decode").textContent, "—");
  assert.equal(h.byId.get("e-ctx").textContent, "—");
  assert.equal(h.byId.get("e-kv").textContent, "—");
  assert.equal(h.byId.get("e-req").textContent, "—");
  assert.equal(h.byId.get("e-vision").textContent, "—");
  assert.equal(h.byId.get("e-vision").title, "");
  // Section 02: expert cache
  assert.equal(h.byId.get("e-hit-rate").textContent, "—");
  assert.equal(h.byId.get("e-hit-bar").style.width, "0%");
  assert.equal(h.byId.get("e-hit-prog").getAttribute("aria-valuenow"), "0");
  assert.equal(h.byId.get("e-hits-misses").textContent, "—");
  assert.equal(h.byId.get("e-evictions").textContent, "—");
  assert.equal(h.byId.get("e-prefetch").textContent, "—");
  // Section 03: arena & SSD I/O
  assert.equal(h.byId.get("e-residency").textContent, "—");
  assert.equal(h.byId.get("e-arena").textContent, "—");
  assert.equal(h.byId.get("e-slots").textContent, "—");
  assert.equal(h.byId.get("e-ssd-read").textContent, "—");
  assert.equal(h.byId.get("e-io-stall").textContent, "—");
  // Section 04: speculation
  assert.equal(h.byId.get("e-spec-status").textContent, "—");
  assert.equal(h.byId.get("e-spec-steps").textContent, "—");
  assert.equal(h.byId.get("e-spec-drafts").textContent, "—");
  assert.equal(h.byId.get("e-spec-acc").textContent, "—");
  // Section 05: engram & memory + pressure alert
  assert.equal(h.byId.get("e-engram").textContent, "—");
  assert.equal(h.byId.get("d-engram-fetch").textContent, "—");
  assert.equal(h.byId.get("e-memory").textContent, "—");
  assert.equal(h.byId.get("d-ram").textContent, "—");
  assert.equal(h.byId.get("d-comp").textContent, "—");
  assert.equal(h.byId.get("e-pressure").hidden, true);
  assert.equal(h.byId.get("e-pressure").textContent, "MEMORY PRESSURE");
  // Module state & API box fallback
  assert.equal(h.api.getLastStatsModel(), "");
  assert.equal(h.api.getContextMax(), 0);
  assert.equal(h.api.currentModel(), "macseek");
  const curl = h.byId.get("api-curl").querySelector("code").textContent;
  assert.ok(curl.includes('"model":"macseek"'), `Expected fallback model in #api-curl, got: ${curl}`);
  if (oldModel) {
    assert.ok(!curl.includes(`"model":"${oldModel}"`), `Stale model ${oldModel} must not remain in #api-curl`);
  }
}

test("Model-A -> OFFLINE -> Model-B restart clears stale telemetry while preserving draft/staged and refreshes on recovery", async () => {
  const h = createHarness();
  await new Promise((r) => setImmediate(r));

  let state = "A";
  let propsCalls = 0;
  h.setFetch(async (url) => {
    const u = String(url);
    if (state === "OFFLINE") throw new Error("ECONNREFUSED");
    if (u.endsWith("/props")) {
      propsCalls++;
      if (state === "A") {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            model: "model-alpha",
            n_ctx: 8192,
            default_max_tokens: 1024,
            modalities: { vision: false },
            vision_loaded: false,
            speculation: { enabled: false, spec_k: 0 },
            quant_profile: { routed_gate_up: ["IQ1_S"], routed_down: ["IQ2_S"], shared: ["Q6_K"], token_embd: "Q6_K", engram: "IQ4_NL" },
            engram: { external: false, type: "IQ4_NL", cache_bytes: 128 * 1048576, mode: "exact", threads: 4 },
            dense_weights: { bytes: 2 * 1073741824, locked: false, token_embd_resident: false },
          }),
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          model: "model-beta-vision",
          n_ctx: 32768,
          default_max_tokens: 4096,
          modalities: { vision: true },
          vision_loaded: true,
          vision_limits: { max_images_per_request: 8 },
          speculation: { enabled: true, spec_k: 6 },
          quant_profile: { routed_gate_up: ["Q4_K"], routed_down: ["Q4_K"], shared: ["Q8_0"], token_embd: "Q8_0", engram: "Q4_0" },
          engram: { external: true, filename: "ext.gguf", type: "Q4_0", cache_bytes: 512 * 1048576, mode: "exact", threads: 16 },
          dense_weights: { bytes: 8 * 1073741824, locked: true, token_embd_resident: true },
        }),
      };
    }
    if (state === "A") {
      return {
        ok: true,
        status: 200,
        json: async () => makeFullStatsPayload({
          model: "model-alpha",
          context_max: 8192,
          vision: { loaded: false },
        }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ phase: "idle", model: "model-beta-vision", context_used: 0, context_max: 32768, requests: 0, last: {}, spec: { enabled: true, k: 6 } }),
    };
  });

  await h.api.loadProps();
  await h.api.refreshStats();
  assert.equal(propsCalls, 1);
  assert.equal(h.byId.get("e-vision").textContent, "OFF");
  assert.equal(h.byId.get("attach").disabled, true);
  assert.equal(h.api.isVisionLoaded(), false);
  // Confirm live stats nodes and #e-pressure are populated before disconnect.
  assert.equal(h.byId.get("model").textContent, "model-alpha");
  assert.equal(h.byId.get("model").title, "model-alpha");
  assert.equal(h.byId.get("ctx").textContent, "1,200");
  assert.equal(h.byId.get("ctxmax").textContent, "8,192");
  assert.equal(h.byId.get("lastspeed").textContent, "20.0 TOK/S");
  assert.equal(h.byId.get("e-hit-rate").textContent, "90.0%");
  assert.equal(h.byId.get("e-hit-bar").style.width, "90.0%");
  assert.equal(h.byId.get("e-hit-prog").getAttribute("aria-valuenow"), "90.0");
  assert.equal(h.byId.get("e-residency").textContent, "RESIDENT");
  assert.equal(h.byId.get("e-spec-status").textContent, "DISABLED");
  assert.equal(h.byId.get("e-engram").textContent, "85.0% HIT · 2.4 MB");
  assert.equal(h.byId.get("e-pressure").hidden, false);
  assert.ok(h.byId.get("e-pressure").textContent.includes("SWAP +512.0 MIB"));
  assert.equal(h.api.getLastStatsModel(), "model-alpha");
  assert.equal(h.api.getContextMax(), 8192);

  // Preserve composer draft text, staged images, and section 06 storage readout across OFFLINE.
  h.byId.get("e-storage").textContent = "IDB · 12.4 KB";
  h.byId.get("input").value = "draft prompt to keep";
  const img = { id: 9, name: "keep.png", type: "image/png", bytes: 100, width: 100, height: 100, dataUrl: "data:image/png;base64,AAAA" };
  h.api.setStaged([img]);

  // Go OFFLINE -> stale capability, diagnostics, and all 30 live stats nodes + #e-pressure must clear.
  state = "OFFLINE";
  await h.api.refreshStats();
  assert.equal(h.api.getServerReachability(), "offline");
  assert.equal(h.byId.get("phase").textContent, "OFFLINE");
  assertLiveTelemetryReset(h, "model-alpha");
  assert.equal(h.byId.get("e-spec").textContent, "—");
  assert.equal(h.byId.get("e-quant").textContent, "—");
  assert.equal(h.byId.get("d-q-rgu").textContent, "—");
  assert.equal(h.byId.get("d-q-rd").textContent, "—");
  assert.equal(h.byId.get("d-q-she").textContent, "—");
  assert.equal(h.byId.get("d-engram-cache").textContent, "—");
  assert.equal(h.byId.get("d-engram-src").textContent, "—");
  assert.equal(h.byId.get("d-dense").textContent, "—");
  assert.equal(h.byId.get("input").value, "draft prompt to keep");
  assert.equal(h.api.getStaged().length, 1);
  assert.equal(h.byId.get("e-storage").textContent, "IDB · 12.4 KB");

  // Fast /props reconnect before /v1/stats completes must immediately populate #model (text + title), #ctxmax, and #api-curl.
  state = "B";
  await h.api.loadProps();
  assert.equal(propsCalls, 2);
  assert.equal(h.byId.get("model").textContent, "model-beta-vision");
  assert.equal(h.byId.get("model").title, "model-beta-vision");
  assert.equal(h.byId.get("ctxmax").textContent, "32,768");
  assert.equal(h.api.getContextMax(), 32768);
  assert.equal(h.api.currentModel(), "model-beta-vision");
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes('"model":"model-beta-vision"'));

  // Subsequent /v1/stats poll completes recovery cleanly.
  await h.api.refreshStats();
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.currentModel(), "model-beta-vision");
  assert.equal(h.api.isVisionLoaded(), true);
  assert.equal(h.byId.get("attach").disabled, false);
  assert.equal(h.byId.get("e-vision").textContent, "ON · MAX 8 IMG");
  assert.equal(h.byId.get("e-spec").textContent, "ON · K=6");
  assert.equal(h.byId.get("e-quant").textContent, "Q4_K / Q4_0 · EXT");
  assert.equal(h.byId.get("d-engram-src").textContent, "EXTERNAL GGUF (Q4_0)");
  assert.equal(h.api.buildBody(false).model, "model-beta-vision");
  assert.equal(h.api.buildBody(false).max_tokens, 4096);
  assert.ok(h.byId.get("api-curl").querySelector("code").textContent.includes('"model":"model-beta-vision"'));
});

test("stats drift, in-flight guard, visibilitychange, currentModel fallback, and max_tokens Reset Defaults work as specified", async () => {
  const h = createHarness();
  await new Promise((r) => setImmediate(r));

  let propsCalls = 0;
  let resolveSlowProps = null;
  let slowMode = false;
  let statsPayload = { phase: "idle", model: "live-only-model", context_used: 0, context_max: 8192, requests: 0, last: {}, spec: { enabled: false, k: 0 } };
  let propsPayload = { model: "live-only-model", n_ctx: 8192, default_max_tokens: 2048, modalities: { vision: false }, speculation: { enabled: false, spec_k: 0 } };

  h.setFetch(async (url) => {
    const u = String(url);
    if (u.endsWith("/props")) {
      propsCalls++;
      if (slowMode) {
        await new Promise((r) => { resolveSlowProps = r; });
      }
      return { ok: true, status: 200, json: async () => propsPayload };
    }
    return { ok: true, status: 200, json: async () => statsPayload };
  });

  // 1. currentModel() falls back to live /v1/stats model when serverProps is null, and "macseek" when both unavailable.
  h.api.setServerProps(null);
  slowMode = true;
  await h.api.refreshStats();
  assert.equal(h.api.currentModel(), "live-only-model");
  assert.equal(propsCalls, 1);

  // 2. In-flight guard prevents overlapping /props requests from concurrent refreshStats or visibilitychange.
  await h.api.refreshStats();
  h.document.visibilityState = "visible";
  h.document.dispatchEvent({ type: "visibilitychange" });
  const dupPromise = h.api.loadProps();
  assert.equal(propsCalls, 1, "Concurrent poll ticks and visibilitychange must not overlap /props");

  // Resolve slow /props.
  slowMode = false;
  resolveSlowProps();
  await dupPromise;
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.prefs.max_tokens, 2048);

  // 3. visibilitychange to visible while online triggers guarded loadProps().
  h.document.visibilityState = "visible";
  h.document.dispatchEvent({ type: "visibilitychange" });
  await new Promise((r) => setImmediate(r));
  assert.equal(propsCalls, 2);

  // 4. Stats drift on context_max or spec.k triggers loadProps() without going offline.
  statsPayload = { phase: "idle", model: "live-only-model", context_used: 0, context_max: 16384, requests: 0, last: {}, spec: { enabled: true, k: 4 } };
  propsPayload = { model: "live-only-model", n_ctx: 16384, default_max_tokens: 3072, modalities: { vision: false }, speculation: { enabled: true, spec_k: 4 } };

  // User edits max_tokens before drift -> custom value must be preserved.
  const maxTokInput = h.byId.get("f-max_tokens");
  if (maxTokInput) {
    maxTokInput.value = "777";
    maxTokInput.dispatchEvent({ type: "input", target: maxTokInput });
  }
  await h.api.refreshStats();
  await new Promise((r) => setImmediate(r));
  assert.equal(propsCalls, 3);
  if (maxTokInput) {
    assert.equal(h.api.prefs.max_tokens, 777, "Custom max_tokens must survive server refresh");
  }

  // Clicking #resetdefaults restores tracking of server default_max_tokens.
  h.byId.get("resetdefaults").click();
  assert.equal(h.api.prefs.max_tokens, 3072);

  // Next server default change now syncs automatically again.
  statsPayload = { phase: "idle", model: "live-model-v2", context_used: 0, context_max: 16384, requests: 0, last: {}, spec: { enabled: true, k: 4 } };
  propsPayload = { model: "live-model-v2", n_ctx: 16384, default_max_tokens: 6144, modalities: { vision: false }, speculation: { enabled: true, spec_k: 4 } };
  await h.api.refreshStats();
  await new Promise((r) => setImmediate(r));
  assert.equal(propsCalls, 4);
  assert.equal(h.api.prefs.max_tokens, 6144);
});

test("Reset Defaults omits max_tokens from persisted prefs so server default_max_tokens still syncs after reload", async () => {
  const h1 = createHarness();
  await new Promise((r) => setImmediate(r));

  h1.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, status: 200, json: async () => ({ model: "m1", n_ctx: 8192, default_max_tokens: 2048 }) };
    }
    return { ok: true, status: 200, json: async () => ({ phase: "idle", model: "m1", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
  });
  await h1.api.loadProps();
  assert.equal(h1.api.prefs.max_tokens, 2048);

  // User edits max_tokens -> persisted to macseek.prefs and survives reload.
  const maxTokInput = h1.byId.get("f-max_tokens");
  maxTokInput.value = "777";
  maxTokInput.dispatchEvent({ type: "input", target: maxTokInput });
  const savedAfterEdit = JSON.parse(h1.storage.get("macseek.prefs"));
  assert.equal(savedAfterEdit.max_tokens, 777);

  const hReloadCustom = createHarness([], { prefs: savedAfterEdit });
  await new Promise((r) => setImmediate(r));
  hReloadCustom.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, status: 200, json: async () => ({ model: "m2", n_ctx: 16384, default_max_tokens: 6144 }) };
    }
    return { ok: true, status: 200, json: async () => ({ phase: "idle", model: "m2", context_used: 0, context_max: 16384, requests: 0, last: {} }) };
  });
  await hReloadCustom.api.loadProps();
  assert.equal(hReloadCustom.api.prefs.max_tokens, 777, "User-edited max_tokens must survive reload");

  // Click Reset Defaults -> max_tokens is omitted from persisted prefs so reload syncs with server default_max_tokens.
  hReloadCustom.byId.get("resetdefaults").click();
  const savedAfterReset = JSON.parse(hReloadCustom.storage.get("macseek.prefs"));
  assert.equal(Object.prototype.hasOwnProperty.call(savedAfterReset, "max_tokens"), false, "Reset Defaults must not persist max_tokens as user-edited");

  const hReloadAfterReset = createHarness([], { prefs: savedAfterReset });
  await new Promise((r) => setImmediate(r));
  hReloadAfterReset.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, status: 200, json: async () => ({ model: "m3", n_ctx: 32768, default_max_tokens: 8192 }) };
    }
    return { ok: true, status: 200, json: async () => ({ phase: "idle", model: "m3", context_used: 0, context_max: 32768, requests: 0, last: {} }) };
  });
  await hReloadAfterReset.api.loadProps();
  assert.equal(hReloadAfterReset.api.prefs.max_tokens, 8192, "After reload following Reset Defaults, server default_max_tokens must sync");
});

test("offline and 401 transitions clear stale serverProps vision capabilities and gate #attach until recovery", async () => {
  const h = createHarness();
  await new Promise((r) => setImmediate(r));

  let mode = "online";
  h.setFetch(async (url) => {
    const u = String(url);
    if (mode === "offline") throw new Error("ECONNREFUSED");
    if (mode === "401") return { ok: false, status: 401, json: async () => ({ error: { message: "Unauthorized" } }) };
    if (u.endsWith("/props")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          model: "vision-model",
          n_ctx: 16384,
          modalities: { vision: true },
          vision_loaded: true,
          vision_limits: { max_images_per_request: 4 },
        }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => makeFullStatsPayload({
        model: "vision-model",
        context_max: 16384,
        spec: { enabled: true, active: true, k: 4, steps: 20, drafts_accepted: 36, drafts_proposed: 50 },
        vision: { loaded: true, last_images: 2, last_tokens: 512, last_encode_ms: 45, total_images: 5, total_encode_ms: 120 },
      }),
    };
  });

  h.byId.get("e-storage").textContent = "IDB · 4.2 KB";
  h.byId.get("input").value = "keep draft across 401";
  h.api.setStaged([{ id: 1, name: "a.png", type: "image/png", bytes: 50, width: 32, height: 32, dataUrl: "data:image/png;base64,AAAA" }]);

  await h.api.loadProps();
  await h.api.refreshStats();
  assert.equal(h.api.isVisionLoaded(), true);
  assert.equal(h.byId.get("attach").disabled, false);
  assert.equal(h.byId.get("e-vision").textContent, "2 IMG · 512 TOK · 45 MS");
  assert.equal(h.byId.get("e-vision").title, "TOTAL 5 IMG · 120 MS");
  assert.equal(h.byId.get("e-pressure").hidden, false);

  // Transition to OFFLINE -> stale vision capabilities and all live telemetry must be cleared and #attach disabled.
  mode = "offline";
  await h.api.refreshStats();
  assert.equal(h.api.getServerProps(), null);
  assert.equal(h.api.getVisionEnabled(), null);
  assert.equal(h.api.isVisionLoaded(), false, "isVisionLoaded() must not stay true after OFFLINE");
  assert.equal(h.byId.get("attach").disabled, true, "#attach must be disabled while OFFLINE");
  assertLiveTelemetryReset(h, "vision-model");
  assert.equal(h.byId.get("input").value, "keep draft across 401");
  assert.equal(h.api.getStaged().length, 1);
  assert.equal(h.byId.get("e-storage").textContent, "IDB · 4.2 KB");

  // Recover online -> vision and live telemetry re-enable.
  mode = "online";
  await h.api.refreshStats();
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.isVisionLoaded(), true);
  assert.equal(h.byId.get("attach").disabled, false);
  assert.equal(h.byId.get("e-vision").title, "TOTAL 5 IMG · 120 MS");
  assert.equal(h.byId.get("e-pressure").hidden, false);

  // Transition to 401 via refreshStats -> stale vision capabilities and all live telemetry must be cleared.
  mode = "401";
  await h.api.refreshStats();
  assert.equal(h.api.getServerProps(), null);
  assert.equal(h.api.getVisionEnabled(), null);
  assert.equal(h.api.isVisionLoaded(), false, "isVisionLoaded() must not stay true after 401");
  assert.equal(h.byId.get("attach").disabled, true, "#attach must be disabled while AUTH REQUIRED");
  assert.equal(h.byId.get("phase").textContent, "AUTH REQUIRED");
  assertLiveTelemetryReset(h, "vision-model");
  assert.equal(h.byId.get("input").value, "keep draft across 401");
  assert.equal(h.api.getStaged().length, 1);
  assert.equal(h.byId.get("e-storage").textContent, "IDB · 4.2 KB");

  // Recover online via fast loadProps() before /v1/stats, then populate live stats again.
  mode = "online";
  await h.api.loadProps();
  assert.equal(h.byId.get("model").textContent, "vision-model");
  assert.equal(h.byId.get("model").title, "vision-model");
  assert.equal(h.byId.get("ctxmax").textContent, "16,384");
  await h.api.refreshStats();
  assert.equal(h.byId.get("e-vision").title, "TOTAL 5 IMG · 120 MS");
  assert.equal(h.byId.get("e-pressure").hidden, false);

  // Transition to 401 via loadProps() -> must perform the exact same full telemetry reset.
  mode = "401";
  await h.api.loadProps();
  assert.equal(h.api.getServerProps(), null);
  assert.equal(h.api.getVisionEnabled(), null);
  assert.equal(h.api.isVisionLoaded(), false, "isVisionLoaded() must not stay true after loadProps 401");
  assert.equal(h.byId.get("attach").disabled, true, "#attach must be disabled after loadProps 401");
  assert.equal(h.byId.get("phase").textContent, "AUTH REQUIRED");
  assertLiveTelemetryReset(h, "vision-model");
  assert.equal(h.byId.get("input").value, "keep draft across 401");
  assert.equal(h.api.getStaged().length, 1);
  assert.equal(h.byId.get("e-storage").textContent, "IDB · 4.2 KB");
});

test("stats scheduler enforces single-flight deduplication and coalesces pending refreshes on slow responses", async () => {
  const h = createHarness();
  await new Promise((r) => setImmediate(r));
  assert.equal(h.getIntervalCount(), 0, "web/index.html must not register any setInterval timers");

  let inFlight = 0;
  let maxConcurrent = 0;
  let statsCalls = 0;
  const resolvers = [];
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/stats")) {
      statsCalls++;
      inFlight++;
      maxConcurrent = Math.max(maxConcurrent, inFlight);
      const payload = await new Promise((resolve) => resolvers.push(resolve));
      inFlight--;
      return { ok: true, json: async () => payload };
    }
    return { ok: true, json: async () => ({}) };
  });

  // Start one slow /v1/stats request, then fire multiple overlapping explicit refreshStats() calls.
  const p1 = h.api.refreshStats();
  const p2 = h.api.refreshStats();
  const p3 = h.api.refreshStats();
  assert.equal(statsCalls, 1, "Only one /v1/stats request may be in flight at a time");
  assert.equal(h.getTimers().length, 0, "No stats timer should be scheduled while a fetch is in flight");

  // Resolve first request -> coalesced statsPending triggers exactly one trailing fetch.
  resolvers.shift()({ phase: "decode", decode_tok_s: 10.0, model: "m", context_used: 10, context_max: 4096, requests: 1, last: {} });
  await new Promise((r) => setImmediate(r));
  assert.equal(statsCalls, 2, "Multiple overlapping explicit refreshes must coalesce into one trailing fetch");
  assert.equal(maxConcurrent, 1, "Concurrent /v1/stats fetches must never exceed 1");

  // Resolve trailing request -> all awaiting callers complete with the latest DOM state and 1500 ms timer is armed.
  resolvers.shift()({ phase: "idle", model: "m", context_used: 20, context_max: 4096, requests: 2, last: {} });
  await Promise.all([p1, p2, p3]);
  assert.equal(h.byId.get("phase").textContent, "IDLE");
  assert.equal(h.byId.get("e-ctx").textContent, "20 / 4,096");
  assert.equal(h.byId.get("e-req").textContent, "2");
  assert.equal(h.getTimers().length, 1);
  assert.equal(h.getTimers()[0].ms, 1500);
});

test("stats scheduler polls at 700 ms during prefill, switches immediately to 1500 ms on first token, and makes 40 calls over 60 s decode", async () => {
  const h = createHarness();
  await new Promise((r) => setImmediate(r));

  let statsPhase = "prefill";
  let prefillDone = 512;
  let statsCalls = 0;
  let prefillStatsCalls = 0;
  let decodeStatsCalls = 0;

  const enc = new TextEncoder();
  const sseQueue = [];
  let releaseRead = null;
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return {
        ok: true,
        body: {
          getReader() {
            return {
              read() {
                if (sseQueue.length) return Promise.resolve(sseQueue.shift());
                return new Promise((resolve) => { releaseRead = resolve; });
              },
            };
          },
        },
      };
    }
    if (String(url).endsWith("/v1/stats")) {
      statsCalls++;
      if (statsPhase === "prefill") {
        prefillStatsCalls++;
        return {
          ok: true,
          json: async () => ({
            phase: "prefill",
            prefill_done: prefillDone,
            prefill_total: 2048,
            model: "ds41",
            context_used: 0,
            context_max: 4096,
            requests: 1,
            last: {},
          }),
        };
      }
      decodeStatsCalls++;
      return {
        ok: true,
        json: async () => ({
          phase: "decode",
          generated: decodeStatsCalls,
          decode_tok_s: 15.0,
          model: "ds41",
          context_used: 500,
          context_max: 4096,
          requests: 1,
          last: {},
        }),
      };
    }
    return { ok: true, json: async () => ({}) };
  });

  // Start generation (stays in prefill until we release first token).
  h.byId.get("input").value = "Long prompt";
  h.byId.get("composer").requestSubmit();
  await new Promise((r) => setImmediate(r));

  // Scheduler must switch to 700 ms cadence while prefillTarget is active.
  assert.ok(h.getTimers().some((t) => t.ms === 700), "Expected 700 ms timer during prefill");
  await h.advanceTimersBy(700);
  h.flushRaf();
  assert.equal(prefillStatsCalls, 1);
  const activeMsg = h.api.getMsgs()[h.api.getMsgs().length - 1];
  assert.equal(activeMsg.progress, "512 / 2,048");
  assert.equal(activeMsg.progressPct, 25);

  prefillDone = 1536;
  await h.advanceTimersBy(700);
  h.flushRaf();
  assert.equal(prefillStatsCalls, 2);
  assert.equal(activeMsg.progress, "1,536 / 2,048");
  assert.equal(activeMsg.progressPct, 75);

  // First streamed token arrives -> immediately clears prefillTarget/progress and switches to 1500 ms cadence.
  statsPhase = "decode";
  const pushChunk = (chunk) => {
    const item = chunk === null ? { value: undefined, done: true } : { value: enc.encode(chunk), done: false };
    if (releaseRead) {
      const fn = releaseRead;
      releaseRead = null;
      fn(item);
    } else {
      sseQueue.push(item);
    }
  };
  pushChunk(`data: ${JSON.stringify({ choices: [{ delta: { content: "Hello" } }] })}\n\n`);
  await new Promise((r) => setImmediate(r));
  h.flushRaf();

  assert.equal(activeMsg.progress, undefined);
  assert.equal(activeMsg.progressPct, undefined);
  assert.ok(!h.getTimers().some((t) => t.ms === 700), "700 ms prefill timer must stop immediately on first token");
  assert.ok(h.getTimers().some((t) => t.ms === 1500), "1500 ms decode timer must be active after first token");

  // Simulate 60 s of decode: 60000 / 1500 = 40 /v1/stats calls, zero discarded 700 ms polls.
  const callsBeforeDecode = statsCalls;
  await h.advanceTimersBy(60_000);
  assert.equal(statsCalls - callsBeforeDecode, 40, "60 s decode must emit exactly 40 /v1/stats calls at 1500 ms");
  assert.equal(decodeStatsCalls, 40);
  assert.equal(h.byId.get("phase").textContent, "DECODE 15.0 TOK/S");

  // Complete stream and confirm final refreshStats() fires.
  pushChunk(`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\n\n`);
  pushChunk(`data: [DONE]\n\n`);
  pushChunk(null);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getBusy(), false);
  assert.equal(statsCalls - callsBeforeDecode, 41, "Completion should trigger one final refreshStats()");
  assert.equal(h.getIntervalCount(), 0);
});

test("stats scheduler pauses when document.hidden is true (0 requests over 60 s) and refreshes immediately on visibilitychange", async () => {
  // Tab opened while already hidden makes zero initial requests and schedules zero timers.
  let hiddenStartCalls = 0;
  const hHidden = createHarness([], { hidden: true });
  hHidden.setFetch(async (url) => {
    if (String(url).endsWith("/v1/stats")) hiddenStartCalls++;
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
  });
  await hHidden.advanceTimersBy(60_000);
  assert.equal(hiddenStartCalls, 0);
  assert.equal(hHidden.getTimers().length, 0);

  // Visible tab pauses immediately when hidden and resumes immediately when visible again.
  const h = createHarness();
  await new Promise((r) => setImmediate(r));
  let statsCalls = 0;
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/stats")) {
      statsCalls++;
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 123, context_max: 4096, requests: statsCalls, last: {} }) };
    }
    return { ok: true, json: async () => ({}) };
  });

  // Hide tab -> pending 1500 ms timer is cleared; 60 s hidden produces 0 requests.
  assert.equal(h.getTimers().length, 1);
  h.setHidden(true);
  assert.equal(h.getTimers().length, 0, "Pending stats timer must be cleared when document becomes hidden");
  await h.advanceTimersBy(60_000);
  assert.equal(statsCalls, 0, "Hidden tab must send 0 /v1/stats requests over 60 s");

  // Explicit refreshStats() while hidden is also a no-op.
  await h.api.refreshStats();
  assert.equal(statsCalls, 0);

  // Unhide tab -> immediate refreshStats() runs and re-arms 1500 ms timer.
  h.setHidden(false);
  await new Promise((r) => setImmediate(r));
  assert.equal(statsCalls, 1, "Becoming visible must trigger an immediate /v1/stats refresh");
  assert.equal(h.byId.get("e-ctx").textContent, "123 / 4,096");
  assert.equal(h.byId.get("e-req").textContent, "1");
  assert.equal(h.getTimers().length, 1);
  assert.equal(h.getTimers()[0].ms, 1500);
});

test("aborting generation before first token clears prefillTarget and restores 1500 ms polling", async () => {
  const h = createHarness();
  await new Promise((r) => setImmediate(r));

  let abortSignal = null;
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      abortSignal = opts.signal;
      return new Promise((_, reject) => {
        abortSignal.addEventListener("abort", () => {
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        });
      });
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  h.byId.get("input").value = "Abort me";
  h.byId.get("composer").requestSubmit();
  await new Promise((r) => setImmediate(r));
  assert.ok(h.getTimers().some((t) => t.ms === 700), "Expected 700 ms timer during prefill before abort");

  // Abort via Escape before any token arrives.
  h.document.dispatchEvent({ type: "keydown", key: "Escape" });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(h.api.getBusy(), false);
  assert.ok(!h.getTimers().some((t) => t.ms === 700), "700 ms timer must not persist after prefill abort");
  assert.ok(h.getTimers().some((t) => t.ms === 1500), "Scheduler must return to 1500 ms after abort");
});

test("serializeTree() byte cache stays exact across add, edit, generate, dismiss, branch switch, delete, trim, and clear", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });
  const enc = new TextEncoder();
  const assertExactBytes = (label) => {
    const { data, bytes } = h.api.serializeTree();
    const expected = enc.encode(JSON.stringify(data)).length;
    assert.equal(bytes, expected, `serializeTree().bytes mismatch at ${label}`);
    assert.equal(h.api.getStorageState().bytes, expected, `storageState.bytes mismatch at ${label}`);
  };

  // 1. Add user node with multi-byte UTF-8 + attachment
  const u1 = h.api.addNode(null, {
    role: "user",
    content: "Hello 世界 🚀 café",
    attachments: [{ name: "notes.txt", size: 24, text: "line 1\n日本語テスト", tokens: 8, exact: true }],
  });
  await h.api.save();
  assertExactBytes("initial user add");

  // 2. Streaming generation completion mutates assistant node in place
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Thinking… 🧠" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Answer: αβγ" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h.api.generate();
  await h.api.getPersistQueue();
  assertExactBytes("after generate completion");

  // 3. Error dismiss mutates assistant node in place
  const activePath = h.api.getMsgs();
  const a1 = activePath[1];
  a1.error = "Temporary backend timeout";
  a1.errorOverflow = false;
  h.api.invalidateNodeBytes(a1);
  await h.api.save();
  assertExactBytes("with error before dismiss");

  const dismissBtn = { dataset: { act: "dismiss", id: a1.id, i: "1" }, closest: () => dismissBtn };
  h.log.dispatchEvent({ type: "click", target: dismissBtn });
  await h.api.getPersistQueue();
  assert.equal(a1.error, undefined);
  assertExactBytes("after error dismiss");

  // 4. Add sibling branch (simulating inline edit / regen) and switch branches
  const a2 = h.api.addNode(u1.id, { role: "assistant", content: "Second branch reply 🌟" });
  await h.api.save();
  assertExactBytes("after sibling branch add");

  const prevBtn = { dataset: { act: "prev", id: a2.id, i: "1" }, closest: () => prevBtn };
  h.log.dispatchEvent({ type: "click", target: prevBtn });
  await h.api.getPersistQueue();
  assert.equal(h.api.getTree().activeLeafId, a1.id);
  assertExactBytes("after branch switch prev");

  const nextBtn = { dataset: { act: "next", id: a1.id, i: "1" }, closest: () => nextBtn };
  h.log.dispatchEvent({ type: "click", target: nextBtn });
  await h.api.getPersistQueue();
  assert.equal(h.api.getTree().activeLeafId, a2.id);
  assertExactBytes("after branch switch next");

  // 5. Add second turn and trim oldest turn
  const u2 = h.api.addNode(a2.id, { role: "user", content: "Follow-up" });
  h.api.addNode(u2.id, { role: "assistant", content: "Follow-up reply" });
  await h.api.save();
  assertExactBytes("after second turn");

  h.api.trimOldestTurn(false);
  await h.api.save();
  assertExactBytes("after trimOldestTurn");

  // 6. Delete subtree
  const delBtn = { dataset: { act: "del", id: h.api.getMsgs()[1].id, i: "1" }, closest: () => delBtn };
  h.log.dispatchEvent({ type: "click", target: delBtn });
  await h.api.getPersistQueue();
  assertExactBytes("after deleteSubtree");

  // 7. Clear chat (#newchat double-click)
  const newchat = h.byId.get("newchat");
  newchat.click();
  newchat.click();
  await h.api.getPersistQueue();
  assertExactBytes("after clear chat");
  assert.ok(h.byId.get("e-storage").textContent.startsWith("IDB · "));
});

test("branch switches and child additions do not re-stringify unchanged image or attachment nodes", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });
  const imgSentinel = "data:image/png;base64," + "A".repeat(4096);
  const attSentinel = "ATTACHMENT_PAYLOAD_" + "B".repeat(4096);

  const rootUser = h.api.addNode(null, {
    role: "user",
    content: "Inspect these",
    images: [{ id: "img1", name: "photo.png", type: "image/png", bytes: 4096, width: 100, height: 100, dataUrl: imgSentinel }],
    attachments: [{ name: "huge.txt", size: 4096, text: attSentinel, tokens: 1000, exact: true }],
  });
  const branchA = h.api.addNode(rootUser.id, { role: "assistant", content: "Branch A" });
  const branchB = h.api.addNode(rootUser.id, { role: "assistant", content: "Branch B" });
  await h.api.save();
  // Let startup async tasks (initStorage/loadProps) settle before spying on JSON.stringify.
  await new Promise((r) => setImmediate(r));

  // Spy on JSON.stringify inside the VM context.
  const origStringify = h.vmJSON.stringify;
  const serializedPayloads = [];
  h.vmJSON.stringify = function (val, ...rest) {
    const out = origStringify.call(this, val, ...rest);
    serializedPayloads.push(out);
    return out;
  };

  try {
    // Switch branch B -> A -> B (mutates rootUser.lastChildId via markPathToRoot)
    h.api.getTree().activeLeafId = branchA.id;
    h.api.markPathToRoot(branchA.id);
    await h.api.save();

    h.api.getTree().activeLeafId = branchB.id;
    h.api.markPathToRoot(branchB.id);
    await h.api.save();

    // Add a new sibling branch under rootUser (mutates rootUser.children & rootUser.lastChildId)
    h.api.addNode(rootUser.id, { role: "assistant", content: "Branch C" });
    await h.api.save();
  } finally {
    h.vmJSON.stringify = origStringify;
  }

  for (const raw of serializedPayloads) {
    assert.ok(!raw.includes(imgSentinel), "Unchanged image node must not be re-stringified on branch switch or child add");
    assert.ok(!raw.includes(attSentinel), "Unchanged attachment node must not be re-stringified on branch switch or child add");
  }

  const { data, bytes } = h.api.serializeTree();
  const expected = new TextEncoder().encode(JSON.stringify(data)).length;
  assert.equal(bytes, expected);
});

test("exportTranscript() calls JSON.stringify once and strips transient progress fields", () => {
  const blobParts = [];
  class MockBlob {
    constructor(parts, opts) {
      this.parts = parts;
      this.type = opts && opts.type;
      blobParts.push(...parts);
    }
  }
  const h = createHarness([], {
    Blob: MockBlob,
    URL: { createObjectURL: () => "blob:test-export", revokeObjectURL: () => {} },
  });
  const u = h.api.addNode(null, { role: "user", content: "Export me" });
  const a = h.api.addNode(u.id, { role: "assistant", content: "Done", progress: "10 / 20", progressPct: 50 });

  const origStringify = h.vmJSON.stringify;
  let stringifyCalls = 0;
  h.vmJSON.stringify = function (...args) {
    stringifyCalls++;
    return origStringify.apply(this, args);
  };
  try {
    h.api.exportTranscript();
  } finally {
    h.vmJSON.stringify = origStringify;
  }

  assert.equal(stringifyCalls, 1, "exportTranscript() must call JSON.stringify exactly once");
  assert.equal(blobParts.length, 1);
  const parsed = JSON.parse(blobParts[0]);
  assert.equal(parsed.version, 2);
  assert.equal(parsed.nodes[a.id].content, "Done");
  assert.equal(parsed.nodes[a.id].progress, undefined);
  assert.equal(parsed.nodes[a.id].progressPct, undefined);
});

test("stripAttachmentTextFromTreeData() on quota fallback updates storageState.bytes without re-stringifying unstripped nodes", async () => {
  const idb = makeMockIndexedDB({ maxPutBytes: 3000 });
  const h = createHarness([], { indexedDB: idb.indexedDB });
  const imgSentinel = "data:image/png;base64," + "Z".repeat(512);
  const u1 = h.api.addNode(null, {
    role: "user",
    content: "Keep image",
    images: [{ id: "img1", name: "a.png", type: "image/png", bytes: 512, width: 10, height: 10, dataUrl: imgSentinel }],
  });
  h.api.addNode(u1.id, {
    role: "user",
    content: "Large attachment",
    attachments: [{ name: "big.txt", size: 5000, text: "x".repeat(5000), tokens: 1250, exact: true }],
  });

  // Prime cache for both nodes and let startup async tasks settle.
  h.api.serializeTree();
  await new Promise((r) => setImmediate(r));

  const origStringify = h.vmJSON.stringify;
  const serializedPayloads = [];
  h.vmJSON.stringify = function (val, ...rest) {
    const out = origStringify.call(this, val, ...rest);
    serializedPayloads.push(out);
    return out;
  };
  try {
    await h.api.save();
  } finally {
    h.vmJSON.stringify = origStringify;
  }

  assert.equal(h.api.getStorageState().mode, "idb");
  const storedTree = readMockV3Tree(idb);
  const expectedCompactBytes = new TextEncoder().encode(JSON.stringify(storedTree)).length;
  assert.equal(h.api.getStorageState().bytes, expectedCompactBytes, "storageState.bytes must match compacted payload");
  for (const raw of serializedPayloads) {
    assert.ok(!raw.includes(imgSentinel), "Unstripped image node must not be re-stringified during quota compaction");
  }
});

test("serializeTree() falls back to string .length when TextEncoder is unavailable", () => {
  const h = createHarness([], { TextEncoder: undefined });
  h.api.addNode(null, { role: "user", content: "こんにちは 🚀" });
  const { data, bytes } = h.api.serializeTree();
  assert.equal(bytes, JSON.stringify(data).length);
});

test("inline edit preserves and deep-clones assistant tool_calls including tool-only turns with empty content", async () => {
  const toolCalls = [
    { id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"SF"}' } },
  ];
  const h = createHarness([
    { role: "user", content: "What is the weather?" },
    { role: "assistant", content: "", tool_calls: toolCalls },
  ]);

  const origAssistant = h.api.getMsgs()[1];
  assert.equal(origAssistant.role, "assistant");
  assert.equal(origAssistant.content, "");
  assert.equal(origAssistant.tool_calls.length, 1);

  // Enter inline edit on the tool-only assistant message and save with empty content.
  const editBtn = { dataset: { act: "edit", id: origAssistant.id }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  const ta1 = h.api.findInlineEditor(origAssistant.id);
  assert.ok(ta1, "Expected inline editor textarea for assistant message");
  ta1.value = "";
  const saveBtn1 = { dataset: { act: "save-edit", id: origAssistant.id }, closest: () => saveBtn1 };
  h.log.dispatchEvent({ type: "click", target: saveBtn1 });
  await new Promise((r) => setImmediate(r));

  const sibling1 = h.api.getMsgs()[1];
  assert.notEqual(sibling1.id, origAssistant.id, "Empty-content save must succeed for tool-only assistant turn");
  assert.equal(sibling1.content, "");
  assert.deepEqual(JSON.parse(JSON.stringify(sibling1.tool_calls)), toolCalls);
  assert.notStrictEqual(sibling1.tool_calls, origAssistant.tool_calls, "tool_calls array must be cloned");
  assert.notStrictEqual(sibling1.tool_calls[0], origAssistant.tool_calls[0], "tool_call object must be cloned");
  assert.notStrictEqual(sibling1.tool_calls[0].function, origAssistant.tool_calls[0].function, "nested function object must be cloned");

  // Mutating original branch's tool_calls must not affect the new sibling branch.
  origAssistant.tool_calls[0].function.arguments = '{"city":"NYC"}';
  assert.equal(sibling1.tool_calls[0].function.arguments, '{"city":"SF"}');

  // Editing with non-empty text also preserves tool_calls.
  const editBtn2 = { dataset: { act: "edit", id: sibling1.id }, closest: () => editBtn2 };
  h.log.dispatchEvent({ type: "click", target: editBtn2 });
  const ta2 = h.api.findInlineEditor(sibling1.id);
  ta2.value = "Checking forecast...";
  const saveBtn2 = { dataset: { act: "save-edit", id: sibling1.id }, closest: () => saveBtn2 };
  h.log.dispatchEvent({ type: "click", target: saveBtn2 });
  await new Promise((r) => setImmediate(r));

  const sibling2 = h.api.getMsgs()[1];
  assert.notEqual(sibling2.id, sibling1.id);
  assert.equal(sibling2.content, "Checking forecast...");
  assert.deepEqual(JSON.parse(JSON.stringify(sibling2.tool_calls)), toolCalls);
});

test("SAVE & SEND, tool-submit, tool-continue-all, and tool-continue enforce overflow guards with includeDraft=false and submitChecking", async () => {
  const h = createHarness([
    { role: "user", content: "hi" },
  ]);
  let chatCalls = 0;
  let tokenizePayloads = [];
  let releaseTokenize = null;

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 100, tokenize: true }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      const body = JSON.parse(opts.body);
      tokenizePayloads.push(body);
      if (releaseTokenize) {
        await new Promise((resolve) => {
          const fn = releaseTokenize;
          releaseTokenize = () => { fn(); resolve(); };
        });
      }
      const totalChars = (body.messages || []).reduce((s, m) => s + String(m.content || "").length, 0);
      return { ok: true, json: async () => ({ count: totalChars, context_max: 100, remaining: Math.max(0, 100 - totalChars) }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] })}\n\n`, `data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 100, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));

  // Unrelated overflowing composer draft must NOT block SAVE & SEND on a short edit.
  h.byId.get("input").value = "d".repeat(250);
  const u0 = h.api.getMsgs()[0];
  const editBtn = { dataset: { act: "edit", id: u0.id }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  h.api.findInlineEditor(u0.id).value = "short edit";
  const saveSendBtn = { dataset: { act: "save-send", id: u0.id }, closest: () => saveSendBtn };
  h.log.dispatchEvent({ type: "click", target: saveSendBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(chatCalls, 1, "Unrelated #input draft must not block SAVE & SEND");
  assert.ok(tokenizePayloads.some((p) => p.messages.every((m) => !String(m.content).includes("dddddddd"))));

  // Overflowing SAVE & SEND keeps the edited node saved but blocks generate().
  const u1 = h.api.getMsgs()[0];
  const editBtn2 = { dataset: { act: "edit", id: u1.id }, closest: () => editBtn2 };
  h.log.dispatchEvent({ type: "click", target: editBtn2 });
  const bigPrompt = "x".repeat(150);
  h.api.findInlineEditor(u1.id).value = bigPrompt;
  const saveSendBtn2 = { dataset: { act: "save-send", id: u1.id }, closest: () => saveSendBtn2 };
  h.log.dispatchEvent({ type: "click", target: saveSendBtn2 });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(chatCalls, 1, "Overflowing SAVE & SEND must not call /v1/chat/completions");
  assert.equal(h.api.isOverflow(), true);
  assert.equal(h.api.getMsgs()[0].content, bigPrompt, "Edited node must remain saved on overflow");

  // Reset to a short conversation with tool_calls for tool-submit / tool-continue-all / tool-continue.
  h.api.setMsgs([
    { role: "user", content: "run tools" },
    {
      role: "assistant",
      content: "",
      tool_calls: [
        { id: "c1", type: "function", function: { name: "f1", arguments: "{}" } },
        { id: "c2", type: "function", function: { name: "f2", arguments: "{}" } },
      ],
    },
  ]);
  h.api.render();
  const aNode = h.api.getMsgs()[1];

  // tool-submit with overflowing tool result keeps the saved tool node and skips generate().
  h.api.toolDrafts[`${aNode.id}:c1`] = "t".repeat(150);
  const toolSubmitBtn = { dataset: { act: "tool-submit", id: aNode.id, callId: "c1" }, closest: (s) => (s === "button[data-act]" ? toolSubmitBtn : null) };
  h.log.dispatchEvent({ type: "click", target: toolSubmitBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(chatCalls, 1, "Overflowing tool-submit must block generate()");
  assert.equal(h.api.isOverflow(), true);
  assert.equal(h.api.getMsgs().length, 3, "Tool node from tool-submit must remain saved");
  assert.equal(h.api.getMsgs()[2].role, "tool");

  // tool-continue on an already overflowing path must also block generate().
  const toolContBtn = { dataset: { act: "tool-continue", id: aNode.id }, closest: () => toolContBtn };
  h.log.dispatchEvent({ type: "click", target: toolContBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(chatCalls, 1, "Overflowing tool-continue must block generate()");

  // tool-continue-all with overflowing tool results keeps saved tool nodes and blocks generate().
  h.api.setMsgs([
    { role: "user", content: "run tools" },
    {
      role: "assistant",
      content: "",
      tool_calls: [
        { id: "c1", type: "function", function: { name: "f1", arguments: "{}" } },
        { id: "c2", type: "function", function: { name: "f2", arguments: "{}" } },
      ],
    },
  ]);
  h.api.render();
  const aNode2 = h.api.getMsgs()[1];
  h.api.toolDrafts[`${aNode2.id}:c1`] = "a".repeat(60);
  h.api.toolDrafts[`${aNode2.id}:c2`] = "b".repeat(60);
  const toolContAllBtn = { dataset: { act: "tool-continue-all", id: aNode2.id }, closest: () => toolContAllBtn };
  h.log.dispatchEvent({ type: "click", target: toolContAllBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(chatCalls, 1, "Overflowing tool-continue-all must block generate()");
  assert.equal(h.api.getMsgs().length, 4, "Both tool nodes from tool-continue-all must remain saved");

  // Concurrent tool-submit clicks while /v1/tokenize is pending must be guarded by submitChecking.
  h.api.setMsgs([
    { role: "user", content: "run tool" },
    {
      role: "assistant",
      content: "",
      tool_calls: [{ id: "c1", type: "function", function: { name: "f1", arguments: "{}" } }],
    },
  ]);
  h.api.render();
  const aNode3 = h.api.getMsgs()[1];
  h.api.toolDrafts[`${aNode3.id}:c1`] = "short";
  let released = false;
  releaseTokenize = () => { released = true; };
  const submitBtnA = { dataset: { act: "tool-submit", id: aNode3.id, callId: "c1" }, closest: (s) => (s === "button[data-act]" ? submitBtnA : null) };
  h.log.dispatchEvent({ type: "click", target: submitBtnA });
  // Second click before /v1/tokenize resolves should be ignored by submitChecking.
  h.log.dispatchEvent({ type: "click", target: submitBtnA });
  assert.equal(h.api.getMsgs().length, 3, "Concurrent tool-submit must not add duplicate tool node");
  const doneFn = releaseTokenize;
  releaseTokenize = null;
  doneFn();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(released, true);
  assert.equal(chatCalls, 2, "Non-overflowing tool-submit should proceed even with overflowing #input draft");
});

test("vision validation blocks SAVE & SEND and tool-submit when history contains images and vision is disabled", async () => {
  const img = { id: 1, name: "pic.png", type: "image/png", bytes: 16, width: 100, height: 100, dataUrl: "data:image/png;base64,AAAA" };
  const h = createHarness([
    { role: "user", content: "describe", images: [img] },
    {
      role: "assistant",
      content: "",
      tool_calls: [{ id: "c1", type: "function", function: { name: "lookup", arguments: "{}" } }],
    },
  ]);
  let chatCalls = 0;

  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 4096, modalities: { vision: false } }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getVisionEnabled(), false);

  // tool-submit keeps tool node, shows attach-err, and skips generate().
  const aNode = h.api.getMsgs()[1];
  h.api.toolDrafts[`${aNode.id}:c1`] = "result";
  const toolSubmitBtn = { dataset: { act: "tool-submit", id: aNode.id, callId: "c1" }, closest: (s) => (s === "button[data-act]" ? toolSubmitBtn : null) };
  h.log.dispatchEvent({ type: "click", target: toolSubmitBtn });
  await new Promise((r) => setImmediate(r));

  assert.equal(chatCalls, 0, "tool-submit must be blocked when history has images and vision is disabled");
  assert.equal(h.api.getMsgs().length, 3, "Tool node must remain saved when vision guard blocks send");
  assert.equal(h.byId.get("attach-err").classList.contains("show"), true);
  assert.ok(h.byId.get("attach-err-msg").textContent.includes("VISION DISABLED"));

  // SAVE & SEND on the image user message keeps the edited sibling, shows attach-err, and skips generate().
  const uNode = h.api.getMsgs()[0];
  const editBtn = { dataset: { act: "edit", id: uNode.id }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  h.api.findInlineEditor(uNode.id).value = "describe again";
  const saveSendBtn = { dataset: { act: "save-send", id: uNode.id }, closest: () => saveSendBtn };
  h.log.dispatchEvent({ type: "click", target: saveSendBtn });
  await new Promise((r) => setImmediate(r));

  assert.equal(chatCalls, 0, "SAVE & SEND must be blocked when history has images and vision is disabled");
  assert.equal(h.api.getMsgs()[0].content, "describe again", "Edited user node must remain saved");
  assert.equal(h.byId.get("attach-err").classList.contains("show"), true);
});

test("blocked SAVE & SEND still refreshes token budget for newly saved active path", async () => {
  const img = { id: 1, name: "pic.png", type: "image/png", bytes: 16, width: 100, height: 100, dataUrl: "data:image/png;base64,AAAA" };
  const h = createHarness([
    { role: "user", content: "short", images: [img] },
  ]);
  let tokenizeCalls = 0;
  let lastTokenizedContent = "";
  let chatCalls = 0;

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 4096, tokenize: true, modalities: { vision: false } }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      tokenizeCalls++;
      const body = JSON.parse(opts.body);
      const first = body.messages && body.messages[0];
      lastTokenizedContent = typeof first?.content === "string"
        ? first.content
        : (Array.isArray(first?.content) ? first.content.map((b) => b.text || "").join("") : "");
      return { ok: true, json: async () => ({ count: lastTokenizedContent.length, context_max: 4096 }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));
  const beforeCalls = tokenizeCalls;

  const uNode = h.api.getMsgs()[0];
  const editBtn = { dataset: { act: "edit", id: uNode.id }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  h.api.findInlineEditor(uNode.id).value = "updated prompt after blocked save-send";
  const saveSendBtn = { dataset: { act: "save-send", id: uNode.id }, closest: () => saveSendBtn };
  h.log.dispatchEvent({ type: "click", target: saveSendBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(chatCalls, 0, "Vision-disabled guard must still block generate()");
  assert.ok(tokenizeCalls > beforeCalls, "Blocked SAVE & SEND must still trigger scheduleBudget(true) to refresh budget");
  assert.equal(lastTokenizedContent, "updated prompt after blocked save-send");
  assert.equal(h.api.getBudgetState().count, "updated prompt after blocked save-send".length);
});

test("invalid tools JSON or schema blocks SAVE & SEND, tool-submit, and tool-continue-all before mutating tree", async () => {
  const h = createHarness([
    { role: "user", content: "original prompt" },
    {
      role: "assistant",
      content: "",
      tool_calls: [
        { id: "c1", type: "function", function: { name: "f1", arguments: "{}" } },
        { id: "c2", type: "function", function: { name: "f2", arguments: "{}" } },
      ],
    },
  ]);

  let chatCalls = 0;
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
  });

  // Configure invalid tools JSON.
  h.api.prefs.tools = "{invalid json";
  h.api.renderToolsStatus();

  const u0 = h.api.getMsgs()[0];
  const a0 = h.api.getMsgs()[1];

  // SAVE & SEND must NOT create a new sibling node when tools JSON is invalid.
  const editBtn = { dataset: { act: "edit", id: u0.id }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  h.api.findInlineEditor(u0.id).value = "mutated prompt";
  const saveSendBtn = { dataset: { act: "save-send", id: u0.id }, closest: () => saveSendBtn };
  h.log.dispatchEvent({ type: "click", target: saveSendBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(Object.keys(h.api.getTree().nodes).length, 2, "SAVE & SEND must not mutate tree when tools JSON is invalid");
  assert.equal(h.api.getMsgs()[0].content, "original prompt");
  assert.equal(chatCalls, 0);

  // tool-submit must NOT add a tool node or clear toolDrafts when tools JSON is invalid.
  h.api.toolDrafts[`${a0.id}:c1`] = "draft1";
  const toolSubmitBtn = { dataset: { act: "tool-submit", id: a0.id, callId: "c1" }, closest: (s) => (s === "button[data-act]" ? toolSubmitBtn : null) };
  h.log.dispatchEvent({ type: "click", target: toolSubmitBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getMsgs().length, 2, "tool-submit must not add tool node when tools JSON is invalid");
  assert.equal(h.api.toolDrafts[`${a0.id}:c1`], "draft1", "tool-submit must preserve tool draft when blocked pre-mutation");

  // Fix tools JSON, break JSON schema, and verify tool-continue-all does NOT mutate tree.
  h.api.prefs.tools = "";
  h.api.renderToolsStatus();
  h.api.prefs.output_format = "json_schema";
  h.api.prefs.schema_body = "{not valid schema";
  h.api.updateSchemaUI();
  h.api.toolDrafts[`${a0.id}:c2`] = "draft2";
  const toolContAllBtn = { dataset: { act: "tool-continue-all", id: a0.id }, closest: () => toolContAllBtn };
  h.log.dispatchEvent({ type: "click", target: toolContAllBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getMsgs().length, 2, "tool-continue-all must not add tool nodes when schema is invalid");
  assert.equal(h.api.toolDrafts[`${a0.id}:c1`], "draft1");
  assert.equal(h.api.toolDrafts[`${a0.id}:c2`], "draft2");
  assert.equal(chatCalls, 0);
});

test("copy handler copies full serialized user prompt including text attachments", async () => {
  const toolCalls = [{ id: "call_1", type: "function", function: { name: "ping", arguments: "{}" } }];
  const h = createHarness([
    {
      role: "user",
      content: "",
      attachments: [{ name: "only.txt", size: 11, text: "hello world" }],
    },
    {
      role: "user",
      content: "Please review",
      attachments: [{ name: "app.js", size: 12, text: "const x = 1;" }],
    },
    {
      role: "assistant",
      content: "",
      tool_calls: toolCalls,
    },
    {
      role: "tool",
      tool_call_id: "call_1",
      content: '{"ok":true}',
    },
  ]);

  const path = h.api.getMsgs();

  // Attachment-only user message copies formatted attachment block (not empty string).
  const copy0 = { dataset: { act: "copy", id: path[0].id }, textContent: "COPY", closest: () => copy0 };
  h.log.dispatchEvent({ type: "click", target: copy0 });
  await new Promise((r) => setImmediate(r));
  assert.equal(h.copied[0], "### File: only.txt\n```txt\nhello world\n```");

  // User message with attachment + text copies both via serializeUserText.
  const copy1 = { dataset: { act: "copy", id: path[1].id }, textContent: "COPY", closest: () => copy1 };
  h.log.dispatchEvent({ type: "click", target: copy1 });
  await new Promise((r) => setImmediate(r));
  assert.equal(h.copied[1], "### File: app.js\n```js\nconst x = 1;\n```\n\nPlease review");

  // Assistant tool-only message keeps JSON tool_calls fallback.
  const copy2 = { dataset: { act: "copy", id: path[2].id }, textContent: "COPY", closest: () => copy2 };
  h.log.dispatchEvent({ type: "click", target: copy2 });
  await new Promise((r) => setImmediate(r));
  assert.equal(h.copied[2], JSON.stringify(toolCalls, null, 2));

  // Tool message keeps raw content.
  const copy3 = { dataset: { act: "copy", id: path[3].id }, textContent: "COPY", closest: () => copy3 };
  h.log.dispatchEvent({ type: "click", target: copy3 });
  await new Promise((r) => setImmediate(r));
  assert.equal(h.copied[3], '{"ok":true}');
});

test("streaming freezes completed markdown blocks with stable DOM identity and flattens tail on finalization", () => {
  const h = createHarness();
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "" });
  h.api.appendMessage(a, 0, true);
  const contentSlot = h.log.children[0].querySelector(".slot-content");

  // Frame 1: heading + first paragraph + blank line commits both blocks, leaving empty tail.
  a.content += "# Overview\nFirst paragraph.\n\n";
  h.api.patchActiveMessage();
  assert.equal(contentSlot.innerHTMLWrites, 0, ".slot-content.innerHTML must not be rewritten during incremental streaming");
  const headingNode = contentSlot.children[0];
  const paraNode = contentSlot.children[1];
  const tailNode = contentSlot.querySelector(".slot-content-tail");
  assert.equal(headingNode.tagName, "H3");
  assert.equal(paraNode.tagName, "P");
  assert.ok(tailNode, "Expected .slot-content-tail during live streaming");

  // Frame 2: open code fence stays in tail while committed nodes keep identity.
  a.content += "```js\nconst x = 1;\n";
  h.api.patchActiveMessage();
  assert.strictEqual(contentSlot.children[0], headingNode, "Committed heading must keep DOM identity");
  assert.strictEqual(contentSlot.children[1], paraNode, "Committed paragraph must keep DOM identity");
  assert.strictEqual(contentSlot.children[2], tailNode, "Tail container must keep DOM identity");
  assert.ok(tailNode.innerHTML.includes("const x = 1;"));

  // Frame 3: closing fence commits <pre>, and a trailing paragraph stays in tail.
  a.content += "```\n\nFinal **summary**";
  h.api.patchActiveMessage();
  const preNode = contentSlot.children[2];
  assert.strictEqual(contentSlot.children[0], headingNode);
  assert.strictEqual(contentSlot.children[1], paraNode);
  assert.equal(preNode.tagName, "PRE");
  assert.strictEqual(contentSlot.children[3], tailNode);
  assert.equal(tailNode.innerHTML, "<p>Final <b>summary</b></p>");

  // Frame 4: appending to trailing paragraph updates only tailNode without touching committed nodes.
  a.content += " line.";
  h.api.patchActiveMessage();
  assert.strictEqual(contentSlot.children[0], headingNode);
  assert.strictEqual(contentSlot.children[1], paraNode);
  assert.strictEqual(contentSlot.children[2], preNode);
  assert.equal(tailNode.innerHTML, "<p>Final <b>summary</b> line.</p>");

  // Finalization flattens tailNode directly into .slot-content and matches md(a.content) exactly.
  h.api.finalizeActiveMessage();
  assert.equal(contentSlot.querySelector(".slot-content-tail"), null, "Finalized message must not retain .slot-content-tail");
  assert.strictEqual(contentSlot.children[0], headingNode, "Committed heading must survive finalization");
  assert.strictEqual(contentSlot.children[1], paraNode, "Committed paragraph must survive finalization");
  assert.strictEqual(contentSlot.children[2], preNode, "Committed <pre> must survive finalization");
  assert.equal(contentSlot.children[3].tagName, "P");
  assert.equal(contentSlot.innerHTML, h.api.md(a.content));
});

test("incremental streaming resets cleanly on prefix rewrite or content clear", () => {
  const h = createHarness();
  const a = h.api.addNode(null, { role: "assistant", content: "", reasoning: "" });
  h.api.appendMessage(a, 0, true);
  const contentSlot = h.log.children[0].querySelector(".slot-content");

  a.content = "# Original\nBody\n\nTail";
  h.api.patchActiveMessage();
  assert.equal(contentSlot.children[0].tagName, "H3");

  // Non-monotonic prefix replacement must reset committed blocks and re-render accurately.
  a.content = "## Replaced\nNew body";
  h.api.patchActiveMessage();
  h.api.finalizeActiveMessage();
  assert.equal(contentSlot.innerHTML, h.api.md("## Replaced\nNew body"));

  // Re-open live streaming and clear content to empty string.
  const b = h.api.addNode(a.id, { role: "assistant", content: "", reasoning: "" });
  h.api.appendMessage(b, 1, true);
  const slotB = h.log.children[1].querySelector(".slot-content");
  b.content = "# Temp\n\nText";
  h.api.patchActiveMessage();
  b.content = "";
  h.api.patchActiveMessage();
  h.api.finalizeActiveMessage();
  assert.equal(slotB.innerHTML, "");
});

test("JSON export and import round-trip restores branching tree, sibling branches, and activeLeafId", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });

  // Build a branching tree: u1 -> a1 -> u2, plus sibling branch u1 -> a2 (active)
  const u1 = h.api.addNode(null, { role: "user", content: "First question" });
  const a1 = h.api.addNode(u1.id, { role: "assistant", content: "Answer branch 1" });
  h.api.addNode(a1.id, { role: "user", content: "Follow-up on branch 1" });
  const a2 = h.api.addNode(u1.id, { role: "assistant", content: "Answer branch 2", reasoning: "Branch 2 thought" });

  h.byId.get("sidebar-export-json").click();
  assert.equal(h.downloads.length, 1);
  assert.equal(h.downloads[0].download, "macseek-transcript.json");
  const exportedJson = await h.downloads[0].blob.text();

  // Clear chat via two-step NEW button.
  h.byId.get("newchat").click();
  h.byId.get("newchat").click();
  await h.api.getPersistQueue();
  assert.equal(h.api.getMsgs().length, 0);

  // Import exported JSON into empty chat (applies immediately without confirmation).
  await h.api.importTranscriptFile({ size: exportedJson.length, text: async () => exportedJson });
  await h.api.getPersistQueue();

  assert.equal(h.byId.get("storage-import-confirm").hidden, true);
  assert.equal(h.byId.get("storage-import-notice").hidden, true);
  const restoredTree = h.api.getTree();
  assert.equal(Object.keys(restoredTree.nodes).length, 4);
  assert.equal(restoredTree.activeLeafId, a2.id);
  assert.equal(restoredTree.nodes[u1.id].children.length, 2);
  const activePath = h.api.getMsgs();
  assert.equal(activePath.length, 2);
  assert.equal(activePath[0].content, "First question");
  assert.equal(activePath[1].content, "Answer branch 2");
  // Persisted to IndexedDB
  const manifest = idb.stores.get("transcripts").get("active");
  assert.equal(manifest.version, 3);
  assert.equal(manifest.activeLeafId, a2.id);
  assert.equal(manifest.nodeIds.length, 4);
  const stored = readMockV3Tree(idb);
  assert.equal(Object.keys(stored.nodes).length, 4);
});

test("JSON import rejects malformed, empty, or oversized payloads without altering active conversation", async () => {
  const h = createHarness([{ role: "user", content: "Keep me" }]);
  const beforeId = h.api.getMsgs()[0].id;

  // Malformed JSON
  await h.api.importTranscriptFile({ size: 12, text: async () => "{not valid!!" });
  assert.equal(h.byId.get("storage-import-notice").hidden, false);
  assert.ok(h.byId.get("storage-import-notice-text").textContent.includes("INVALID JSON"));
  assert.equal(h.api.getMsgs().length, 1);
  assert.equal(h.api.getMsgs()[0].id, beforeId);

  // Empty object {}
  await h.api.importTranscriptFile({ size: 2, text: async () => "{}" });
  assert.equal(h.byId.get("storage-import-notice").hidden, false);
  assert.ok(h.byId.get("storage-import-notice-text").textContent.includes("UNRECOGNIZED"));
  assert.equal(h.api.getMsgs().length, 1);

  // Tree with zero valid nodes
  const zeroNodes = JSON.stringify({ version: 2, nodes: { bad: { role: "bogus" } }, rootIds: [], activeLeafId: null });
  await h.api.importTranscriptFile({ size: zeroNodes.length, text: async () => zeroNodes });
  assert.equal(h.byId.get("storage-import-notice").hidden, false);
  assert.ok(h.byId.get("storage-import-notice-text").textContent.includes("NO VALID MESSAGES"));
  assert.equal(h.api.getMsgs().length, 1);

  // Oversized file (> 32 MB)
  await h.api.importTranscriptFile({ size: 40 * 1024 * 1024, text: async () => "[]" });
  assert.equal(h.byId.get("storage-import-notice").hidden, false);
  assert.ok(h.byId.get("storage-import-notice-text").textContent.includes("EXCEEDS"));
  assert.equal(h.api.getMsgs().length, 1);

  // Dismiss notice
  h.byId.get("storage-import-notice-close").click();
  assert.equal(h.byId.get("storage-import-notice").hidden, true);
});

test("JSON import on non-empty chat requires confirmation, cancels on Escape/Cancel, and blocks while busy", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([{ role: "user", content: "Existing message" }], { indexedDB: idb.indexedDB });
  h.api.toolDrafts.call_1 = "unsaved draft";
  h.api.setStaged([{ id: 1, name: "a.png", type: "image/png", bytes: 10, width: 1, height: 1, dataUrl: "data:image/png;base64,AA==" }]);

  const incoming = JSON.stringify([
    { role: "user", content: "Imported prompt" },
    { role: "assistant", content: "Imported answer" },
  ]);

  // Blocked while busy
  h.api.setBusy(true);
  assert.equal(h.byId.get("sidebar-import-json").disabled, true);
  await h.api.importTranscriptFile({ size: incoming.length, text: async () => incoming });
  assert.equal(h.byId.get("storage-import-confirm").hidden, true);
  assert.equal(h.api.getMsgs()[0].content, "Existing message");
  h.api.setBusy(false);
  assert.equal(h.byId.get("sidebar-import-json").disabled, false);

  // Non-empty chat shows confirmation first
  await h.api.importTranscriptFile({ size: incoming.length, text: async () => incoming });
  assert.equal(h.byId.get("storage-import-confirm").hidden, false);
  assert.equal(h.api.getMsgs()[0].content, "Existing message");

  // Escape cancels cleanly
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() {} });
  assert.equal(h.byId.get("storage-import-confirm").hidden, true);
  assert.equal(h.api.getMsgs()[0].content, "Existing message");

  // Re-trigger and cancel via Cancel button
  await h.api.importTranscriptFile({ size: incoming.length, text: async () => incoming });
  assert.equal(h.byId.get("storage-import-confirm").hidden, false);
  h.byId.get("storage-import-confirm-cancel").click();
  assert.equal(h.byId.get("storage-import-confirm").hidden, true);
  assert.equal(h.api.getMsgs()[0].content, "Existing message");

  // Re-trigger and confirm via Replace button
  await h.api.importTranscriptFile({ size: incoming.length, text: async () => incoming });
  h.byId.get("storage-import-confirm-ok").click();
  await h.api.getPersistQueue();

  assert.equal(h.byId.get("storage-import-confirm").hidden, true);
  assert.equal(h.api.getMsgs().length, 2);
  assert.equal(h.api.getMsgs()[0].content, "Imported prompt");
  assert.equal(h.api.getMsgs()[1].content, "Imported answer");
  assert.equal(Object.keys(h.api.toolDrafts).length, 0);
  assert.equal(h.api.getStaged().length, 0);
});

test("exportMarkdown downloads macseek-transcript.md for active branch only with dynamic fences and attachment status", async () => {
  const h = createHarness();
  const u1 = h.api.addNode(null, {
    role: "user",
    content: "Check these files",
    attachments: [
      { name: "snippet.md", size: 42, text: "Here is ```js\ncode()\n``` inside\n", tokens: 12, exact: true },
      { name: "omitted.log", size: 1500000, textOmitted: true, tokens: 38420, exact: false },
    ],
  });
  // Inactive sibling branch (must NOT appear in Markdown export)
  h.api.addNode(u1.id, { role: "assistant", content: "INACTIVE BRANCH REPLY" });
  // Active branch with reasoning, tool call, tool result, and final answer
  const a2 = h.api.addNode(u1.id, {
    role: "assistant",
    reasoning: "Thinking with ```triple``` backticks",
    content: "Running tool now.",
    tool_calls: [{ id: "call_42", type: "function", function: { name: "get_stats", arguments: '{"detail":"```full```"}' } }],
  });
  const t1 = h.api.addNode(a2.id, { role: "tool", tool_call_id: "call_42", content: '{"ok":true,"note":"```done```"}' });
  h.api.addNode(t1.id, { role: "assistant", content: "All checks passed." });

  h.byId.get("sidebar-export-md").click();
  assert.equal(h.downloads.length, 1);
  assert.equal(h.downloads[0].download, "macseek-transcript.md");
  const mdText = await h.downloads[0].blob.text();

  assert.ok(mdText.includes("# MacSeek Transcript"));
  assert.ok(mdText.includes("## 01 · User"));
  assert.ok(mdText.includes("### Attachment: snippet.md"));
  assert.ok(mdText.includes("````md\nHere is ```js\ncode()\n``` inside\n````"), "Attachment with triple backticks must use 4-backtick fence");
  assert.ok(mdText.includes("### Attachment: omitted.log"));
  assert.ok(mdText.includes("> [Attachment content omitted from saved storage]"));
  assert.ok(!mdText.includes("INACTIVE BRANCH REPLY"), "Inactive sibling branches must be excluded from Markdown export");
  assert.ok(mdText.includes("### Reasoning"));
  assert.ok(mdText.includes("````text\nThinking with ```triple``` backticks\n````"), "Reasoning with triple backticks must use 4-backtick fence");
  assert.ok(mdText.includes("### Tool Call: get_stats (`call_42`)"));
  assert.ok(mdText.includes("## 03 · Tool Result · get_stats (`call_42`)"));
  assert.ok(mdText.includes("All checks passed."));
});

test("reloaded attachment chips with textOmitted render OMITTED badge and accessible title", async () => {
  const idb = makeMockIndexedDB({ maxPutBytes: 1000 });
  const h1 = createHarness([], { indexedDB: idb.indexedDB });
  h1.api.addNode(null, {
    role: "user",
    content: "Summarize trace",
    attachments: [{ name: "bench_200k_trace.log", size: 1468006, text: "x".repeat(5000), tokens: 38420, exact: false }],
  });
  await h1.api.save();

  // Simulate reload from IndexedDB where textOmitted: true was stored.
  const storedTree = readMockV3Tree(idb);
  const h2 = createHarness(storedTree);
  const firstMsgHtml = h2.log.children[0].innerHTML;
  assert.ok(firstMsgHtml.includes('class="msg-text-att-chip omitted"'), "Omitted attachment chip should have omitted class");
  assert.ok(firstMsgHtml.includes('title="Attachment content was omitted from saved storage after quota fallback"'), "Omitted chip must have accessible title");
  assert.ok(firstMsgHtml.includes('<span class="msg-text-att-badge">OMITTED</span>'), "Omitted chip must render OMITTED badge");

  // Non-omitted attachment chip should NOT render the OMITTED badge.
  const h3 = createHarness([{
    role: "user",
    content: "Normal file",
    attachments: [{ name: "notes.txt", size: 120, text: "hello", tokens: 5, exact: true }],
  }]);
  const normalHtml = h3.log.children[0].innerHTML;
  assert.ok(normalHtml.includes('class="msg-text-att-chip"'));
  assert.ok(!normalHtml.includes("msg-text-att-badge"));
  assert.ok(!normalHtml.includes("OMITTED"));
});

test("JSON import sanitizes crafted meta XSS payloads, drops unsafe SVG/AVIF images, and resets composer draft", async () => {
  const validPng = "data:image/png;base64,iVBORw0KGgo=";
  const svgUrl = "data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9YWxlcnQoMSk+PC9zdmc+";
  const avifUrl = "data:image/avif;base64,AAAAIGZ0eXBhdmlm";
  const h = createHarness([{ role: "user", content: "Old chat" }]);
  h.byId.get("input").value = "Unsent composer draft";

  const craftedPayload = JSON.stringify({
    version: 2,
    rootIds: ["n1"],
    activeLeafId: "n2",
    nodes: {
      n1: {
        id: "n1",
        parentId: null,
        role: "user",
        content: "Imported prompt",
        children: ["n2"],
        lastChildId: "n2",
        images: [
          { id: 1, name: "evil.svg", type: "image/svg+xml", bytes: 40, width: 10, height: 10, dataUrl: svgUrl },
          { id: 2, name: "bad.avif", type: "image/avif", bytes: 40, width: 10, height: 10, dataUrl: avifUrl },
          { id: 3, name: "safe.png", type: "image/png", bytes: 40, width: 10, height: 10, dataUrl: validPng },
        ],
      },
      n2: {
        id: "n2",
        parentId: "n1",
        role: "assistant",
        content: "Imported reply",
        children: [],
        lastChildId: null,
        meta: {
          ttft: "<img src=x onerror=alert(1)>",
          t: {
            prompt_n: "<svg/onload=alert(2)>",
            cache_n: 4,
            predicted_n: 7,
            prompt_per_second: "bad",
            predicted_per_second: 12.5,
          },
          finish: "<img src=x onerror=alert(3)>",
        },
      },
    },
  });

  await h.api.importTranscriptFile({ size: craftedPayload.length, text: async () => craftedPayload });
  assert.equal(h.byId.get("storage-import-confirm").hidden, false);
  h.byId.get("storage-import-confirm-ok").click();
  await h.api.getPersistQueue();

  assert.equal(h.byId.get("storage-import-confirm").hidden, true);
  assert.equal(h.byId.get("input").value, "", "Composer draft must be cleared on import");

  const msgs = h.api.getMsgs();
  assert.equal(msgs.length, 2);
  assert.equal(msgs[0].images.length, 1, "Unsafe SVG and AVIF images must be stripped during JSON import");
  assert.equal(msgs[0].images[0].dataUrl, validPng);
  assert.equal(msgs[1].meta.ttft, undefined);
  assert.equal(msgs[1].meta.t.prompt_n, undefined);
  assert.equal(msgs[1].meta.t.cache_n, 4);
  assert.equal(msgs[1].meta.t.predicted_n, 7);
  assert.equal(msgs[1].meta.t.prompt_per_second, undefined);
  assert.equal(msgs[1].meta.t.predicted_per_second, 12.5);

  const metaDom = h.log.children[1].querySelector(".slot-meta").innerHTML;
  assert.ok(!metaDom.includes("<img"), "Imported meta.finish must not inject raw HTML");
  assert.ok(!metaDom.includes("<svg"), "Imported meta.t.prompt_n must not inject raw HTML");
  assert.ok(metaDom.includes("&lt;IMG SRC=X ONERROR=ALERT(3)&gt;"), "Imported meta.finish must be HTML-escaped");
});

test("crafted meta fields are sanitized in sanitizeNodeData, SSE chunks, and metaHtml", async () => {
  const craftedMeta = {
    ttft: "<img src=x onerror=alert(1)>",
    t: {
      prompt_n: "<svg/onload=alert(1)>",
      cache_n: "<script>alert(2)</script>",
      predicted_n: "<b>bad</b>",
      prompt_per_second: "Infinity",
      predicted_per_second: NaN,
      extra: "ignored",
    },
    finish: "<img src=x onerror=alert(3)>",
    evil: "<script>alert(4)</script>",
  };

  // Persisted storage with crafted meta should strip invalid numeric fields and keep only safe values.
  const h = createHarness([
    { role: "user", content: "Hi" },
    { role: "assistant", content: "Hello", meta: craftedMeta },
  ]);

  const sanitized = h.api.sanitizeNodeData({ role: "assistant", content: "x", meta: craftedMeta });
  assert.deepEqual(JSON.parse(JSON.stringify(sanitized.meta)), { finish: "<img src=x onerror=alert(3)>" });

  // Valid numeric fields survive sanitizeNodeData while malformed ones are dropped.
  const mixed = h.api.sanitizeNodeData({
    role: "assistant",
    content: "ok",
    meta: {
      ttft: 450,
      t: { prompt_n: 12, cache_n: "<b>1</b>", predicted_n: 8, prompt_per_second: 100.5, predicted_per_second: 25.25 },
      finish: "length",
    },
  });
  assert.deepEqual(JSON.parse(JSON.stringify(mixed.meta)), {
    ttft: 450,
    t: { prompt_n: 12, predicted_n: 8, prompt_per_second: 100.5, predicted_per_second: 25.25 },
    finish: "length",
  });

  // Direct metaHtml() call coerces numeric fields and escapes finish.
  const directHtml = h.api.metaHtml(craftedMeta);
  assert.ok(!directHtml.includes("<img"), "Raw HTML in finish must be escaped");
  assert.ok(!directHtml.includes("<svg"), "Crafted prompt_n must not be rendered");
  assert.ok(!directHtml.includes("<script"), "Crafted cache_n must not be rendered");
  assert.ok(!directHtml.includes("NaN"), "Invalid numbers must not render NaN");
  assert.ok(directHtml.includes("&lt;IMG SRC=X ONERROR=ALERT(3)&gt;"), "Escaped finish text should be rendered");

  // Rendered DOM node for persisted message must not contain raw HTML tags from meta.
  const persistedMetaHtml = h.log.children[1].querySelector(".slot-meta").innerHTML;
  assert.ok(!persistedMetaHtml.includes("<img"));
  assert.ok(persistedMetaHtml.includes("&lt;IMG SRC=X ONERROR=ALERT(3)&gt;"));

  // SSE stream with crafted timings and finish_reason must be sanitized before rendering.
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Hi" } }] })}\n\n`,
        `data: ${JSON.stringify({
          choices: [{ delta: {}, finish_reason: "<img src=x onerror=alert(9)>" }],
          timings: { prompt_n: "<svg/onload=1>", cache_n: 5, predicted_n: 3, prompt_per_second: 50, predicted_per_second: "bad" },
        })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  h.byId.get("input").value = "Trigger SSE";
  h.byId.get("composer").requestSubmit();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  h.flushRaf();

  const msgs = h.api.getMsgs();
  const lastMsg = msgs[msgs.length - 1];
  assert.equal(lastMsg.meta.t.prompt_n, undefined);
  assert.equal(lastMsg.meta.t.cache_n, 5);
  assert.equal(lastMsg.meta.t.predicted_n, 3);
  assert.equal(lastMsg.meta.t.predicted_per_second, undefined);
  const sseMetaHtml = h.log.children[h.log.children.length - 1].querySelector(".slot-meta").innerHTML;
  assert.ok(!sseMetaHtml.includes("<svg"));
  assert.ok(!sseMetaHtml.includes("<img"));
  assert.ok(sseMetaHtml.includes("&lt;IMG SRC=X ONERROR=ALERT(9)&gt;"));
});

test("tampered macseek.prefs values fall back to INITIAL_PREFS and renderFields escapes attribute values", () => {
  const h = createHarness([], {
    prefs: {
      temperature: '0.6" onfocus="alert(1)',
      top_p: 0.85,
      max_tokens: '" onload="alert(2)',
      seed: "",
      top_k: null,
      min_p: "Infinity",
    },
  });

  // Tampered numeric fields revert to INITIAL_PREFS; valid finite numbers and blank seed are preserved.
  assert.equal(h.api.prefs.temperature, 0.6);
  assert.equal(h.api.prefs.top_p, 0.85);
  assert.equal(h.api.prefs.max_tokens, 4096);
  assert.equal(h.api.prefs.seed, "");
  assert.equal(h.api.prefs.top_k, 0);
  assert.equal(h.api.prefs.min_p, 0);

  const initialFieldsHtml = h.byId.get("fields").innerHTML;
  assert.ok(!initialFieldsHtml.includes("onfocus="));
  assert.ok(!initialFieldsHtml.includes("onload="));

  // Even if prefs is mutated directly before renderFields(), HTML attributes are escaped.
  h.api.prefs.temperature = '1" onfocus="alert(1)';
  h.api.renderFields();
  const escapedFieldsHtml = h.byId.get("fields").innerHTML;
  assert.ok(!escapedFieldsHtml.includes('" onfocus="'), "Unescaped attribute injection must be prevented");
  assert.ok(escapedFieldsHtml.includes('value="1&quot; onfocus=&quot;alert(1)"'));
});

test("raster image allowlist rejects SVG/AVIF and accepts HEIC across safeImageUrl, sanitizeNodeData, and addImageFiles", async () => {
  const svgDataUrl = "data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9YWxlcnQoMSk+PC9zdmc+";
  const svgRawUrl = "data:image/svg+xml,<svg onload=alert(1)>";
  const validPng = "data:image/png;base64,iVBORw0KGgo=";
  const validJpeg = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
  const validWebp = "data:image/webp;base64,UklGRh4AAABXRUJQ";
  const validGif = "data:image/gif;base64,R0lGODlhAQABAAAAACw=";
  const validHeic = "data:image/heic;base64,AAAAIGZ0eXBoZWlj";
  const validBmp = "data:image/bmp;base64,Qk0=";
  const rejectedAvif = "data:image/avif;base64,AAAAIGZ0eXBhdmlm";

  class MockFileReader {
    readAsDataURL(file) {
      queueMicrotask(() => {
        this.result = file._dataUrl;
        if (this.onload) this.onload();
      });
    }
  }
  class MockImage {
    set src(v) {
      this._src = v;
      queueMicrotask(() => {
        this.naturalWidth = 64;
        this.naturalHeight = 64;
        if (this.onload) this.onload();
      });
    }
  }

  const h = createHarness([
    {
      role: "user",
      content: "Legacy transcript",
      images: [
        { id: 1, name: "evil.svg", bytes: 100, width: 10, height: 10, dataUrl: svgDataUrl },
        { id: 2, name: "unsupported.avif", bytes: 100, width: 10, height: 10, dataUrl: rejectedAvif },
        { id: 3, name: "good.png", bytes: 100, width: 10, height: 10, dataUrl: validPng },
        { id: 4, name: "good.heic", bytes: 100, width: 10, height: 10, dataUrl: validHeic },
      ],
    },
  ], { FileReader: MockFileReader, Image: MockImage });

  // safeImageUrl accepts only the six backend-supported raster MIME types with valid base64 payloads.
  assert.equal(h.api.safeImageUrl(svgDataUrl), "");
  assert.equal(h.api.safeImageUrl(svgRawUrl), "");
  assert.equal(h.api.safeImageUrl(rejectedAvif), "");
  assert.equal(h.api.safeImageUrl("data:image/tiff;base64,AAAA"), "");
  assert.equal(h.api.safeImageUrl("data:image/png;base64,"), "");
  assert.equal(h.api.safeImageUrl(validPng), validPng);
  assert.equal(h.api.safeImageUrl(validJpeg), validJpeg);
  assert.equal(h.api.safeImageUrl(validWebp), validWebp);
  assert.equal(h.api.safeImageUrl(validGif), validGif);
  assert.equal(h.api.safeImageUrl(validHeic), validHeic);
  assert.equal(h.api.safeImageUrl(validBmp), validBmp);

  // sanitizeNodeData drops legacy SVG and AVIF data URLs while preserving PNG and HEIC.
  const msgs = h.api.getMsgs();
  assert.equal(msgs.length, 1);
  assert.equal(msgs[0].images.length, 2);
  assert.equal(msgs[0].images[0].dataUrl, validPng);
  assert.equal(msgs[0].images[1].dataUrl, validHeic);

  // isImageFile routes SVG and AVIF as image files (for explicit rejection rather than text attachment).
  assert.equal(h.api.isImageFile({ name: "icon.svg", type: "image/svg+xml" }), true);
  assert.equal(h.api.isImageFile({ name: "icon.svg", type: "" }), true);
  assert.equal(h.api.isImageFile({ name: "photo.avif", type: "image/avif" }), true);
  assert.equal(h.api.isImageFile({ name: "photo.heic", type: "image/heic" }), true);
  assert.equal(h.api.isImageFile({ name: "photo.png", type: "image/png" }), true);

  // addImageFiles rejects image/svg+xml and image/avif, and accepts image/png and image/heic.
  await h.api.addImageFiles([
    { name: "evil.svg", type: "image/svg+xml", size: 64, _dataUrl: svgDataUrl },
    { name: "unsupported.avif", type: "image/avif", size: 64, _dataUrl: rejectedAvif },
    { name: "ok.png", type: "image/png", size: 64, _dataUrl: validPng },
    { name: "ok.heic", type: "image/heic", size: 64, _dataUrl: validHeic },
  ]);
  assert.equal(h.api.getStaged().length, 2);
  assert.equal(h.api.getStaged()[0].name, "ok.png");
  assert.equal(h.api.getStaged()[1].name, "ok.heic");
  const attachErrText = h.byId.get("attach-err-msg").textContent;
  assert.ok(attachErrText.includes("UNSUPPORTED IMAGE FORMAT: evil.svg"));
  assert.ok(attachErrText.includes("(+1 MORE)"));

  await h.api.addImageFiles([
    { name: "unsupported.avif", type: "image/avif", size: 64, _dataUrl: rejectedAvif },
  ]);
  assert.equal(h.api.getStaged().length, 2);
  assert.ok(h.byId.get("attach-err-msg").textContent.includes("UNSUPPORTED IMAGE FORMAT: unsupported.avif"));
});

function buildIsoBox(type, payload) {
  const body = Buffer.isBuffer(payload) ? payload : Buffer.concat(payload);
  const hdr = Buffer.alloc(8);
  hdr.writeUInt32BE(8 + body.length, 0);
  hdr.write(type, 4, 4, "ascii");
  return Buffer.concat([hdr, body]);
}

function buildSyntheticHeicBytes({
  majorBrand = "heic",
  compatBrands = ["mif1", "heic"],
  width = 4032,
  height = 3024,
  irotAngle = null,
  extraIspeBefore = null,
  includePitmIpma = false,
} = {}) {
  const ftypParts = [Buffer.from(majorBrand, "ascii"), Buffer.alloc(4)];
  for (const b of compatBrands) ftypParts.push(Buffer.from(b, "ascii"));
  const ftyp = buildIsoBox("ftyp", ftypParts);

  const ipcoChildren = [];
  let primaryIspeIdx = 1;
  let primaryIrotIdx = null;
  if (extraIspeBefore) {
    const pre = Buffer.alloc(12);
    pre.writeUInt32BE(extraIspeBefore.width, 4);
    pre.writeUInt32BE(extraIspeBefore.height, 8);
    ipcoChildren.push(buildIsoBox("ispe", pre));
    primaryIspeIdx = 2;
  }
  const ispePayload = Buffer.alloc(12);
  ispePayload.writeUInt32BE(width, 4);
  ispePayload.writeUInt32BE(height, 8);
  ipcoChildren.push(buildIsoBox("ispe", ispePayload));
  if (irotAngle !== null) {
    ipcoChildren.push(buildIsoBox("irot", Buffer.from([irotAngle & 0x03])));
    primaryIrotIdx = ipcoChildren.length;
  }
  const ipco = buildIsoBox("ipco", ipcoChildren);
  const iprpChildren = [ipco];

  const metaChildren = [Buffer.alloc(4)]; // FullBox version + flags
  if (includePitmIpma) {
    const pitmPayload = Buffer.alloc(6);
    pitmPayload.writeUInt16BE(2, 4); // primary item_ID = 2
    metaChildren.push(buildIsoBox("pitm", pitmPayload));

    const assocBytes = [primaryIspeIdx & 0x7f];
    if (primaryIrotIdx !== null) assocBytes.push(primaryIrotIdx & 0x7f);
    const ipmaPayload = Buffer.concat([
      Buffer.alloc(4), // version=0, flags=0
      Buffer.from([0, 0, 0, 2]), // entry_count = 2
      Buffer.from([0, 1, 1, 1]), // item 1 -> prop 1 (tile/thumb)
      Buffer.from([0, 2, assocBytes.length, ...assocBytes]), // item 2 (primary)
    ]);
    iprpChildren.push(buildIsoBox("ipma", ipmaPayload));
  }
  metaChildren.push(buildIsoBox("iprp", iprpChildren));
  const meta = buildIsoBox("meta", metaChildren);
  return Buffer.concat([ftyp, meta]);
}

function buildSyntheticHeicDataUrl(opts) {
  return `data:image/heic;base64,${buildSyntheticHeicBytes(opts).toString("base64")}`;
}

test("non-Safari HEIC fallback parses ISOBMFF dimensions, enforces limits, rejects corrupt files, and renders monochrome badges", async () => {
  class MockFileReader {
    readAsDataURL(file) {
      queueMicrotask(() => {
        this.result = file._dataUrl;
        if (this.onload) this.onload();
      });
    }
  }
  // Simulate Chrome/Edge/Firefox: reject HEIC in new Image(), decode PNG/JPEG natively.
  class NonSafariImage {
    set src(url) {
      this._src = url;
      queueMicrotask(() => {
        if (/^data:image\/heic;/i.test(String(url))) {
          if (this.onerror) this.onerror(new Error("HEIC unsupported"));
        } else {
          this.naturalWidth = 320;
          this.naturalHeight = 200;
          if (this.onload) this.onload();
        }
      });
    }
  }

  const h = createHarness([], { FileReader: MockFileReader, Image: NonSafariImage });

  // 1. parseHeicDims handles standard brands, compatible brands, irot 90/270 swaps, and pitm+ipma primary selection.
  const landscapeHeic = buildSyntheticHeicDataUrl({ majorBrand: "heic", width: 4032, height: 3024 });
  assert.deepEqual({ ...h.api.parseHeicDims(landscapeHeic) }, { width: 4032, height: 3024 });

  const rotated90Heic = buildSyntheticHeicDataUrl({ majorBrand: "mif1", compatBrands: ["heix"], width: 4032, height: 3024, irotAngle: 1 });
  assert.deepEqual({ ...h.api.parseHeicDims(rotated90Heic) }, { width: 3024, height: 4032 });

  const rotated270Heic = buildSyntheticHeicDataUrl({ majorBrand: "msf1", compatBrands: ["hevc"], width: 1200, height: 800, irotAngle: 3 });
  assert.deepEqual({ ...h.api.parseHeicDims(rotated270Heic) }, { width: 800, height: 1200 });

  const rotated180Heic = buildSyntheticHeicDataUrl({ majorBrand: "hevx", width: 1200, height: 800, irotAngle: 2 });
  assert.deepEqual({ ...h.api.parseHeicDims(rotated180Heic) }, { width: 1200, height: 800 });

  const multiIspeHeic = buildSyntheticHeicDataUrl({
    majorBrand: "heic",
    width: 4032,
    height: 3024,
    extraIspeBefore: { width: 512, height: 512 },
    irotAngle: 1,
    includePitmIpma: true,
  });
  assert.deepEqual({ ...h.api.parseHeicDims(multiIspeHeic) }, { width: 3024, height: 4032 });

  // 2. Corrupt / wrong-brand / missing-ispe files return null and are rejected by addImageFiles with FAILED TO DECODE IMAGE.
  const wrongBrandHeic = buildSyntheticHeicDataUrl({ majorBrand: "mp42", compatBrands: ["isom"], width: 800, height: 600 });
  const missingIspeHeic = `data:image/heic;base64,${buildIsoBox("ftyp", [Buffer.from("heic"), Buffer.alloc(4)]).toString("base64")}`;
  const renamedPngAsHeic = "data:image/heic;base64,iVBORw0KGgo=";
  assert.equal(h.api.parseHeicDims(wrongBrandHeic), null);
  assert.equal(h.api.parseHeicDims(missingIspeHeic), null);
  assert.equal(h.api.parseHeicDims(renamedPngAsHeic), null);

  for (const [name, badUrl] of [
    ["wrong-brand.heic", wrongBrandHeic],
    ["no-ispe.heic", missingIspeHeic],
    ["renamed-png.heic", renamedPngAsHeic],
  ]) {
    await h.api.addImageFiles([{ name, type: "image/heic", size: 256, _dataUrl: badUrl }]);
    assert.equal(h.api.getStaged().length, 0, `${name} must not be staged`);
    assert.ok(
      h.byId.get("attach-err-msg").textContent.includes(`${name}: FAILED TO DECODE IMAGE`),
      `Expected FAILED TO DECODE IMAGE for ${name}, got: ${h.byId.get("attach-err-msg").textContent}`
    );
  }

  // 3. Dimension/pixel limits are enforced using ISOBMFF-parsed dimensions.
  const oversizeEdgeHeic = buildSyntheticHeicDataUrl({ width: 20000, height: 1000 });
  await h.api.addImageFiles([{ name: "huge-edge.heic", type: "image/heic", size: 1024, _dataUrl: oversizeEdgeHeic }]);
  assert.equal(h.api.getStaged().length, 0);
  assert.ok(h.byId.get("attach-err-msg").textContent.includes("EXCEEDS MAX EDGE"));

  const oversizeMpHeic = buildSyntheticHeicDataUrl({ width: 7000, height: 6000 }); // 42 MP > 36 MP default
  await h.api.addImageFiles([{ name: "huge-mp.heic", type: "image/heic", size: 1024, _dataUrl: oversizeMpHeic }]);
  assert.equal(h.api.getStaged().length, 0);
  assert.ok(h.byId.get("attach-err-msg").textContent.includes("EXCEEDS MAX"));

  // 4. Valid HEIC + PNG staging: HEIC gets previewUnsupported=true and monochrome tray badge; PNG keeps <img>.
  const validPng = "data:image/png;base64,iVBORw0KGgo=";
  await h.api.addImageFiles([
    { name: "portrait.heic", type: "image/heic", size: 245760, _dataUrl: rotated90Heic },
    { name: "native.png", type: "image/png", size: 2048, _dataUrl: validPng },
  ]);
  const staged = h.api.getStaged();
  assert.equal(staged.length, 2);
  assert.equal(staged[0].name, "portrait.heic");
  assert.equal(staged[0].width, 3024);
  assert.equal(staged[0].height, 4032);
  assert.equal(staged[0].previewUnsupported, true);
  assert.equal(staged[1].name, "native.png");
  assert.equal(staged[1].width, 320);
  assert.equal(staged[1].height, 200);
  assert.equal(staged[1].previewUnsupported, undefined);

  const trayHtml = h.byId.get("tray-tiles").innerHTML;
  assert.ok(trayHtml.includes("heic-fallback-tile"), "Staged HEIC tile should render monochrome fallback");
  assert.ok(trayHtml.includes("3024x4032"), "Staged HEIC tile should display parsed dimensions");
  assert.ok(trayHtml.includes("240.0 KB"), "Staged HEIC tile should display formatted file size");
  assert.ok(trayHtml.includes(`<img src="${validPng}"`), "Non-HEIC PNG tile should still render native <img>");

  // 5. Zoom modal renders monochrome fallback for previewUnsupported HEIC and restores <img> for PNG.
  const zImg = h.byId.get("zoom-img");
  const zFallback = h.byId.get("zoom-fallback");
  h.api.openZoom(staged[0]);
  assert.equal(zImg.hidden, true);
  assert.equal(zFallback.hidden, false);
  assert.ok(zFallback.innerHTML.includes("HEIC"));
  assert.ok(zFallback.innerHTML.includes("3024x4032"));
  assert.ok(zFallback.innerHTML.includes("240.0 KB"));
  h.api.closeZoom();
  assert.equal(zImg.hidden, false);
  assert.equal(zFallback.hidden, true);

  h.api.openZoom(staged[1]);
  assert.equal(zImg.hidden, false);
  assert.equal(zFallback.hidden, true);
  assert.equal(zImg.src, validPng);
  h.api.closeZoom();

  // 6. Message history renders fallback badge when previewUnsupported is true, and swaps Safari-saved HEIC <img> on error.
  h.api.setMsgs([
    {
      role: "user",
      content: "Mixed HEIC transcript",
      images: [
        { id: 10, name: "chrome-staged.heic", type: "image/heic", bytes: 153600, width: 1600, height: 1200, dataUrl: landscapeHeic, previewUnsupported: true },
        { id: 11, name: "safari-saved.heic", type: "image/heic", bytes: 51200, width: 800, height: 600, dataUrl: landscapeHeic },
      ],
    },
  ]);
  h.api.render();
  const logHtml = h.log.innerHTML;
  assert.ok(logHtml.includes("heic-fallback-msg"), "History image with previewUnsupported should render fallback badge");
  assert.ok(logHtml.includes("1600x1200"), "History fallback badge should show dimensions");
  assert.ok(logHtml.includes("150.0 KB"), "History fallback badge should show size");
  assert.ok(logHtml.includes(`<img src="${landscapeHeic}"`), "Safari-saved HEIC initially renders <img> before onerror");

  // Simulate browser firing error on the Safari-saved HEIC <img> in history.
  const fakeMsgBtn = h.document.createElement("button");
  fakeMsgBtn.className = "msg-thumb";
  fakeMsgBtn.dataset.zoomMsg = "0";
  fakeMsgBtn.dataset.zoomImg = "1";
  const fakeMsgImg = h.document.createElement("img");
  fakeMsgImg.closest = () => fakeMsgBtn;
  h.log.dispatchEvent({ type: "error", target: fakeMsgImg });
  assert.equal(h.api.getMsgs()[0].images[1].previewUnsupported, true);
  assert.ok(fakeMsgBtn.innerHTML.includes("heic-fallback-msg"));
  assert.ok(fakeMsgBtn.innerHTML.includes("800x600"));
  assert.ok(fakeMsgBtn.innerHTML.includes("50.0 KB"));

  // Also verify zoom modal swaps Safari-saved HEIC <img> when zImg.onerror fires.
  const safariImg = { id: 12, name: "safari-zoom.heic", type: "image/heic", bytes: 4096, width: 640, height: 480, dataUrl: landscapeHeic };
  h.api.openZoom(safariImg);
  assert.equal(zImg.hidden, false);
  assert.equal(typeof zImg.onerror, "function");
  zImg.onerror();
  assert.equal(safariImg.previewUnsupported, true);
  assert.equal(zImg.hidden, true);
  assert.equal(zFallback.hidden, false);
  assert.ok(zFallback.innerHTML.includes("640x480"));
  assert.ok(zFallback.innerHTML.includes("4.0 KB"));
  h.api.closeZoom();
});

test("image allowlist rejects SVG/AVIF/TIFF/HEIF and stages valid empty-MIME PNG with normalized data URL", async () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const fileInputMatch = html.match(/<input id="file-input"[^>]*accept="([^"]+)"/);
  assert.ok(fileInputMatch, "Expected #file-input accept attribute");
  assert.equal(
    fileInputMatch[1],
    "image/png,image/jpeg,image/webp,image/gif,image/heic,image/bmp,.png,.jpg,.jpeg,.webp,.gif,.heic,.bmp"
  );

  class MockFileReader {
    readAsDataURL(file) {
      queueMicrotask(() => {
        this.result = file._dataUrl || "data:application/octet-stream;base64,iVBORw0KGgo=";
        if (this.onload) this.onload();
      });
    }
  }
  class MockImage {
    set src(val) {
      this._src = val;
      queueMicrotask(() => {
        if (/^data:image\//i.test(val)) {
          this.naturalWidth = 16;
          this.naturalHeight = 12;
          if (this.onload) this.onload();
        } else if (this.onerror) {
          this.onerror();
        }
      });
    }
  }

  const h = createHarness([], { FileReader: MockFileReader, Image: MockImage });
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, vision_loaded: true, modalities: { vision: true } }) };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
  });
  await h.api.loadProps();

  // Unsupported formats must be rejected with allowed-formats error and never staged.
  for (const bad of [
    { name: "diagram.svg", type: "image/svg+xml", size: 64 },
    { name: "photo.avif", type: "image/avif", size: 64 },
    { name: "scan.tiff", type: "image/tiff", size: 64 },
    { name: "photo.heif", type: "image/heif", size: 64 },
    { name: "photo.avif", type: "", size: 64 },
  ]) {
    assert.equal(h.api.isImageFile(bad), true, `${bad.name} should route as an image file`);
    await h.api.addImageFiles([bad]);
    assert.equal(h.api.getStaged().length, 0, `${bad.name} must not be staged`);
    assert.equal(h.byId.get("attach-err").classList.contains("show"), true);
    const errText = h.byId.get("attach-err-msg").textContent;
    for (const fmt of ["PNG", "JPEG", "WebP", "GIF", "HEIC", "BMP"]) {
      assert.ok(errText.includes(fmt), `Expected ${fmt} in error message: ${errText}`);
    }
  }

  // Valid PNG with empty file.type resolves image/png, normalizes data URL, and stages one tile.
  const emptyMimePng = {
    name: "photo.png",
    type: "",
    size: 128,
    _dataUrl: "data:application/octet-stream;base64,iVBORw0KGgo=",
  };
  assert.equal(h.api.isImageFile(emptyMimePng), true);
  assert.equal(h.api.resolveAllowedImageMime(emptyMimePng), "image/png");
  await h.api.addImageFiles([emptyMimePng]);
  assert.equal(h.api.getStaged().length, 1);
  assert.equal(h.api.getStaged()[0].type, "image/png");
  assert.equal(h.api.getStaged()[0].dataUrl, "data:image/png;base64,iVBORw0KGgo=");
  assert.equal(h.api.safeImageUrl(h.api.getStaged()[0].dataUrl), "data:image/png;base64,iVBORw0KGgo=");
  assert.equal(h.byId.get("attach-err").classList.contains("show"), false);
});

test("saved vision chat blocks submit when vision_loaded is false and clears on new text-only chat", async () => {
  const savedImg = {
    id: 1,
    name: "photo.png",
    type: "image/png",
    bytes: 68,
    width: 1,
    height: 1,
    dataUrl: "data:image/png;base64,iVBORw0KGgo=",
  };
  const h = createHarness([
    { role: "user", content: "Describe this", images: [savedImg] },
    { role: "assistant", content: "A tiny pixel." },
  ]);

  let chatCalls = 0;
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, vision_loaded: false, modalities: { vision: false } }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  assert.equal(h.byId.get("send").disabled, true, "#send must be disabled when history has images and vision is off");
  assert.equal(h.byId.get("attach-err").classList.contains("show"), true, "#attach-err must show vision-disabled notice");
  assert.ok(h.byId.get("attach-err-msg").textContent.includes("VISION DISABLED"));

  // Attempting to submit must NOT append a user message or call /v1/chat/completions.
  h.byId.get("input").value = "Follow-up question";
  h.byId.get("composer").requestSubmit();
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getMsgs().length, 2, "Blocked submit must not add a user message");
  assert.equal(chatCalls, 0, "Blocked submit must not call /v1/chat/completions");
  assert.equal(h.byId.get("send").disabled, true);

  // Starting a fresh text-only chat clears the alert and re-enables #send even with vision_loaded=false.
  h.byId.get("newchat").click(); // arm confirmation
  h.byId.get("newchat").click(); // confirm clear
  assert.equal(h.api.getMsgs().length, 0);
  assert.equal(h.byId.get("send").disabled, false, "#send must be enabled in a fresh text-only chat");
  assert.equal(h.byId.get("attach-err").classList.contains("show"), false, "#attach-err must clear on fresh chat");
});

test("multimodal budgeting strips base64 from /v1/tokenize, includes staged images & response_format, and redacts #api-curl", async () => {
  const h = createHarness();
  const tokenizeBodies = [];
  const chatBodies = [];
  const fakePngDataUrl = "data:image/png;base64," + "A".repeat(4096);

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 4096, tokenize: true, modalities: { vision: true } }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      tokenizeBodies.push(opts.body);
      const parsed = JSON.parse(opts.body);
      let n = 10;
      for (const m of parsed.messages || []) {
        if (Array.isArray(m.content)) {
          for (const b of m.content) {
            if (b.type === "image_url" && b.image_url && b.image_url.width) n += 184;
            if (b.type === "text") n += b.text.length;
          }
        } else if (typeof m.content === "string") {
          n += m.content.length;
        }
      }
      if (parsed.response_format) n += JSON.stringify(parsed.response_format).length;
      return { ok: true, json: async () => ({ count: n, context_max: 4096, remaining: Math.max(0, 4096 - n) }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatBodies.push(opts.body);
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "ok" } }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));

  // Add a historical multimodal user turn and a staged image.
  h.api.addNode(null, {
    role: "user",
    content: "first turn",
    images: [{ id: 1, name: "hist.png", type: "image/png", bytes: 3000, width: 64, height: 64, dataUrl: fakePngDataUrl }],
  });
  h.api.setStaged([
    { id: 2, name: "staged.png", type: "image/png", bytes: 3000, width: 128, height: 96, dataUrl: fakePngDataUrl },
  ]);

  // Switch output format to json_schema -> triggers immediate scheduleBudget(true) and updateCurl().
  const fmtBtn = h.byId.get("seg-format").querySelectorAll("button").find((b) => b.dataset.v === "json_schema");
  assert.ok(fmtBtn, "Expected json_schema format button");
  fmtBtn.click();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.ok(tokenizeBodies.length >= 1, "Expected /v1/tokenize call after switching format");
  const lastTokRaw = tokenizeBodies[tokenizeBodies.length - 1];
  assert.ok(!lastTokRaw.includes("data:image/"), "/v1/tokenize payload must contain zero data:image/ base64 strings");
  assert.ok(lastTokRaw.length < 1024, `Expected compact /v1/tokenize payload (< 1024 B), got ${lastTokRaw.length}`);
  const lastTok = JSON.parse(lastTokRaw);
  assert.equal(lastTok.response_format?.type, "json_schema", "/v1/tokenize must include response_format");
  const imgBlocks = lastTok.messages.flatMap((m) => Array.isArray(m.content) ? m.content.filter((b) => b.type === "image_url") : []);
  assert.equal(imgBlocks.length, 2, "Both historical and staged images must be serialized as dimension blocks");
  assert.deepEqual(imgBlocks[0].image_url, { width: 64, height: 64 });
  assert.deepEqual(imgBlocks[1].image_url, { width: 128, height: 96 });

  // #api-curl must redact both images cleanly in code textContent and dataset.copy.
  h.api.updateCurl();
  const curlEl = h.byId.get("api-curl");
  const curlCmd = curlEl.dataset.copy;
  assert.ok(!curlCmd.includes("A".repeat(64)), "#api-curl must not contain raw base64 bytes");
  assert.ok(curlCmd.includes("data:image/png;base64,<REDACTED_IMAGE_1_64x64>"), "Expected redacted placeholder for image 1");
  assert.ok(curlCmd.includes("data:image/png;base64,<REDACTED_IMAGE_2_128x96>"), "Expected redacted placeholder for image 2");
  assert.equal(curlEl.querySelector("code").textContent, curlCmd);

  // Actual buildBody() for /v1/chat/completions must preserve full base64 dataUrl.
  const fullBody = h.api.buildBody();
  const fullImgBlocks = fullBody.messages.flatMap((m) => Array.isArray(m.content) ? m.content.filter((b) => b.type === "image_url") : []);
  assert.equal(fullImgBlocks[0].image_url.url, fakePngDataUrl);

  // Editing #schema-body updates draft key and schedules budget recalculation.
  const keyBefore = h.api.computeDraftKey();
  const schemaBody = h.byId.get("schema-body");
  schemaBody.value = '{"type":"object","properties":{"title":{"type":"string"}}}';
  schemaBody.dispatchEvent({ type: "input", target: schemaBody });
  assert.notEqual(h.api.computeDraftKey(), keyBefore, "computeDraftKey must change when #schema-body changes");

  // Removing staged image via tray button updates #api-curl and triggers /v1/tokenize immediately.
  h.api.renderTray();
  assert.ok(h.byId.get("tray-tiles").innerHTML.includes("data-rm-staged=\"0\""), "Expected staged image remove button in tray HTML");
  const tokCountBeforeRm = tokenizeBodies.length;
  const mockRmBtn = { dataset: { rmStaged: "0" } };
  h.byId.get("tray-tiles").dispatchEvent({ type: "click", target: { closest: (sel) => (sel === "[data-rm-staged]" ? mockRmBtn : null) } });
  await new Promise((r) => setImmediate(r));
  assert.ok(tokenizeBodies.length > tokCountBeforeRm, "Removing staged image must trigger /v1/tokenize");
  assert.ok(!h.byId.get("api-curl").dataset.copy.includes("<REDACTED_IMAGE_2_128x96>"), "Removed staged image must disappear from #api-curl");
});

test("fallback budget mode (404 /v1/tokenize) estimates non-zero vision tokens and response_format tokens", async () => {
  const h = createHarness();
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 4096, tokenize: true, modalities: { vision: true } }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      return { ok: false, status: 404, json: async () => ({ error: { message: "not found" } }) };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  h.api.setStaged([
    { id: 1, name: "img.png", type: "image/png", bytes: 200, width: 64, height: 64, dataUrl: "data:image/png;base64,AAAA" },
  ]);
  await h.api.runBudget();
  const imgOnlyBudget = h.api.getBudgetState();
  assert.equal(imgOnlyBudget.exact, false);
  assert.ok(imgOnlyBudget.count >= 184, `Expected >= 184 fallback tokens for 64x64 image, got ${imgOnlyBudget.count}`);

  // Enable json_schema and verify fallback estimate increases to include schema tokens.
  const fmtBtn = h.byId.get("seg-format").querySelectorAll("button").find((b) => b.dataset.v === "json_schema");
  fmtBtn.click();
  await h.api.runBudget();
  const withSchemaBudget = h.api.getBudgetState();
  assert.equal(withSchemaBudget.exact, false);
  assert.ok(withSchemaBudget.count > imgOnlyBudget.count, "Fallback budget must include response_format schema tokens");
});

test("mobile header reflows status onto a full-width second row at <= 560px without hiding #model or clipping #phase", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
  assert.ok(styleMatch, "Expected <style> block");
  const css = styleMatch[1];

  // Old 420px breakpoint that hid #model and truncated span:first-child must be removed.
  assert.ok(!/@media\s*\(max-width:\s*420px\)/.test(css), "Legacy @media (max-width: 420px) breakpoint should be replaced by 560px");

  // Extract @media (max-width: 560px) block.
  const m560 = css.match(/@media\s*\(max-width:\s*560px\)\s*\{([\s\S]*?)\n\}/);
  assert.ok(m560, "Expected @media (max-width: 560px) media query");
  const block = m560[1];

  assert.match(block, /header\s+\.brand\s*\{[^}]*order:\s*1\b/, "header .brand should have order: 1");
  assert.match(block, /header\s+\.acts\s*\{[^}]*order:\s*2\b/, "header .acts should have order: 2");
  assert.match(
    block,
    /header\s+\.status\s*\{[^}]*order:\s*3\b[^}]*flex:\s*1\s+0\s+100%[^}]*flex-wrap:\s*wrap[^}]*border-top:\s*var\(--hair\)/,
    "header .status should span row two with order: 3, flex: 1 0 100%, flex-wrap: wrap, and border-top: var(--hair)"
  );
  assert.match(block, /header\s+\.status\s*>\s*span:first-child\s*\{[^}]*flex:\s*0\s+0\s+auto\b/, "header .status > span:first-child should keep flex: 0 0 auto");
  assert.match(
    block,
    /header\s+\.status\s*>\s*#model\s*\{[^}]*flex:\s*1\s+1\s+120px[^}]*min-width:\s*0[^}]*border-right:\s*none\b/,
    "header .status > #model should have flex: 1 1 120px, min-width: 0, and border-right: none"
  );
  assert.ok(!/display:\s*none/.test(block), "@media (max-width: 560px) must not hide #model");

  // Preserve 860px single-row tablet rules and 44px touch targets via global --target-min token.
  assert.match(css, /@media\s*\(max-width:\s*860px\)\s*\{[\s\S]*?header\s+\.status\s*>\s*#model\s*\{\s*flex:\s*1\s+1\s+0;\s*\}/);
  assert.match(css, /button\s*\{\s*min-width:\s*var\(--target-min\);\s*min-height:\s*var\(--target-min\);\s*\}/);
  assert.match(css, /@media\s*\(pointer:\s*coarse\),\s*\(max-width:\s*860px\)\s*\{[\s\S]*?:root\s*\{\s*--target-min:\s*44px;\s*\}/);
});

test("@media (forced-colors: active) styles overflow budget bar, invalid banners, and tool/input focus outlines", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)[1];
  const fcStart = styleBlock.indexOf("@media (forced-colors: active)");
  assert.notEqual(fcStart, -1, "Expected @media (forced-colors: active) block in web/index.html");
  const fcBlock = styleBlock.slice(fcStart);

  // Overflow budget bar and nested track/fill must match specificity (1,1,1) and contrast with Highlight/HighlightText.
  assert.match(fcBlock, /#budget-bar\.overflow\s*,[\s\S]*?background:\s*Highlight;[\s\S]*?color:\s*HighlightText;/);
  assert.match(
    fcBlock,
    /#budget-bar\.overflow\s+\.budget-track\s*\{[^}]*forced-color-adjust:\s*none;[^}]*background:\s*Highlight;[^}]*border-color:\s*HighlightText;/,
  );
  assert.match(
    fcBlock,
    /#budget-bar\.overflow\s+\.budget-fill\s*\{[^}]*forced-color-adjust:\s*none;[^}]*background:\s*HighlightText;/,
  );

  // Invalid error banners and buttons on inverted surfaces must use Highlight/HighlightText.
  assert.match(fcBlock, /\.tools-bar\.invalid\s*,[\s\S]*?\.schema-status\.invalid\s*\{[^}]*background:\s*Highlight;[^}]*color:\s*HighlightText;/);
  assert.match(
    fcBlock,
    /\.tools-bar\.invalid\s+button\s*\{[^}]*forced-color-adjust:\s*none;[^}]*background:\s*Highlight;[^}]*color:\s*HighlightText;[^}]*border-color:\s*HighlightText;/,
  );

  // Active header buttons (expanded, pressed, confirm) must keep system colors on hover and focus.
  assert.match(
    fcBlock,
    /header\s+\.acts\s+button\[data-confirm="true"\][\s\S]*?header\s+\.acts\s+button\[aria-expanded="true"\]:not\(:disabled\):hover[\s\S]*?header\s+\.acts\s+button\[aria-pressed="true"\]:not\(:disabled\):hover[\s\S]*?header\s+\.acts\s+button\[data-confirm="true"\]:not\(:disabled\):hover[\s\S]*?forced-color-adjust:\s*none;[^}]*background:\s*Highlight;[^}]*color:\s*HighlightText;/,
  );
  assert.match(
    fcBlock,
    /header\s+\.acts\s+button\[data-confirm="true"\]:focus-visible[\s\S]*?header\s+\.acts\s+button\[aria-expanded="true"\]:not\(:disabled\):hover:focus-visible[\s\S]*?header\s+\.acts\s+button\[aria-pressed="true"\]:not\(:disabled\):hover:focus-visible[\s\S]*?header\s+\.acts\s+button\[data-confirm="true"\]:not\(:disabled\):hover:focus-visible[\s\S]*?outline:\s*2px solid HighlightText;/,
  );

  // Composer error/notice banners and their dismiss buttons must use system colors.
  assert.match(
    fcBlock,
    /#attach-err\s*,[\s\S]*?#text-attach-notice\s*,[\s\S]*?\.composer-err\s*,[\s\S]*?forced-color-adjust:\s*none;[^}]*background:\s*Highlight;[^}]*color:\s*HighlightText;[^}]*border-left:\s*4px solid Highlight;/,
  );
  assert.match(
    fcBlock,
    /#attach-err\s+button\s*,[\s\S]*?\.tools-bar\.invalid\s+button\s*\{[^}]*forced-color-adjust:\s*none;[^}]*background:\s*Highlight;[^}]*color:\s*HighlightText;[^}]*border-color:\s*HighlightText;/,
  );
  assert.match(
    fcBlock,
    /#attach-err\s+button:hover\s*,[\s\S]*?\.tools-bar\.invalid\s+button:hover\s*\{[^}]*forced-color-adjust:\s*none;[^}]*background:\s*Canvas;[^}]*color:\s*CanvasText;[^}]*border-color:\s*CanvasText;/,
  );

  // Missing focus and focus-visible selectors must be present in forced-colors mode.
  assert.match(fcBlock, /\.tc-input:focus\s*\{[^}]*outline:\s*2px solid Highlight;/);
  assert.match(fcBlock, /\.tools-bar\s+button:focus-visible\s*,[\s\S]*?outline:\s*2px solid Highlight;/);
  assert.match(fcBlock, /\.tools-bar\.invalid\s+button:hover:focus-visible\s*,[\s\S]*?outline:\s*2px solid Highlight;/);
  assert.match(fcBlock, /#attach-err\s+button:hover:focus-visible\s*,[\s\S]*?outline:\s*2px solid Highlight;/);
  assert.match(fcBlock, /\.tc-btn:focus-visible\s*,[\s\S]*?outline:\s*2px solid Highlight;/);
  assert.match(fcBlock, /\.tc-input:focus-visible\s*,[\s\S]*?outline:\s*2px solid Highlight;/);
  assert.match(fcBlock, /#attach-err\s+button:focus-visible\s*,[\s\S]*?#text-attach-notice\s+button:focus-visible\s*,[\s\S]*?\.tools-bar\.invalid\s+button:focus-visible\s*\{[^}]*outline:\s*2px solid HighlightText;/);
  assert.match(fcBlock, /\.tools-bar\.invalid\s+button:focus-visible\s*\{[^}]*outline:\s*2px solid HighlightText;/);
});

test("RETRY on a failed assistant node with a sibling branch anchors to original user or tool parent", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });

  const sentBodies = [];
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBodies.push(JSON.parse(opts.body));
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Fresh reply" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  // Case 1: Branched under a user parent (sibling branch + failed assistant branch).
  const u0 = h.api.addNode(null, { role: "user", content: "Hello" });
  const a0Sib = h.api.addNode(u0.id, { role: "assistant", content: "Sibling reply" });
  const a0Err = h.api.addNode(u0.id, { role: "assistant", content: "", error: "network timeout" });
  h.api.render();

  const retryBtn = { dataset: { act: "retry", i: "1", id: a0Err.id }, disabled: false, closest: () => retryBtn };
  h.log.dispatchEvent({ type: "click", target: retryBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const t1 = h.api.getTree();
  assert.equal(t1.nodes[a0Err.id], undefined, "Failed assistant node must be deleted");
  assert.ok(t1.nodes[a0Sib.id], "Sibling branch must remain intact");
  assert.equal(t1.nodes[u0.id].children.length, 2, "Original user parent must have sibling + retried child");
  assert.equal(t1.nodes[u0.id].children[0], a0Sib.id);
  const retriedId = t1.nodes[u0.id].children[1];
  assert.equal(t1.nodes[retriedId].parentId, u0.id);
  assert.equal(t1.nodes[retriedId].content, "Fresh reply");
  assert.deepEqual(sentBodies[0].messages, [{ role: "user", content: "Hello" }]);

  // Case 2: Branched under a tool parent (tool -> sibling assistant, tool -> failed assistant).
  const uTool = h.api.addNode(null, { role: "user", content: "Use tool" });
  const aCall = h.api.addNode(uTool.id, {
    role: "assistant",
    content: "",
    tool_calls: [{ id: "call_1", type: "function", function: { name: "lookup", arguments: "{}" } }],
  });
  const toolRes = h.api.addNode(aCall.id, { role: "tool", tool_call_id: "call_1", content: "42" });
  const aToolSib = h.api.addNode(toolRes.id, { role: "assistant", content: "Old answer" });
  const aToolErr = h.api.addNode(toolRes.id, { role: "assistant", content: "", error: "server 500" });
  h.api.render();

  const retryToolBtn = { dataset: { act: "retry", i: "3", id: aToolErr.id }, disabled: false, closest: () => retryToolBtn };
  h.log.dispatchEvent({ type: "click", target: retryToolBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const t2 = h.api.getTree();
  assert.equal(t2.nodes[aToolErr.id], undefined, "Failed tool-chain assistant node must be deleted");
  assert.ok(t2.nodes[aToolSib.id], "Sibling branch under tool node must remain intact");
  assert.equal(t2.nodes[toolRes.id].children.length, 2);
  const retriedToolId = t2.nodes[toolRes.id].children[1];
  assert.equal(t2.nodes[retriedToolId].parentId, toolRes.id);
  assert.deepEqual(sentBodies[1].messages.map((m) => m.role), ["user", "assistant", "tool"]);
});

test("TRIM OLDEST stays disabled on single-turn tool chain and setBusy(false) preserves disabled state", () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([
    { role: "user", content: "Run tool" },
    { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "f", arguments: "{}" } }] },
    { role: "tool", tool_call_id: "c1", content: "res" },
    { role: "assistant", content: "", error: "prompt exceeds context limit", errorOverflow: true },
  ], { indexedDB: idb.indexedDB });

  const path = h.api.getMsgs();
  assert.equal(h.api.findNextUserTurnIndex(path, 3), -1);
  const html = h.api.errHtml(path[3], 3, path);
  assert.ok(html.includes('data-act="trim-retry"'), "Overflow error must render trim-retry button");
  assert.ok(html.includes('data-can-trim="false"'), "Single-turn tool chain must mark data-can-trim=false");
  assert.ok(html.includes(" disabled"), "TRIM OLDEST must be disabled when no later user turn exists");

  // Verify setBusy(false) preserves disabled state based on data-can-trim.
  const errEl = h.document.createElement("div");
  errEl.className = "err";
  const actsEl = h.document.createElement("div");
  actsEl.className = "err-acts";
  const btn = h.document.createElement("button");
  btn.dataset.act = "trim-retry";
  btn.dataset.i = "3";
  btn.dataset.canTrim = "false";
  btn.disabled = true;
  actsEl.appendChild(btn);
  errEl.appendChild(actsEl);
  h.log.children[3].appendChild(errEl);

  h.api.setBusy(true);
  assert.equal(btn.disabled, true);
  h.api.setBusy(false);
  assert.equal(btn.disabled, true, "setBusy(false) must keep TRIM OLDEST disabled when data-can-trim is false");

  // Programmatic trim-retry click or trimOldestTurn(true) must not mutate the tree.
  const beforeIds = h.api.getMsgs().map((m) => m.id);
  h.api.trimOldestTurn(true);
  assert.deepEqual(h.api.getMsgs().map((m) => m.id), beforeIds, "trimOldestTurn(true) must abort without mutating");
  const fakeBtn = { dataset: { act: "trim-retry", i: "3", id: path[3].id }, disabled: false, closest: () => fakeBtn };
  h.log.dispatchEvent({ type: "click", target: fakeBtn });
  assert.deepEqual(h.api.getMsgs().map((m) => m.id), beforeIds, "trim-retry handler must abort when no later user turn exists");
});

test("TRIM OLDEST on multi-turn tool chain removes entire oldest user turn atomically and preserves sibling roots", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });

  const sentBodies = [];
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBodies.push(JSON.parse(opts.body));
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Recovered" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  // Create sibling root 0 and root 2 around the active root 1 to verify rootIds position preservation.
  const rootBefore = h.api.addNode(null, { role: "user", content: "Other branch A" });
  const u0 = h.api.addNode(null, { role: "user", content: "Turn 0" });
  const a0 = h.api.addNode(u0.id, { role: "assistant", content: "", tool_calls: [{ id: "c0", type: "function", function: { name: "f", arguments: "{}" } }] });
  const t0 = h.api.addNode(a0.id, { role: "tool", tool_call_id: "c0", content: "tool out" });
  const a1 = h.api.addNode(t0.id, { role: "assistant", content: "Turn 0 done" });
  const u1 = h.api.addNode(a1.id, { role: "user", content: "Turn 1" });
  const a2Sib = h.api.addNode(u1.id, { role: "assistant", content: "Turn 1 sibling" });
  const a2Err = h.api.addNode(u1.id, { role: "assistant", content: "", error: "prompt exceeds context limit", errorOverflow: true });
  const rootAfter = h.api.addNode(null, { role: "user", content: "Other branch B" });

  // Switch active leaf back to a2Err on the middle root branch.
  const tree = h.api.getTree();
  tree.activeLeafId = a2Err.id;
  h.api.render();

  const path = h.api.getMsgs();
  assert.equal(path.length, 6);
  assert.equal(h.api.findNextUserTurnIndex(path, 5), 4);
  const html = h.api.errHtml(path[5], 5, path);
  assert.ok(html.includes('data-can-trim="true"'));
  assert.ok(!html.includes(" disabled"));

  const trimBtn = { dataset: { act: "trim-retry", i: "5", id: a2Err.id }, disabled: false, closest: () => trimBtn };
  h.log.dispatchEvent({ type: "click", target: trimBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(sentBodies.length, 1);
  assert.deepEqual(sentBodies[0].messages, [{ role: "user", content: "Turn 1" }]);
  assert.deepEqual(Array.from(tree.rootIds), [rootBefore.id, u1.id, rootAfter.id], "Promoted u1 must replace u0 at its former rootIds position");
  assert.equal(tree.nodes[u0.id], undefined);
  assert.equal(tree.nodes[a0.id], undefined);
  assert.equal(tree.nodes[t0.id], undefined);
  assert.equal(tree.nodes[a1.id], undefined);
  assert.equal(tree.nodes[a2Err.id], undefined);
  assert.ok(tree.nodes[a2Sib.id], "Sibling branch under u1 must remain intact");
  assert.equal(tree.nodes[u1.id].parentId, null);
  assert.equal(tree.nodes[u1.id].children.length, 2);
  assert.deepEqual(Array.from(h.api.getMsgs(), (m) => [m.role, m.content]), [
    ["user", "Turn 1"],
    ["assistant", "Recovered"],
  ]);
});

test("#warn-trim on a single-turn branch with sibling roots deletes only the active root branch", () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });

  const rootA = h.api.addNode(null, { role: "user", content: "Root A" });
  const replyA = h.api.addNode(rootA.id, { role: "assistant", content: "Reply A" });
  const rootB = h.api.addNode(null, { role: "user", content: "Root B" });
  const replyB = h.api.addNode(rootB.id, { role: "assistant", content: "Reply B" });
  h.api.render();

  h.api.enterStorageFallback(new Error("QuotaExceededError"));
  const warnTrim = h.byId.get("warn-trim");
  assert.equal(warnTrim.disabled, false, "#warn-trim must be enabled when active path is non-empty and not busy");

  h.api.setBusy(true);
  assert.equal(warnTrim.disabled, true);
  h.api.setBusy(false);
  assert.equal(warnTrim.disabled, false, "setBusy(false) must re-enable #warn-trim when active path is non-empty");

  warnTrim.click();

  const tree = h.api.getTree();
  assert.deepEqual(Array.from(tree.rootIds), [rootA.id], "Only active single-turn root branch B must be deleted");
  assert.equal(tree.nodes[rootB.id], undefined);
  assert.equal(tree.nodes[replyB.id], undefined);
  assert.ok(tree.nodes[rootA.id] && tree.nodes[replyA.id], "Unrelated root branch A must be preserved");
  assert.equal(tree.activeLeafId, replyA.id, "Active leaf must switch to remaining root branch A");
  assert.equal(warnTrim.disabled, false, "#warn-trim stays enabled while remaining root branch is non-empty");

  // Trimming the final remaining single-turn root empties the tree and disables #warn-trim.
  warnTrim.click();
  assert.deepEqual(Array.from(tree.rootIds), []);
  assert.equal(tree.activeLeafId, null);
  assert.equal(warnTrim.disabled, true);
});

test("sidebar CSS uses fluid reflow and rem-bounded tracks for 200% text scaling", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const style = html.match(/<style>([\s\S]*?)<\/style>/)[1];

  const rule = (selector) => {
    const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const m = style.match(new RegExp(`(^|\\n)${escaped}\\s*\\{([^}]*)\\}`));
    assert.ok(m, `Expected CSS rule for ${selector}`);
    return m[2];
  };

  // Requirement 1: desktop .tabs button expands vertically instead of fixed 36px height
  const tabsBtn = rule(".tabs button");
  assert.match(tabsBtn, /min-height:\s*max\(36px,\s*var\(--target-min\)\)/);
  assert.doesNotMatch(tabsBtn, /(^|[;\s])height:\s*36px/);
  assert.match(tabsBtn, /padding:\s*[^;]*[1-9]/);

  // Requirement 2: .tkv and .tkv-bar .row wrap without white-space: nowrap
  assert.match(rule(".tkv"), /flex-wrap:\s*wrap/);
  assert.doesNotMatch(rule(".tkv .k"), /white-space:\s*nowrap/);
  assert.doesNotMatch(rule(".tkv .v"), /white-space:\s*nowrap/);
  assert.match(rule(".tkv-bar .row"), /flex-wrap:\s*wrap/);

  // Requirement 3: .field and .toggle-row use rem-based tracks bounded by percentage cap
  assert.match(rule(".field"), /grid-template-columns:\s*minmax\(0,\s*1fr\)\s+min\(\s*5\.5rem\s*,\s*\d+%\s*\)/);
  assert.match(rule(".toggle-row"), /grid-template-columns:\s*minmax\(0,\s*1fr\)\s+min\(\s*6rem\s*,\s*\d+%\s*\)/);

  // Requirement 4: .tools-bar and .schema-bar wrap and .tstatus does not ellipsis-clip
  assert.match(rule(".tools-bar"), /flex-wrap:\s*wrap/);
  const tstatus = rule(".tools-bar .tstatus");
  assert.doesNotMatch(tstatus, /text-overflow:\s*ellipsis/);
  assert.doesNotMatch(tstatus, /white-space:\s*nowrap/);
  assert.match(rule(".schema-bar"), /flex-wrap:\s*wrap/);

  // Requirement 5: .kv wraps so left-column labels do not collapse
  assert.match(rule(".kv"), /flex-wrap:\s*wrap/);

  // Guardrails: desktop aside stays 340px and coarse/mobile 44px touch targets remain intact
  assert.match(rule("main"), /grid-template-columns:\s*minmax\(0,\s*1fr\)\s+340px/);
  assert.match(style, /@media\s*\(pointer:\s*coarse\),\s*\(max-width:\s*860px\)\s*\{[\s\S]*?--target-min:\s*44px/);
});

test("staged thumbnails use native buttons and #zoom-modal uses native <dialog> with focus management", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  assert.ok(html.includes('<dialog id="zoom-modal" aria-label="Image preview">'), "#zoom-modal must be a native <dialog>");
  assert.ok(html.includes(".tile-thumb:focus-visible"), "Staged thumbnail buttons must style :focus-visible");
  assert.ok(html.includes("#zoom-modal::backdrop"), "Native dialog must style ::backdrop");

  const h = createHarness([{ role: "user", content: "Hello" }]);
  const img = { id: 1, name: "diagram.png", bytes: 2048, width: 320, height: 240, dataUrl: "data:image/png;base64,AAAA" };
  h.api.setStaged([img]);
  h.api.renderTray();

  const trayHtml = h.byId.get("tray-tiles").innerHTML;
  assert.ok(trayHtml.includes('<button class="tile-thumb" type="button" data-zoom-staged="0" aria-label="Preview diagram.png">'));
  assert.ok(trayHtml.includes('</button><button class="tile-rm" type="button" data-rm-staged="0" aria-label="Remove diagram.png">X</button>'));

  const zModal = h.byId.get("zoom-modal");
  const zClose = h.byId.get("zoom-close");
  const zImg = h.byId.get("zoom-img");
  const trigger = new MockElement("button");
  trigger._ownerDocument = h.document;
  trigger.isConnected = true;

  // Opening via openZoom calls showModal() and focuses #zoom-close.
  h.api.openZoom(img, trigger);
  assert.equal(zModal.open, true);
  assert.equal(zModal.showModalCalls, 1);
  assert.equal(h.document.activeElement, zClose);
  assert.equal(zImg.src, img.dataUrl);

  // Global Escape listener must not clear inline editing while #zoom-modal is open.
  const firstId = h.api.getMsgs()[0].id;
  const editBtn = new MockElement("button");
  editBtn.dataset.act = "edit";
  editBtn.dataset.id = firstId;
  editBtn.closest = () => editBtn;
  h.log.dispatchEvent({ type: "click", target: editBtn });
  assert.ok(h.api.findInlineEditor(firstId), "Inline editor should be active before Escape");
  h.document.dispatchEvent({ type: "keydown", key: "Escape" });
  assert.ok(h.api.findInlineEditor(firstId), "Global Escape must not clear edit state while #zoom-modal is open");

  // Closing restores focus to connected trigger and clears #zoom-img src attribute.
  h.api.closeZoom();
  assert.equal(zModal.open, false);
  assert.equal(zModal.closeCalls, 1);
  assert.equal(zImg.getAttribute("src"), null);
  assert.equal(h.document.activeElement, trigger);

  // If trigger is detached before close, focus falls back to #input.
  h.api.openZoom(img, trigger);
  trigger.isConnected = false;
  h.api.closeZoom();
  assert.equal(h.document.activeElement, h.byId.get("input"));
});

test("composer uses rem container query to stack actions and wraps #text-attachments-bar", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)[1];

  // form#composer must declare inline-size container containment
  assert.match(styleBlock, /form#composer\s*\{[^}]*container-type:\s*inline-size/i);

  // @container query must use rem threshold and stack .composer-row with 44px touch targets
  const containerIdx = styleBlock.search(/@container\s+composer\s*\(\s*max-width:\s*38rem\s*\)/);
  assert.ok(containerIdx >= 0, "Expected @container composer (max-width: 38rem) rule");
  const maxHeightIdx = styleBlock.indexOf("@media (max-height: 450px)");
  const maxWidth860Idx = styleBlock.indexOf("@media (max-width: 860px)");
  assert.ok(containerIdx > maxWidth860Idx, "@container rule must appear after @media (max-width: 860px)");
  assert.ok(containerIdx < maxHeightIdx, "@container rule must appear before @media (max-height: 450px)");

  const containerBlock = styleBlock.slice(containerIdx, maxHeightIdx);
  assert.match(containerBlock, /\.composer-row\s*\{[^}]*grid-template-columns:\s*repeat\(3,\s*minmax\(0,\s*1fr\)\)/);
  assert.match(containerBlock, /#input\s*\{[^}]*grid-column:\s*1\s*\/\s*-1/);
  assert.match(containerBlock, /min-width:\s*0/);
  assert.match(containerBlock, /min-height:\s*44px/);
  assert.match(containerBlock, /white-space:\s*normal/);

  // #text-attachments-bar must wrap and .text-att-drop-hint must allow normal wrapping
  assert.match(styleBlock, /#text-attachments-bar\s*\{[^}]*flex-wrap:\s*wrap/);
  assert.match(styleBlock, /\.text-att-drop-hint\s*\{[^}]*white-space:\s*normal/);
});

test("legacy migration QuotaExceededError leaves persistQueue healthy so #warn-trim recovers to IDB", async () => {
  const unhandled = [];
  const onUnhandled = (reason) => unhandled.push(reason);
  process.on("unhandledRejection", onUnhandled);
  try {
    // Two-turn legacy chat whose serialized tree exceeds maxPutBytes, while one turn fits.
    const legacyMsgs = [
      { role: "user", content: "Turn 1 " + "a".repeat(220) },
      { role: "assistant", content: "Reply 1 " + "b".repeat(220) },
      { role: "user", content: "Turn 2" },
      { role: "assistant", content: "Reply 2" },
    ];
    const idb = makeMockIndexedDB({ maxPutBytes: 500 });
    const h = createHarness(legacyMsgs, { indexedDB: idb.indexedDB });

    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    // Migration hit QuotaExceededError -> fallback mode, legacy localStorage preserved.
    assert.equal(h.api.getStorageState().mode, "fallback");
    assert.match(h.byId.get("e-storage").textContent, /^MEM · /);
    assert.equal(h.byId.get("storage-warn").hidden, false);
    assert.equal(h.storage.has("macseek.chat"), true, "Legacy chat must not be cleared before IDB write succeeds");

    // Clicking #warn-trim removes the oldest turn, writes smaller transcript to IDB, and recovers.
    h.byId.get("warn-trim").click();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    assert.equal(h.api.getStorageState().mode, "idb");
    assert.match(h.byId.get("e-storage").textContent, /^IDB · /);
    assert.equal(h.byId.get("storage-warn").hidden, true);
    assert.equal(h.byId.get("storage-bar").hidden, true);
    assert.equal(h.storage.has("macseek.chat"), false, "Legacy chat should be cleared after successful IDB recovery");
    assert.equal(h.api.getMsgs().length, 2);
    assert.ok(idb.stores.get("transcripts")?.get("active"), "Trimmed transcript must be written to IndexedDB");
    assert.equal(unhandled.length, 0, `Expected no unhandled rejections, got: ${unhandled}`);
  } finally {
    process.off("unhandledRejection", onUnhandled);
  }
});

test("legacy migration compacts oversized attachment text on QuotaExceededError without entering fallback", async () => {
  const bigText = "z".repeat(4000);
  const legacyMsgs = [
    {
      role: "user",
      content: "Inspect attachment",
      attachments: [{ name: "huge.log", size: 4000, text: bigText, tokens: 1000, exact: true }],
    },
  ];
  const idb = makeMockIndexedDB({ maxPutBytes: 1000 });
  const h = createHarness(legacyMsgs, { indexedDB: idb.indexedDB });

  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(h.api.getStorageState().mode, "idb");
  assert.match(h.byId.get("e-storage").textContent, /^IDB · /);
  assert.equal(h.byId.get("storage-warn").hidden, true);
  assert.equal(h.storage.has("macseek.chat"), false);
  assert.equal(h.byId.get("text-attach-notice").classList.contains("visible"), true);
  assert.ok(h.byId.get("text-attach-notice-text").textContent.includes("STORAGE QUOTA EXCEEDED"));

  const manifest = idb.stores.get("transcripts")?.get("active");
  assert.ok(manifest, "Compacted legacy transcript must be persisted in IndexedDB");
  assert.equal(manifest.version, 3);
  const stored = readMockV3Tree(idb);
  const storedNode = Object.values(stored.nodes)[0];
  assert.equal(storedNode.attachments[0].name, "huge.log");
  assert.equal(storedNode.attachments[0].text, undefined);
  assert.equal(storedNode.attachments[0].textOmitted, true);
});

test("delayed IndexedDB hydration past loadProps() triggers /v1/tokenize and updates #budget-text from PROMPT 0", async () => {
  const savedTree = {
    version: 2,
    nodes: {
      n1: { id: "n1", parentId: null, children: ["n2"], lastChildId: "n2", role: "user", content: "Hello saved history" },
      n2: { id: "n2", parentId: "n1", children: [], lastChildId: null, role: "assistant", content: "Saved reply" },
    },
    rootIds: ["n1"],
    activeLeafId: "n2",
  };
  let tokenizeCalls = 0;
  const idb = makeMockIndexedDB({ deferOpen: true, initialData: savedTree });
  const h = createHarness([], {
    indexedDB: idb.indexedDB,
    fetch: async (url) => {
      if (String(url).endsWith("/props")) {
        return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, tokenize: true }) };
      }
      if (String(url).endsWith("/v1/tokenize")) {
        tokenizeCalls++;
        return { ok: true, json: async () => ({ count: 42, context_max: 8192, remaining: 8150 }) };
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
    },
  });

  // loadProps() finishes while IndexedDB open is still pending -> empty tree -> PROMPT 0, 0 tokenize calls.
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, 0);
  assert.ok(h.byId.get("budget-text").textContent.includes("PROMPT 0"));

  // Now IndexedDB open resolves and hydrates the saved transcript -> triggers /v1/tokenize once.
  idb.flushOpen();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(tokenizeCalls, 1);
  assert.ok(h.byId.get("budget-text").textContent.includes("PROMPT 42"), `Expected PROMPT 42, got: ${h.byId.get("budget-text").textContent}`);
});

test("fast startup deduplicates /v1/tokenize when initStorage() finishes before loadProps() and for empty chats", async () => {
  const savedTree = {
    version: 2,
    nodes: {
      n1: { id: "n1", parentId: null, children: [], lastChildId: null, role: "user", content: "Fast startup prompt" },
    },
    rootIds: ["n1"],
    activeLeafId: "n1",
  };
  let tokenizeCalls = 0;
  let resolveProps;
  const propsPromise = new Promise((r) => { resolveProps = r; });

  const idb = makeMockIndexedDB({ initialData: savedTree });
  const h = createHarness([], {
    indexedDB: idb.indexedDB,
    fetch: async (url) => {
      if (String(url).endsWith("/props")) {
        return propsPromise;
      }
      if (String(url).endsWith("/v1/tokenize")) {
        tokenizeCalls++;
        return { ok: true, json: async () => ({ count: 17, context_max: 8192, remaining: 8175 }) };
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
    },
  });

  // initStorage() completes before /props resolves -> sends 1 /v1/tokenize call.
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, 1);
  assert.ok(h.byId.get("budget-text").textContent.includes("PROMPT 17"));

  // Now /props resolves with tokenize: true -> scheduleBudget(true) skips duplicate /v1/tokenize.
  resolveProps({ ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, tokenize: true }) });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, 1, "loadProps() must not send a duplicate /v1/tokenize for unchanged draft and mode");

  // Empty chat startup sends 0 /v1/tokenize calls.
  let emptyTokenizeCalls = 0;
  const emptyIdb = makeMockIndexedDB();
  createHarness([], {
    indexedDB: emptyIdb.indexedDB,
    fetch: async (url) => {
      if (String(url).endsWith("/props")) {
        return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, tokenize: true }) };
      }
      if (String(url).endsWith("/v1/tokenize")) {
        emptyTokenizeCalls++;
        return { ok: true, json: async () => ({ count: 0, context_max: 8192, remaining: 8192 }) };
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
    },
  });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(emptyTokenizeCalls, 0);
});

test("same-length edits to system prompt, tools JSON, schema, and input invalidate budget freshness and re-tokenize", async () => {
  let tokenizeCalls = 0;
  const h = createHarness([{ role: "user", content: "Hello" }], {
    fetch: async (url) => {
      if (String(url).endsWith("/props")) {
        return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, tokenize: true }) };
      }
      if (String(url).endsWith("/v1/tokenize")) {
        tokenizeCalls++;
        return { ok: true, json: async () => ({ count: 10 + tokenizeCalls, context_max: 8192 }) };
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
    },
  });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  const baseline = tokenizeCalls;
  assert.ok(baseline >= 1);

  // Same-length edit to system prompt must invalidate freshness and trigger a new /v1/tokenize call.
  h.api.prefs.system = "Be helpful.";
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, baseline + 1);
  h.api.prefs.system = "Be concise."; // exact same length (11 chars)
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, baseline + 2, "Same-length system prompt edit must trigger /v1/tokenize");

  // Same-length edit to tools JSON must invalidate freshness and trigger a new /v1/tokenize call.
  h.api.prefs.tools = '[{"type":"function","function":{"name":"foo"}}]';
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, baseline + 3);
  h.api.prefs.tools = '[{"type":"function","function":{"name":"bar"}}]'; // exact same length
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, baseline + 4, "Same-length tools JSON edit must trigger /v1/tokenize");

  // Same-length middle edit to input (> 64 chars so prefix & suffix match) must trigger /v1/tokenize.
  const pad = "a".repeat(40);
  h.byId.get("input").value = `${pad}XXXX${pad}`;
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, baseline + 5);
  h.byId.get("input").value = `${pad}YYYY${pad}`;
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, baseline + 6, "Same-length middle edit to #input must trigger /v1/tokenize");

  // Same-length edit to schema_body must also invalidate freshness.
  h.api.prefs.output_format = "json_schema";
  h.api.prefs.schema_body = '{"type":"object","properties":{"a":{"type":"string"}}}';
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, baseline + 7);
  h.api.prefs.schema_body = '{"type":"object","properties":{"b":{"type":"string"}}}';
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, baseline + 8, "Same-length schema_body edit must trigger /v1/tokenize");
});

test("continue, regen, and retry stream mutations invalidate budget key and re-tokenize on completion", async () => {
  let tokenizeCalls = 0;
  let lastTokenizedMessages = null;
  const h = createHarness([
    { role: "user", content: "Tell me a story" },
    { role: "assistant", content: "Once upon" },
  ], {
    fetch: async (url, opts) => {
      if (String(url).endsWith("/props")) {
        return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, tokenize: true }) };
      }
      if (String(url).endsWith("/v1/tokenize")) {
        tokenizeCalls++;
        const parsed = JSON.parse(opts.body);
        lastTokenizedMessages = parsed.messages;
        const totalChars = (parsed.messages || []).reduce((acc, m) => acc + String(m.content || "").length, 0);
        return { ok: true, json: async () => ({ count: totalChars, context_max: 8192 }) };
      }
      if (String(url).endsWith("/v1/chat/completions")) {
        return makeSseResponse([
          `data: ${JSON.stringify({ choices: [{ delta: { content: " a time in a faraway land." } }] })}\n\n`,
          `data: [DONE]\n\n`,
        ]);
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
    },
  });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  // 1. Continue mutates the existing assistant node in place.
  const assistant1 = h.api.getMsgs()[1];
  const beforeContinue = tokenizeCalls;
  const contBtn = { dataset: { act: "continue", id: assistant1.id }, closest: () => contBtn };
  h.log.dispatchEvent({ type: "click", target: contBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.ok(tokenizeCalls > beforeContinue, "continue completion must re-tokenize updated assistant node");
  assert.equal(lastTokenizedMessages[1].content, "Once upon a time in a faraway land.");
  assert.equal(h.api.getBudgetState().count, "Tell me a story".length + "Once upon a time in a faraway land.".length);

  // 2. Regen adds an empty sibling assistant node, schedules budget, then streams into that same node ID.
  const beforeRegen = tokenizeCalls;
  const regenBtn = { dataset: { act: "regen", id: assistant1.id }, closest: () => regenBtn };
  h.log.dispatchEvent({ type: "click", target: regenBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.ok(tokenizeCalls >= beforeRegen + 2, "regen must re-tokenize both empty sibling and completed streamed content");
  assert.equal(lastTokenizedMessages[1].content, " a time in a faraway land.");
  assert.equal(h.api.getBudgetState().count, "Tell me a story".length + " a time in a faraway land.".length);

  // 3. Retry replaces the assistant node with an empty targetNode, schedules budget, then streams into it.
  const currentLeaf = h.api.getMsgs()[1];
  const beforeRetry = tokenizeCalls;
  const retryBtn = { dataset: { act: "retry", id: currentLeaf.id }, closest: () => retryBtn };
  h.log.dispatchEvent({ type: "click", target: retryBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.ok(tokenizeCalls >= beforeRetry + 2, "retry must re-tokenize both empty targetNode and completed streamed content");
  assert.equal(lastTokenizedMessages[1].content, " a time in a faraway land.");
});

test("mid-stream typing and visibilitychange loadProps do not prevent post-stream re-tokenization", async () => {
  let tokenizeCalls = 0;
  let lastTokenizedAssistant = "";
  let releaseSecondChunk;
  const secondChunkGate = new Promise((resolve) => { releaseSecondChunk = resolve; });

  const enc = new TextEncoder();
  const h = createHarness([
    { role: "user", content: "Hello" },
  ], {
    fetch: async (url, opts) => {
      if (String(url).endsWith("/props")) {
        return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, tokenize: true }) };
      }
      if (String(url).endsWith("/v1/tokenize")) {
        tokenizeCalls++;
        const parsed = JSON.parse(opts.body);
        const asst = (parsed.messages || []).find((m) => m.role === "assistant");
        lastTokenizedAssistant = asst ? String(asst.content || "") : "";
        return { ok: true, json: async () => ({ count: 20 + lastTokenizedAssistant.length, context_max: 8192 }) };
      }
      if (String(url).endsWith("/v1/chat/completions")) {
        let step = 0;
        return {
          ok: true,
          body: {
            getReader() {
              return {
                async read() {
                  if (step === 0) {
                    step++;
                    return { value: enc.encode(`data: ${JSON.stringify({ choices: [{ delta: { content: "part1" } }] })}\n\n`), done: false };
                  }
                  if (step === 1) {
                    step++;
                    await secondChunkGate;
                    return { value: enc.encode(`data: ${JSON.stringify({ choices: [{ delta: { content: " part2 final" } }] })}\n\n`), done: false };
                  }
                  if (step === 2) {
                    step++;
                    return { value: enc.encode(`data: [DONE]\n\n`), done: false };
                  }
                  return { value: undefined, done: true };
                },
              };
            },
          },
        };
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
    },
  });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const targetNode = h.api.addNode(h.api.getMsgs()[0].id, { role: "assistant", content: "", reasoning: "" });
  const genPromise = h.api.generate({ targetNode });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getBusy(), true, "Generation must be in progress after first chunk");
  assert.equal(targetNode.content, "part1");

  // Mid-stream #input typing caches the partial streaming node.
  h.byId.get("input").value = "next draft";
  h.byId.get("input").dispatchEvent({ type: "input" });
  await h.advanceTimersBy(300);
  assert.equal(lastTokenizedAssistant, "part1");

  // Returning to the tab while busy calls loadProps() -> scheduleBudget(true) with partial content.
  h.setHidden(false);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  const callsBeforeFinish = tokenizeCalls;

  // Complete the stream; generate() finally calls scheduleBudget(true) and must re-tokenize the final content.
  releaseSecondChunk();
  await genPromise;
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.ok(tokenizeCalls > callsBeforeFinish, "Stream completion must re-tokenize after mid-stream caching");
  assert.equal(lastTokenizedAssistant, "part1 part2 final");
  assert.equal(h.api.getBudgetState().count, 20 + "part1 part2 final".length);
});

test("JSON transcript re-import with same path length and activeLeafId invalidates budget cache", async () => {
  let tokenizeCalls = 0;
  let lastTokenizedContent = "";
  const h = createHarness([], {
    fetch: async (url, opts) => {
      if (String(url).endsWith("/props")) {
        return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, tokenize: true }) };
      }
      if (String(url).endsWith("/v1/tokenize")) {
        tokenizeCalls++;
        const parsed = JSON.parse(opts.body);
        lastTokenizedContent = (parsed.messages || []).map((m) => String(m.content || "")).join("|");
        return { ok: true, json: async () => ({ count: lastTokenizedContent.length, context_max: 8192 }) };
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
    },
  });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const treeV1 = {
    version: 2,
    rootIds: ["n1"],
    activeLeafId: "n2",
    nodes: {
      n1: { id: "n1", parentId: null, role: "user", content: "Alpha", children: ["n2"] },
      n2: { id: "n2", parentId: "n1", role: "assistant", content: "Reply one", children: [] },
    },
  };
  await h.api.importTranscriptFile({ name: "v1.json", size: 200, text: async () => JSON.stringify(treeV1) });
  await new Promise((r) => setImmediate(r));
  const afterFirstImport = tokenizeCalls;
  assert.ok(afterFirstImport >= 1);
  assert.equal(lastTokenizedContent, "Alpha|Reply one");

  // Re-import edited transcript keeping identical path.length (2) and activeLeafId ("n2").
  const treeV2 = {
    version: 2,
    rootIds: ["n1"],
    activeLeafId: "n2",
    nodes: {
      n1: { id: "n1", parentId: null, role: "user", content: "Bravo", children: ["n2"] },
      n2: { id: "n2", parentId: "n1", role: "assistant", content: "Reply two", children: [] },
    },
  };
  await h.api.importTranscriptFile({ name: "v2.json", size: 200, text: async () => JSON.stringify(treeV2) });
  // Confirm overwrite when import confirmation is armed.
  const confirmBtn = h.byId.get("storage-import-confirm-ok");
  assert.ok(confirmBtn, "Expected #storage-import-confirm-ok button");
  confirmBtn.click();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.ok(tokenizeCalls > afterFirstImport, "Re-importing edited JSON transcript must re-tokenize");
  assert.equal(lastTokenizedContent, "Bravo|Reply two");
  assert.equal(h.api.getBudgetState().count, "Bravo|Reply two".length);
});

test("non-vision HTTP 400 fallback is settled for unchanged drafts while 5xx/network errors remain retryable", async () => {
  let tokenizeCalls = 0;
  let tokenizeMode = "400";
  let propsVision = false;
  let resolveInitialProps;
  const initialPropsGate = new Promise((resolve) => { resolveInitialProps = resolve; });

  const img = { id: 1, name: "pic.png", type: "image/png", bytes: 64, width: 128, height: 128, dataUrl: "data:image/png;base64,AAAA" };
  const h = createHarness([
    { role: "user", content: "Describe image", images: [img] },
  ], {
    fetch: async (url) => {
      if (String(url).endsWith("/props")) {
        await initialPropsGate;
        return { ok: true, json: async () => ({ model: "ds41", n_ctx: 8192, tokenize: true, vision_loaded: propsVision, modalities: { vision: propsVision } }) };
      }
      if (String(url).endsWith("/v1/tokenize")) {
        tokenizeCalls++;
        if (tokenizeMode === "400") {
          return { ok: false, status: 400, json: async () => ({ error: "vision projector not loaded" }) };
        }
        if (tokenizeMode === "500") {
          return { ok: false, status: 500, json: async () => ({ error: "temporary server error" }) };
        }
        if (tokenizeMode === "network") {
          throw new Error("connection reset");
        }
        return { ok: true, status: 200, json: async () => ({ count: 321, context_max: 8192 }) };
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 8192, requests: 0, last: {} }) };
    },
  });

  // Before /props resolves (visionEnabled === null), the first HTTP 400 settles the fallback.
  await h.api.runBudget();
  assert.equal(h.api.getVisionEnabled(), null);
  assert.equal(tokenizeCalls, 1);
  assert.equal(h.api.getBudgetState().exact, false);
  assert.ok(h.api.getBudgetState().count > 0);

  // Repeated scheduleBudget(true) for the same unchanged draft must NOT spam /v1/tokenize.
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, 1, "Settled HTTP 400 fallback must be treated as fresh for unchanged draft");

  // When /props resolves with vision_loaded: true, visionEnabled changes in computeDraftKey and re-tokenizes to exact.
  propsVision = true;
  tokenizeMode = "200";
  resolveInitialProps();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getVisionEnabled(), true);
  assert.equal(tokenizeCalls, 2, "Capability change to vision_loaded=true must invalidate settled fallback");
  assert.equal(h.api.getBudgetState().exact, true);
  assert.equal(h.api.getBudgetState().count, 321);

  // Transient 500 error must NOT settle the fallback, so subsequent scheduleBudget(true) retries.
  tokenizeMode = "500";
  h.byId.get("input").value = "new draft for 500";
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, 3);
  assert.equal(h.api.getBudgetState().exact, false);

  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, 4, "Transient 500 error must remain retryable");

  // Network error must also NOT settle the fallback, so subsequent scheduleBudget(true) retries.
  tokenizeMode = "network";
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, 5);
  assert.equal(h.api.getBudgetState().exact, false);

  tokenizeMode = "200";
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  assert.equal(tokenizeCalls, 6, "Network error must remain retryable and recover on 200");
  assert.equal(h.api.getBudgetState().exact, true);
  assert.equal(h.api.getBudgetState().count, 321);
});

test("monotonic persist sequence prevents an earlier save() completion from overwriting newer storageState.bytes", async () => {
  const writeTxs = [];
  const customIdb = {
    open() {
      const req = { result: null, onupgradeneeded: null, onsuccess: null, onerror: null };
      queueMicrotask(() => {
        req.result = {
          objectStoreNames: { contains: () => true },
          transaction(_storeName, mode = "readonly") {
            const tx = {
              oncomplete: null,
              onerror: null,
              onabort: null,
              objectStore() {
                return {
                  get() {
                    const gr = { result: undefined, onsuccess: null, onerror: null };
                    queueMicrotask(() => { if (gr.onsuccess) gr.onsuccess(); });
                    return gr;
                  },
                  getAllKeys() {
                    const kr = { result: [], onsuccess: null, onerror: null };
                    queueMicrotask(() => { if (kr.onsuccess) kr.onsuccess(); });
                    return kr;
                  },
                  put(val, key) {
                    const pr = { onsuccess: null, onerror: null };
                    txEntry.puts.push({ key, val, pr });
                    return pr;
                  },
                  delete(key) {
                    const dr = { onsuccess: null, onerror: null };
                    txEntry.deletes.push({ key, dr });
                    return dr;
                  },
                };
              },
            };
            const txEntry = {
              puts: [],
              deletes: [],
              finish: () => {
                for (const d of txEntry.deletes) { if (d.dr.onsuccess) d.dr.onsuccess(); }
                for (const p of txEntry.puts) { if (p.pr.onsuccess) p.pr.onsuccess(); }
                if (tx.oncomplete) tx.oncomplete();
              },
            };
            if (mode === "readwrite") writeTxs.push(txEntry);
            return tx;
          },
        };
        if (req.onsuccess) req.onsuccess();
      });
      return req;
    },
  };

  const h = createHarness([], { indexedDB: customIdb });
  await new Promise((r) => setImmediate(r));

  // First save with large payload.
  h.api.addNode(null, { role: "user", content: "x".repeat(4000) });
  const p1 = h.api.save();
  const largeBytes = h.api.getStorageState().bytes;
  assert.ok(largeBytes > 4000);

  // Before save #1 finishes, replace with a much smaller chat and trigger save #2.
  h.api.setMsgs([{ role: "user", content: "tiny" }]);
  const p2 = h.api.save();
  const smallBytes = h.api.getStorageState().bytes;
  assert.ok(smallBytes < 500);

  // Let save #1 complete while save #2 is still pending.
  await new Promise((r) => setImmediate(r));
  assert.equal(writeTxs.length, 1);
  writeTxs[0].finish();
  await p1;
  assert.equal(h.api.getStorageState().bytes, smallBytes, "Stale save #1 must not overwrite newer storageState.bytes");

  // Now let save #2 complete.
  await new Promise((r) => setImmediate(r));
  assert.equal(writeTxs.length, 2);
  writeTxs[1].finish();
  await p2;
  assert.equal(h.api.getStorageState().bytes, smallBytes);
});

test("ARIA roles, error associations, progressbar values, and accessible labels are wired across workflows", async () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");

  // Static markup checks (Requirements 1-5)
  assert.match(html, /id="attach-text"[^>]*aria-label="Attach local text or code files"/);
  assert.match(html, /id="attach"[^>]*aria-label="Attach images"/);
  assert.match(html, /class="budget-track"[^>]*role="progressbar"[^>]*aria-label="Token budget usage"[^>]*aria-valuemin="0"[^>]*aria-valuemax="100"[^>]*aria-valuenow="0"[^>]*aria-valuetext=/);
  assert.match(html, /id="schema-status"[^>]*role="status"[^>]*aria-live="polite"/);
  assert.match(html, /id="tools-err"[^>]*role="alert"[^>]*hidden/);
  assert.match(html, /id="api-key-err"[^>]*role="alert"[^>]*hidden/);

  const h = createHarness();

  // Requirement 1: renderBudget updates aria-valuenow and aria-valuetext on #budget-track
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 10000, default_max_tokens: 2000 }) };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 10000, requests: 0, last: {} }) };
  });
  await h.api.loadProps();
  const trackEl = h.byId.get("budget-track");
  assert.equal(trackEl.getAttribute("aria-valuenow"), "20");
  assert.ok(trackEl.getAttribute("aria-valuetext").includes("2,000"));
  assert.ok(trackEl.getAttribute("aria-valuetext").includes("8,000 REMAINING"));

  // Requirement 2: renderToolsStatus toggles aria-invalid and aria-describedby on #tools-json
  const toolsEl = h.byId.get("tools-json");
  h.api.prefs.tools = "{bad json";
  h.api.renderToolsStatus();
  assert.equal(toolsEl.getAttribute("aria-invalid"), "true");
  assert.equal(toolsEl.getAttribute("aria-describedby"), "tools-err");
  assert.equal(h.byId.get("tools-err").hidden, false);

  h.api.prefs.tools = '[{"type":"function","function":{"name":"get_weather"}}]';
  h.api.renderToolsStatus();
  assert.equal(toolsEl.getAttribute("aria-invalid"), null);
  assert.equal(toolsEl.getAttribute("aria-describedby"), null);
  assert.equal(h.byId.get("tools-err").hidden, true);

  h.api.prefs.tools = "";
  h.api.renderToolsStatus();
  assert.equal(toolsEl.getAttribute("aria-invalid"), null);
  assert.equal(toolsEl.getAttribute("aria-describedby"), null);

  // Requirement 3: updateSchemaUI toggles aria-invalid and aria-describedby on #schema-body
  const schemaEl = h.byId.get("schema-body");
  h.api.prefs.output_format = "json_schema";
  h.api.prefs.schema_body = "{invalid";
  h.api.updateSchemaUI();
  assert.equal(schemaEl.getAttribute("aria-invalid"), "true");
  assert.equal(schemaEl.getAttribute("aria-describedby"), "schema-status");

  h.api.prefs.schema_body = '{"type":"object"}';
  h.api.updateSchemaUI();
  assert.equal(schemaEl.getAttribute("aria-invalid"), null);
  assert.equal(schemaEl.getAttribute("aria-describedby"), null);

  h.api.prefs.schema_body = "{invalid";
  h.api.updateSchemaUI();
  assert.equal(schemaEl.getAttribute("aria-invalid"), "true");
  h.api.prefs.output_format = "text";
  h.api.updateSchemaUI();
  assert.equal(schemaEl.getAttribute("aria-invalid"), null);
  assert.equal(schemaEl.getAttribute("aria-describedby"), null);

  // Requirement 4: HTTP 401 from /props, /v1/stats, and /v1/chat/completions links #f-api-key to #api-key-err
  const apiKeyEl = h.byId.get("f-api-key");
  const apiKeyErrEl = h.byId.get("api-key-err");
  h.setFetch(async () => ({ ok: false, status: 401, text: async () => "unauthorized", json: async () => ({}) }));
  await h.api.loadProps();
  assert.equal(apiKeyEl.getAttribute("aria-invalid"), "true");
  assert.equal(apiKeyEl.getAttribute("aria-describedby"), "api-key-err");
  assert.equal(apiKeyErrEl.hidden, false);
  assert.ok(apiKeyErrEl.textContent.length > 0);

  // Successful /props clears auth error
  h.setFetch(async () => ({ ok: true, status: 200, json: async () => ({ model: "ds41", n_ctx: 4096 }) }));
  await h.api.loadProps();
  assert.equal(apiKeyEl.getAttribute("aria-invalid"), null);
  assert.equal(apiKeyEl.getAttribute("aria-describedby"), null);
  assert.equal(apiKeyErrEl.hidden, true);

  // 401 from /v1/stats sets error; 200 from /v1/stats clears it
  h.setFetch(async () => ({ ok: false, status: 401, text: async () => "unauthorized", json: async () => ({}) }));
  await h.api.refreshStats();
  assert.equal(apiKeyEl.getAttribute("aria-invalid"), "true");
  assert.equal(apiKeyEl.getAttribute("aria-describedby"), "api-key-err");
  assert.equal(apiKeyErrEl.hidden, false);

  h.setFetch(async () => ({ ok: true, status: 200, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) }));
  await h.api.refreshStats();
  assert.equal(apiKeyEl.getAttribute("aria-invalid"), null);
  assert.equal(apiKeyEl.getAttribute("aria-describedby"), null);
  assert.equal(apiKeyErrEl.hidden, true);

  // 401 from /v1/chat/completions sets error (and finally's refreshStats also sees 401 until key is fixed)
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions") || String(url).endsWith("/v1/stats")) {
      return { ok: false, status: 401, text: async () => "unauthorized", json: async () => ({}) };
    }
    return { ok: true, status: 200, json: async () => ({ count: 2, context_max: 4096, remaining: 4094 }) };
  });
  h.byId.get("input").value = "hi";
  h.byId.get("composer").requestSubmit();
  for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r));
  assert.equal(apiKeyEl.getAttribute("aria-invalid"), "true");
  assert.equal(apiKeyEl.getAttribute("aria-describedby"), "api-key-err");
  assert.equal(apiKeyErrEl.hidden, false);

  // Subsequent 200 from /props clears error
  h.setFetch(async () => ({ ok: true, status: 200, json: async () => ({ model: "ds41", n_ctx: 4096 }) }));
  await h.api.loadProps();
  assert.equal(apiKeyEl.getAttribute("aria-invalid"), null);
  assert.equal(apiKeyEl.getAttribute("aria-describedby"), null);
  assert.equal(apiKeyErrEl.hidden, true);

  // Requirement 6: toolCallsHtml includes fnName in textarea and button aria-labels (single & multi-pending)
  const singleMsg = {
    id: "m1",
    role: "assistant",
    content: "",
    tool_calls: [{ id: "c1", type: "function", function: { name: "get_weather", arguments: '{"city":"NYC"}' } }],
  };
  const singleHtml = h.api.toolCallsHtml(singleMsg, 0, false, [singleMsg]);
  assert.ok(singleHtml.includes('aria-label="Tool result for get_weather"'));
  assert.ok(singleHtml.includes('aria-label="Submit tool result for get_weather and continue"'));
  assert.ok(singleHtml.includes('aria-label="Save tool result for get_weather"'));

  const multiMsg = {
    id: "m2",
    role: "assistant",
    content: "",
    tool_calls: [
      { id: "c1", type: "function", function: { name: "get_weather", arguments: "{}" } },
      { id: "c2", type: "function", function: { name: "lookup_time", arguments: "{}" } },
    ],
  };
  const multiHtml = h.api.toolCallsHtml(multiMsg, 0, false, [multiMsg]);
  assert.ok(multiHtml.includes('aria-label="Tool result for get_weather"'));
  assert.ok(multiHtml.includes('aria-label="Save tool result for get_weather"'));
  assert.ok(multiHtml.includes('aria-label="Tool result for lookup_time"'));
  assert.ok(multiHtml.includes('aria-label="Save tool result for lookup_time"'));
});

test("web/index.html enforces global --target-min CSS tokens for buttons across desktop and coarse-pointer viewports", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
  assert.ok(styleMatch, "Expected <style> block");
  const css = styleMatch[1];

  // Default --target-min in :root and global button base rule
  assert.match(css, /:root\s*\{[^}]*--target-min:\s*24px;/, "Expected --target-min: 24px in :root");
  assert.match(css, /button\s*\{\s*min-width:\s*var\(--target-min\);\s*min-height:\s*var\(--target-min\);\s*\}/, "Expected base button rule using --target-min");

  // .tile-rm uses --target-min instead of hardcoded 20px dimensions
  const tileRmMatch = css.match(/\.tile-rm\s*\{[^}]*\}/);
  assert.ok(tileRmMatch, "Expected .tile-rm CSS rule");
  assert.ok(tileRmMatch[0].includes("min-width: var(--target-min)") && tileRmMatch[0].includes("min-height: var(--target-min)"));
  assert.doesNotMatch(tileRmMatch[0], /\b(?:width|height):\s*20px\b/, ".tile-rm must not hardcode 20px dimensions");

  // .tabs button respects --target-min floor while keeping 36px desktop minimum
  const tabsBtnMatch = css.match(/\.tabs\s+button\s*\{[^}]*\}/);
  assert.ok(tabsBtnMatch, "Expected .tabs button CSS rule");
  assert.match(tabsBtnMatch[0], /min-height:\s*max\(36px,\s*var\(--target-min\)\)/, ".tabs button should use var(--target-min) floor");

  // Coarse-pointer / narrow viewport media query overrides --target-min to 44px and keeps only non-button controls in allowlist
  const coarseMatch = css.match(/@media\s*\(pointer:\s*coarse\),\s*\(max-width:\s*860px\)\s*\{([\s\S]*?)\n\}/);
  assert.ok(coarseMatch, "Expected @media (pointer: coarse), (max-width: 860px) block");
  const coarseBlock = coarseMatch[1];
  assert.match(coarseBlock, /:root\s*\{\s*--target-min:\s*44px;\s*\}/, "Expected --target-min: 44px in coarse-pointer media query");
  assert.ok(coarseBlock.includes(".msg .tools .branch-pos"));
  assert.ok(coarseBlock.includes("details.think summary"));
  assert.ok(coarseBlock.includes("details.diag summary"));
  assert.ok(coarseBlock.includes(".field input"));
  assert.ok(coarseBlock.includes("min-height: var(--target-min)"));
  assert.ok(!coarseBlock.includes("header .acts button"), "Redundant button selectors should be removed from coarse-pointer allowlist");

  // On coarse/mobile viewports, .tile-rm sits beside .tile-thumb instead of overlapping it.
  assert.match(coarseBlock, /\.tile-box\s*\{[^}]*display:\s*flex/, "Coarse/mobile .tile-box should lay out thumbnail and remove button side-by-side");
  assert.match(coarseBlock, /\.tile-rm\s*\{[^}]*position:\s*static/, "Coarse/mobile .tile-rm must not overlay .tile-thumb");
});

test("mobile dock caps #input autosize, condenses #budget-bar, and preserves desktop and short-viewport rules", async () => {
  const mkMatchMedia = ({ mobile = false, short = false } = {}) => {
    const listeners = [];
    const mq = (q) => ({
      get matches() {
        if (q.includes("max-width: 860px")) return mobile;
        if (q.includes("max-height: 450px")) return short;
        return false;
      },
      addEventListener: (_ev, fn) => listeners.push(fn),
    });
    return {
      matchMedia: mq,
      setState(next) {
        if (next.mobile !== undefined) mobile = next.mobile;
        if (next.short !== undefined) short = next.short;
        for (const fn of listeners) fn();
      },
    };
  };

  // Mobile viewport (360x640): autosize caps at min(640*0.22, 96) = 96px and budget text is condensed.
  const mm = mkMatchMedia({ mobile: true, short: false });
  const h = createHarness([], { innerHeight: 640, matchMedia: mm.matchMedia });
  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 32768, tokenize: true }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      return { ok: true, json: async () => ({ count: 2480, context_max: 32768, remaining: 26192 }) };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 32768, requests: 0, last: {} }) };
  });
  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));

  const input = h.byId.get("input");
  input.scrollHeight = 400;
  h.api.autosize();
  assert.equal(input.style.height, "96px", "Mobile autosize must cap #input at 96px");

  // Short-viewport fallback (max-height: 450px) caps at min(innerHeight * 0.25, 88).
  mm.setState({ mobile: true, short: true });
  assert.equal(input.style.height, "88px", "Short viewport autosize must cap #input at 88px");

  // Desktop viewport (> 860px) caps at innerHeight * 0.4 and restores full budget text.
  mm.setState({ mobile: false, short: false });
  assert.equal(input.style.height, `${640 * 0.4}px`, "Desktop autosize must cap #input at 40% of innerHeight");
  assert.ok(h.byId.get("budget-text").textContent.includes("REPLY MAX"), "Desktop budget text must show full REPLY MAX label");
  assert.ok(h.byId.get("budget-rem").textContent.includes("REMAINING"), "Desktop budget remainder must show REMAINING");

  // Switch back to mobile: budget bar condenses into single-line summary while #budget-track keeps full ARIA values.
  mm.setState({ mobile: true, short: false });
  assert.ok(h.byId.get("budget-text").textContent.includes("/ 32K TOK"), `Expected condensed 32K TOK label, got: ${h.byId.get("budget-text").textContent}`);
  assert.ok(h.byId.get("budget-rem").textContent.endsWith("REM"), `Expected condensed REM label, got: ${h.byId.get("budget-rem").textContent}`);
  const trackEl = h.byId.get("budget-track");
  assert.ok(Number(trackEl.getAttribute("aria-valuenow")) > 0, "#budget-track aria-valuenow must remain updated on mobile");
  assert.ok(trackEl.getAttribute("aria-valuetext").includes("REMAINING"), "#budget-track aria-valuetext must preserve full accessible text on mobile");

  // Verify universal & mobile dock CSS structure & fallback rules in web/index.html.
  const html = fs.readFileSync(HTML_PATH, "utf8");
  assert.ok(html.includes('<div class="dock-aux">'), "Auxiliary dock panels must be wrapped in .dock-aux");
  assert.ok(html.includes("max-height: 48vh; max-height: 48dvh;"), "Base .dock must cap vertical height with dvh and vh fallback");
  assert.ok(html.includes("overflow-y: auto; overscroll-behavior: contain;"), "Base .dock and .dock-aux must scroll internally with overscroll containment");
  assert.ok(html.includes("max-height: 22vh; max-height: 22dvh;"), "Base .dock-aux must bound its scrollable height");
  assert.ok(html.includes("max-height: min(24vh, 12rem); max-height: min(24dvh, 12rem);"), "Base #input must bound max-height with dvh and rem");
  assert.ok(html.includes("max-height: 42dvh"), "Mobile .dock must cap vertical height");
  assert.ok(html.includes("grid-template-rows: auto minmax(min(200px, 32dvh), 1fr) auto;"), "Mobile .chat must use viewport-proportional transcript floor");
  assert.ok(html.includes("max-height: min(22vh, 6rem); max-height: min(22dvh, 6rem);"), "Mobile #input must bound max-height with dvh and rem");
  assert.ok(html.includes(".tile-box { width: 100%; height: 56px; }"), "Mobile .tile-box must shrink to 56px height alongside .tile-rm");
  assert.ok(html.includes(".tile-thumb { width: 56px; height: 100%; }"), "Mobile .tile-thumb must stay 56px wide without .tile-rm overlap");
  assert.ok(html.includes("@media (max-width: 640px)"), "Narrow mobile breakpoint must hide .text-att-drop-hint");
  assert.ok(html.includes(".dock, .dock-aux { max-height: none; overflow-y: visible; }"), "Short-viewport fallback must lift dock height/scroll cap");
});

test("restoreFocus skips hidden, disabled, and detached controls and banner dismissals restore focus without background theft", () => {
  const h = createHarness();
  const input = h.byId.get("input");
  const send = h.byId.get("send");
  const attach = h.byId.get("attach");
  const exportJson = h.byId.get("export-json");

  // Hidden ancestor (#storage-bar.hidden === true), disabled, and disconnected candidates are skipped.
  attach.disabled = true;
  const detached = { isConnected: false, focus() { throw new Error("must not focus detached"); } };
  const focused = h.api.restoreFocus([detached, "#export-json", "#attach", "#input"]);
  assert.equal(focused, input);
  assert.equal(h.document.activeElement, input);
  attach.disabled = false;

  // Background clearTextNotice() / setAttachError("") must NOT steal focus from another control.
  send.focus();
  h.api.clearTextNotice();
  h.api.setAttachError("");
  assert.equal(h.document.activeElement, send);

  // Explicit banner dismiss clicks move focus to #input or #export-json.
  h.byId.get("attach-err-close").click();
  assert.equal(h.document.activeElement, input);

  send.focus();
  h.byId.get("text-attach-notice-close").click();
  assert.equal(h.document.activeElement, input);

  // Dismissing #storage-warn reveals #storage-bar and focuses #export-json.
  h.api.enterStorageFallback(new Error("IndexedDB unavailable"));
  assert.equal(h.byId.get("storage-warn").hidden, false);
  assert.equal(h.byId.get("storage-bar").hidden, true);
  h.byId.get("warn-dismiss").click();
  assert.equal(h.byId.get("storage-warn").hidden, true);
  assert.equal(h.byId.get("storage-bar").hidden, false);
  assert.equal(h.document.activeElement, exportJson);
});

test("mobile Escape closes the settings drawer and focuses #togglesettings while native #zoom-modal dialog retains higher priority", async () => {
  const h = createHarness([{ role: "user", content: "Hello" }], { mobile: true });
  const main = h.byId.get("main");
  const toggle = h.byId.get("togglesettings");
  const zoomModal = h.byId.get("zoom-modal");

  // Open mobile settings drawer.
  toggle.click();
  assert.equal(main.classList.contains("showsettings-mobile"), true);
  assert.equal(toggle.getAttribute("aria-expanded"), "true");

  // Start an in-flight generation so we also verify Escape does not abort generation while #zoom-modal is open.
  let aborted = false;
  h.setFetch((_url, init) => new Promise((_resolve, reject) => {
    init.signal.addEventListener("abort", () => {
      aborted = true;
      const err = new Error("Aborted");
      err.name = "AbortError";
      reject(err);
    });
  }));
  const genPromise = h.api.generate();
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getBusy(), true, "Generation should be busy");

  // If native <dialog> #zoom-modal is open via showModal(), Escape closes it first without closing drawer or aborting generation.
  zoomModal.showModal();
  assert.equal(zoomModal.open, true);
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() {} });
  assert.equal(zoomModal.open, false);
  assert.equal(zoomModal.closeCalls, 1);
  assert.equal(main.classList.contains("showsettings-mobile"), true);
  assert.equal(toggle.getAttribute("aria-expanded"), "true");
  assert.equal(aborted, false, "Escape while #zoom-modal is open must not abort generation");

  // Next Escape closes the mobile settings drawer and returns focus to #togglesettings without aborting generation.
  let prevented = false;
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(main.classList.contains("showsettings-mobile"), false);
  assert.equal(toggle.getAttribute("aria-expanded"), "false");
  assert.equal(h.document.activeElement, toggle);
  assert.equal(aborted, false, "Escape closing mobile drawer must not abort generation");

  // Final Escape aborts the in-flight generation cleanly.
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() {} });
  await genPromise;
  assert.equal(aborted, true, "Escape with no dialog/drawer open should abort generation");
});

test("v2-to-v3 IndexedDB hydration migrates on next save() and rehydrates cleanly without leaking blobId", async () => {
  const imgUrl = "data:image/png;base64," + "A".repeat(4096);
  const attText = "log line\n".repeat(512);
  const legacyV2 = {
    version: 2,
    rootIds: ["u1"],
    activeLeafId: "a1",
    nodes: {
      u1: {
        id: "u1",
        parentId: null,
        children: ["a1"],
        lastChildId: "a1",
        role: "user",
        content: "Inspect media",
        images: [{ id: 1, name: "shot.png", type: "image/png", bytes: 3072, width: 100, height: 80, dataUrl: imgUrl }],
        attachments: [{ name: "trace.log", size: attText.length, text: attText, tokens: 200, exact: true }],
      },
      a1: {
        id: "a1",
        parentId: "u1",
        children: [],
        lastChildId: null,
        role: "assistant",
        content: "Looks good",
      },
    },
  };

  const idb = makeMockIndexedDB({ initialData: legacyV2 });
  const h1 = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  // Legacy v2 hydrated cleanly into memory; storage stays v2 until next save().
  assert.equal(h1.api.getMsgs().length, 2);
  assert.equal(h1.api.getMsgs()[0].images[0].dataUrl, imgUrl);
  assert.equal(h1.api.getMsgs()[0].attachments[0].text, attText);
  assert.equal(idb.stores.get("transcripts").get("active").version, 2);

  // Next save() migrates to v3 manifest + node:* + blob:* records.
  h1.api.addNode("a1", { role: "user", content: "Follow-up" });
  await h1.api.save();

  const storeMap = idb.stores.get("transcripts");
  const manifest = storeMap.get("active");
  assert.equal(manifest.version, 3);
  assert.equal(manifest.nodeIds.length, 3);
  const u1Rec = storeMap.get("node:u1");
  assert.equal(u1Rec.images[0].dataUrl, undefined, "v3 node record must store blobId, not inline dataUrl");
  assert.ok(typeof u1Rec.images[0].blobId === "string" && u1Rec.images[0].blobId.length > 0);
  assert.equal(u1Rec.attachments[0].text, undefined, "v3 node record must store blobId, not inline text");
  assert.ok(typeof u1Rec.attachments[0].blobId === "string" && u1Rec.attachments[0].blobId.length > 0);
  assert.equal(storeMap.get("blob:" + u1Rec.images[0].blobId).data, imgUrl);
  assert.equal(storeMap.get("blob:" + u1Rec.attachments[0].blobId).data, attText);

  // Reload a fresh harness from the v3 store and verify exact in-memory shape without leaked blobId.
  const h2 = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const msgs = h2.api.getMsgs();
  assert.equal(msgs.length, 3);
  assert.equal(msgs[0].images[0].dataUrl, imgUrl);
  assert.equal(msgs[0].images[0].blobId, undefined, "In-memory image object must not expose internal blobId");
  assert.equal(msgs[0].attachments[0].text, attText);
  assert.equal(msgs[0].attachments[0].blobId, undefined, "In-memory attachment object must not expose internal blobId");
  assert.equal(msgs[2].content, "Follow-up");
});

test("branch-switch save() clones zero image or attachment bytes both in-session and after v3 reload", async () => {
  const bigImg = "data:image/png;base64," + "B".repeat(65536);
  const bigAtt = "C".repeat(65536);
  const idb = makeMockIndexedDB();
  const h1 = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));

  const u1 = h1.api.addNode(null, {
    role: "user",
    content: "Compare branches",
    images: [{ id: 1, name: "big.png", type: "image/png", bytes: 49152, width: 1024, height: 1024, dataUrl: bigImg }],
    attachments: [{ name: "big.txt", size: bigAtt.length, text: bigAtt, tokens: 16000, exact: true }],
  });
  const a1 = h1.api.addNode(u1.id, { role: "assistant", content: "Branch 1" });
  const a2 = h1.api.addNode(u1.id, { role: "assistant", content: "Branch 2" });
  await h1.api.save();

  // In-session branch switch from a2 -> a1: must write only manifest + u1 pointer update, zero blobs.
  idb.resetPutStats();
  h1.api.getTree().activeLeafId = a1.id;
  h1.api.markPathToRoot(a1.id);
  await h1.api.save();

  const stats1 = idb.getPutStats();
  assert.equal(stats1.txCount, 1);
  assert.equal(stats1.puts.some((p) => p.key.startsWith("blob:")), false, "Branch switch must not put any blob records");
  assert.ok(stats1.totalPutBytes < 1024, `Expected sub-1KB metadata write, got ${stats1.totalPutBytes} bytes`);

  // Reload fresh harness from v3 IndexedDB, then switch branch back to a2: still zero blob puts!
  const h2 = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(h2.api.getTree().activeLeafId, a1.id);

  idb.resetPutStats();
  h2.api.getTree().activeLeafId = a2.id;
  h2.api.markPathToRoot(a2.id);
  await h2.api.save();

  const stats2 = idb.getPutStats();
  assert.equal(stats2.txCount, 1);
  assert.equal(stats2.puts.some((p) => p.key.startsWith("blob:")), false, "Post-reload branch switch must not re-put blobs");
  assert.ok(stats2.totalPutBytes < 1024, `Expected sub-1KB metadata write after reload, got ${stats2.totalPutBytes} bytes`);
});

test("inline-edit commitInlineEdit() deduplicates shared image and attachment blobs without re-putting payloads", async () => {
  const bigImg = "data:image/png;base64," + "D".repeat(32768);
  const bigAtt = "E".repeat(32768);
  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));

  const u1 = h.api.addNode(null, {
    role: "user",
    content: "Original prompt",
    images: [{ id: 1, name: "pic.png", type: "image/png", bytes: 24576, width: 512, height: 512, dataUrl: bigImg }],
    attachments: [{ name: "notes.txt", size: bigAtt.length, text: bigAtt, tokens: 8000, exact: true }],
  });
  await h.api.save();
  h.api.render();

  const storeMap = idb.stores.get("transcripts");
  const origImgBlobId = storeMap.get("node:" + u1.id).images[0].blobId;
  const origAttBlobId = storeMap.get("node:" + u1.id).attachments[0].blobId;

  // Trigger inline edit on u1 and save sibling branch.
  idb.resetPutStats();
  h.log.dispatchEvent({
    type: "click",
    target: { closest: (sel) => (sel === "button[data-act]" ? { dataset: { act: "edit", id: u1.id } } : null) },
  });
  // Attach mock inline-edit textarea so findInlineEditor(u1.id) finds it.
  const ta = h.document.createElement("textarea");
  ta.className = "inline-edit";
  ta.dataset.editId = u1.id;
  ta.value = "Edited prompt";
  h.log.appendChild(ta);

  h.log.dispatchEvent({
    type: "click",
    target: { closest: (sel) => (sel === "button[data-act]" ? { dataset: { act: "save-edit", id: u1.id } } : null) },
  });
  await h.api.getPersistQueue();

  const stats = idb.getPutStats();
  assert.equal(stats.puts.some((p) => p.key.startsWith("blob:")), false, "Inline edit must reuse existing image and attachment blobs");
  assert.ok(stats.totalPutBytes < 1024, `Expected sub-1KB metadata write on inline edit, got ${stats.totalPutBytes} bytes`);

  const siblingId = h.api.getTree().activeLeafId;
  assert.notEqual(siblingId, u1.id);
  const siblingRec = storeMap.get("node:" + siblingId);
  assert.equal(siblingRec.images[0].blobId, origImgBlobId, "Sibling node must reference the exact same image blobId");
  assert.equal(siblingRec.attachments[0].blobId, origAttBlobId, "Sibling node must reference the exact same attachment blobId");
  const blobKeys = Array.from(storeMap.keys()).filter((k) => k.startsWith("blob:"));
  assert.equal(blobKeys.length, 2, "Must not duplicate blobs in IndexedDB");
});

test("subtree delete, trimOldestTurn, applyImportedTree, and newchat sweep orphaned node and blob records", async () => {
  const imgShared = { id: 1, name: "shared.png", type: "image/png", bytes: 128, width: 10, height: 10, dataUrl: "data:image/png;base64,AAAA" };
  const imgUnique = { id: 2, name: "unique.png", type: "image/png", bytes: 128, width: 10, height: 10, dataUrl: "data:image/png;base64,BBBB" };
  const attTurn2 = { name: "turn2.txt", size: 20, text: "turn 2 payload", tokens: 5, exact: true };

  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));

  const u1 = h.api.addNode(null, { role: "user", content: "Root 1", images: [imgShared] });
  const a1 = h.api.addNode(u1.id, { role: "assistant", content: "Reply 1" });
  const u2 = h.api.addNode(a1.id, { role: "user", content: "Turn 2", attachments: [attTurn2] });
  const a2 = h.api.addNode(u2.id, { role: "assistant", content: "Reply 2" });
  // Sibling root sharing imgShared plus a unique image.
  const u1b = h.api.addNode(null, { role: "user", content: "Root 1b", images: [imgShared, imgUnique] });
  await h.api.save();

  const storeMap = idb.stores.get("transcripts");
  const sharedBlobId = storeMap.get("node:" + u1.id).images[0].blobId;
  const uniqueBlobId = storeMap.get("node:" + u1b.id).images[1].blobId;
  const turn2BlobId = storeMap.get("node:" + u2.id).attachments[0].blobId;
  assert.ok(storeMap.has("blob:" + sharedBlobId));
  assert.ok(storeMap.has("blob:" + uniqueBlobId));
  assert.ok(storeMap.has("blob:" + turn2BlobId));

  // 1. Delete u1b: uniqueBlobId must be deleted, sharedBlobId must remain (still referenced by u1).
  h.api.deleteSubtree(u1b.id);
  await h.api.save();
  assert.equal(storeMap.has("node:" + u1b.id), false);
  assert.equal(storeMap.has("blob:" + uniqueBlobId), false, "Unreferenced unique blob must be garbage-collected");
  assert.equal(storeMap.has("blob:" + sharedBlobId), true, "Shared blob still referenced by u1 must be preserved");

  // 2. trimOldestTurn() removes u1 + a1 (and sharedBlobId), keeping u2 + a2 (and turn2BlobId).
  h.api.getTree().activeLeafId = a2.id;
  h.api.markPathToRoot(a2.id);
  h.api.trimOldestTurn();
  await h.api.save();
  assert.equal(storeMap.has("node:" + u1.id), false);
  assert.equal(storeMap.has("node:" + a1.id), false);
  assert.equal(storeMap.has("blob:" + sharedBlobId), false, "Trimmed root blob must be garbage-collected");
  assert.equal(storeMap.has("node:" + u2.id), true);
  assert.equal(storeMap.has("blob:" + turn2BlobId), true);

  // 3. applyImportedTree (via importTranscriptFile) sweeps old u2/a2 and turn2BlobId.
  const importedPayload = JSON.stringify([{ role: "user", content: "Imported fresh" }]);
  await h.api.importTranscriptFile({ size: importedPayload.length, text: async () => importedPayload });
  h.byId.get("storage-import-confirm-ok").click();
  await h.api.getPersistQueue();
  assert.equal(storeMap.has("node:" + u2.id), false);
  assert.equal(storeMap.has("node:" + a2.id), false);
  assert.equal(storeMap.has("blob:" + turn2BlobId), false, "Replaced tree blobs must be swept on import");
  assert.equal(storeMap.get("active").nodeIds.length, 1);

  // 4. Two-step newchat clear sweeps every remaining node:* and blob:* record.
  h.byId.get("newchat").click();
  h.byId.get("newchat").click();
  await h.api.getPersistQueue();
  assert.deepEqual(Array.from(storeMap.keys()), ["active"], "newchat clear must delete all node:* and blob:* records");
  assert.deepEqual(storeMap.get("active"), { version: 3, rootIds: [], activeLeafId: null, nodeIds: [] });
});

test("v3 hydration handles missing or corrupt blob records gracefully without crashing initStorage()", async () => {
  const validPng = "data:image/png;base64,iVBORw0KGgo=";
  const idb = makeMockIndexedDB({
    initialEntries: {
      active: { version: 3, rootIds: ["u1"], activeLeafId: "u1", nodeIds: ["u1", "missing_node"] },
      "node:u1": {
        id: "u1",
        parentId: null,
        children: [],
        lastChildId: null,
        role: "user",
        content: "Partial blobs",
        images: [
          { id: 1, name: "good.png", type: "image/png", bytes: 10, width: 1, height: 1, blobId: "b_good_img" },
          { id: 2, name: "missing.png", type: "image/png", bytes: 10, width: 1, height: 1, blobId: "b_missing_img" },
          { id: 3, name: "evil.svg", type: "image/svg+xml", bytes: 10, width: 1, height: 1, blobId: "b_svg_img" },
        ],
        attachments: [
          { name: "present.txt", size: 5, blobId: "b_good_att", tokens: 2, exact: true },
          { name: "lost.txt", size: 500, blobId: "b_missing_att", tokens: 100, exact: false },
        ],
      },
      "blob:b_good_img": { kind: "image", data: validPng },
      "blob:b_svg_img": { kind: "image", data: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=" },
      "blob:b_good_att": { kind: "attachment", data: "hello" },
      "blob:stale_orphan": { kind: "attachment", data: "should be swept" },
    },
  });

  const h = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(h.api.getStorageState().mode, "idb");
  const msgs = h.api.getMsgs();
  assert.equal(msgs.length, 1);
  assert.equal(msgs[0].images.length, 1, "Broken and unsafe images must be skipped gracefully");
  assert.equal(msgs[0].images[0].name, "good.png");
  assert.equal(msgs[0].images[0].dataUrl, validPng);
  assert.equal(msgs[0].attachments.length, 2);
  assert.equal(msgs[0].attachments[0].text, "hello");
  assert.equal(msgs[0].attachments[1].name, "lost.txt");
  assert.equal(msgs[0].attachments[1].text, undefined);
  assert.equal(msgs[0].attachments[1].textOmitted, true, "Missing attachment blob must be marked textOmitted: true");

  // Next save() repairs the manifest and sweeps stale orphan/corrupt blobs.
  await h.api.save();
  const storeMap = idb.stores.get("transcripts");
  assert.equal(storeMap.has("blob:stale_orphan"), false);
  assert.equal(storeMap.has("blob:b_svg_img"), false);
  assert.deepEqual(storeMap.get("active").nodeIds, ["u1"]);
});

test("JSON and Markdown exports are byte-for-byte identical before and after v3 IndexedDB reload", async () => {
  const validPng = "data:image/png;base64,iVBORw0KGgo=";
  const idb = makeMockIndexedDB();
  const h1 = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));

  const u1 = h1.api.addNode(null, {
    role: "user",
    content: "Analyze this",
    images: [{ id: 7, name: "chart.png", type: "image/png", bytes: 12, width: 64, height: 64, dataUrl: validPng }],
    attachments: [
      { name: "code.js", size: 24, text: "console.log('hi');\n", tokens: 6, exact: true },
      { name: "skipped.log", size: 9999, textOmitted: true, tokens: 2000, exact: false },
    ],
  });
  h1.api.addNode(u1.id, { role: "assistant", content: "Inactive branch reply" });
  const a2 = h1.api.addNode(u1.id, {
    role: "assistant",
    reasoning: "Step-by-step",
    content: "Active reply",
    tool_calls: [{ id: "call_1", type: "function", function: { name: "ping", arguments: '{"ok":true}' } }],
  });
  const t1 = h1.api.addNode(a2.id, { role: "tool", tool_call_id: "call_1", content: '{"pong":1}' });
  h1.api.addNode(t1.id, { role: "assistant", content: "Done!" });
  await h1.api.save();

  h1.byId.get("sidebar-export-json").click();
  h1.byId.get("sidebar-export-md").click();
  const jsonBefore = await h1.downloads[0].blob.text();
  const mdBefore = await h1.downloads[1].blob.text();

  // Reload fresh harness from v3 IndexedDB and export again.
  const h2 = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  h2.byId.get("sidebar-export-json").click();
  h2.byId.get("sidebar-export-md").click();
  const jsonAfter = await h2.downloads[0].blob.text();
  const mdAfter = await h2.downloads[1].blob.text();

  assert.deepEqual(JSON.parse(jsonAfter), JSON.parse(jsonBefore), "JSON export after v3 reload must be structurally identical to pre-reload export");
  assert.equal(mdAfter, mdBefore, "Markdown export after v3 reload must match pre-reload export exactly");
});

test("quota fallback deletes previously persisted attachment blobs while preserving image blobs", async () => {
  const imgUrl = "data:image/png;base64," + "F".repeat(512);
  const idb = makeMockIndexedDB();
  const h = createHarness([], { indexedDB: idb.indexedDB });
  await new Promise((r) => setImmediate(r));

  const u1 = h.api.addNode(null, {
    role: "user",
    content: "Turn 1",
    images: [{ id: 1, name: "keep.png", type: "image/png", bytes: 384, width: 10, height: 10, dataUrl: imgUrl }],
    attachments: [{ name: "first.txt", size: 2000, text: "a".repeat(2000), tokens: 500, exact: true }],
  });
  await h.api.save();

  const storeMap = idb.stores.get("transcripts");
  const imgBlobId = storeMap.get("node:" + u1.id).images[0].blobId;
  const att1BlobId = storeMap.get("node:" + u1.id).attachments[0].blobId;
  assert.ok(storeMap.has("blob:" + imgBlobId));
  assert.ok(storeMap.has("blob:" + att1BlobId));

  // Tighten quota so adding another large attachment triggers QuotaExceededError.
  idb.setMaxPutBytes(2200);
  h.api.addNode(u1.id, {
    role: "user",
    content: "Turn 2",
    attachments: [{ name: "second.txt", size: 4000, text: "b".repeat(4000), tokens: 1000, exact: true }],
  });
  await h.api.save();

  assert.equal(h.api.getStorageState().mode, "idb");
  assert.equal(storeMap.has("blob:" + imgBlobId), true, "Image blob must remain persisted after quota compaction");
  assert.equal(storeMap.has("blob:" + att1BlobId), false, "Previously persisted attachment blob must be deleted on quota compaction");
  const remainingBlobKeys = Array.from(storeMap.keys()).filter((k) => k.startsWith("blob:"));
  assert.deepEqual(remainingBlobKeys, ["blob:" + imgBlobId]);
  assert.equal(storeMap.get("node:" + u1.id).attachments[0].textOmitted, true);
});

function totalInnerHTMLWrites(node) {
  let sum = node.innerHTMLWrites || 0;
  for (const c of node.children || []) sum += totalInnerHTMLWrites(c);
  return sum;
}

test("render() reconciles unchanged <article> nodes across Edit, Cancel Edit, Escape, Dismiss Error, Branch Switch, Tool Save, and Continue/Regen/Retry", async () => {
  const h = createHarness([
    { role: "user", content: "Turn 1 user" },
    { role: "assistant", content: "Turn 1 **assistant**", reasoning: "Thought 1" },
    { role: "user", content: "Turn 2 user" },
    { role: "assistant", content: "Turn 2 **assistant**", error: "Temporary failure" },
  ]);
  const clickAct = (act, id, extra = {}) => {
    const btn = {
      dataset: { act, id, ...extra },
      disabled: false,
      closest: (sel) => (sel === "button[data-act]" ? btn : null),
    };
    h.log.dispatchEvent({ type: "click", target: btn });
  };

  let nodes = [...h.log.children];
  assert.equal(nodes.length, 4);
  const path0 = h.api.getMsgs();
  const baseWrites = nodes.map(totalInnerHTMLWrites);

  // 1. Edit message 2 (Turn 2 user) -> only node 2 is rebuilt; nodes 0, 1, 3 keep identity and 0 extra innerHTMLWrites.
  clickAct("edit", path0[2].id);
  let after = [...h.log.children];
  assert.equal(after.length, 4);
  assert.equal(after[0], nodes[0]);
  assert.equal(after[1], nodes[1]);
  assert.notEqual(after[2], nodes[2], "Edited node must be rebuilt with inline editor");
  assert.ok(after[2].querySelector(".inline-edit"), "Edited node should contain inline textarea");
  assert.equal(after[3], nodes[3]);
  assert.equal(totalInnerHTMLWrites(after[0]), baseWrites[0]);
  assert.equal(totalInnerHTMLWrites(after[1]), baseWrites[1]);
  assert.equal(totalInnerHTMLWrites(after[3]), baseWrites[3]);

  // 2. Cancel Edit -> only node 2 is rebuilt back to display mode; nodes 0, 1, 3 untouched.
  const editingNode2 = after[2];
  clickAct("cancel-edit", path0[2].id);
  after = [...h.log.children];
  assert.equal(after[0], nodes[0]);
  assert.equal(after[1], nodes[1]);
  assert.notEqual(after[2], editingNode2);
  assert.equal(after[2].querySelector(".inline-edit"), null);
  assert.equal(after[3], nodes[3]);
  assert.equal(totalInnerHTMLWrites(after[0]), baseWrites[0]);
  assert.equal(totalInnerHTMLWrites(after[1]), baseWrites[1]);
  assert.equal(totalInnerHTMLWrites(after[3]), baseWrites[3]);

  // 3. Edit + Escape -> only node 2 is rebuilt; nodes 0, 1, 3 untouched.
  const restoredNode2 = after[2];
  const writesRestored2 = totalInnerHTMLWrites(restoredNode2);
  clickAct("edit", path0[2].id);
  const inlineTa = after[2] !== h.log.children[2] ? h.log.children[2].querySelector(".inline-edit") : null;
  assert.ok(inlineTa);
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() {} });
  after = [...h.log.children];
  assert.equal(after[0], nodes[0]);
  assert.equal(after[1], nodes[1]);
  assert.equal(after[2].querySelector(".inline-edit"), null);
  assert.equal(after[3], nodes[3]);
  assert.equal(totalInnerHTMLWrites(after[0]), baseWrites[0]);
  assert.equal(totalInnerHTMLWrites(after[1]), baseWrites[1]);
  assert.equal(totalInnerHTMLWrites(after[3]), baseWrites[3]);
  assert.ok(writesRestored2 > 0);

  // 4. Dismiss Error on message 3 (in-place delete node.error) -> only node 3 is rebuilt; nodes 0, 1, 2 untouched.
  const preDismiss = [...h.log.children];
  const preDismissWrites = preDismiss.map(totalInnerHTMLWrites);
  clickAct("dismiss", path0[3].id);
  after = [...h.log.children];
  assert.equal(after[0], preDismiss[0]);
  assert.equal(after[1], preDismiss[1]);
  assert.equal(after[2], preDismiss[2]);
  assert.notEqual(after[3], preDismiss[3], "Dismissed error node must rebuild to remove .err");
  assert.equal(after[3].querySelector(".slot-err").innerHTML, "");
  assert.equal(totalInnerHTMLWrites(after[0]), preDismissWrites[0]);
  assert.equal(totalInnerHTMLWrites(after[1]), preDismissWrites[1]);
  assert.equal(totalInnerHTMLWrites(after[2]), preDismissWrites[2]);

  // 5. Branch Switch on message 3 -> shared prefix (nodes 0, 1, 2) keeps identity and 0 extra writes.
  const siblingAsst = h.api.addNode(path0[2].id, { role: "assistant", content: "Turn 2 alt branch", meta: { finish: "length" } });
  h.api.render();
  const preSwitch = [...h.log.children];
  const preSwitchWrites = preSwitch.map(totalInnerHTMLWrites);
  assert.equal(preSwitch[0], preDismiss[0]);
  assert.equal(preSwitch[1], preDismiss[1]);
  assert.equal(preSwitch[2], preDismiss[2]);
  assert.equal(preSwitch[3].dataset.id, siblingAsst.id);
  assert.ok(preSwitch[3].querySelector(".slot-tools").innerHTML.includes("2 / 2"));

  clickAct("prev", siblingAsst.id);
  after = [...h.log.children];
  assert.equal(after[0], preSwitch[0]);
  assert.equal(after[1], preSwitch[1]);
  assert.equal(after[2], preSwitch[2]);
  assert.equal(after[3].dataset.id, path0[3].id);
  assert.ok(after[3].querySelector(".slot-tools").innerHTML.includes("1 / 2"));
  assert.equal(totalInnerHTMLWrites(after[0]), preSwitchWrites[0]);
  assert.equal(totalInnerHTMLWrites(after[1]), preSwitchWrites[1]);
  assert.equal(totalInnerHTMLWrites(after[2]), preSwitchWrites[2]);

  // Switch back to siblingAsst (finish: "length") and test Continue, Regen, and Retry.
  clickAct("next", path0[3].id);
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: " continued" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  // 6. Continue -> prefix nodes 0, 1, 2 keep identity and 0 extra writes; finalized node 3 is reused on subsequent render().
  const preGen = [...h.log.children];
  const preGenWrites = preGen.map(totalInnerHTMLWrites);
  clickAct("continue", siblingAsst.id);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  h.flushRaf();
  await new Promise((r) => setImmediate(r));
  after = [...h.log.children];
  assert.equal(after[0], preGen[0]);
  assert.equal(after[1], preGen[1]);
  assert.equal(after[2], preGen[2]);
  assert.equal(totalInnerHTMLWrites(after[0]), preGenWrites[0]);
  assert.equal(totalInnerHTMLWrites(after[1]), preGenWrites[1]);
  assert.equal(totalInnerHTMLWrites(after[2]), preGenWrites[2]);

  // Subsequent render() after finalizeActiveMessage() must reuse the finalized assistant node too.
  const finalizedNode3 = after[3];
  const finalizedWrites3 = totalInnerHTMLWrites(finalizedNode3);
  h.api.render();
  assert.equal(h.log.children[3], finalizedNode3, "finalizeActiveMessage() must refresh render metadata so render() reuses node");
  assert.equal(totalInnerHTMLWrites(h.log.children[3]), finalizedWrites3);

  // 7. Regen -> prefix nodes 0, 1, 2 keep identity and 0 extra writes.
  clickAct("regen", siblingAsst.id);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  h.flushRaf();
  await new Promise((r) => setImmediate(r));
  after = [...h.log.children];
  assert.equal(after[0], preGen[0]);
  assert.equal(after[1], preGen[1]);
  assert.equal(after[2], preGen[2]);
  assert.equal(totalInnerHTMLWrites(after[0]), preGenWrites[0]);
  assert.equal(totalInnerHTMLWrites(after[1]), preGenWrites[1]);
  assert.equal(totalInnerHTMLWrites(after[2]), preGenWrites[2]);

  // 8. Retry on a failed node -> prefix nodes 0, 1, 2 keep identity and 0 extra writes.
  const latestId = after[3].dataset.id;
  h.api.getTree().nodes[latestId].error = "Network glitch";
  h.api.render();
  assert.equal(h.log.children[0], preGen[0]);
  assert.equal(h.log.children[1], preGen[1]);
  assert.equal(h.log.children[2], preGen[2]);
  clickAct("retry", latestId, { i: "3" });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  h.flushRaf();
  await new Promise((r) => setImmediate(r));
  after = [...h.log.children];
  assert.equal(after[0], preGen[0]);
  assert.equal(after[1], preGen[1]);
  assert.equal(after[2], preGen[2]);
  assert.equal(totalInnerHTMLWrites(after[0]), preGenWrites[0]);
  assert.equal(totalInnerHTMLWrites(after[1]), preGenWrites[1]);
  assert.equal(totalInnerHTMLWrites(after[2]), preGenWrites[2]);
});

test("render() invalidates only affected nodes when tool calls resolve or branch counts change", () => {
  const h = createHarness([
    { role: "user", content: "Earlier turn" },
    { role: "assistant", content: "Earlier answer" },
    { role: "user", content: "Check weather" },
    {
      role: "assistant",
      content: "",
      tool_calls: [
        { id: "call_a", type: "function", function: { name: "get_weather", arguments: '{"city":"SF"}' } },
        { id: "call_b", type: "function", function: { name: "get_time", arguments: '{"tz":"PST"}' } },
      ],
    },
  ]);

  const initial = [...h.log.children];
  const initialWrites = initial.map(totalInnerHTMLWrites);
  const path = h.api.getMsgs();
  const asstId = path[3].id;

  // Save tool result for call_a -> nodes 0, 1, 2 keep identity and 0 extra writes; node 3 rebuilds with RESULT SUBMITTED for call_a; node 4 added.
  h.api.toolDrafts[`${asstId}:call_a`] = '{"temp":72}';
  const saveBtn = {
    dataset: { act: "tool-save", id: asstId, i: "3", callId: "call_a" },
    disabled: false,
    closest: (sel) => (sel === "button[data-act]" ? saveBtn : null),
  };
  h.log.dispatchEvent({ type: "click", target: saveBtn });

  const afterTool = [...h.log.children];
  assert.equal(afterTool.length, 5);
  assert.equal(afterTool[0], initial[0]);
  assert.equal(afterTool[1], initial[1]);
  assert.equal(afterTool[2], initial[2]);
  assert.equal(totalInnerHTMLWrites(afterTool[0]), initialWrites[0]);
  assert.equal(totalInnerHTMLWrites(afterTool[1]), initialWrites[1]);
  assert.equal(totalInnerHTMLWrites(afterTool[2]), initialWrites[2]);
  assert.notEqual(afterTool[3], initial[3], "Assistant node with newly resolved tool call must rebuild");
  assert.ok(afterTool[3].querySelector(".slot-tool-calls").innerHTML.includes("RESULT SUBMITTED"));
  assert.equal(afterTool[4].dataset.i, "4");
  assert.ok(afterTool[4].innerHTML.includes("get_weather"));

  // Adding a sibling to node 1 changes only node 1's branch count; nodes 0, 2, 3, 4 stay mounted.
  const preBranch = [...h.log.children];
  const preBranchWrites = preBranch.map(totalInnerHTMLWrites);
  const activeLeafBefore = h.api.getTree().activeLeafId;
  const altNode = h.api.addNode(path[0].id, { role: "assistant", content: "Alt earlier answer" });
  h.api.getTree().activeLeafId = activeLeafBefore;
  h.api.markPathToRoot(activeLeafBefore);
  h.api.render();

  const afterBranch = [...h.log.children];
  assert.equal(afterBranch.length, 5);
  assert.equal(afterBranch[0], preBranch[0]);
  assert.notEqual(afterBranch[1], preBranch[1], "Node whose sibling count changed must rebuild");
  assert.ok(afterBranch[1].querySelector(".slot-tools").innerHTML.includes("1 / 2"));
  assert.equal(afterBranch[2], preBranch[2]);
  assert.equal(afterBranch[3], preBranch[3]);
  assert.equal(afterBranch[4], preBranch[4]);
  assert.equal(totalInnerHTMLWrites(afterBranch[0]), preBranchWrites[0]);
  assert.equal(totalInnerHTMLWrites(afterBranch[2]), preBranchWrites[2]);
  assert.equal(totalInnerHTMLWrites(afterBranch[3]), preBranchWrites[3]);
  assert.equal(totalInnerHTMLWrites(afterBranch[4]), preBranchWrites[4]);
  assert.ok(altNode.id);
});

test("safeImageFor caches per object, rejects unsafe URLs, and re-validates on in-place dataUrl mutation", () => {
  const h = createHarness([]);
  const re = h.api.SAFE_IMAGE_DATA_URL_RE;
  const origTest = re.test.bind(re);
  let testCalls = 0;
  re.test = (str) => {
    testCalls++;
    return origTest(str);
  };

  const validPng = "data:image/png;base64,iVBORw0KGgo=";
  const validJpeg = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
  const unsafeSvg = "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=";

  assert.equal(h.api.safeImageFor(null), "");
  assert.equal(h.api.safeImageFor(undefined), "");
  assert.equal(h.api.safeImageFor("not-an-object"), "");
  assert.equal(testCalls, 0, "Non-object inputs should short-circuit before regex");

  const img = { id: 1, name: "a.png", dataUrl: validPng };
  assert.equal(h.api.safeImageFor(img), validPng);
  assert.equal(testCalls, 1);

  // Repeated calls with unchanged dataUrl hit the WeakMap cache.
  assert.equal(h.api.safeImageFor(img), validPng);
  assert.equal(h.api.safeImageFor(img), validPng);
  assert.equal(testCalls, 1, "Cached valid dataUrl must not re-run SAFE_IMAGE_DATA_URL_RE.test");

  // Mutating img.dataUrl in place to an unsafe URL invalidates the cache entry and rejects it.
  img.dataUrl = unsafeSvg;
  assert.equal(h.api.safeImageFor(img), "");
  assert.equal(testCalls, 2, "Mutated dataUrl must re-run SAFE_IMAGE_DATA_URL_RE.test");
  assert.equal(h.api.safeImageFor(img), "");
  assert.equal(testCalls, 2, "Cached rejected dataUrl must not re-run SAFE_IMAGE_DATA_URL_RE.test");

  // Mutating img.dataUrl in place to a different valid URL re-validates and accepts it.
  img.dataUrl = validJpeg;
  assert.equal(h.api.safeImageFor(img), validJpeg);
  assert.equal(testCalls, 3);
  assert.equal(h.api.safeImageFor(img), validJpeg);
  assert.equal(testCalls, 3);

  // Raw string helper remains uncached and enforces the same allowlist.
  assert.equal(h.api.safeImageUrl(unsafeSvg), "");
  assert.equal(h.api.safeImageUrl(validPng), validPng);
  assert.equal(testCalls, 5);
});

test("idle refreshStats skips renderBudget when contextMax and authRequired are unchanged, and redraws when either changes", async () => {
  const validPng = "data:image/png;base64,iVBORw0KGgo=";
  const h = createHarness([
    {
      role: "user",
      content: "Inspect image",
      images: [{ id: 1, name: "img.png", bytes: 100, width: 64, height: 64, dataUrl: validPng }],
    },
  ]);

  let statsStatus = 200;
  let statsContextMax = 32768;
  h.setFetch(async (url) => {
    if (String(url).includes("/v1/stats")) {
      if (statsStatus === 401) return { ok: false, status: 401, json: async () => ({}) };
      return {
        ok: true,
        status: 200,
        json: async () => ({
          phase: "idle",
          model: "test-model",
          context_max: statsContextMax,
          context_used: 128,
          requests: 1,
          vision: { loaded: true },
        }),
      };
    }
    if (String(url).includes("/props")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({ model: "test-model", context_max: statsContextMax, vision_loaded: true }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ count: 64, context_max: statsContextMax }) };
  });

  await h.api.loadProps();
  await h.api.refreshStats();

  const re = h.api.SAFE_IMAGE_DATA_URL_RE;
  const origTest = re.test.bind(re);
  let regexCalls = 0;
  re.test = (str) => {
    regexCalls++;
    return origTest(str);
  };

  const budgetText = h.byId.get("budget-text");
  budgetText.textContent = "UNCHANGED_SENTINEL";

  // Idle polls with unchanged contextMax and authRequired must skip renderBudget() and avoid regex scans.
  await h.api.refreshStats();
  await h.api.refreshStats();
  assert.equal(budgetText.textContent, "UNCHANGED_SENTINEL", "Idle refreshStats must skip renderBudget when contextMax and authRequired are unchanged");
  assert.equal(regexCalls, 0, "Idle refreshStats must not run SAFE_IMAGE_DATA_URL_RE.test");

  // When context_max changes, refreshStats must invoke renderBudget().
  statsContextMax = 65536;
  await h.api.refreshStats();
  assert.ok(budgetText.textContent.includes("65,536"), `Expected renderBudget() to update #budget-text on contextMax change, got: ${budgetText.textContent}`);
  assert.equal(regexCalls, 0, "Cached history images must not re-run SAFE_IMAGE_DATA_URL_RE.test even when renderBudget() runs");

  // When authRequired transitions true -> false with unchanged context_max, refreshStats must invoke renderBudget().
  statsStatus = 401;
  await h.api.refreshStats();
  budgetText.textContent = "AUTH_RECOVERY_SENTINEL";
  statsStatus = 200;
  await h.api.refreshStats();
  assert.notEqual(budgetText.textContent, "AUTH_RECOVERY_SENTINEL", "Auth recovery transition must invoke renderBudget()");
  assert.equal(regexCalls, 0);
});

test("setBusy(false) and multi-file addImageFiles avoid redundant base64 regex scans and enforce exact body byte limits", async () => {
  const validPngA = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ";
  const validPngB = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0k";

  class MockFileReader {
    readAsDataURL(file) {
      queueMicrotask(() => {
        this.result = file._dataUrl;
        if (this.onload) this.onload();
      });
    }
  }
  class MockImage {
    set src(v) {
      this._src = v;
      queueMicrotask(() => {
        this.naturalWidth = 64;
        this.naturalHeight = 64;
        if (this.onload) this.onload();
      });
    }
  }

  const h = createHarness([
    {
      role: "user",
      content: "History turn",
      images: [
        { id: 1, name: "h1.png", bytes: 40, width: 64, height: 64, dataUrl: validPngA },
        { id: 2, name: "h2.png", bytes: 40, width: 64, height: 64, dataUrl: validPngB },
      ],
    },
  ], { FileReader: MockFileReader, Image: MockImage });

  h.api.applyVisionProps({
    vision_loaded: true,
    vision_limits: {
      max_images_per_request: 10,
      max_image_bytes: 1024 * 1024,
      max_image_edge: 4096,
      max_image_pixels: 4_000_000,
      max_request_pixels: 16_000_000,
      max_body_bytes: 1024 * 1024,
    },
  });

  const re = h.api.SAFE_IMAGE_DATA_URL_RE;
  const origTest = re.test.bind(re);
  let regexCalls = 0;
  re.test = (str) => {
    regexCalls++;
    return origTest(str);
  };

  // setBusy(false) must not re-run SAFE_IMAGE_DATA_URL_RE.test on cached history images.
  h.api.setBusy(true);
  h.api.setBusy(false);
  assert.equal(regexCalls, 0, "setBusy(false) must not rescan cached history images");

  // Multi-file addImageFiles should scan each newly attached file exactly once (O(N), not O(N^2)).
  const files = [0, 1, 2, 3].map((i) => ({
    name: `new_${i}.png`,
    type: "image/png",
    size: 40,
    _dataUrl: validPngA,
  }));
  await h.api.addImageFiles(files);
  assert.equal(h.api.getStaged().length, 4);
  assert.equal(regexCalls, 4, `Expected exactly 1 regex test per attached file (4), got ${regexCalls}`);

  // Subsequent setBusy(false) with 2 history + 4 staged images must still perform 0 regex scans.
  h.api.setBusy(true);
  h.api.setBusy(false);
  assert.equal(regexCalls, 4, "setBusy(false) with staged + history images must not re-run regex");

  // Incremental body byte limit in addImageFiles must still reject an image that pushes total bytes over max_body_bytes.
  h.byId.get("input").value = "Some composer draft text";
  h.api.applyVisionProps({
    vision_loaded: true,
    max_body_bytes: 1200,
    vision_limits: {
      max_images_per_request: 10,
      max_image_bytes: 1024 * 1024,
      max_image_edge: 4096,
      max_image_pixels: 4_000_000,
      max_request_pixels: 16_000_000,
    },
  });
  await h.api.addImageFiles([
    { name: "too_big_body.png", type: "image/png", size: 40, _dataUrl: validPngB },
  ]);
  assert.equal(h.api.getStaged().length, 4, "Image exceeding max_body_bytes must be rejected");
  assert.ok(
    h.byId.get("attach-err-msg").textContent.includes("REQUEST BODY"),
    `Expected REQUEST BODY limit error, got: ${h.byId.get("attach-err-msg").textContent}`
  );
  assert.equal(regexCalls, 5, "Only the 1 newly attempted file should have been regex-tested");
});

test("inline storage import controls use accessible region/live roles and restore focus across dismissal and #warn-trim", async () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");

  // Requirement 1: #storage-import-confirm uses role="region" + aria-labelledby and prompt text has polite live status;
  // zero interactive buttons sit inside role="alert" in the Engine tab storage section.
  assert.match(
    html,
    /<div class="storage-confirm" id="storage-import-confirm" role="region" aria-labelledby="storage-import-confirm-text" hidden>/,
    "#storage-import-confirm must use role=region with aria-labelledby"
  );
  assert.match(
    html,
    /<span id="storage-import-confirm-text"[^>]*role="status"[^>]*aria-live="polite"[^>]*>/,
    "#storage-import-confirm-text must announce via role=status / aria-live=polite"
  );
  assert.doesNotMatch(
    html,
    /<div[^>]*id="storage-import-confirm"[^>]*role="alert"/,
    "#storage-import-confirm must not use role=alert"
  );
  assert.doesNotMatch(
    html,
    /<div[^>]*id="storage-import-notice"[^>]*role="alert"/,
    "#storage-import-notice container must not wrap its close button in role=alert"
  );
  assert.match(
    html,
    /<span id="storage-import-notice-text" role="alert"><\/span>/,
    "#storage-import-notice-text should carry role=alert for error announcements"
  );

  // Desktop test with Engine tab active so #sidebar-import-json is visible and focusable.
  const idb = makeMockIndexedDB();
  const h = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "Reply 2" },
  ], { indexedDB: idb.indexedDB });
  h.byId.get("tab-btn-engine").click();
  assert.equal(h.byId.get("tab-engine").hidden, false);

  const importBtn = h.byId.get("sidebar-import-json");
  const noticeClose = h.byId.get("storage-import-notice-close");
  const confirmOk = h.byId.get("storage-import-confirm-ok");
  const confirmCancel = h.byId.get("storage-import-confirm-cancel");

  // Dismissing #storage-import-notice via close button returns focus to #sidebar-import-json.
  await h.api.importTranscriptFile({ size: 8, text: async () => "{invalid" });
  assert.equal(h.byId.get("storage-import-notice").hidden, false);
  noticeClose.focus();
  noticeClose.click();
  assert.equal(h.byId.get("storage-import-notice").hidden, true);
  assert.equal(h.document.activeElement, importBtn);

  // Requirement 2: showImportConfirm() moves focus to non-destructive #storage-import-confirm-cancel.
  const incoming = JSON.stringify([
    { role: "user", content: "Imported turn" },
    { role: "assistant", content: "Imported reply" },
  ]);
  await h.api.importTranscriptFile({ size: incoming.length, text: async () => incoming });
  assert.equal(h.byId.get("storage-import-confirm").hidden, false);
  assert.equal(h.document.activeElement, confirmCancel);

  // Clicking CANCEL hides banner and returns focus to #sidebar-import-json.
  confirmCancel.click();
  assert.equal(h.byId.get("storage-import-confirm").hidden, true);
  assert.equal(h.document.activeElement, importBtn);

  // Clicking REPLACE applies transcript and returns focus to #sidebar-import-json.
  await h.api.importTranscriptFile({ size: incoming.length, text: async () => incoming });
  assert.equal(h.document.activeElement, confirmCancel);
  confirmOk.focus();
  confirmOk.click();
  await h.api.getPersistQueue();
  assert.equal(h.byId.get("storage-import-confirm").hidden, true);
  assert.equal(h.api.getMsgs()[0].content, "Imported turn");
  assert.equal(h.document.activeElement, importBtn);

  // Fallback when Engine tab is hidden: restoreFocus skips hidden #sidebar-import-json and focuses #togglesettings.
  h.byId.get("tab-btn-settings").click();
  assert.equal(h.byId.get("tab-engine").hidden, true);
  await h.api.importTranscriptFile({ size: 8, text: async () => "{invalid" });
  noticeClose.click();
  assert.equal(h.document.activeElement, h.byId.get("togglesettings"));

  // Requirement 4: #warn-trim keeps focus while turns remain, moves focus to #warn-export when 0 turns remain in fallback.
  idb.setPutError(new Error("QuotaExceededError"));
  h.api.addNode(null, { role: "user", content: "Second turn" });
  h.api.enterStorageFallback(new Error("QuotaExceededError"));
  const warnTrim = h.byId.get("warn-trim");
  const warnExport = h.byId.get("warn-export");
  assert.equal(h.byId.get("storage-warn").hidden, false);
  assert.equal(warnTrim.disabled, false);

  // First trim (2 turns -> 1 turn): #warn-trim remains enabled and keeps focus.
  warnTrim.focus();
  warnTrim.click();
  await h.api.getPersistQueue();
  assert.equal(h.api.getMsgs().length > 0, true);
  assert.equal(warnTrim.disabled, false);
  assert.equal(h.document.activeElement, warnTrim);

  // Final trim (1 turn -> 0 turns): #warn-trim becomes disabled and focus moves to #warn-export.
  warnTrim.click();
  assert.equal(warnTrim.disabled, true);
  assert.equal(h.document.activeElement, warnExport);
  await h.api.getPersistQueue();
  assert.equal(h.document.activeElement, warnExport);

  // Async IDB recovery during #warn-trim hides #storage-warn and restores focus to #input instead of document.body.
  idb.setPutError(null);
  h.api.addNode(null, { role: "user", content: "Recoverable turn" });
  h.api.enterStorageFallback(new Error("QuotaExceededError"));
  warnTrim.focus();
  warnTrim.click();
  await h.api.getPersistQueue();
  assert.equal(h.byId.get("storage-warn").hidden, true);
  assert.equal(h.document.activeElement, h.byId.get("input"));
});

test("mobile Escape prioritizes #storage-import-confirm and focused #storage-import-notice before closing Settings drawer", async () => {
  const h = createHarness([{ role: "user", content: "Active chat" }], { mobile: true });
  const main = h.byId.get("main");
  const toggle = h.byId.get("togglesettings");
  const importBtn = h.byId.get("sidebar-import-json");
  const confirmEl = h.byId.get("storage-import-confirm");
  const confirmCancel = h.byId.get("storage-import-confirm-cancel");
  const noticeEl = h.byId.get("storage-import-notice");
  const noticeClose = h.byId.get("storage-import-notice-close");
  const zoomModal = h.byId.get("zoom-modal");

  // Open mobile Settings drawer and switch to Engine tab.
  toggle.click();
  h.byId.get("tab-btn-engine").click();
  assert.equal(main.classList.contains("showsettings-mobile"), true);
  assert.equal(toggle.getAttribute("aria-expanded"), "true");

  // Show import confirmation -> focus lands on CANCEL.
  const incoming = JSON.stringify([{ role: "user", content: "New chat" }]);
  await h.api.importTranscriptFile({ size: incoming.length, text: async () => incoming });
  assert.equal(confirmEl.hidden, false);
  assert.equal(h.document.activeElement, confirmCancel);

  // #zoom-modal still has higher priority than #storage-import-confirm.
  zoomModal.showModal();
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() {} });
  assert.equal(zoomModal.open, false);
  assert.equal(confirmEl.hidden, false, "#zoom-modal Escape must not dismiss #storage-import-confirm");
  assert.equal(toggle.getAttribute("aria-expanded"), "true");

  // First Escape cancels #storage-import-confirm, keeps drawer open, and focuses #sidebar-import-json.
  let prevented1 = false;
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() { prevented1 = true; } });
  assert.equal(prevented1, true);
  assert.equal(confirmEl.hidden, true);
  assert.equal(main.classList.contains("showsettings-mobile"), true);
  assert.equal(toggle.getAttribute("aria-expanded"), "true");
  assert.equal(h.document.activeElement, importBtn);

  // Second Escape closes the mobile Settings drawer and focuses #togglesettings.
  let prevented2 = false;
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() { prevented2 = true; } });
  assert.equal(prevented2, true);
  assert.equal(main.classList.contains("showsettings-mobile"), false);
  assert.equal(toggle.getAttribute("aria-expanded"), "false");
  assert.equal(h.document.activeElement, toggle);

  // Re-open drawer and trigger #storage-import-notice; Escape while focused inside notice dismisses notice first.
  toggle.click();
  await h.api.importTranscriptFile({ size: 5, text: async () => "{bad!" });
  assert.equal(noticeEl.hidden, false);
  noticeClose.focus();
  let prevented3 = false;
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() { prevented3 = true; } });
  assert.equal(prevented3, true);
  assert.equal(noticeEl.hidden, true);
  assert.equal(main.classList.contains("showsettings-mobile"), true);
  assert.equal(toggle.getAttribute("aria-expanded"), "true");
  assert.equal(h.document.activeElement, importBtn);

  // If focus is NOT inside #storage-import-notice, Escape closes the mobile drawer directly.
  await h.api.importTranscriptFile({ size: 5, text: async () => "{bad!" });
  assert.equal(noticeEl.hidden, false);
  importBtn.focus();
  h.document.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() {} });
  assert.equal(main.classList.contains("showsettings-mobile"), false);
  assert.equal(toggle.getAttribute("aria-expanded"), "false");
  assert.equal(h.document.activeElement, toggle);
});

test("zoom modal constrains #zoom-img inside flex .zoom-body with safe centering", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const frameRule = html.match(/\.zoom-frame\s*\{([^}]*)\}/);
  const barRule = html.match(/\.zoom-bar\s*\{([^}]*)\}/);
  const bodyRule = html.match(/\.zoom-body\s*\{([^}]*)\}/);
  const imgRule = html.match(/\.zoom-body\s+img\s*\{([^}]*)\}/);

  assert.ok(frameRule, ".zoom-frame rule must exist");
  assert.match(frameRule[1], /max-width:\s*min\(92vw,\s*100%\)/);
  assert.match(frameRule[1], /max-height:\s*min\(92vh,\s*100%\)/);
  assert.match(frameRule[1], /max-height:\s*min\(92dvh,\s*100%\)/);
  assert.match(frameRule[1], /min-width:\s*0/);
  assert.match(frameRule[1], /min-height:\s*0/);
  assert.match(frameRule[1], /overflow:\s*hidden/);

  assert.ok(barRule, ".zoom-bar rule must exist");
  assert.match(barRule[1], /flex-shrink:\s*0/);

  assert.ok(bodyRule, ".zoom-body rule must exist");
  assert.match(bodyRule[1], /flex:\s*1\s+1\s+auto/);
  assert.match(bodyRule[1], /min-height:\s*0/);
  assert.match(bodyRule[1], /min-width:\s*0/);
  assert.match(bodyRule[1], /flex-direction:\s*column/);
  assert.match(bodyRule[1], /align-items:\s*safe\s+center/);
  assert.match(bodyRule[1], /justify-content:\s*safe\s+center/);
  assert.match(bodyRule[1], /overflow:\s*auto/);

  assert.ok(imgRule, ".zoom-body img rule must exist");
  assert.match(imgRule[1], /max-width:\s*100%/);
  assert.match(imgRule[1], /max-height:\s*100%/);
  assert.match(imgRule[1], /min-width:\s*0/);
  assert.match(imgRule[1], /min-height:\s*0/);
  assert.match(imgRule[1], /width:\s*auto/);
  assert.match(imgRule[1], /height:\s*auto/);
  assert.match(imgRule[1], /flex:\s*0\s+1\s+auto/);
  assert.match(imgRule[1], /object-fit:\s*contain/);
  assert.doesNotMatch(imgRule[1], /max-height:\s*80vh/);
  assert.doesNotMatch(imgRule[1], /max-width:\s*86vw/);
});

test("desktop .msg role column scales with rem units and guards .msg .who against overflow across desktop and mobile", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
  assert.ok(styleMatch, "Expected <style> block");
  const css = styleMatch[1];

  // Desktop .msg uses clamp(112px, 7rem, 192px) for the role column so it stays 112px at 100% and scales cleanly up to 192px.
  const msgRule = css.match(/\.msg\s*\{[^}]*\}/);
  assert.ok(msgRule, "Expected desktop .msg rule");
  assert.match(
    msgRule[0],
    /grid-template-columns:\s*clamp\(112px,\s*7rem,\s*192px\)\s+minmax\(0,\s*1fr\);/,
    "Desktop .msg must use clamp(112px, 7rem, 192px) minmax(0, 1fr)"
  );

  // Desktop .msg .who includes min-width: 0 and overflow-wrap: anywhere to prevent divider crossing / body overlap.
  const whoRule = css.match(/\.msg\s+\.who\s*\{[^}]*\}/);
  assert.ok(whoRule, "Expected desktop .msg .who rule");
  assert.match(whoRule[0], /\bmin-width:\s*0;/, ".msg .who must set min-width: 0");
  assert.match(whoRule[0], /\boverflow-wrap:\s*anywhere;/, ".msg .who must set overflow-wrap: anywhere");

  // Preserve role contrast/shading and forced-colors rules.
  assert.match(css, /\.msg\.user\s+\.who\s*\{\s*background:\s*var\(--ink\);\s*color:\s*var\(--paper\);\s*\}/);
  assert.match(css, /\.msg\.tool\s+\.who\s*\{\s*background:\s*var\(--code-bg\);\s*color:\s*var\(--ink\);\s*\}/);
  const forcedMatch = css.match(/@media\s*\(forced-colors:\s*active\)\s*\{([\s\S]*?)\n\}/);
  assert.ok(forcedMatch && forcedMatch[1].includes(".msg.user .who"), "Expected forced-colors .msg.user .who rule to remain intact");

  // Mobile @media (max-width: 860px) preserves single-column stacking and adds flex-wrap: wrap on .msg .who.
  const mobileMatch = css.match(/@media\s*\(max-width:\s*860px\)\s*\{([\s\S]*?)\n\}/);
  assert.ok(mobileMatch, "Expected @media (max-width: 860px) block");
  const mobileBlock = mobileMatch[1];
  assert.match(mobileBlock, /\.msg\s*\{\s*grid-template-columns:\s*minmax\(0,\s*1fr\);\s*\}/);
  const mobileWho = mobileBlock.match(/\.msg\s+\.who\s*\{[^}]*\}/);
  assert.ok(mobileWho, "Expected mobile .msg .who rule");
  assert.match(mobileWho[0], /\bflex-direction:\s*row;/, "Mobile .msg .who must keep row header layout");
  assert.match(mobileWho[0], /\bflex-wrap:\s*wrap;/, "Mobile .msg .who must set flex-wrap: wrap");
});

test("hidden #api-curl defers serialization and timers across collapsed sidebar, Engine tab, and hidden document, then flushes on reveal", () => {
  const h = createHarness([{ role: "user", content: "Initial message" }]);
  const curlEl = h.byId.get("api-curl");
  const codeEl = curlEl.querySelector("code");
  const input = h.byId.get("input");

  assert.equal(h.api.isCurlVisible(), true);
  assert.equal(h.api.getCurlDirty(), false);
  assert.ok(codeEl.textContent.includes("Initial message"));

  let bodyStringifyCalls = 0;
  const origStringify = h.vmJSON.stringify;
  h.vmJSON.stringify = (val, ...rest) => {
    if (val && typeof val === "object" && Array.isArray(val.messages)) bodyStringifyCalls++;
    return origStringify(val, ...rest);
  };

  try {
    // 1. Collapsed sidebar skips both scheduleCurlUpdate timers and direct updateCurl serialization.
    h.byId.get("togglesettings").click();
    assert.equal(h.api.isCurlVisible(), false);
    bodyStringifyCalls = 0;
    input.value = "Hidden sidebar draft";
    h.api.scheduleCurlUpdate(200);
    assert.equal(h.api.getCurlTimer(), null, "scheduleCurlUpdate must not schedule a timer when sidebar is collapsed");
    assert.equal(h.api.getCurlDirty(), true);
    h.api.updateCurl();
    assert.equal(bodyStringifyCalls, 0, "updateCurl must skip JSON.stringify while sidebar is collapsed");
    assert.ok(!codeEl.textContent.includes("Hidden sidebar draft"));

    // Expanding sidebar flushes dirty curl immediately.
    h.byId.get("togglesettings").click();
    assert.equal(h.api.isCurlVisible(), true);
    assert.equal(h.api.getCurlDirty(), false);
    assert.equal(bodyStringifyCalls, 1, "Revealing sidebar must serialize once");
    assert.ok(codeEl.textContent.includes("Hidden sidebar draft"));

    // 2. Switching to Engine tab cancels any pending curl timer and defers subsequent updates.
    bodyStringifyCalls = 0;
    input.value = "Pending before engine tab";
    h.api.scheduleCurlUpdate(200);
    assert.notEqual(h.api.getCurlTimer(), null);
    h.byId.get("tab-btn-engine").click();
    assert.equal(h.api.isCurlVisible(), false);
    assert.equal(h.api.getCurlTimer(), null, "Switching to Engine tab must cancel pending curl timer");
    assert.equal(h.api.getCurlDirty(), true);

    input.value = "Engine tab draft";
    h.api.scheduleCurlUpdate(200);
    h.api.updateCurl();
    assert.equal(h.api.getCurlTimer(), null);
    assert.equal(bodyStringifyCalls, 0, "Updates on Engine tab must not call JSON.stringify");
    assert.ok(!codeEl.textContent.includes("Engine tab draft"));

    // Switching back to Settings tab flushes immediately.
    h.byId.get("tab-btn-settings").click();
    assert.equal(h.api.isCurlVisible(), true);
    assert.equal(h.api.getCurlDirty(), false);
    assert.equal(bodyStringifyCalls, 1, "Returning to Settings tab must serialize once");
    assert.ok(codeEl.textContent.includes("Engine tab draft"));

    // 3. Hidden document defers updates and flushes on visibilitychange when Settings is visible.
    bodyStringifyCalls = 0;
    h.setHidden(true);
    assert.equal(h.api.isCurlVisible(), false);
    input.value = "Background tab draft";
    h.api.scheduleCurlUpdate(200);
    h.api.updateCurl();
    assert.equal(h.api.getCurlTimer(), null);
    assert.equal(h.api.getCurlDirty(), true);
    assert.equal(bodyStringifyCalls, 0, "Updates while document.hidden is true must not call JSON.stringify");
    assert.ok(!codeEl.textContent.includes("Background tab draft"));

    h.setHidden(false);
    assert.equal(h.api.isCurlVisible(), true);
    assert.equal(h.api.getCurlDirty(), false);
    assert.equal(bodyStringifyCalls, 1, "Returning document to visible must flush dirty curl once");
    assert.ok(codeEl.textContent.includes("Background tab draft"));

    // 4. Returning document to visible while Engine tab is active keeps curl deferred.
    bodyStringifyCalls = 0;
    h.byId.get("tab-btn-engine").click();
    h.setHidden(true);
    input.value = "Still hidden on engine";
    h.api.updateCurl();
    h.setHidden(false);
    assert.equal(h.api.getCurlDirty(), true);
    assert.equal(bodyStringifyCalls, 0, "Visibility reveal while Engine tab is active must not serialize");
  } finally {
    h.vmJSON.stringify = origStringify;
  }
});

test("clicking #api-curl forces fresh serialization when dirty even if hidden (mobile/collapsed)", async () => {
  const h = createHarness([{ role: "user", content: "Mobile start" }], { mobile: true });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  const curlEl = h.byId.get("api-curl");
  const codeEl = curlEl.querySelector("code");
  const input = h.byId.get("input");

  // On mobile startup, sidebar drawer is closed so #api-curl stays unrendered and dirty.
  assert.equal(h.api.isCurlVisible(), false);
  assert.equal(h.api.getCurlDirty(), true);
  assert.equal(codeEl.textContent, "");

  input.value = "Programmatic copy payload";
  h.api.updateCurl();
  assert.equal(codeEl.textContent, "", "Hidden updateCurl must remain deferred before click");

  // Programmatic click on #api-curl while hidden forces updateCurl(true) and copies fresh output.
  curlEl.click();
  await new Promise((r) => setImmediate(r));

  assert.equal(h.api.getCurlDirty(), false);
  assert.ok(curlEl.dataset.copy.includes("Programmatic copy payload"));
  assert.equal(codeEl.textContent, curlEl.dataset.copy);
  assert.equal(h.copied.length, 1);
  assert.equal(h.copied[0], curlEl.dataset.copy);
  assert.ok(h.copied[0].includes("Mobile start"));
});
test("@media (prefers-reduced-motion: reduce) uses var(--mute) for .progress.indet i and forced-colors matches specificity", () => {
  const html = fs.readFileSync(HTML_PATH, "utf8");
  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)[1];

  const rmMatch = styleBlock.match(/@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{([\s\S]*?)\n\}/);
  assert.ok(rmMatch, "Expected @media (prefers-reduced-motion: reduce) block in web/index.html");
  const rmBlock = rmMatch[1];

  const indetRule = rmBlock.match(/\.progress\.indet\s+i\s*\{([^}]*background:[^}]*)\}/);
  assert.ok(indetRule, "Expected .progress.indet i background rule inside @media (prefers-reduced-motion: reduce)");
  assert.match(indetRule[1], /left:\s*0;/);
  assert.match(indetRule[1], /width:\s*100%;/);
  assert.match(indetRule[1], /background:\s*var\(--mute\);/);
  assert.doesNotMatch(rmBlock, /\.progress\.indet\s+i\s*\{[^}]*opacity:/, "Must not dim .progress.indet i via opacity");

  const fcStart = styleBlock.indexOf("@media (forced-colors: active)");
  assert.notEqual(fcStart, -1, "Expected @media (forced-colors: active) block in web/index.html");
  const fcBlock = styleBlock.slice(fcStart);
  assert.match(
    fcBlock,
    /\.progress\s+i\s*,\s*\.progress\.indet\s+i\s*,[\s\S]*?\{\s*forced-color-adjust:\s*none;\s*background:\s*Highlight;\s*\}/,
    "Expected .progress.indet i in forced-colors Highlight rule to match (0,2,1) specificity",
  );
});

test("regen, continue, retry, and trim-retry block when vision_loaded is false without mutating tree", async () => {
  const img = {
    id: 1,
    name: "chart.png",
    type: "image/png",
    bytes: 64,
    width: 128,
    height: 128,
    dataUrl: "data:image/png;base64,iVBORw0KGgo=",
  };
  const h = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Describe image", images: [img] },
    { role: "assistant", content: "Partial reply", error: "context overflow", errorOverflow: true },
  ]);
  let chatCalls = 0;

  h.setFetch(async (url) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 4096, vision_loaded: false, modalities: { vision: false } }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] })}\n\n`, `data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.getVisionEnabled(), false);

  const beforeTree = JSON.stringify(h.api.getTree());
  const aNode = h.api.getMsgs()[3];

  for (const act of ["regen", "continue", "retry", "trim-retry"]) {
    h.api.setAttachError("", { dismissed: true });
    const btn = { dataset: { act, i: "3", id: aNode.id }, disabled: false, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    assert.equal(chatCalls, 0, `${act} must not call /v1/chat/completions when vision is disabled`);
    assert.equal(JSON.stringify(h.api.getTree()), beforeTree, `${act} must not mutate tree when blocked by vision guard`);
    assert.equal(h.byId.get("attach-err").classList.contains("show"), true, `${act} must show #attach-err when blocked by vision guard`);
    assert.ok(h.byId.get("attach-err-msg").textContent.includes("VISION DISABLED"), `${act} must display VISION DISABLED message`);
  }
});

test("regen, continue, retry, and overflowing trim-retry block on context overflow without mutating tree", async () => {
  const h = createHarness([
    { role: "user", content: "a".repeat(60) },
    { role: "assistant", content: "b".repeat(20) },
    { role: "user", content: "c".repeat(120) },
    { role: "assistant", content: "partial", error: "prompt exceeds context limit", errorOverflow: true },
  ]);
  let chatCalls = 0;
  let tokenizePayloads = [];

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 100, tokenize: true }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      const body = JSON.parse(opts.body);
      tokenizePayloads.push(body);
      const count = (body.messages || []).reduce((s, m) => s + String(m.content || "").length, 0);
      return { ok: true, json: async () => ({ count, context_max: 100, remaining: Math.max(0, 100 - count) }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] })}\n\n`, `data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 100, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const beforeTree = JSON.stringify(h.api.getTree());
  const aNode = h.api.getMsgs()[3];

  for (const act of ["regen", "continue", "retry", "trim-retry"]) {
    tokenizePayloads = [];
    const btn = { dataset: { act, i: "3", id: aNode.id }, disabled: false, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    assert.equal(chatCalls, 0, `${act} must not call /v1/chat/completions on context overflow`);
    assert.equal(JSON.stringify(h.api.getTree()), beforeTree, `${act} must leave tree unchanged on context overflow`);
    assert.equal(h.api.isOverflow(), true, `${act} must leave overflow state active`);
    assert.equal(h.byId.get("budget-bar").classList.contains("overflow"), true, `${act} must keep #budget-bar in overflow state`);
    assert.ok(tokenizePayloads.length >= 1, `${act} must evaluate candidate path via /v1/tokenize`);
    if (act === "continue") {
      assert.equal(tokenizePayloads[0].messages.at(-1).wo_eos, true, "continue must tokenize with wo_eos: true");
    } else if (act === "trim-retry") {
      assert.equal(tokenizePayloads[0].messages.length, 1, "trim-retry must tokenize only the trimmed candidate path");
      assert.equal(tokenizePayloads[0].messages[0].content, "c".repeat(120));
    } else {
      assert.equal(tokenizePayloads[0].messages.length, 3, `${act} must exclude target node from candidate path`);
    }
  }
});

test("earlier-turn regen and valid trim-retry evaluate exact candidate paths and succeed", async () => {
  const h = createHarness([
    { role: "user", content: "short q1" },
    { role: "assistant", content: "short a1" },
    { role: "user", content: "x".repeat(120) },
    { role: "assistant", content: "late reply" },
  ]);
  const chatBodies = [];

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 100, tokenize: true }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      const body = JSON.parse(opts.body);
      const count = (body.messages || []).reduce((s, m) => s + String(m.content || "").length, 0);
      return { ok: true, json: async () => ({ count, context_max: 100, remaining: Math.max(0, 100 - count) }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatBodies.push(JSON.parse(opts.body));
      return makeSseResponse([`data: ${JSON.stringify({ choices: [{ delta: { content: "fresh reply" }, finish_reason: "stop" }] })}\n\n`, `data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 100, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.isOverflow(), true, "Full active path should initially overflow n_ctx");

  // Earlier-turn regen on index 1 evaluates only [short q1] (8 chars < 100) and succeeds.
  const earlierAssistant = h.api.getMsgs()[1];
  const regenBtn = { dataset: { act: "regen", i: "1", id: earlierAssistant.id }, disabled: false, closest: () => regenBtn };
  h.log.dispatchEvent({ type: "click", target: regenBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(chatBodies.length, 1, "Earlier-turn regen must not be falsely blocked by later overflowing turns");
  assert.deepEqual(chatBodies[0].messages.map((m) => [m.role, m.content]), [["user", "short q1"]]);
  assert.deepEqual(Array.from(h.api.getMsgs(), (m) => [m.role, m.content]), [
    ["user", "short q1"],
    ["assistant", "fresh reply"],
  ]);

  // Valid trim-retry: Turn 1 overflows (90 + 20), Turn 2 fits (20 < 100).
  h.api.setMsgs([
    { role: "user", content: "y".repeat(90) },
    { role: "assistant", content: "z".repeat(20) },
    { role: "user", content: "short follow-up" },
    { role: "assistant", content: "", error: "prompt exceeds context limit", errorOverflow: true },
  ]);
  h.api.render();
  h.api.scheduleBudget(true);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(h.api.isOverflow(), true, "Untrimmed path should overflow n_ctx");

  const failedNode = h.api.getMsgs()[3];
  const trimBtn = { dataset: { act: "trim-retry", i: "3", id: failedNode.id }, disabled: false, closest: () => trimBtn };
  h.log.dispatchEvent({ type: "click", target: trimBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(chatBodies.length, 2, "Valid trim-retry must trim oldest turn and dispatch /v1/chat/completions");
  assert.deepEqual(chatBodies[1].messages.map((m) => [m.role, m.content]), [["user", "short follow-up"]]);
  assert.deepEqual(Array.from(h.api.getMsgs(), (m) => [m.role, m.content]), [
    ["user", "short follow-up"],
    ["assistant", "fresh reply"],
  ]);
});

test("regen, continue, retry, and trim-retry ignore duplicate clicks while submitChecking is active", async () => {
  const h = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "Reply 2", error: "overflow", errorOverflow: true },
  ]);
  let chatCalls = 0;
  let tokenizeAborts = 0;
  let releaseTokenize = null;

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 200, tokenize: true }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      if (releaseTokenize) {
        await new Promise((resolve, reject) => {
          if (opts && opts.signal) {
            opts.signal.addEventListener("abort", () => {
              tokenizeAborts++;
              const err = new Error("Aborted");
              err.name = "AbortError";
              reject(err);
            });
          }
          const fn = releaseTokenize;
          releaseTokenize = () => { fn(); resolve(); };
        });
      }
      const body = JSON.parse(opts.body);
      const count = (body.messages || []).reduce((s, m) => s + String(m.content || "").length, 0);
      return { ok: true, json: async () => ({ count, context_max: 200, remaining: Math.max(0, 200 - count) }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] })}\n\n`, `data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 200, requests: 0, last: {} }) };
  });

  await h.api.loadProps();
  await new Promise((r) => setImmediate(r));

  for (const [idx, act] of ["regen", "continue", "retry", "trim-retry"].entries()) {
    h.api.setMsgs([
      { role: "user", content: "Turn 1" },
      { role: "assistant", content: "Reply 1" },
      { role: "user", content: "Turn 2" },
      { role: "assistant", content: "Reply 2", error: "overflow", errorOverflow: true },
    ]);
    h.api.render();
    const beforeTree = JSON.stringify(h.api.getTree());
    const aNode = h.api.getMsgs()[3];

    let released = false;
    releaseTokenize = () => { released = true; };
    const btn = { dataset: { act, i: "3", id: aNode.id }, disabled: false, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
    // Second rapid click while /v1/tokenize is still pending must be ignored by submitChecking.
    h.log.dispatchEvent({ type: "click", target: btn });

    assert.equal(JSON.stringify(h.api.getTree()), beforeTree, `${act} must not mutate tree while submitChecking is pending`);
    assert.equal(tokenizeAborts, 0, `${act} duplicate click must not abort in-flight /v1/tokenize`);

    const doneFn = releaseTokenize;
    releaseTokenize = null;
    doneFn();
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    assert.equal(released, true, `${act} in-flight tokenize should resolve`);
    assert.equal(chatCalls, idx + 1, `${act} should dispatch exactly one /v1/chat/completions after tokenize resolves`);
  }
});


test("all eight transcript generation handlers hand focus to #send during streaming and settle to #input on completion or abort", async () => {
  const flush = async (n = 4) => {
    for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r));
  };

  async function runActionCase(name, setupAndTrigger, { abortMidStream = false } = {}) {
    const h = createHarness([]);
    const send = h.byId.get("send");
    const input = h.byId.get("input");
    let releaseStream = null;
    let streamStarted = false;

    h.setFetch(async (url, init) => {
      if (String(url).endsWith("/props")) {
        return { ok: true, json: async () => ({ model: "ds41", n_ctx: 4096, tokenize: true }) };
      }
      if (String(url).endsWith("/v1/tokenize")) {
        return { ok: true, json: async () => ({ count: 10, context_max: 4096, remaining: 4086 }) };
      }
      if (String(url).endsWith("/v1/chat/completions")) {
        streamStarted = true;
        return new Promise((resolve, reject) => {
          if (init && init.signal) {
            init.signal.addEventListener("abort", () => {
              const err = new Error("Aborted");
              err.name = "AbortError";
              reject(err);
            });
          }
          releaseStream = () => resolve(makeSseResponse([
            `data: ${JSON.stringify({ choices: [{ delta: { content: "done" }, finish_reason: "stop" }] })}\n\n`,
            `data: [DONE]\n\n`,
          ]));
        });
      }
      return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
    });

    await h.api.loadProps();
    await flush();
    input.value = "";
    h.document.activeElement = h.document.body;

    setupAndTrigger(h);
    await flush(6);

    assert.equal(streamStarted, true, `[${name}] expected /v1/chat/completions to start`);
    assert.equal(h.api.getBusy(), true, `[${name}] expected busy=true while stream is in flight`);
    assert.equal(h.document.activeElement, send, `[${name}] expected #send to receive focus immediately on generation launch`);

    if (abortMidStream) {
      h.byId.get("composer").requestSubmit();
    } else {
      releaseStream();
    }
    await flush(6);

    assert.equal(h.api.getBusy(), false, `[${name}] expected busy=false after stream settles`);
    assert.equal(h.document.activeElement, input, `[${name}] expected #input to receive focus after empty-composer stream settles`);
  }

  // 1. regen
  await runActionCase("regen", (h) => {
    h.api.setMsgs([{ role: "user", content: "hi" }, { role: "assistant", content: "hello" }]);
    h.api.render();
    const a = h.api.getMsgs()[1];
    const btn = { dataset: { act: "regen", i: "1", id: a.id }, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
  });

  // 2. continue (also test abort path)
  await runActionCase("continue", (h) => {
    h.api.setMsgs([{ role: "user", content: "hi" }, { role: "assistant", content: "partial", meta: { finish: "length" } }]);
    h.api.render();
    const a = h.api.getMsgs()[1];
    const btn = { dataset: { act: "continue", i: "1", id: a.id }, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
  }, { abortMidStream: true });

  // 3. retry
  await runActionCase("retry", (h) => {
    h.api.setMsgs([{ role: "user", content: "hi" }, { role: "assistant", content: "", error: "boom" }]);
    h.api.render();
    const a = h.api.getMsgs()[1];
    const btn = { dataset: { act: "retry", i: "1", id: a.id }, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
  });

  // 4. trim-retry
  await runActionCase("trim-retry", (h) => {
    h.api.setMsgs([
      { role: "user", content: "turn 1" },
      { role: "assistant", content: "reply 1" },
      { role: "user", content: "turn 2" },
      { role: "assistant", content: "", error: "overflow", errorOverflow: true },
    ]);
    h.api.render();
    const a = h.api.getMsgs()[3];
    const btn = { dataset: { act: "trim-retry", i: "3", id: a.id }, disabled: false, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
  });

  // 5. save-send
  await runActionCase("save-send", (h) => {
    h.api.setMsgs([{ role: "user", content: "original" }]);
    h.api.render();
    const u = h.api.getMsgs()[0];
    const editBtn = { dataset: { act: "edit", id: u.id }, closest: () => editBtn };
    h.log.dispatchEvent({ type: "click", target: editBtn });
    h.api.findInlineEditor(u.id).value = "edited prompt";
    const saveSendBtn = { dataset: { act: "save-send", id: u.id }, closest: () => saveSendBtn };
    h.log.dispatchEvent({ type: "click", target: saveSendBtn });
  });

  // 6. tool-submit
  await runActionCase("tool-submit", (h) => {
    h.api.setMsgs([
      { role: "user", content: "call tool" },
      { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "f1", arguments: "{}" } }] },
    ]);
    h.api.render();
    const a = h.api.getMsgs()[1];
    h.api.toolDrafts[`${a.id}:c1`] = "result 1";
    const btn = { dataset: { act: "tool-submit", id: a.id, callId: "c1" }, closest: (s) => (s === "button[data-act]" ? btn : null) };
    h.log.dispatchEvent({ type: "click", target: btn });
  });

  // 7. tool-continue-all
  await runActionCase("tool-continue-all", (h) => {
    h.api.setMsgs([
      { role: "user", content: "call tools" },
      {
        role: "assistant",
        content: "",
        tool_calls: [
          { id: "c1", type: "function", function: { name: "f1", arguments: "{}" } },
          { id: "c2", type: "function", function: { name: "f2", arguments: "{}" } },
        ],
      },
    ]);
    h.api.render();
    const a = h.api.getMsgs()[1];
    h.api.toolDrafts[`${a.id}:c1`] = "r1";
    h.api.toolDrafts[`${a.id}:c2`] = "r2";
    const btn = { dataset: { act: "tool-continue-all", id: a.id }, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
  });

  // 8. tool-continue
  await runActionCase("tool-continue", (h) => {
    h.api.setMsgs([
      { role: "user", content: "call tool" },
      { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "f1", arguments: "{}" } }] },
      { role: "tool", tool_call_id: "c1", content: "r1" },
    ]);
    h.api.render();
    const t = h.api.getMsgs()[2];
    const btn = { dataset: { act: "tool-continue", id: t.id }, closest: () => btn };
    h.log.dispatchEvent({ type: "click", target: btn });
  });
});

test("blocked pre-send guards restore focus to #send or #input, and 401 or manual focus is preserved on settlement", async () => {
  const flush = async (n = 6) => {
    for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r));
  };

  // Part 1: Overflow-blocked pre-send guards across save-send, tool-submit, tool-continue-all, tool-continue.
  const h = createHarness([{ role: "user", content: "hi" }]);
  const input = h.byId.get("input");
  const send = h.byId.get("send");
  let chatCalls = 0;
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/props")) {
      return { ok: true, json: async () => ({ model: "ds41", n_ctx: 50, tokenize: true }) };
    }
    if (String(url).endsWith("/v1/tokenize")) {
      const body = JSON.parse(opts.body);
      const total = (body.messages || []).reduce((s, m) => s + String(m.content || "").length, 0);
      return { ok: true, json: async () => ({ count: total, context_max: 50, remaining: Math.max(0, 50 - total) }) };
    }
    if (String(url).endsWith("/v1/chat/completions")) {
      chatCalls++;
      return makeSseResponse([`data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 50, requests: 0, last: {} }) };
  });
  await h.api.loadProps();
  await flush();

  // Blocked save-send
  h.document.activeElement = h.document.body;
  const u0 = h.api.getMsgs()[0];
  const editBtn = { dataset: { act: "edit", id: u0.id }, closest: () => editBtn };
  h.log.dispatchEvent({ type: "click", target: editBtn });
  h.api.findInlineEditor(u0.id).value = "x".repeat(80);
  const saveSendBtn = { dataset: { act: "save-send", id: u0.id }, closest: () => saveSendBtn };
  h.log.dispatchEvent({ type: "click", target: saveSendBtn });
  await flush();
  assert.equal(chatCalls, 0);
  assert.ok(h.document.activeElement === send || h.document.activeElement === input, "Blocked save-send must focus #send or #input");

  // Blocked tool-submit
  h.api.setMsgs([
    { role: "user", content: "hi" },
    { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "f1", arguments: "{}" } }] },
  ]);
  h.api.render();
  h.document.activeElement = h.document.body;
  const a0 = h.api.getMsgs()[1];
  h.api.toolDrafts[`${a0.id}:c1`] = "y".repeat(80);
  const toolSubmitBtn = { dataset: { act: "tool-submit", id: a0.id, callId: "c1" }, closest: (s) => (s === "button[data-act]" ? toolSubmitBtn : null) };
  h.log.dispatchEvent({ type: "click", target: toolSubmitBtn });
  await flush();
  assert.equal(chatCalls, 0);
  assert.ok(h.document.activeElement === send || h.document.activeElement === input, "Blocked tool-submit must focus #send or #input");

  // Blocked tool-continue
  h.document.activeElement = h.document.body;
  const toolContBtn = { dataset: { act: "tool-continue", id: a0.id }, closest: () => toolContBtn };
  h.log.dispatchEvent({ type: "click", target: toolContBtn });
  await flush();
  assert.equal(chatCalls, 0);
  assert.ok(h.document.activeElement === send || h.document.activeElement === input, "Blocked tool-continue must focus #send or #input");

  // Blocked tool-continue-all
  h.api.setMsgs([
    { role: "user", content: "hi" },
    {
      role: "assistant",
      content: "",
      tool_calls: [
        { id: "c1", type: "function", function: { name: "f1", arguments: "{}" } },
        { id: "c2", type: "function", function: { name: "f2", arguments: "{}" } },
      ],
    },
  ]);
  h.api.render();
  h.document.activeElement = h.document.body;
  const a1 = h.api.getMsgs()[1];
  h.api.toolDrafts[`${a1.id}:c1`] = "a".repeat(40);
  h.api.toolDrafts[`${a1.id}:c2`] = "b".repeat(40);
  const toolContAllBtn = { dataset: { act: "tool-continue-all", id: a1.id }, closest: () => toolContAllBtn };
  h.log.dispatchEvent({ type: "click", target: toolContAllBtn });
  await flush();
  assert.equal(chatCalls, 0);
  assert.ok(h.document.activeElement === send || h.document.activeElement === input, "Blocked tool-continue-all must focus #send or #input");

  // Part 2: HTTP 401 preserves focus on #f-api-key.
  const h401 = createHarness([{ role: "user", content: "hi" }, { role: "assistant", content: "old" }]);
  h401.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions") || String(url).endsWith("/v1/stats")) {
      return { ok: false, status: 401, text: async () => "unauthorized", json: async () => ({}) };
    }
    return { ok: true, status: 200, json: async () => ({ model: "ds41", n_ctx: 4096, count: 4, context_max: 4096, remaining: 4092 }) };
  });
  const a401 = h401.api.getMsgs()[1];
  const regenBtn = { dataset: { act: "regen", i: "1", id: a401.id }, closest: () => regenBtn };
  h401.log.dispatchEvent({ type: "click", target: regenBtn });
  await flush(8);
  assert.equal(h401.document.activeElement, h401.byId.get("f-api-key"), "401 response must keep focus on #f-api-key");

  // Part 3: Manual focus change during streaming is not overwritten on settlement.
  const hManual = createHarness([{ role: "user", content: "hi" }, { role: "assistant", content: "old" }]);
  let releaseManual = null;
  hManual.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return new Promise((resolve) => {
        releaseManual = () => resolve(makeSseResponse([
          `data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] })}\n\n`,
          `data: [DONE]\n\n`,
        ]));
      });
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "ds41", context_used: 0, context_max: 4096, requests: 0, last: {} }) };
  });
  const aManual = hManual.api.getMsgs()[1];
  const regenManual = { dataset: { act: "regen", i: "1", id: aManual.id }, closest: () => regenManual };
  hManual.log.dispatchEvent({ type: "click", target: regenManual });
  await flush();
  assert.equal(hManual.document.activeElement, hManual.byId.get("send"));
  const toggleSettings = hManual.byId.get("togglesettings");
  toggleSettings.focus();
  assert.equal(hManual.document.activeElement, toggleSettings);
  releaseManual();
  await flush(8);
  assert.equal(hManual.document.activeElement, toggleSettings, "Manual focus change during streaming must be preserved after settlement");
});

test("mid-stream SSE error and stream disconnect set finish=error, enable CONTINUE, and preserve CONTINUE after DISMISS", async () => {
  const h = createHarness([{ role: "user", content: "Write a long answer" }]);
  const sentBodies = [];
  let callCount = 0;

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      callCount++;
      sentBodies.push(JSON.parse(opts.body));
      if (callCount === 1) {
        return makeSseResponse([
          `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Step 1" } }] })}\n\n`,
          `data: ${JSON.stringify({ choices: [{ delta: { content: "Part A " } }] })}\n\n`,
          `data: ${JSON.stringify({ error: { message: "transient backend reset", type: "server_error" } })}\n\n`,
          `data: [DONE]\n\n`,
        ]);
      }
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Part B" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  await h.api.generate();
  const msg = h.api.getMsgs()[1];
  assert.equal(msg.reasoning, "Step 1");
  assert.equal(msg.content, "Part A ");
  assert.equal(msg.error, "transient backend reset");
  assert.equal(msg.meta && msg.meta.finish, "error", "Mid-stream SSE error after partial output must record finish=error");

  const errHtmlStr = h.log.children[1].querySelector(".slot-err").innerHTML;
  assert.ok(errHtmlStr.includes('class="primary" data-act="continue"'), "Banner must promote CONTINUE as primary CTA");
  assert.ok(errHtmlStr.includes('data-act="retry"'), "Banner must include retry action");
  assert.ok(errHtmlStr.includes("RETRY AS BRANCH"), "Banner must label retry as RETRY AS BRANCH");
  assert.ok(errHtmlStr.includes('data-act="dismiss"'), "Banner must include DISMISS");

  const toolsHtmlStr = h.log.children[1].querySelector(".slot-tools").innerHTML;
  assert.ok(toolsHtmlStr.includes('data-act="continue"'), "Toolbar must show CONTINUE on mid-stream error with partial output");

  // Dismiss error banner: partial output stays, banner clears, toolbar CONTINUE stays visible.
  const dismissBtn = { dataset: { act: "dismiss", i: "1", id: msg.id }, disabled: false, closest: () => dismissBtn };
  h.log.dispatchEvent({ type: "click", target: dismissBtn });
  await new Promise((r) => setImmediate(r));
  assert.equal(msg.error, undefined, "DISMISS must clear error");
  assert.equal(msg.content, "Part A ", "DISMISS must preserve partial content");
  assert.equal(msg.reasoning, "Step 1", "DISMISS must preserve partial reasoning");
  assert.equal(msg.meta && msg.meta.finish, "error", "finish=error must remain so toolbar CONTINUE stays enabled");
  assert.equal(h.log.children[1].querySelector(".slot-err").innerHTML, "", "Error banner must be removed after DISMISS");
  assert.ok(h.log.children[1].querySelector(".slot-tools").innerHTML.includes('data-act="continue"'), "CONTINUE must remain in toolbar after DISMISS");

  // Click CONTINUE from toolbar: resumes same node with wo_eos: true and add_generation_prompt: false.
  const contBtn = { dataset: { act: "continue", i: "1", id: msg.id }, disabled: false, closest: () => contBtn };
  h.log.dispatchEvent({ type: "click", target: contBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(sentBodies.length, 2);
  assert.equal(sentBodies[1].chat_template_kwargs.add_generation_prompt, false);
  assert.equal(sentBodies[1].messages[1].wo_eos, true);
  assert.equal(sentBodies[1].messages[1].content, "Part A ");
  assert.equal(sentBodies[1].messages[1].reasoning_content, "Step 1");
  assert.equal(h.api.getMsgs().length, 2, "CONTINUE must resume in place without adding a sibling");
  assert.equal(h.api.getMsgs()[1].id, msg.id);
  assert.equal(h.api.getMsgs()[1].content, "Part A Part B");
  assert.equal(h.api.getMsgs()[1].meta.finish, "stop");

  // Stream read exception after reasoning-only partial output also records finish=error and enables CONTINUE.
  const h2 = createHarness([{ role: "user", content: "Think deeply" }]);
  h2.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      const enc = new TextEncoder();
      let step = 0;
      return {
        ok: true,
        status: 200,
        body: {
          getReader() {
            return {
              async read() {
                step++;
                if (step === 1) {
                  return {
                    done: false,
                    value: enc.encode(`data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Initial thought" } }] })}\n\n`),
                  };
                }
                throw new Error("socket closed mid-stream");
              },
            };
          },
        },
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h2.api.generate();
  const rMsg = h2.api.getMsgs()[1];
  assert.equal(rMsg.reasoning, "Initial thought");
  assert.equal(rMsg.error, "socket closed mid-stream");
  assert.equal(rMsg.meta && rMsg.meta.finish, "error");
  assert.ok(h2.log.children[1].querySelector(".slot-err").innerHTML.includes('data-act="continue"'));
  assert.ok(h2.log.children[1].querySelector(".slot-tools").innerHTML.includes('data-act="continue"'));
});

test("failed continuation restores prevFinish and keeps non-destructive recovery actions", async () => {
  const h = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "Truncated answer", meta: { finish: "length" } },
  ]);

  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return {
        ok: false,
        status: 400,
        text: async () => JSON.stringify({ error: { message: "prompt exceeds context limit", code: "context_length_exceeded" } }),
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  const node = h.api.getMsgs()[3];
  await h.api.generate({ continueNode: node });

  assert.equal(node.content, "Truncated answer", "Failed continuation must preserve prior content");
  assert.equal(node.meta && node.meta.finish, "length", "Failed continuation must restore prevFinish");
  assert.equal(node.errorOverflow, true);
  const errHtmlStr = h.log.children[3].querySelector(".slot-err").innerHTML;
  assert.ok(errHtmlStr.includes('class="primary" data-act="trim-continue"'));
  assert.ok(errHtmlStr.includes("TRIM &amp; CONTINUE"));
  assert.ok(errHtmlStr.includes('data-act="trim-retry"'));
  assert.ok(errHtmlStr.includes("TRIM &amp; RETRY"));
  assert.ok(errHtmlStr.includes('data-act="dismiss"'));
});

test("TRIM & CONTINUE trims oldest turn, preserves partial leaf, and enforces disabled state when no earlier turn exists", async () => {
  const idb = makeMockIndexedDB();
  const h = createHarness([
    { role: "user", content: "Old turn" },
    { role: "assistant", content: "Old reply" },
    { role: "user", content: "Current turn" },
    { role: "assistant", content: "Partial text ", reasoning: "Thought ", error: "prompt exceeds context limit", errorOverflow: true, meta: { finish: "error" } },
  ], { indexedDB: idb.indexedDB });

  const sentBodies = [];
  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBodies.push(JSON.parse(opts.body));
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "continued cleanly" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  const partialNode = h.api.getMsgs()[3];
  const trimContBtn = { dataset: { act: "trim-continue", i: "3", id: partialNode.id }, disabled: false, closest: () => trimContBtn };
  h.log.dispatchEvent({ type: "click", target: trimContBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  assert.equal(sentBodies.length, 1);
  assert.equal(sentBodies[0].chat_template_kwargs.add_generation_prompt, false);
  assert.deepEqual(sentBodies[0].messages.map((m) => m.role), ["user", "assistant"]);
  assert.equal(sentBodies[0].messages[0].content, "Current turn");
  assert.equal(sentBodies[0].messages[1].content, "Partial text ");
  assert.equal(sentBodies[0].messages[1].reasoning_content, "Thought ");
  assert.equal(sentBodies[0].messages[1].wo_eos, true);

  const afterPath = h.api.getMsgs();
  assert.equal(afterPath.length, 2, "Oldest turn must be trimmed");
  assert.equal(afterPath[1].id, partialNode.id, "Active leaf must remain the partial assistant node");
  assert.equal(afterPath[1].content, "Partial text continued cleanly");
  assert.equal(afterPath[1].error, undefined);

  // Single-turn overflow partial error: TRIM & CONTINUE and TRIM & RETRY must stay disabled including after setBusy(false).
  const hSingle = createHarness([
    { role: "user", content: "Only turn" },
    { role: "assistant", content: "Partial", error: "prompt exceeds context limit", errorOverflow: true, meta: { finish: "error" } },
  ], { indexedDB: idb.indexedDB });

  const singlePath = hSingle.api.getMsgs();
  const singleHtml = hSingle.api.errHtml(singlePath[1], 1, singlePath);
  assert.ok(singleHtml.includes('data-act="trim-continue" data-i="1" data-can-trim="false" disabled'));
  assert.ok(singleHtml.includes('data-act="trim-retry" data-i="1" data-can-trim="false" disabled'));

  const errEl = hSingle.document.createElement("div");
  errEl.className = "err";
  const actsEl = hSingle.document.createElement("div");
  actsEl.className = "err-acts";
  const tcBtn = hSingle.document.createElement("button");
  tcBtn.dataset.act = "trim-continue";
  tcBtn.dataset.i = "1";
  tcBtn.dataset.canTrim = "false";
  tcBtn.disabled = true;
  const trBtn = hSingle.document.createElement("button");
  trBtn.dataset.act = "trim-retry";
  trBtn.dataset.i = "1";
  trBtn.dataset.canTrim = "false";
  trBtn.disabled = true;
  actsEl.appendChild(tcBtn);
  actsEl.appendChild(trBtn);
  errEl.appendChild(actsEl);
  hSingle.log.children[1].appendChild(errEl);

  hSingle.api.setBusy(true);
  assert.equal(tcBtn.disabled, true);
  assert.equal(trBtn.disabled, true);
  hSingle.api.setBusy(false);
  assert.equal(tcBtn.disabled, true, "setBusy(false) must keep TRIM & CONTINUE disabled when data-can-trim is false");
  assert.equal(trBtn.disabled, true, "setBusy(false) must keep TRIM & RETRY disabled when data-can-trim is false");

  // Programmatic trim-continue click on single-turn chat must abort without mutating tree.
  const beforeIds = hSingle.api.getMsgs().map((m) => m.id);
  const fakeTcBtn = { dataset: { act: "trim-continue", i: "1", id: singlePath[1].id }, disabled: false, closest: () => fakeTcBtn };
  hSingle.log.dispatchEvent({ type: "click", target: fakeTcBtn });
  assert.deepEqual(hSingle.api.getMsgs().map((m) => m.id), beforeIds, "trim-continue must abort when no earlier user turn exists");
});

test("RETRY AS BRANCH and TRIM & RETRY preserve partial output as sibling branch while empty nodes still delete", async () => {
  const idb = makeMockIndexedDB();
  const sentBodies = [];
  const h = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "Valuable partial output", error: "connection reset", meta: { finish: "error" } },
  ], { indexedDB: idb.indexedDB });

  h.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBodies.push(JSON.parse(opts.body));
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Fresh sibling reply" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  const partialId = h.api.getMsgs()[3].id;
  const parentId = h.api.getMsgs()[2].id;
  const retryBtn = { dataset: { act: "retry", i: "3", id: partialId }, disabled: false, closest: () => retryBtn };
  h.log.dispatchEvent({ type: "click", target: retryBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const tree = h.api.getTree();
  assert.ok(tree.nodes[partialId], "Partial assistant node must NOT be deleted on retry");
  assert.equal(tree.nodes[partialId].content, "Valuable partial output");
  assert.equal(tree.nodes[parentId].children.length, 2, "Parent must have partial branch + fresh sibling");
  assert.equal(tree.nodes[parentId].children[0], partialId);
  const newSibId = tree.nodes[parentId].children[1];
  assert.equal(tree.nodes[newSibId].content, "Fresh sibling reply");
  assert.ok(h.log.children[3].querySelector(".slot-tools").innerHTML.includes("2 / 2"), "Branch switcher must show 2 / 2");

  // TRIM & RETRY on a partial overflow node trims oldest turn AND preserves the partial node as branch 1 / 2.
  const h2 = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "Partial before overflow", error: "prompt exceeds context limit", errorOverflow: true, meta: { finish: "error" } },
  ], { indexedDB: idb.indexedDB });
  h2.setFetch(async (url, opts) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      sentBodies.push(JSON.parse(opts.body));
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Trimmed fresh branch" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  const partialId2 = h2.api.getMsgs()[3].id;
  const u2Id = h2.api.getMsgs()[2].id;
  const trimRetryBtn = { dataset: { act: "trim-retry", i: "3", id: partialId2 }, disabled: false, closest: () => trimRetryBtn };
  h2.log.dispatchEvent({ type: "click", target: trimRetryBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const tree2 = h2.api.getTree();
  assert.deepEqual(Array.from(tree2.rootIds), [u2Id], "Oldest turn must be trimmed");
  assert.ok(tree2.nodes[partialId2], "Partial node must be preserved as sibling branch on trim-retry");
  assert.equal(tree2.nodes[u2Id].children.length, 2);
  assert.equal(tree2.nodes[u2Id].children[0], partialId2);
  assert.equal(h2.api.getMsgs()[1].content, "Trimmed fresh branch");

  // Empty failed node still shows RETRY / TRIM OLDEST and deletes the empty stub cleanly.
  const hEmpty = createHarness([
    { role: "user", content: "Hello" },
    { role: "assistant", content: "", error: "network error" },
  ], { indexedDB: idb.indexedDB });
  const emptyErrHtml = hEmpty.log.children[1].querySelector(".slot-err").innerHTML;
  assert.ok(emptyErrHtml.includes(">RETRY<"));
  assert.equal(emptyErrHtml.includes("CONTINUE"), false);
  assert.equal(emptyErrHtml.includes("RETRY AS BRANCH"), false);
  const emptyId = hEmpty.api.getMsgs()[1].id;
  const uEmptyId = hEmpty.api.getMsgs()[0].id;
  hEmpty.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Clean retry" }, finish_reason: "stop" }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  const emptyRetryBtn = { dataset: { act: "retry", i: "1", id: emptyId }, disabled: false, closest: () => emptyRetryBtn };
  hEmpty.log.dispatchEvent({ type: "click", target: emptyRetryBtn });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(hEmpty.api.getTree().nodes[emptyId], undefined, "Empty failed node must still be deleted on retry");
  assert.equal(hEmpty.api.getTree().nodes[uEmptyId].children.length, 1, "Empty retry must not leave an empty branch");
});

test("non-final partial nodes and tool_calls nodes omit CONTINUE and show RETRY AS BRANCH / TRIM & RETRY", () => {
  // Non-final partial node (non-overflow & overflow)
  const hNonFinal = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Turn 2" },
    { role: "assistant", content: "Partial mid-chat", error: "transient error", meta: { finish: "error" } },
    { role: "user", content: "Turn 3" },
    { role: "assistant", content: "Reply 3" },
  ]);
  const nfPath = hNonFinal.api.getMsgs();
  const nfErr = hNonFinal.api.errHtml(nfPath[3], 3, nfPath);
  assert.equal(nfErr.includes('data-act="continue"'), false, "Non-final node must not show CONTINUE");
  assert.ok(nfErr.includes('class="primary" data-act="retry"'), "Non-final non-overflow must promote RETRY AS BRANCH");
  assert.ok(nfErr.includes("RETRY AS BRANCH"));
  assert.equal(hNonFinal.log.children[3].querySelector(".slot-tools").innerHTML.includes('data-act="continue"'), false);

  nfPath[3].errorOverflow = true;
  const nfOverflowErr = hNonFinal.api.errHtml(nfPath[3], 3, nfPath);
  assert.equal(nfOverflowErr.includes('data-act="trim-continue"'), false, "Non-final overflow node must not show TRIM & CONTINUE");
  assert.ok(nfOverflowErr.includes('class="primary" data-act="trim-retry"'));
  assert.ok(nfOverflowErr.includes("TRIM &amp; RETRY"));
  assert.ok(nfOverflowErr.includes("RETRY AS BRANCH"));

  // Latest node with partial tool_calls (non-overflow & overflow)
  const hTools = createHarness([
    { role: "user", content: "Turn 1" },
    { role: "assistant", content: "Reply 1" },
    { role: "user", content: "Call tool" },
    {
      role: "assistant",
      content: "Calling tool",
      tool_calls: [{ id: "call_1", type: "function", function: { name: "lookup", arguments: '{"q":"a"}' } }],
      error: "tool stream interrupted",
      meta: { finish: "error" },
    },
  ]);
  const tcPath = hTools.api.getMsgs();
  const tcErr = hTools.api.errHtml(tcPath[3], 3, tcPath);
  assert.equal(tcErr.includes('data-act="continue"'), false, "Node with tool_calls must not show CONTINUE");
  assert.ok(tcErr.includes('class="primary" data-act="retry"'));
  assert.ok(tcErr.includes("RETRY AS BRANCH"));
  assert.equal(hTools.log.children[3].querySelector(".slot-tools").innerHTML.includes('data-act="continue"'), false, "Toolbar must not show CONTINUE when tool_calls exist");

  tcPath[3].errorOverflow = true;
  const tcOverflowErr = hTools.api.errHtml(tcPath[3], 3, tcPath);
  assert.equal(tcOverflowErr.includes('data-act="trim-continue"'), false, "Overflow node with tool_calls must not show TRIM & CONTINUE");
  assert.ok(tcOverflowErr.includes('class="primary" data-act="trim-retry"'));
  assert.ok(tcOverflowErr.includes("TRIM &amp; RETRY"));
  assert.ok(tcOverflowErr.includes("RETRY AS BRANCH"));
});
test("SSE generate() flushes split UTF-8 bytes, normalizes CRLF, and drains a trailing frame lacking a closing blank line", async () => {
  const h = createHarness([{ role: "user", content: "Say hello" }]);
  const enc = new TextEncoder();
  const frame1 = enc.encode(
    `data: ${JSON.stringify({ choices: [{ delta: { content: "Hi 🚀" } }] })}\r\n\r\n`
  );
  // Split the 4-byte UTF-8 emoji sequence across two binary chunks, and omit the trailing \n\n on the final frame.
  const emojiOffset = frame1.indexOf(0xf0);
  assert.ok(emojiOffset > 0, "Expected 4-byte UTF-8 emoji bytes in encoded frame");
  const partA = frame1.slice(0, emojiOffset + 2);
  const partB = frame1.slice(emojiOffset + 2);
  const tailNoBlankLine = enc.encode(
    `data: ${JSON.stringify({ choices: [{ delta: { content: " done" }, finish_reason: "stop" }] })}`
  );
  const rawChunks = [partA, partB, tailNoBlankLine];

  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      let i = 0;
      return {
        ok: true,
        body: {
          getReader() {
            return {
              async read() {
                if (i >= rawChunks.length) return { value: undefined, done: true };
                return { value: rawChunks[i++], done: false };
              },
            };
          },
        },
      };
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  await h.api.generate();
  const msg = h.api.getMsgs()[1];
  assert.equal(msg.content, "Hi 🚀 done");
  assert.equal(msg.meta?.finish, "stop");
  assert.equal(msg.error, undefined);
  assert.equal(h.log.children[1].querySelector(".slot-err").innerHTML, "");
});

test("SSE premature EOF with no output sets a.error and renders RETRY without CONTINUE", async () => {
  const h = createHarness([{ role: "user", content: "Hello" }]);
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { role: "assistant", content: "" } }] })}\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  await h.api.generate();
  const msg = h.api.getMsgs()[1];
  assert.equal(msg.content, "");
  assert.ok(typeof msg.error === "string" && msg.error.length > 0, "Premature empty EOF must set a.error");
  assert.equal(msg.meta?.finish, undefined);
  const errHtmlStr = h.log.children[1].querySelector(".slot-err").innerHTML;
  assert.ok(errHtmlStr.includes('role="alert"'), "Error banner must render");
  assert.ok(errHtmlStr.includes('data-act="retry"'), "Error banner must expose RETRY");
  const toolsHtmlStr = h.log.children[1].querySelector(".slot-tools").innerHTML;
  assert.equal(toolsHtmlStr.includes('data-act="continue"'), false, "Empty failed turn must not expose CONTINUE");
});

test("SSE premature EOF with partial output preserves text, sets finish=interrupted, and exposes RETRY and CONTINUE", async () => {
  const h = createHarness([{ role: "user", content: "Write a story" }]);
  h.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { role: "assistant", content: "" } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Once upon a " } }] })}\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });

  await h.api.generate();
  const msg = h.api.getMsgs()[1];
  assert.equal(msg.content, "Once upon a ");
  assert.equal(msg.meta?.finish, "interrupted");
  assert.ok(typeof msg.error === "string" && msg.error.length > 0, "Premature partial EOF must set a.error");
  const metaHtmlStr = h.log.children[1].querySelector(".slot-meta").innerHTML;
  assert.ok(metaHtmlStr.includes("FINISH <b>INTERRUPTED</b>"), "Meta bar must show FINISH INTERRUPTED badge");
  const errHtmlStr = h.log.children[1].querySelector(".slot-err").innerHTML;
  assert.ok(errHtmlStr.includes('data-act="retry"'), "Error banner must expose RETRY");
  const toolsHtmlStr = h.log.children[1].querySelector(".slot-tools").innerHTML;
  assert.ok(toolsHtmlStr.includes('data-act="continue"'), "Interrupted partial turn must expose CONTINUE");
});

test("SSE [DONE]-only empty stream surfaces an error alert while minimal [DONE] streams with output succeed and continueNode preserves prevFinish", async () => {
  // 1) [DONE]-only empty stream (no output, no finish_reason) -> error alert with RETRY
  const h1 = createHarness([{ role: "user", content: "Ping" }]);
  h1.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([`data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h1.api.generate();
  const emptyDoneMsg = h1.api.getMsgs()[1];
  assert.ok(typeof emptyDoneMsg.error === "string" && emptyDoneMsg.error.length > 0, "[DONE]-only stream must set a.error");
  assert.ok(h1.log.children[1].querySelector(".slot-err").innerHTML.includes('data-act="retry"'));

  // 2) Minimal OpenAI-compatible stream: content delta + [DONE] without finish_reason -> succeeds cleanly
  const h2 = createHarness([{ role: "user", content: "Ping" }]);
  h2.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Pong" } }] })}\n\n`,
        `data: [DONE]\n\n`,
      ]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  await h2.api.generate();
  const okDoneMsg = h2.api.getMsgs()[1];
  assert.equal(okDoneMsg.content, "Pong");
  assert.equal(okDoneMsg.error, undefined);
  assert.equal(h2.log.children[1].querySelector(".slot-err").innerHTML, "");

  // 3) Failed continuation on premature empty EOF preserves prior finish state
  const h3 = createHarness([
    { role: "user", content: "Long answer" },
    { role: "assistant", content: "Part 1", meta: { finish: "length" } },
  ]);
  h3.setFetch(async (url) => {
    if (String(url).endsWith("/v1/chat/completions")) {
      return makeSseResponse([`data: [DONE]\n\n`]);
    }
    return { ok: true, json: async () => ({ phase: "idle", model: "m", context_used: 0, context_max: 4096, requests: 1, last: {} }) };
  });
  const contNode = h3.api.getMsgs()[1];
  await h3.api.generate({ continueNode: contNode });
  assert.equal(contNode.content, "Part 1");
  assert.equal(contNode.meta?.finish, "length");
  assert.ok(typeof contNode.error === "string" && contNode.error.length > 0);
});

test("mobile .skip-link closes showsettings-mobile and focuses #input while respecting #zoom-modal and desktop layout", () => {
  // Mobile: opening Settings hides .chat; activating .skip-link closes Settings and focuses #input.
  const m = createHarness([{ role: "user", content: "Hello" }], { mobile: true });
  const mMain = m.byId.get("main");
  const mToggle = m.byId.get("togglesettings");
  const mInput = m.byId.get("input");
  const mZoom = m.byId.get("zoom-modal");
  const mZoomClose = m.byId.get("zoom-close");
  const mSkip = m.document.querySelector(".skip-link");

  mToggle.click();
  assert.equal(mMain.classList.contains("showsettings-mobile"), true);
  assert.equal(mToggle.getAttribute("aria-expanded"), "true");

  // Guard: while #zoom-modal is open via showModal(), .skip-link must not close Settings or steal focus.
  mZoom.showModal();
  mZoomClose.focus();
  let preventedModal = false;
  mSkip.dispatchEvent({ type: "click", preventDefault() { preventedModal = true; } });
  assert.equal(preventedModal, true);
  assert.equal(mMain.classList.contains("showsettings-mobile"), true);
  assert.equal(m.document.activeElement, mZoomClose);
  mZoom.close();

  // Guard: while #zoom-modal is open via fallback open attribute, .skip-link must still not steal focus.
  mZoom.setAttribute("open", "");
  mZoomClose.focus();
  mSkip.click();
  assert.equal(mMain.classList.contains("showsettings-mobile"), true);
  assert.equal(m.document.activeElement, mZoomClose);
  mZoom.removeAttribute("open");

  // Normal mobile activation closes Settings drawer and focuses #input.
  let prevented = false;
  mSkip.dispatchEvent({ type: "click", preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(mMain.classList.contains("showsettings-mobile"), false);
  assert.equal(mToggle.getAttribute("aria-expanded"), "false");
  assert.equal(m.document.activeElement, mInput);

  // Desktop: activating .skip-link focuses #input without closing the desktop sidebar.
  const d = createHarness([{ role: "user", content: "Hello" }], { mobile: false });
  const dMain = d.byId.get("main");
  const dToggle = d.byId.get("togglesettings");
  const dInput = d.byId.get("input");
  const dSkip = d.document.querySelector(".skip-link");
  assert.equal(dMain.classList.contains("nosettings"), false);
  assert.equal(dToggle.getAttribute("aria-expanded"), "true");
  dSkip.click();
  assert.equal(dMain.classList.contains("nosettings"), false);
  assert.equal(dToggle.getAttribute("aria-expanded"), "true");
  assert.equal(d.document.activeElement, dInput);
});

test("Alt+Shift+N works while #input is focused and is blocked while #zoom-modal is open or during IME composition", () => {
  const h = createHarness([{ role: "user", content: "Hello" }]);
  const newchat = h.byId.get("newchat");
  const zoomModal = h.byId.get("zoom-modal");
  const input = h.byId.get("input");

  const pressAltShiftN = (extra = {}) => {
    let prevented = false;
    h.document.dispatchEvent({
      type: "keydown",
      altKey: true,
      shiftKey: true,
      ctrlKey: false,
      metaKey: false,
      key: "N",
      code: "KeyN",
      preventDefault() { prevented = true; },
      ...extra,
    });
    return prevented;
  };

  // 1. Blocked while #zoom-modal is open via showModal().
  h.document.body.focus();
  zoomModal.showModal();
  assert.equal(pressAltShiftN(), false);
  assert.equal(newchat.dataset.confirm, undefined);
  zoomModal.close();

  // 2. Blocked while #zoom-modal is open via fallback open attribute or .show class.
  zoomModal.setAttribute("open", "");
  assert.equal(pressAltShiftN(), false);
  assert.equal(newchat.dataset.confirm, undefined);
  zoomModal.removeAttribute("open");

  zoomModal.classList.add("show");
  assert.equal(pressAltShiftN(), false);
  assert.equal(newchat.dataset.confirm, undefined);
  zoomModal.classList.remove("show");

  // 3. Blocked during IME composition.
  h.document.body.focus();
  assert.equal(pressAltShiftN({ isComposing: true }), false);
  assert.equal(newchat.dataset.confirm, undefined);

  // 4. Works normally while #input is focused (#input is focused by default and while chatting).
  input.focus();
  assert.equal(h.document.activeElement, input);
  assert.equal(pressAltShiftN({ target: input }), true);
  assert.equal(newchat.dataset.confirm, "true");
  assert.equal(h.api.getMsgs().length, 1);

  // Second press clears, still from #input focus.
  assert.equal(h.document.activeElement, input);
  assert.equal(pressAltShiftN(), true);
  assert.equal(h.api.getMsgs().length, 0);
});
