"use strict";
/* Aether Web Console - Hadrian Labs SPA Controller */

(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = v => typeof v === "number" && Number.isFinite(v);
  const gib = b => num(b) ? (b / (1024 ** 3)).toFixed(1) : "--";
  const fmtInt = n => num(n) ? Math.round(n).toLocaleString("en-US") : "0";
  const fmtTime = ts => {
    if (!num(ts)) return "--";
    const d = new Date(ts * 1000);
    return d.toTimeString().slice(0, 8);
  };
  const fmtRelTime = ts => {
    if (!num(ts)) return "";
    const diff = Math.max(0, Math.floor((Date.now() - ts) / 1000));
    if (diff < 60) return "now";
    if (diff < 3600) return `${Math.floor(diff / 60)}m`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h`;
    return `${Math.floor(diff / 86400)}d`;
  };
  const shSingle = s => "'" + String(s ?? "").replace(/'/g, "'\\''") + "'";
  const psSingle = s => "'" + String(s ?? "").replace(/'/g, "''") + "'";

  async function copyText(text) {
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch {}
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch {
      return false;
    }
  }

  function flashButton(btn, label, ms = 1300) {
    if (!btn) return;
    const prev = btn.dataset.origLabel || btn.textContent;
    btn.dataset.origLabel = prev;
    btn.textContent = label;
    btn.classList.add("copied");
    clearTimeout(Number(btn.dataset.flashTimer || 0));
    btn.dataset.flashTimer = String(setTimeout(() => {
      btn.textContent = prev;
      btn.classList.remove("copied");
    }, ms));
  }

  let toastTimer = 0;
  function showToast(msg, kind = "info", ms = 3800) {
    const el = $("#ae-toast");
    if (!el || !msg) return;
    el.textContent = msg;
    el.className = `ae-toast mono${kind === "err" ? " err" : kind === "ok" ? " ok" : ""}`;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, ms);
  }

  function parseErrText(raw, status) {
    try {
      const j = JSON.parse(raw);
      const m = j?.error?.message || j?.reason || j?.message;
      if (m) return String(m);
    } catch {}
    return raw ? `HTTP ${status}: ${raw.slice(0, 200)}` : `HTTP ${status}`;
  }

  /* ---- Persistent local state ---- */
  const KEY_API = "aether.api_key";
  const KEY_BENCH = "aether.last_bench";
  const KEY_CHATS = "aether.chats.v1";
  const KEY_TUNE = "aether.chat_tune.v1";
  const KEY_EFFORT = "aether.chat_effort";
  const MAX_SAVED_CHATS = 40;
  const MAX_ATTACH_IMAGES = 6;
  const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
  const MAX_TEXT_FILE_BYTES = 256 * 1024;

  const storeGet = k => { try { return localStorage.getItem(k); } catch { return null; } };
  const storeSet = (k, v) => { try { localStorage.setItem(k, v); return true; } catch { return false; } };

  let apiKey = storeGet(KEY_API) || "";
  let currentView = /(^|\/)api-monitor\/?$/.test(location.pathname) ? "requests" : "console";
  let userPickedView = currentView === "requests";
  let autoSwitchedIdle = false;
  let lastState = null;
  let lastLogs = [];
  let lastLogId = 0;
  let logInstanceId = null;
  let logFilter = "all";
  let logAutoScroll = true;
  let docsAvailable = false;
  let activeModalClose = null;

  // Render-key caches to avoid 1Hz SSE DOM thrashing
  let lastBannerKey = "";
  let lastPopModelKey = "";
  let lastPopConnectKey = "";
  let lastLibLiveKey = "";
  let sleepInFlight = false;

  // Library state (#1, #2, #3)
  let libData = null;
  let libLoading = false;
  let libPickerOpen = false;
  let libLoadPendingPath = null;
  let libDraftOpts = {};
  let libEstimateTimers = {};
  let dirtyOptsPaths = new Set();
  let libNotice = null;

  // Connect popover state (#9)
  const isWinPlatform = /Win/i.test(navigator.userAgentData?.platform || navigator.platform || navigator.userAgent || "");
  let connectTab = "claude";
  let connectShell = isWinPlatform ? "ps" : "bash";

  // Chat state (#4, #5, #6, #7)
  let chatSessions = [];
  let activeChatId = null;
  let chatMsgs = [];
  let chatStreaming = false;
  let chatAbort = null;
  let streamGen = 0;
  let chatDocsOn = false;
  let chatSidebarOpen = window.innerWidth > 980;
  let pendingAttachments = [];
  let editingBackup = null;    // { idx, msgs, draft, attachments }
  let pendingDeleteChatId = null;
  let pendingDeleteTimer = 0;
  let chatTune = {
    preset: "default",
    temperature: "",
    top_p: "",
    max_tokens: "",
    system_prompt: "",
  };

  // Requests monitor state
  let monList = [];
  let monFilter = "all";
  let monSelectedId = null;
  let monSelectedDetail = null;
  let monDetailTab = "output";
  let monTimer = 0;

  // Bench state
  let lastBench = null;
  try { lastBench = JSON.parse(storeGet(KEY_BENCH) || "null"); } catch {}

  function authHeaders(extra = {}) {
    const h = { ...extra };
    if (apiKey) h.Authorization = `Bearer ${apiKey}`;
    return h;
  }

  async function apiPostJson(url, body = {}) {
    try {
      const r = await fetch(url, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(body),
      });
      let data = {};
      try { data = await r.json(); } catch {}
      return { ok: r.ok, status: r.status, data };
    } catch (e) {
      return { ok: false, status: 0, data: { error: { message: e.message || "Network error" } } };
    }
  }

  function showLock(msg = "") {
    const el = $("#ae-lock");
    const wasHidden = el.hidden;
    el.hidden = false;
    if (wasHidden) {
      $("#lock-err").textContent = msg;
      $("#lock-input").focus();
    } else if (msg && !$("#lock-err").textContent) {
      $("#lock-err").textContent = msg;
    }
  }
  function hideLock() {
    $("#ae-lock").hidden = true;
    $("#lock-err").textContent = "";
  }

  /* ---- Strict Allowlist Markdown Renderer -> Live DocumentFragment (Zero mXSS / Zero Spoofing) ---- */
  const MD_ALLOWED_TAGS = new Set([
    "P", "BR", "HR", "H1", "H2", "H3", "H4", "H5", "H6",
    "UL", "OL", "LI", "BLOCKQUOTE", "PRE", "CODE",
    "STRONG", "B", "EM", "I", "DEL", "S", "U", "SUB", "SUP",
    "A", "TABLE", "THEAD", "TBODY", "TR", "TH", "TD",
    "SPAN", "DIV", "IMG", "DETAILS", "SUMMARY", "DL", "DT", "DD", "KBD", "MARK", "ABBR",
  ]);
  const MD_DROP_SUBTREE = new Set([
    "SCRIPT", "STYLE", "IFRAME", "OBJECT", "EMBED", "SVG", "MATH",
    "NOSCRIPT", "TEMPLATE", "NOEMBED", "NOFRAMES", "XMP", "PLAINTEXT", "TITLE", "HEAD", "FORM",
  ]);
  const SAFE_IMG_DATA_RE = /^data:image\/(png|jpeg|gif|webp);base64,[A-Za-z0-9+/=\s]+$/i;
  const SAFE_HREF_RE = /^(https?:\/\/|mailto:)/i;
  const SAFE_CODE_CLS_RE = /^language-[a-z0-9_+#.-]+$/i;

  let markedParser = null;
  function getMarkedParser() {
    if (markedParser) return markedParser;
    if (typeof marked === "undefined" || !marked || typeof marked.parse !== "function") return null;
    try {
      const renderer = new marked.Renderer();
      renderer.html = tok => esc(typeof tok === "string" ? tok : (tok && (tok.raw || tok.text)) || "");
      markedParser = txt => marked.parse(txt || "", { breaks: true, gfm: true, renderer });
    } catch {
      markedParser = txt => marked.parse(txt || "", { breaks: true, gfm: true });
    }
    return markedParser;
  }

  function renderMdToFragment(txt) {
    const parser = getMarkedParser();
    if (!parser) {
      const frag = document.createDocumentFragment();
      const p = document.createElement("p");
      const lines = String(txt || "").split("\n");
      lines.forEach((line, i) => {
        if (i > 0) p.appendChild(document.createElement("br"));
        p.appendChild(document.createTextNode(line));
      });
      frag.appendChild(p);
      return frag;
    }

    const rawHtml = parser(txt || "");
    const doc = new DOMParser().parseFromString(rawHtml, "text/html");
    const out = document.createDocumentFragment();

    function cloneSafe(srcNode, dstParent) {
      for (const ch of Array.from(srcNode.childNodes)) {
        if (ch.nodeType === Node.TEXT_NODE) {
          dstParent.appendChild(document.createTextNode(ch.nodeValue || ""));
          continue;
        }
        if (ch.nodeType !== Node.ELEMENT_NODE) continue;
        const tag = ch.tagName.toUpperCase();
        if (MD_DROP_SUBTREE.has(tag)) continue;
        if (!MD_ALLOWED_TAGS.has(tag)) {
          cloneSafe(ch, dstParent);
          continue;
        }
        const el = document.createElement(tag.toLowerCase());
        if (tag === "A") {
          const href = (ch.getAttribute("href") || "").trim();
          if (SAFE_HREF_RE.test(href)) {
            el.setAttribute("href", href);
            el.setAttribute("target", "_blank");
            el.setAttribute("rel", "noopener noreferrer");
          }
          const title = ch.getAttribute("title");
          if (title) el.setAttribute("title", title.slice(0, 200));
        } else if (tag === "IMG") {
          const src = (ch.getAttribute("src") || "").trim();
          if (!SAFE_IMG_DATA_RE.test(src)) continue; // block external beacons & svg+xml
          el.setAttribute("src", src);
          const alt = ch.getAttribute("alt");
          if (alt) el.setAttribute("alt", alt.slice(0, 200));
        } else if (tag === "CODE") {
          const cls = (ch.getAttribute("class") || "").trim().split(/\s+/).find(c => SAFE_CODE_CLS_RE.test(c));
          if (cls) el.className = cls;
        } else if (tag === "TH" || tag === "TD") {
          const align = (ch.getAttribute("align") || "").toLowerCase();
          if (["left", "center", "right"].includes(align)) el.setAttribute("align", align);
        } else if (tag === "DETAILS") {
          if (ch.hasAttribute("open")) el.open = true;
        }
        cloneSafe(ch, el);
        dstParent.appendChild(el);
      }
    }

    cloneSafe(doc.body, out);
    return out;
  }

  function renderMdInto(el, txt) {
    if (!el) return;
    el.textContent = "";
    el.appendChild(renderMdToFragment(txt));
    enhanceCodeBlocks(el);
  }

  function enhanceCodeBlocks(root) {
    if (!root) return;
    $$("pre", root).forEach(pre => {
      if (pre.parentElement && pre.parentElement.classList.contains("code-wrap")) return;
      const code = $("code", pre);
      const cls = (code && code.className) || "";
      const m = cls.match(/language-([a-z0-9_+#.-]+)/i);
      const lang = m ? m[1] : "code";

      const wrap = document.createElement("div");
      wrap.className = "code-wrap";
      const bar = document.createElement("div");
      bar.className = "code-bar";

      const lbl = document.createElement("span");
      lbl.textContent = lang;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "code-copy-btn";
      btn.textContent = "Copy";
      btn.addEventListener("click", async () => {
        const txt = (code ? code.textContent : pre.textContent) || "";
        const ok = await copyText(txt);
        flashButton(btn, ok ? "Copied" : "Failed");
      });

      bar.appendChild(lbl);
      bar.appendChild(btn);
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(bar);
      wrap.appendChild(pre);
    });
  }

  /* ---- Navigation ---- */
  function closeAllPopovers() {
    for (const [popId, btnId] of [["#pop-model", "#btn-model"], ["#pop-connect", "#btn-copy-addr"], ["#pop-tune", "#btn-chat-tune"]]) {
      const p = $(popId);
      if (p) p.hidden = true;
      const b = $(btnId);
      if (b) b.setAttribute("aria-expanded", "false");
    }
    lastPopModelKey = "";
    lastPopConnectKey = "";
  }

  function setView(view, push = true) {
    if (!["console", "models", "chat", "requests", "hardware"].includes(view)) view = "console";
    currentView = view;
    closeAllPopovers();
    $$(".nav-tab").forEach(b => b.setAttribute("aria-selected", String(b.dataset.view === view)));
    $$(".ae-view").forEach(s => { s.hidden = s.id !== `view-${view}`; });
    if (push) {
      const targetPath = view === "requests" ? "api-monitor" : "./";
      try { history.replaceState(null, "", targetPath); } catch {}
    }
    if (view === "console" && lastState) renderConsole(lastState);
    if (view === "models") refreshLibrary();
    if (view === "hardware" && lastState) renderHardware(lastState);
    if (view === "chat") {
      renderChatSidebar();
      renderChat();
      renderAttachmentChips();
      updateVisionWarning();
      updateChatStatusBanner();
      updateTokenEstimate();
      setTimeout(() => $("#chat-input")?.focus(), 20);
    }
    if (view === "requests") {
      refreshMonitor();
      clearInterval(monTimer);
      monTimer = setInterval(() => { if (currentView === "requests") refreshMonitor(); }, 2000);
    } else {
      clearInterval(monTimer);
    }
  }

  /* ---- SSE Stream Reader (supports Bearer Authorization + pauses cleanly on 401) ---- */
  function openSSE(urlOrFn, onEvent, onStatus) {
    let stopped = false;
    let ctrl = null;
    async function loop() {
      while (!stopped) {
        ctrl = new AbortController();
        try {
          const url = typeof urlOrFn === "function" ? urlOrFn() : urlOrFn;
          const r = await fetch(url, { headers: authHeaders({ Accept: "text/event-stream" }), signal: ctrl.signal });
          if (r.status === 401) {
            onStatus("locked");
            showLock("API key required.");
            // Stop polling while locked so focus and error text on the lock screen are never disrupted
            return;
          }
          if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
          onStatus("live");
          const reader = r.body.getReader();
          const dec = new TextDecoder();
          let buf = "", evName = "message", dataLines = [];
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buf += dec.decode(value, { stream: true });
            let nl;
            while ((nl = buf.indexOf("\n")) >= 0) {
              const line = buf.slice(0, nl).replace(/\r$/, "");
              buf = buf.slice(nl + 1);
              if (line === "") {
                if (dataLines.length) {
                  try { onEvent(evName, JSON.parse(dataLines.join("\n"))); } catch {}
                }
                evName = "message";
                dataLines = [];
              } else if (line.startsWith("event:")) {
                evName = line.slice(6).trim();
              } else if (line.startsWith("data:")) {
                dataLines.push(line.slice(5).trimStart());
              }
            }
          }
        } catch {
          if (stopped) break;
          onStatus("offline");
        }
        await new Promise(res => setTimeout(res, 1800));
      }
    }
    loop();
    return { stop() { stopped = true; ctrl?.abort(); } };
  }

  /* ---- Render Topbar, Banners & Model Popover (#8 + Async Failure Visibility) ---- */
  function renderTopbar(d) {
    const eng = d.engine || {};
    const live = d.live || {};
    const models = Array.isArray(d.models) ? d.models : [];
    const active = models.find(m => m.id === eng.model) || models[0];
    const failed = models.find(m => m.status && m.status.value === "failed");
    const name = eng.model || (active && active.id) || "No model loaded";
    $("#model-name").textContent = name;
    $("#chat-model-label").textContent = name;

    const tags = [eng.quant, eng.kv ? `${eng.kv.toUpperCase()} KV` : "", eng.max_context ? AetherViz.fmtK(eng.max_context) : ""].filter(Boolean);
    $("#model-meta").textContent = tags.join(" · ");

    const dot = $("#model-dot");
    const isAsleep = Boolean(eng.asleep) || live.state === "asleep";
    const isLoading = Boolean(live.load) || live.state === "loading" || Boolean(d.swap) || (active && active.status?.value === "loading");
    if (isLoading || (eng.model_path && libLoadPendingPath && eng.model_path.toLowerCase() === libLoadPendingPath.toLowerCase()) || failed) {
      libLoadPendingPath = null;
    }
    const st = live.state === "generating" || live.state === "reading" ? "busy"
             : isLoading ? "loading"
             : isAsleep ? "asleep"
             : failed && (!eng.model || live.state === "unloaded") ? "error"
             : eng.model && live.state !== "unloaded" ? "ready" : "idle";
    dot.dataset.state = st;

    // Auto-open Models view once if server booted in idle zero-CLI mode
    if (!autoSwitchedIdle && !userPickedView && !eng.model && !models.length && d.startup && d.startup.state === "ready") {
      autoSwitchedIdle = true;
      setView("models", false);
    }

    // Console Banner: loading progress, swap, async load failure, asleep state, or idle callout
    const banner = $("#load-banner");
    const loadDot = $("#load-dot");
    const loadTitle = $("#load-title");
    const loadPct = $("#load-pct");
    const loadBarWrap = $("#load-bar-wrap");
    const loadActions = $("#load-actions");

    let bMode = "none";
    let bKey = "none";
    if (live.load && live.load.percent != null) {
      bMode = "progress";
      bKey = `progress:${live.load.stage || ""}`;
    } else if (d.swap) {
      bMode = "swap";
      bKey = `swap:${d.swap.from || ""}:${d.swap.to || ""}:${d.swap.phase || ""}`;
    } else if (failed && (live.state === "unloaded" || !eng.model)) {
      bMode = "failed";
      bKey = `failed:${failed.id}:${failed.status.error || ""}`;
    } else if (isAsleep) {
      bMode = "asleep";
      bKey = `asleep:${name}:${sleepInFlight}`;
    } else if (!eng.model && !models.length && d.startup && d.startup.state === "ready") {
      bMode = "idle";
      bKey = "idle";
    }

    if (bMode === "progress") {
      banner.hidden = false;
      banner.classList.remove("info", "asleep", "err");
      loadDot.dataset.state = "loading";
      loadTitle.textContent = live.load.stage || "Loading model weights...";
      loadPct.textContent = `${Math.round(live.load.percent)}%`;
      loadBarWrap.hidden = false;
      $("#load-fill").style.width = `${Math.min(100, Math.max(0, live.load.percent))}%`;
      if (lastBannerKey !== bKey) loadActions.innerHTML = "";
    } else if (bMode === "swap") {
      banner.hidden = false;
      banner.classList.remove("info", "asleep", "err");
      loadDot.dataset.state = "loading";
      loadTitle.textContent = d.swap.from ? `Swapping ${d.swap.from} -> ${d.swap.to} (${d.swap.phase})...` : `Loading ${d.swap.to}...`;
      loadPct.textContent = `${d.swap.elapsed_s || 0}s`;
      loadBarWrap.hidden = true;
      if (lastBannerKey !== bKey) loadActions.innerHTML = "";
    } else if (bMode !== lastBannerKey) {
      banner.classList.remove("info", "asleep", "err");
      if (bMode === "failed") {
        banner.hidden = false;
        banner.classList.add("err");
        loadDot.dataset.state = "error";
        loadTitle.textContent = `${failed.id} failed to load: ${failed.status.error || "check live logs"}`;
        loadPct.textContent = "";
        loadBarWrap.hidden = true;
        loadActions.innerHTML = `<button type="button" class="mini-btn" id="btn-banner-logs">View Logs</button>
          <button type="button" class="mini-btn" id="btn-banner-models">Back to Models</button>`;
        $("#btn-banner-logs").onclick = () => { $('.subtab[data-sub="logs"]')?.click(); };
        $("#btn-banner-models").onclick = () => { userPickedView = true; setView("models"); };
      } else if (bMode === "asleep") {
        banner.hidden = false;
        banner.classList.add("asleep");
        loadDot.dataset.state = "asleep";
        loadTitle.textContent = `${name} is asleep (VRAM freed, state kept in host RAM). API requests paused until woken.`;
        loadPct.textContent = "";
        loadBarWrap.hidden = true;
        loadActions.innerHTML = `<button type="button" class="mini-btn" id="btn-banner-wake" ${sleepInFlight ? "disabled" : ""}>${sleepInFlight ? "Waking..." : "Wake Model"}</button>`;
        $("#btn-banner-wake").onclick = () => triggerSleepWake(true);
      } else if (bMode === "idle") {
        banner.hidden = false;
        banner.classList.add("info");
        loadDot.dataset.state = "idle";
        loadTitle.textContent = "No model loaded yet. Pick a folder in Models to discover and load a .aether pack.";
        loadPct.textContent = "";
        loadBarWrap.hidden = true;
        loadActions.innerHTML = `<button type="button" class="ae-btn primary" id="btn-banner-models" style="padding:4px 11px;font-size:12px">Open Models Library</button>`;
        $("#btn-banner-models").onclick = () => { userPickedView = true; setView("models"); };
      } else {
        banner.hidden = true;
      }
    }
    lastBannerKey = bKey;

    // Active requests badge
    const activeCount = (live.slots && live.slots.active) || 0;
    const badge = $("#nav-req-badge");
    badge.hidden = activeCount <= 0;
    badge.textContent = String(activeCount);

    // Lightweight updates without tearing down interactive DOM
    if (currentView === "chat") {
      updateVisionWarning();
      updateChatStatusBanner();
      updateTokenEstimate();
    }
    if (currentView === "models" && libData) {
      patchLibraryActiveState();
    }

    // Popovers only re-render when their underlying state key actually changes
    if (!$("#pop-model").hidden) {
      const mKey = `${name}|${live.state}|${isAsleep}|${sleepInFlight}|${models.map(m => `${m.id}:${m.status?.value}`).join(",")}`;
      if (mKey !== lastPopModelKey) {
        lastPopModelKey = mKey;
        renderModelPopover(d);
      }
    }
    if (!$("#pop-connect").hidden) {
      const cKey = `${name}|${Boolean(apiKey)}|${connectTab}|${connectShell}`;
      if (cKey !== lastPopConnectKey) {
        lastPopConnectKey = cKey;
        renderConnectPopover();
      }
    }
  }

  function renderModelPopover(d) {
    const pop = $("#pop-model");
    const models = Array.isArray(d.models) ? d.models : [];
    const eng = d.engine || {};
    const live = d.live || {};
    const cur = eng.model;
    const isAsleep = Boolean(eng.asleep) || live.state === "asleep";
    const sleepOk = Boolean(eng.sleep_supported);
    const sleepWhy = eng.sleep_unavailable_reason || (isWinPlatform ? "windows" : "driver");
    const hasModel = Boolean(cur);
    const isLoaded = hasModel && live.state !== "unloaded";

    const rows = models.map(m => {
      const st = m.status?.value || "ready";
      const isCur = m.id === cur;
      return `<button type="button" class="pop-item" role="menuitem" data-load-model="${esc(m.id)}">
        <span>${isCur ? "* " : ""}${esc(m.id)}</span>
        <span class="mono muted small">${esc(st)}</span>
      </button>`;
    }).join("") || `<div class="pop-label">No active models</div>`;

    let sleepBtn = "";
    if (isAsleep) {
      sleepBtn = `<button type="button" class="pop-item" role="menuitem" data-act="wake" ${sleepInFlight ? "disabled" : ""}>
        <span>${sleepInFlight ? "Waking model..." : "Wake model (restore to VRAM)"}</span>
        <span class="mono small" style="color:var(--violet-hi)">asleep</span>
      </button>`;
    } else {
      const unavailShort = sleepWhy === "windows" ? "Linux only" : "R550+ driver";
      const tip = sleepOk
        ? "Move GPU state to host RAM to free VRAM immediately while keeping fast wake"
        : (sleepWhy === "windows"
            ? "VRAM sleep requires Linux NVIDIA driver suspend (use Unload on Windows)"
            : "VRAM sleep requires an NVIDIA R550+ driver with checkpoint support");
      sleepBtn = `<button type="button" class="pop-item" role="menuitem" data-act="sleep" ${(!sleepOk || !isLoaded || sleepInFlight) ? "disabled" : ""} title="${esc(tip)}">
        <span>${sleepInFlight ? "Sleeping..." : "Sleep (Free VRAM)"}</span>
        <span class="mono muted small">${sleepOk ? (isLoaded ? "RAM park" : "unloaded") : unavailShort}</span>
      </button>`;
    }

    pop.innerHTML = `<div class="pop-label">Models</div>${rows}<div class="pop-hr"></div>
      <button type="button" class="pop-item" role="menuitem" data-act="open-library">
        <span>Manage Models Library...</span>
        <span class="mono muted small">Browse .aether</span>
      </button>
      ${sleepBtn}
      <button type="button" class="pop-item danger" role="menuitem" data-act="unload" ${!isLoaded ? "disabled" : ""}>
        <span>Unload active model</span>
        <span class="mono muted small">${isLoaded ? "free VRAM" : "idle"}</span>
      </button>`;
  }

  async function triggerSleepWake(wake) {
    if (sleepInFlight) return;
    sleepInFlight = true;
    showToast(wake ? "Waking model into VRAM..." : "Moving GPU state to host RAM...", "info", 8000);
    if (lastState) {
      lastBannerKey = "";
      lastPopModelKey = "";
      renderTopbar(lastState);
    }
    const res = await apiPostJson(wake ? "wake" : "sleep", {});
    sleepInFlight = false;
    if (!res.ok) {
      const msg = (res.data && (res.data.reason || res.data.error?.message || res.data.status)) || `HTTP ${res.status}`;
      showToast(`${wake ? "Wake" : "Sleep"} failed: ${msg}`, "err", 5500);
      setLibNotice(`${wake ? "Wake" : "Sleep"} failed: ${msg}`, true);
    } else {
      const okMsg = wake ? "Model woken and restored to VRAM." : "Model asleep: VRAM freed, state kept in host RAM.";
      showToast(okMsg, "ok", 4000);
      setLibNotice(okMsg, false);
    }
    if (lastState) {
      lastBannerKey = "";
      lastPopModelKey = "";
      renderTopbar(lastState);
    }
    if (currentView === "models") patchLibraryActiveState(true);
  }

  /* ---- Connect External Tools Popover (#9) ---- */
  function buildConnectSnippets() {
    const origin = location.origin;
    const base = `${origin}/v1`;
    const activeModel = (lastState && lastState.engine && lastState.engine.model) || "";
    const model = activeModel || "aether";
    const keyVal = apiKey || "aether-local";

    const claudeCode = connectShell === "ps"
      ? `$env:ANTHROPIC_BASE_URL=${psSingle(origin)}\n$env:ANTHROPIC_AUTH_TOKEN=${psSingle(keyVal)}\n$env:ANTHROPIC_MODEL=${psSingle(model)}\nclaude`
      : `export ANTHROPIC_BASE_URL=${shSingle(origin)}\nexport ANTHROPIC_AUTH_TOKEN=${shSingle(keyVal)}\nexport ANTHROPIC_MODEL=${shSingle(model)}\nclaude`;

    const jsonPayload = JSON.stringify({ model, messages: [{ role: "user", content: "Hi" }] });
    const curlCode = connectShell === "ps"
      ? `curl.exe ${psSingle(`${base}/chat/completions`)} \`\n  -H "Content-Type: application/json" \`\n  -H ${psSingle(`Authorization: Bearer ${keyVal}`)} \`\n  -d ${psSingle(jsonPayload)}`
      : `curl ${shSingle(`${base}/chat/completions`)} \\\n  -H "Content-Type: application/json" \\\n  -H ${shSingle(`Authorization: Bearer ${keyVal}`)} \\\n  -d ${shSingle(jsonPayload)}`;

    const pyCode = [
      "from openai import OpenAI",
      "",
      `client = OpenAI(base_url=${JSON.stringify(base)}, api_key=${JSON.stringify(keyVal)})`,
      "resp = client.chat.completions.create(",
      `    model=${JSON.stringify(model)},`,
      '    messages=[{"role": "user", "content": "Hello from Aether!"}],',
      ")",
      "print(resp.choices[0].message.content)",
    ].join("\n");

    const editorJson = JSON.stringify({ provider: "openai", apiBase: base, apiKey: keyVal, model }, null, 2);

    return {
      base,
      model,
      keyVal,
      isIdle: !activeModel,
      tabs: {
        claude: {
          label: "Claude Code",
          hasShell: true,
          hint: "Anthropic Messages API compatible",
          code: claudeCode,
        },
        editor: {
          label: "Cursor / Cline",
          hasShell: false,
          isFields: true,
          hint: "OpenAI-compatible provider settings",
          code: editorJson,
        },
        python: {
          label: "Python",
          hasShell: false,
          hint: "Standard OpenAI Python SDK",
          code: pyCode,
        },
        curl: {
          label: "curl",
          hasShell: true,
          hint: "Direct POST to /v1/chat/completions",
          code: curlCode,
        },
      },
    };
  }

  function renderConnectPopover() {
    const pop = $("#pop-connect");
    const info = buildConnectSnippets();
    const cur = info.tabs[connectTab] || info.tabs.claude;
    const shellToggle = cur.hasShell ? `
      <div class="seg" id="conn-shell-seg">
        <button type="button" data-sh="ps" aria-pressed="${connectShell === "ps"}">PowerShell</button>
        <button type="button" data-sh="bash" aria-pressed="${connectShell === "bash"}">Bash</button>
      </div>` : "";
    const fieldsHtml = cur.isFields ? `
      <div class="conn-kv-list mono">
        <div class="conn-kv-row"><span class="k">Base URL</span><code>${esc(info.base)}</code><button type="button" class="mini-btn" data-copy-val="${esc(info.base)}">Copy</button></div>
        <div class="conn-kv-row"><span class="k">API Key</span><code>${esc(info.keyVal)}</code><button type="button" class="mini-btn" data-copy-val="${esc(info.keyVal)}">Copy</button></div>
        <div class="conn-kv-row"><span class="k">Model</span><code>${esc(info.model)}</code><button type="button" class="mini-btn" data-copy-val="${esc(info.model)}">Copy</button></div>
      </div>` : "";

    pop.innerHTML = `
      <div class="conn-head">
        <span class="kicker">CONNECT EXTERNAL TOOLS</span>
        <span class="mono muted small">OpenAI + Anthropic</span>
      </div>
      ${info.isIdle ? `<div class="conn-idle-note mono">Load a model in the Models tab before sending requests.</div>` : ""}
      <div class="conn-url-row mono">
        <code>${esc(info.base)}</code>
        <button type="button" class="mini-btn" id="btn-conn-copy-url">Copy /v1</button>
      </div>
      <div class="conn-tabs-bar">
        <div class="conn-tabs" role="tablist">
          ${Object.entries(info.tabs).map(([k, t]) =>
            `<button type="button" class="conn-tab" role="tab" data-ctab="${k}" aria-selected="${k === connectTab}">${esc(t.label)}</button>`
          ).join("")}
        </div>
        ${shellToggle}
      </div>
      ${fieldsHtml}
      <div class="conn-code-wrap">
        <pre class="conn-pre">${esc(cur.code)}</pre>
      </div>
      <div class="conn-foot mono">
        <span>${esc(cur.hint)}</span>
        <button type="button" class="mini-btn" id="btn-conn-copy-code">Copy snippet</button>
      </div>`;

    $("#btn-conn-copy-url", pop).onclick = async e => {
      const ok = await copyText(info.base);
      flashButton(e.currentTarget, ok ? "Copied" : "Failed");
    };
    $("#btn-conn-copy-code", pop).onclick = async e => {
      const ok = await copyText(cur.code);
      flashButton(e.currentTarget, ok ? "Copied" : "Failed");
    };
    $$("[data-copy-val]", pop).forEach(b => b.onclick = async () => {
      const ok = await copyText(b.dataset.copyVal || "");
      flashButton(b, ok ? "Copied" : "Failed");
    });
    $$(".conn-tab", pop).forEach(b => b.onclick = () => {
      connectTab = b.dataset.ctab;
      lastPopConnectKey = "";
      renderConnectPopover();
    });
    $$("#conn-shell-seg button", pop).forEach(b => b.onclick = () => {
      connectShell = b.dataset.sh;
      lastPopConnectKey = "";
      renderConnectPopover();
    });
  }

  /* ---- Models Library View (#1, #2, #3) ---- */
  function setLibNotice(text, isErr = false) {
    libNotice = text ? { text, isErr } : null;
    const el = $("#lib-notice");
    if (!el) return;
    if (!libNotice) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.hidden = false;
    el.classList.toggle("err", Boolean(libNotice.isErr));
    el.textContent = libNotice.text;
  }

  async function refreshLibrary(silent = false) {
    if (libLoading) return;
    libLoading = true;
    if (!silent && !libData) {
      $("#lib-models-grid").innerHTML = `<article class="ae-card lib-empty"><div class="empty-state">Scanning .aether headers...</div></article>`;
    }
    try {
      const r = await fetch("api/library", { headers: authHeaders() });
      if (r.status === 401) { showLock("API key required."); return; }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      libData = await r.json();
      renderLibraryView();
    } catch (e) {
      if (!silent) setLibNotice(`Library scan failed: ${e.message}`, true);
    } finally {
      libLoading = false;
    }
  }

  function getPackOpts(pack) {
    if (!libDraftOpts[pack.path]) {
      const base = (pack.fit && pack.fit.effective) || pack.saved_options || (pack.fit && pack.fit.recommended) || {};
      libDraftOpts[pack.path] = { ...base };
    }
    return libDraftOpts[pack.path];
  }

  function buildGpuChoices(hw) {
    const gpus = (hw && Array.isArray(hw.gpus)) ? hw.gpus : [];
    const opts = [];
    if (!gpus.length) {
      opts.push({ value: "0", label: "GPU 0 (default)" });
      return opts;
    }
    for (const g of gpus) {
      const shortName = String(g.name || `GPU ${g.index}`).replace(/^NVIDIA GeForce\s+/i, "");
      opts.push({ value: String(g.index), label: `GPU ${g.index} - ${shortName} (${g.total_gib} GiB)` });
    }
    if (gpus.length >= 2) {
      for (let i = 0; i < Math.min(gpus.length, 4); i++) {
        for (let j = i + 1; j < Math.min(gpus.length, 4); j++) {
          const gi = gpus[i], gj = gpus[j];
          opts.push({ value: `${gi.index},${gj.index}`, label: `GPUs ${gi.index},${gj.index} (${(gi.total_gib + gj.total_gib).toFixed(1)} GiB)` });
        }
      }
      const sum = gpus.reduce((a, g) => a + (g.total_gib || 0), 0);
      opts.push({ value: "all", label: `All ${gpus.length} GPUs (${sum.toFixed(1)} GiB)` });
    }
    return opts;
  }

  function renderLibraryView() {
    if (!libData) return;
    const hw = libData.hardware || {};
    const gpus = Array.isArray(hw.gpus) ? hw.gpus : [];
    const gpuNames = gpus.map(g => `${String(g.name || "GPU").replace(/^NVIDIA GeForce\s+/i, "")} ${g.total_gib} GiB`);
    let hwText = gpus.length
      ? (gpuNames.every(n => n === gpuNames[0]) && gpus.length > 1
          ? `${gpus.length}x ${gpuNames[0]}`
          : gpuNames.join(" + "))
      : "No NVML GPU detected";
    if (hw.ram_total_gib) hwText += ` · ${hw.ram_total_gib} GiB RAM (${hw.ram_avail_gib} GiB free)`;
    if (libData.mock_engine) hwText += " · Mock Engine Mode";
    $("#lib-hw-strip").textContent = hwText;

    const pickBtn = $("#btn-lib-pick");
    pickBtn.hidden = !libData.is_loopback;
    pickBtn.disabled = libPickerOpen;

    const count = (libData.models || []).length;
    const badge = $("#nav-models-badge");
    badge.hidden = count <= 0;
    badge.textContent = String(count);

    const folders = Array.isArray(libData.folders) ? libData.folders : [];
    $("#lib-folders").innerHTML = folders.map(f =>
      `<span class="folder-chip mono" title="${esc(f)}"><span>${esc(f)}</span><button type="button" data-rm-folder="${esc(f)}" aria-label="Remove folder">&times;</button></span>`
    ).join("");

    const errs = Array.isArray(libData.errors) ? libData.errors : [];
    const errEl = $("#lib-scan-errs");
    if (errs.length && count > 0) {
      errEl.hidden = false;
      errEl.textContent = `Scan note (${errs.length}): ${errs.slice(0, 2).map(e => `${e.path}: ${e.error}`).join(" | ")}`;
    } else {
      errEl.hidden = true;
      errEl.textContent = "";
    }

    renderLibraryGrid();
  }

  function renderFitMiniBar(fit) {
    const tier = fit.tier || "unknown";
    const fill = Math.max(0, Math.min(100, Number(fit.vram_fill_pct ?? fit.gpu_pct ?? 0)));
    const kvShare = fit.need_vram_gib > 0 ? Math.min(Math.max(4, Math.round((fit.kv_gib / Math.max(0.1, fit.total_vram_gib || fit.need_vram_gib)) * 100)), Math.max(0, fill - 4)) : 0;
    const expShare = Math.max(0, fill - kvShare);
    const spillPct = tier === "hybrid" ? Math.max(5, 100 - Number(fit.gpu_pct || 0)) : (tier === "tight" ? 45 : 0);
    const spillCells = spillPct > 0 ? Math.min(8, Math.max(1, Math.round(spillPct / 12))) : 0;
    return `<div class="fit-track-wrap" title="Ether: model weights in VRAM | Violet: KV cache | Line: VRAM limit | Sand: host RAM offload">
      <div class="fit-track">
        <div class="fit-seg experts" style="width:${expShare}%"></div>
        <div class="fit-seg kv" style="width:${kvShare}%"></div>
      </div>
      <div class="fit-line" title="VRAM capacity boundary"></div>
      ${spillCells ? `<div class="fit-spill-cells" title="Spills to host RAM">${"<span class=\"fit-spill-px\"></span>".repeat(spillCells)}</div>` : ""}
    </div>`;
  }

  function summarizeOpts(opts) {
    const parts = [];
    if (opts.gpu) parts.push(`GPU ${opts.gpu}${opts.gpu_mode ? " " + opts.gpu_mode : ""}`);
    if (opts.max_context) parts.push(AetherViz.fmtK(opts.max_context));
    if (opts.kv) parts.push(`${String(opts.kv).toUpperCase()} KV`);
    if (opts.drafter && opts.drafter !== "off") parts.push(`${opts.drafter}${opts.spec ? " s=" + opts.spec : ""}`);
    else if (opts.drafter === "off") parts.push("drafter:off");
    if (opts.vision && opts.vision !== "off") parts.push(`vision:${opts.vision}`);
    if (opts.ple_io) parts.push(`engram:${opts.ple_io}`);
    return parts.join(" · ");
  }

  function getLibraryLiveContext() {
    const liveEng = (lastState && lastState.engine) || {};
    const liveSt = (lastState && lastState.live) || {};
    const models = (lastState && Array.isArray(lastState.models)) ? lastState.models : [];
    const activePath = liveEng.model_path || (libData && libData.active_path) || "";
    const activeName = liveEng.model || (libData && libData.active_model) || "";
    const isAsleep = Boolean(liveEng.asleep) || liveSt.state === "asleep";
    const isLoading = Boolean(liveSt.load) || liveSt.state === "loading" || Boolean(lastState && lastState.swap);
    const sleepOk = Boolean(liveEng.sleep_supported ?? (libData && libData.sleep_supported));
    const sleepWhy = liveEng.sleep_unavailable_reason || (libData && libData.sleep_unavailable_reason) || (isWinPlatform ? "windows" : "driver");
    const failedMap = {};
    for (const m of models) {
      if (m.status && m.status.value === "failed") failedMap[m.id] = m.status.error || "load failed";
    }
    return { liveEng, liveSt, activePath, activeName, isAsleep, isLoading, sleepOk, sleepWhy, failedMap };
  }

  function isPackActive(pack, ctx) {
    if (ctx.activePath) {
      return ctx.activePath.toLowerCase() === pack.path.toLowerCase();
    }
    return Boolean(ctx.activeName && ctx.activeName === pack.name && ctx.liveSt.state !== "unloaded");
  }

  function renderCardActionsHtml(pack, ctx) {
    const active = isPackActive(pack, ctx);
    const loaded = active && ctx.liveSt.state !== "unloaded" && !ctx.isLoading;
    const pendingThis = libLoadPendingPath && libLoadPendingPath.toLowerCase() === pack.path.toLowerCase();
    const loadDisabled = !pack.compatible || (!libData.engine_available && !libData.mock_engine) || ctx.isLoading || Boolean(libLoadPendingPath);
    const loadLabel = pendingThis ? "Starting..." : (active ? (ctx.isLoading ? "Loading..." : "Reload Settings") : "Load Model");
    const sleepAction = loaded
      ? (ctx.isAsleep
          ? `<button type="button" class="ae-btn" data-lib-wake ${sleepInFlight ? "disabled" : ""}>${sleepInFlight ? "Waking..." : "Wake"}</button>`
          : (ctx.sleepOk
              ? `<button type="button" class="ae-btn" data-lib-sleep ${sleepInFlight ? "disabled" : ""} title="Suspend GPU state to RAM">${sleepInFlight ? "Sleeping..." : "Sleep"}</button>`
              : ""))
      : "";
    return `<div class="left">
      <button type="button" class="ae-btn primary" data-lib-load="${esc(pack.path)}" ${loadDisabled ? "disabled" : ""}>${esc(loadLabel)}</button>
      ${sleepAction}
      ${loaded ? `<button type="button" class="ae-btn danger" data-lib-unload>Unload</button>` : ""}
    </div>
    <div class="right">
      <button type="button" class="mini-btn mono" data-lib-cli="${esc(pack.path)}" title="Copy exact CLI launch command">Copy CLI</button>
    </div>`;
  }

  function patchLibraryActiveState(force = false) {
    if (!libData) return;
    const ctx = getLibraryLiveContext();
    const key = [ctx.activePath, ctx.activeName, ctx.liveSt.state, ctx.isAsleep, ctx.isLoading, ctx.sleepOk, sleepInFlight, libLoadPendingPath || "", JSON.stringify(ctx.failedMap)].join("|");
    if (!force && key === lastLibLiveKey) return;
    lastLibLiveKey = key;

    const grid = $("#lib-models-grid");
    for (const pack of (libData.models || [])) {
      const card = $$(".lib-card[data-path]", grid).find(el => el.dataset.path === pack.path);
      if (!card) continue;
      const active = isPackActive(pack, ctx);
      const failErr = ctx.failedMap[pack.name] || ctx.failedMap[pack.filename.replace(/\.aether$/i, "")];
      card.classList.toggle("active", active);
      const badgeHost = $("[data-state-badge]", card);
      if (badgeHost) {
        if (active) {
          badgeHost.innerHTML = `<span class="lib-tag ${ctx.isAsleep ? "violet" : ctx.isLoading ? "sand" : "mint"}">${ctx.isAsleep ? "Asleep" : ctx.isLoading ? "Loading..." : "Loaded"}</span>`;
        } else if (failErr) {
          badgeHost.innerHTML = `<span class="lib-tag warn" title="${esc(failErr)}">Load failed</span>`;
        } else {
          badgeHost.innerHTML = "";
        }
      }
      const actHost = $("[data-card-actions]", card);
      if (actHost) actHost.innerHTML = renderCardActionsHtml(pack, ctx);
    }
  }

  function renderLibraryGrid() {
    const grid = $("#lib-models-grid");
    if (!libData) return;
    const folders = libData.folders || [];
    const models = libData.models || [];
    const errs = libData.errors || [];

    if (!folders.length) {
      grid.innerHTML = `<article class="ae-card lib-empty">
        <h3>Point Aether at your .aether models folder</h3>
        <p>Add any folder containing <code>.aether</code> packs. Aether reads only the 64 KiB container header so discovery is instant and allocates zero VRAM until you click Load.</p>
        <div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap">
          ${libData.is_loopback ? `<button type="button" class="ae-btn primary" id="btn-empty-pick">Browse Folder...</button>` : ""}
          <a class="ae-btn" href="https://huggingface.co/HadrianLabs" target="_blank" rel="noopener noreferrer" style="text-decoration:none">Browse HadrianLabs Packs &nearr;</a>
        </div>
      </article>`;
      const b = $("#btn-empty-pick", grid);
      if (b) b.onclick = pickLibraryFolder;
      return;
    }

    if (!models.length) {
      const errHtml = errs.length ? `<p class="mono small" style="color:var(--coral)">${esc(errs[0].path)}: ${esc(errs[0].error)}</p>` : "";
      grid.innerHTML = `<article class="ae-card lib-empty">
        <h3>No .aether packs found in configured folders</h3>
        <p>Checked ${folders.length} folder${folders.length === 1 ? "" : "s"} (up to 3 levels deep). Download a Blackwell-native <code>.aether</code> pack or pick another directory.</p>
        ${errHtml}
        <div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap">
          ${libData.is_loopback ? `<button type="button" class="ae-btn" id="btn-empty-pick2">Browse Folder...</button>` : ""}
          <a class="ae-btn primary" href="https://huggingface.co/HadrianLabs" target="_blank" rel="noopener noreferrer" style="text-decoration:none">Download from HadrianLabs &nearr;</a>
        </div>
      </article>`;
      const b2 = $("#btn-empty-pick2", grid);
      if (b2) b2.onclick = pickLibraryFolder;
      return;
    }

    const gpuChoices = buildGpuChoices(libData.hardware);
    const ctx = getLibraryLiveContext();
    lastLibLiveKey = "";

    const openDetails = new Set($$(".lib-card[data-path] details[open]", grid).map(d => d.closest(".lib-card").dataset.path));

    grid.innerHTML = models.map((pack, idx) => {
      const opts = getPackOpts(pack);
      const fit = pack.fit || {};
      const active = isPackActive(pack, ctx);
      const failErr = ctx.failedMap[pack.name];

      const tags = [
        `<span class="lib-tag ether">${esc(pack.arch_label || pack.arch)}</span>`,
        `<span class="lib-tag">${esc(pack.quant || "Aether")}</span>`,
        pack.hadamard ? `<span class="lib-tag violet">Hadamard-${pack.hadamard}</span>` : "",
        pack.kv_scales ? `<span class="lib-tag violet">KVC1</span>` : "",
        ...(pack.drafters || []).map(dr => `<span class="lib-tag mint">${esc(dr)}</span>`),
        pack.has_vision ? `<span class="lib-tag ether">Vision</span>` : "",
        pack.engram_gib > 0.1 ? `<span class="lib-tag sand">Engram ${pack.engram_gib} GiB</span>` : "",
        !pack.compatible ? `<span class="lib-tag warn">Unsupported arch</span>` : "",
      ].filter(Boolean).join("");

      const multiGpu = opts.gpu === "all" || String(opts.gpu || "").includes(",");
      const gpuVal = String(opts.gpu || "0");
      const hasCustomGpu = gpuVal && !gpuChoices.some(c => c.value === gpuVal);
      const gpuOptionsHtml = [
        ...gpuChoices.map(c => `<option value="${esc(c.value)}"${c.value === gpuVal ? " selected" : ""}>${esc(c.label)}</option>`),
        hasCustomGpu ? `<option value="${esc(gpuVal)}" selected>Custom (${esc(gpuVal)})</option>` : "",
      ].join("");

      const ctxChoices = [4096, 8192, 16384, 32768, 65536, 131072, 262144].filter(v => v <= Math.max(pack.context_length || 131072, 32768));
      const curCtx = Number(opts.max_context || 32768);
      if (!ctxChoices.includes(curCtx)) ctxChoices.push(curCtx);
      ctxChoices.sort((a, b) => a - b);

      const hasDrafters = Array.isArray(pack.drafters) && pack.drafters.length > 0;
      const drafterChoices = ["off", ...(pack.drafters || [])];
      const curDrafter = opts.drafter || (hasDrafters ? pack.drafters[0] : "off");
      const recKv = pack.arch === "deepseek41" ? "fp8" : "int8";
      const kvList = [
        ["int8", recKv === "int8" ? "INT8 (recommended)" : "INT8"],
        ["fp8", recKv === "fp8" ? "FP8 (recommended)" : "FP8"],
        ["fp16", "FP16"],
        ["nvfp4", "NVFP4"],
        ["q4_0", "Q4_0"],
        ["k8v4", "K8V4"],
      ];
      const modeList = [
        ["peer", "Peer (MoE - recommended)"],
        ["split", "Split (layers across GPUs)"],
        ["tensor", "Tensor (parallel matmul)"],
        ["pool", "Pool (1 replica per GPU)"],
      ];

      const stateBadge = active
        ? `<span class="lib-tag ${ctx.isAsleep ? "violet" : ctx.isLoading ? "sand" : "mint"}">${ctx.isAsleep ? "Asleep" : ctx.isLoading ? "Loading..." : "Loaded"}</span>`
        : (failErr ? `<span class="lib-tag warn" title="${esc(failErr)}">Load failed</span>` : "");

      return `<article class="ae-card lib-card${active ? " active" : ""}" data-path="${esc(pack.path)}" data-idx="${idx}">
        <div class="lib-card-head">
          <div style="min-width:0;flex:1">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <h3 class="lib-card-title">${esc(pack.name)}</h3>
              <span data-state-badge>${stateBadge}</span>
            </div>
            <div class="lib-card-path mono" title="${esc(pack.path)}">${esc(pack.filename)}</div>
          </div>
          <span class="mono badge">${pack.size_gib.toFixed(2)} GiB</span>
        </div>

        <p class="lib-card-desc">${esc(pack.description)}</p>
        <div class="lib-tags">${tags}</div>

        <div class="lib-fit-box" data-fit-box>
          <div class="lib-fit-top">
            <span class="fit-pill" data-tier="${esc(fit.tier || "unknown")}">${esc(fit.label || "Estimating...")}</span>
            <span class="mono muted small">Need ~${fit.need_vram_gib ?? "--"} / ${fit.total_vram_gib ?? "--"} GiB VRAM · KV ${fit.kv_gib ?? "--"} GiB · RAM ~${fit.ram_need_gib ?? "--"} GiB</span>
          </div>
          ${renderFitMiniBar(fit)}
        </div>

        <details class="lib-opts"${openDetails.has(pack.path) ? " open" : ""}>
          <summary class="mono">
            <span class="opt-title">
              <svg class="ic sm chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 6.2L8 9.8l3.5-3.6" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              <span>Load Settings</span>
            </span>
            <span class="muted small" data-opts-sum>${esc(summarizeOpts(opts))}</span>
          </summary>
          <div class="lib-opts-body">
            <label class="lib-field mono">
              <span>GPU Selection</span>
              <select data-opt="gpu">${gpuOptionsHtml}</select>
            </label>
            <label class="lib-field mono">
              <span>Multi-GPU Mode</span>
              <select data-opt="gpu_mode" ${multiGpu ? "" : "disabled"}>
                ${modeList.map(([m, lbl]) => `<option value="${m}"${(opts.gpu_mode || "peer") === m ? " selected" : ""}>${lbl}</option>`).join("")}
              </select>
            </label>
            <label class="lib-field mono">
              <span>KV Cache Precision</span>
              <select data-opt="kv">
                ${kvList.map(([v, l]) => `<option value="${v}"${(opts.kv || recKv) === v ? " selected" : ""}>${l}</option>`).join("")}
              </select>
            </label>
            <label class="lib-field mono">
              <span>Max Context</span>
              <select data-opt="max_context">
                ${ctxChoices.map(v => `<option value="${v}"${curCtx === v ? " selected" : ""}>${AetherViz.fmtK(v)} (${fmtInt(v)})</option>`).join("")}
              </select>
            </label>
            ${hasDrafters ? `<label class="lib-field mono">
              <span>Speculative Drafter</span>
              <select data-opt="drafter">
                ${drafterChoices.map(v => `<option value="${esc(v)}"${curDrafter === v ? " selected" : ""}>${v === "off" ? "Off" : v}</option>`).join("")}
              </select>
            </label>
            <label class="lib-field mono">
              <span>Draft Window (--spec)</span>
              <select data-opt="spec" ${curDrafter === "off" ? "disabled" : ""}>
                ${[0, 4, 8, 12, 16].map(v => `<option value="${v}"${Number(opts.spec ?? 12) === v ? " selected" : ""}>${v === 0 ? "Auto" : v}</option>`).join("")}
              </select>
            </label>` : ""}
            ${pack.has_vision ? `<label class="lib-field mono">
              <span>Vision Encoder</span>
              <select data-opt="vision">
                ${[["dynamic", "Dynamic (zero idle VRAM)"], ["cpu", "CPU sidecar"], ["off", "Off"]].map(([v, l]) =>
                  `<option value="${v}"${(opts.vision || "dynamic") === v ? " selected" : ""}>${l}</option>`
                ).join("")}
              </select>
            </label>` : ""}
            ${pack.engram_gib > 0.1 ? `<label class="lib-field mono">
              <span>Engram Table I/O</span>
              <select data-opt="ple_io">
                ${[["ram", "Host RAM (fastest)"], ["direct", "Direct SSD"]].map(([v, l]) =>
                  `<option value="${v}"${(opts.ple_io || "ram") === v ? " selected" : ""}>${l}</option>`
                ).join("")}
              </select>
            </label>` : ""}
          </div>
        </details>

        <div class="lib-card-actions" data-card-actions>${renderCardActionsHtml(pack, ctx)}</div>
      </article>`;
    }).join("");
  }

  async function pickLibraryFolder() {
    if (libPickerOpen) return;
    libPickerOpen = true;
    const btn = $("#btn-lib-pick");
    if (btn) btn.disabled = true;
    setLibNotice("Folder picker open (check your taskbar if the dialog opened behind the browser)...", false);
    const res = await apiPostJson("api/library/pick-folder", {});
    libPickerOpen = false;
    if (btn) btn.disabled = false;
    if (!res.ok) {
      const msg = res.data?.error?.message || `Folder picker unavailable (HTTP ${res.status}). Paste the folder path instead.`;
      setLibNotice(msg, true);
      showToast(msg, "err");
      return;
    }
    if (res.data.cancelled) {
      setLibNotice(null);
      return;
    }
    if (res.data.library) {
      libData = res.data.library;
      renderLibraryView();
    } else {
      await refreshLibrary();
    }
    setLibNotice(`Added folder: ${res.data.folder}`, false);
  }

  async function addLibraryFolder(path) {
    const clean = (path || "").trim();
    if (!clean) return;
    const res = await apiPostJson("api/library/folders", { action: "add", path: clean });
    if (!res.ok) {
      const msg = res.data?.error?.message || `Could not add folder (HTTP ${res.status})`;
      setLibNotice(msg, true);
      showToast(msg, "err");
      return;
    }
    libData = res.data;
    $("#lib-folder-input").value = "";
    const normClean = clean.replace(/^["']|["']$/g, "").replace(/[\\/]+$/, "").toLowerCase();
    const inThis = (libData.models || []).filter(m => (m.folder || "").replace(/[\\/]+$/, "").toLowerCase() === normClean).length;
    setLibNotice(`Added folder (${inThis} pack${inThis === 1 ? "" : "s"} here, ${(libData.models || []).length} total).`, false);
    renderLibraryView();
  }

  async function removeLibraryFolder(path) {
    const res = await apiPostJson("api/library/folders", { action: "remove", path });
    if (!res.ok) {
      setLibNotice(res.data?.error?.message || "Could not remove folder", true);
      return;
    }
    libData = res.data;
    setLibNotice(null);
    renderLibraryView();
  }

  async function runPackEstimate(packPath) {
    clearTimeout(libEstimateTimers[packPath]);
    delete libEstimateTimers[packPath];
    const opts = libDraftOpts[packPath] || {};
    const res = await apiPostJson("api/library/estimate", { path: packPath, options: opts });
    dirtyOptsPaths.delete(packPath);
    if (!res.ok || !res.data || !res.data.fit) return null;
    const pack = libData && (libData.models || []).find(m => m.path === packPath);
    if (pack) pack.fit = res.data.fit;
    // Always re-query the live DOM card by data-path
    const cardEl = $$(".lib-card[data-path]", $("#lib-models-grid")).find(el => el.dataset.path === packPath);
    if (cardEl) {
      const fit = res.data.fit;
      const box = $("[data-fit-box]", cardEl);
      if (box) {
        box.innerHTML = `<div class="lib-fit-top">
          <span class="fit-pill" data-tier="${esc(fit.tier || "unknown")}">${esc(fit.label || "")}</span>
          <span class="mono muted small">Need ~${fit.need_vram_gib ?? "--"} / ${fit.total_vram_gib ?? "--"} GiB VRAM · KV ${fit.kv_gib ?? "--"} GiB · RAM ~${fit.ram_need_gib ?? "--"} GiB</span>
        </div>${renderFitMiniBar(fit)}`;
      }
      const sumEl = $("[data-opts-sum]", cardEl);
      if (sumEl) sumEl.textContent = summarizeOpts(opts);
    }
    return res.data.fit;
  }

  function schedulePackEstimate(packPath) {
    dirtyOptsPaths.add(packPath);
    clearTimeout(libEstimateTimers[packPath]);
    libEstimateTimers[packPath] = setTimeout(() => { runPackEstimate(packPath); }, 120);
  }

  async function loadPackFromLibrary(packPath) {
    if (libLoadPendingPath) return;
    libLoadPendingPath = packPath;
    patchLibraryActiveState(true);
    setLibNotice("Validating pack and starting model load...", false);
    const opts = libDraftOpts[packPath] || {};
    const res = await apiPostJson("api/library/load", { path: packPath, options: opts });
    if (!res.ok) {
      libLoadPendingPath = null;
      patchLibraryActiveState(true);
      const msg = res.data?.error?.message || `Load failed (HTTP ${res.status})`;
      setLibNotice(msg, true);
      showToast(msg, "err", 5500);
      return;
    }
    const okMsg = `Loading ${res.data.model}... Switching to Console for live telemetry.`;
    setLibNotice(okMsg, false);
    showToast(`Loading ${res.data.model}...`, "info", 3500);
    setTimeout(() => {
      userPickedView = true;
      setView("console");
    }, 450);
  }

  /* ---- Render Console View ---- */
  function renderConsole(d) {
    const eng = d.engine || {};
    const live = d.live || {};
    const hist = d.history || {};
    const slots = Array.isArray(d.slots) ? d.slots : [];
    const s0 = slots[0] || {};
    const reqs = Array.isArray(d.requests) ? d.requests : [];
    const lastReq = reqs[0] || {};
    const best = d.best || {};
    const totals = d.totals || {};

    const liveTok = num(live.tok_s) && live.tok_s > 0 ? live.tok_s
                  : num(lastReq.decode_tok_s) ? lastReq.decode_tok_s : null;
    $("#m-decode").textContent = liveTok != null ? liveTok.toFixed(1) : "--";
    const phaseEl = $("#m-decode-phase");
    if (live.phase && (live.state === "generating" || live.state === "reading")) {
      phaseEl.hidden = false;
      phaseEl.textContent = live.phase;
    } else {
      phaseEl.hidden = true;
    }

    const bestDec = best.decode && num(best.decode.tok_s) ? best.decode.tok_s : null;
    const accOffered = s0.drafts_offered || lastReq.drafts_offered || 0;
    const accAccepted = s0.drafts_accepted || lastReq.drafts_accepted || 0;
    const accPct = accOffered > 0 ? Math.round((accAccepted / accOffered) * 100) : null;
    const dlen = num(s0.draft_len) ? s0.draft_len : (num(lastReq.draft_len) ? lastReq.draft_len : null);
    $("#m-decode-chips").innerHTML = [
      bestDec != null ? `<span class="chip">best <b>${bestDec.toFixed(1)}</b></span>` : "",
      accPct != null ? `<span class="chip">draft acc <b>${accPct}%</b></span>` : "",
      dlen != null ? `<span class="chip">win <b>${dlen.toFixed(1)} tok</b></span>` : "",
    ].join("");

    AetherViz.drawSparkChart($("#chart-decode"), hist.tok_s, {
      stroke: "#74C7EC", strokeHi: "#B8E6FA", gradId: "ae-grad-dec", fallbackMax: 200,
      emptyLabel: "Idle - awaiting decode"
    });
    $("#foot-decode").innerHTML = `<span>60s rolling decode window</span><span>${s0.is_processing ? `${fmtInt(s0.generated)} tok generated · ${live.elapsed_s?.toFixed(1) || "0.0"}s` : `${fmtInt(totals.written || 0)} session tokens written`}</span>`;

    const preLive = num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0 ? live.prefill_tok_s_mean : null;
    const preLast = num(lastReq.prompt_tokens) && num(lastReq.prompt_ms) && lastReq.prompt_ms > 0
                  ? (lastReq.prompt_tokens / (lastReq.prompt_ms / 1000)) : null;
    const preVal = preLive ?? preLast;
    $("#m-prefill").textContent = preVal != null ? Math.round(preVal).toLocaleString("en-US") : "--";

    const ttft = num(s0.ttft_s) ? s0.ttft_s : (num(lastReq.ttft_s) ? lastReq.ttft_s : null);
    const pTot = s0.prompt_tokens || lastReq.prompt_tokens || 0;
    const pReused = s0.reused || lastReq.reused || 0;
    const cachePct = pTot > 0 ? Math.round((pReused / pTot) * 100) : null;
    $("#m-prefill-chips").innerHTML = [
      ttft != null ? `<span class="chip">TTFT <b>${ttft.toFixed(2)}s</b></span>` : "",
      cachePct != null ? `<span class="chip">cached <b>${cachePct}%</b></span>` : "",
      eng.spec ? `<span class="chip">spec <b>${eng.spec}</b></span>` : "",
    ].join("");

    AetherViz.drawSparkChart($("#chart-prefill"), hist.prefill_tok_s_mean, {
      stroke: "#8D7CF2", strokeHi: "#B8ABFC", gradId: "ae-grad-pre", fallbackMax: 4000,
      emptyLabel: "Idle - awaiting prefill"
    });
    const preLabel = preLive != null ? "60s rolling prefill rate" : (preLast != null ? "last prompt prefill rate" : "60s rolling prefill rate");
    $("#foot-prefill").innerHTML = `<span>${preLabel}</span><span>${eng.kv ? `${eng.kv.toUpperCase()} KV` : ""}${eng.max_context ? ` · ${AetherViz.fmtK(eng.max_context)} ctx` : ""}</span>`;

    const nCtx = s0.n_ctx || eng.max_context || 32768;
    const cPrompt = s0.is_processing ? (s0.prompt_tokens || 0) : (lastReq.prompt_tokens || 0);
    const cCached = s0.is_processing ? (s0.reused || 0) : (lastReq.reused || 0);
    const cGen = s0.is_processing ? (s0.generated || 0) : (lastReq.output_tokens || 0);
    const cUsed = Math.min(nCtx, cPrompt + cGen);
    const pct = nCtx > 0 ? (cUsed / nCtx) * 100 : 0;

    AetherViz.drawContextCore($("#canvas-ctx-core"), { nCtx, cached: cCached, prompt: cPrompt, generated: cGen });
    $("#ctx-pct-badge").textContent = `${pct < 1 && pct > 0 ? pct.toFixed(1) : Math.round(pct)}%`;
    const tokPerPx = Math.max(1, Math.round(nCtx / 256));
    $("#ctx-core-meta").innerHTML = `<span>32 &times; 8 cells &middot; ${fmtInt(tokPerPx)} tok/px at ${AetherViz.fmtK(nCtx)}</span><span>${fmtInt(cUsed)} / ${fmtInt(nCtx)} tok</span>`;
    $("#leg-cached").textContent = fmtInt(cCached);
    $("#leg-prompt").textContent = fmtInt(Math.max(0, cPrompt - cCached));
    $("#leg-gen").textContent = fmtInt(cGen);
    $("#leg-free").textContent = `${Math.max(0, 100 - Math.round(pct))}%`;

    const em = d.experts_map;
    AetherViz.drawExpertStrata($("#canvas-experts"), em);
    const hit = s0.hit || {};
    if (em && Array.isArray(em.tier) && em.tier.length) {
      const N = em.tier.length;
      const c0 = em.tier.filter(t => t === 0).length;
      const c1 = em.tier.filter(t => t === 1).length;
      const c2 = em.tier.filter(t => t === 2).length;
      const c3 = em.tier.filter(t => t === 3).length;
      const p = c => Math.round((c / N) * 100);
      const parts = [
        `<span style="color:var(--ether)">■</span> GPU 0 ${p(c0)}%`,
        c1 ? `<span style="color:var(--violet-hi)">■</span> Peer ${p(c1)}%` : "",
        c2 ? `<span style="color:var(--sand-hi)">■</span> RAM ${p(c2)}%` : "",
        c3 ? `<span style="color:var(--coral)">■</span> SSD ${p(c3)}%` : "",
      ].filter(Boolean).join(" &nbsp;·&nbsp; ");
      $("#exp-map-meta").innerHTML = `<span>${parts}</span><span>${fmtInt(em.total || 0)} experts</span>`;
      const gpuPct = num(hit.vram) ? Math.round(((hit.vram || 0) + (hit.peer || 0)) * 100) : Math.round(((c0 + c1) / N) * 100);
      $("#exp-hit-badge").textContent = `${gpuPct}% GPU`;
    } else {
      $("#exp-map-meta").textContent = eng.model ? "Dense or loading expert map..." : "No model loaded yet";
      $("#exp-hit-badge").textContent = "--";
    }

    AetherViz.renderFitBars($("#fit-bars"), (d.hardware || {}).gpus, d.hardware_static, em, eng);
    renderRecentTable(reqs);

    const reqN = totals.requests || reqs.length || 0;
    const totStr = `${reqN} req · ${AetherViz.fmtK(totals.prompt || 0)} in · ${AetherViz.fmtK(totals.written || 0)} out`;
    $("#totals-strip").textContent = totStr;
    $("#foot-session").textContent = `${eng.version ? `v${eng.version}` : "aether"} · ${totStr}`;
  }

  function renderRecentTable(reqs) {
    const wrap = $("#sub-recent");
    if (!reqs.length) {
      wrap.innerHTML = `<div class="empty-state">No completed requests yet. Send a message in <b>Chat</b> or hit <code>/v1/chat/completions</code>.</div>`;
      return;
    }
    const rows = reqs.slice(0, 25).map((r, idx) => {
      const acc = r.drafts_offered > 0 ? `${Math.round((r.drafts_accepted / r.drafts_offered) * 100)}%` : "--";
      const hit = num(r.hit_rate) ? `${Math.round(r.hit_rate * 100)}%` : "--";
      return `<tr data-jump-req="${esc(r.id)}" data-jump-idx="${idx}" data-jump-time="${num(r.time) ? r.time : ""}">
        <td>${esc(r.id)}</td>
        <td>${fmtTime(r.time)}</td>
        <td>${esc(r.path || "/v1/chat/completions")}</td>
        <td class="num">${fmtInt(r.prompt_tokens)}${r.reused ? ` <span class="muted">(${fmtInt(r.reused)}c)</span>` : ""}</td>
        <td class="num">${fmtInt(r.output_tokens)}</td>
        <td class="num">${num(r.ttft_s) ? `${r.ttft_s.toFixed(2)}s` : "--"}</td>
        <td class="num hi">${num(r.decode_tok_s) ? `${r.decode_tok_s.toFixed(1)} t/s` : "--"}</td>
        <td class="num">${acc}</td>
        <td class="num">${hit}</td>
      </tr>`;
    }).join("");
    wrap.innerHTML = `<table class="ae-table">
      <thead><tr>
        <th>ID</th><th>Time</th><th>Endpoint</th><th class="num">Prompt</th><th class="num">Output</th>
        <th class="num">TTFT</th><th class="num">Decode</th><th class="num">Draft</th><th class="num">GPU Hit</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  }

  /* ---- Render Hardware View ---- */
  function renderHardware(d) {
    const hw = d.hardware || {};
    const st = d.hardware_static || {};
    const eng = d.engine || {};
    const gpus = Array.isArray(hw.gpus) ? hw.gpus : [];
    const stGpus = Array.isArray(st.gpus) ? st.gpus : [];

    $("#hw-gpus").innerHTML = gpus.map((g, idx) => {
      const meta = stGpus.find(s => s.index === g.index) || stGpus[idx] || {};
      const vp = g.vram_parts || {};
      const pcie = g.pcie_gen ? `Gen ${g.pcie_gen} x${g.pcie_width || "?"}` : "--";
      const bw = (num(g.pcie_rx_mb) || num(g.pcie_tx_mb)) ? `RX ${Math.round(g.pcie_rx_mb || 0)} / TX ${Math.round(g.pcie_tx_mb || 0)} MB/s` : "--";
      return `<article class="ae-card">
        <div class="card-head tight">
          <div>
            <div class="kicker">GPU ${g.index}${idx > 0 ? " · PEER TIER" : " · PRIMARY"}</div>
            <h2 class="card-title">${esc(meta.name || `CUDA Device ${g.index}`)}</h2>
          </div>
          <span class="mono badge ether">${num(g.util) ? `${g.util}% util` : "--"}</span>
        </div>
        <div class="fit-bars" id="hw-fit-${idx}"></div>
        <div class="kv-grid mono">
          <div class="kv-box"><div class="kv-k">VRAM Used</div><div class="kv-v">${gib(g.mem_used)} / ${gib(g.mem_total)} GiB</div></div>
          <div class="kv-box"><div class="kv-k">Experts / KV</div><div class="kv-v">${gib(vp.experts)} / ${gib(vp.kv)} GiB</div></div>
          <div class="kv-box"><div class="kv-k">Temp / Power</div><div class="kv-v">${num(g.temp) ? `${g.temp}°C` : "--"} · ${num(g.power) ? `${Math.round(g.power)}W` : "--"}</div></div>
          <div class="kv-box"><div class="kv-k">Clocks</div><div class="kv-v">${g.sm_clock || "--"} / ${g.mem_clock || "--"} MHz</div></div>
          <div class="kv-box"><div class="kv-k">PCIe Link</div><div class="kv-v">${pcie}</div></div>
          <div class="kv-box"><div class="kv-k">PCIe Traffic</div><div class="kv-v">${bw}</div></div>
        </div>
      </article>`;
    }).join("") || `<article class="ae-card"><div class="empty-state">No GPU telemetry reported yet.</div></article>`;

    gpus.forEach((g, idx) => {
      AetherViz.renderFitBars($(`#hw-fit-${idx}`), [g], { gpus: [stGpus.find(s => s.index === g.index) || stGpus[idx] || {}] }, idx === 0 ? d.experts_map : null, eng);
    });

    const cpuTitle = String(st.cpu_name || "Host CPU").replace(/\s+/g, " ").trim();
    const expSlots = eng.expert_slots || 0;
    const expTotal = eng.expert_total || 0;
    const expLabel = gpus.length > 1 ? "Expert Slots (VRAM + Peer)" : "Expert Slots";
    const expVal = expTotal > 0 && expSlots > expTotal
      ? `${fmtInt(expSlots)} (${fmtInt(expTotal)} model)`
      : `${fmtInt(expSlots)} / ${fmtInt(expTotal)}`;
    $("#hw-system").innerHTML = `
      <article class="ae-card">
        <div class="kicker">HOST SYSTEM</div>
        <h2 class="card-title">${esc(cpuTitle)}</h2>
        <div class="kv-grid mono">
          <div class="kv-box"><div class="kv-k">CPU Load</div><div class="kv-v">${num(hw.cpu) ? `${Math.round(hw.cpu)}%` : "--"} (${st.cores || "?"}C/${st.threads || "?"}T)</div></div>
          <div class="kv-box"><div class="kv-k">Host RAM</div><div class="kv-v">${gib(hw.ram_used)} / ${gib(hw.ram_total)} GiB</div></div>
          <div class="kv-box"><div class="kv-k">Disk Read</div><div class="kv-v">${num(hw.disk_read_mb) ? `${hw.disk_read_mb.toFixed(1)} MB/s` : "0.0 MB/s"}</div></div>
          <div class="kv-box"><div class="kv-k">Driver / CUDA</div><div class="kv-v">${esc(st.driver || "--")} · ${esc(st.cuda || "--")}</div></div>
        </div>
      </article>
      <article class="ae-card">
        <div class="kicker">AETHER ENGINE</div>
        <h2 class="card-title">v${esc(eng.version || "1.0.1")} <span class="mono muted small">${esc(eng.commit || "")}</span></h2>
        <div class="kv-grid mono">
          <div class="kv-box"><div class="kv-k">Context Cap</div><div class="kv-v">${fmtInt(eng.max_context || 0)} tok</div></div>
          <div class="kv-box"><div class="kv-k">KV Precision</div><div class="kv-v">${esc((eng.kv || "--").toUpperCase())}</div></div>
          <div class="kv-box"><div class="kv-k">${expLabel}</div><div class="kv-v">${expVal}</div></div>
          <div class="kv-box"><div class="kv-k">CPU Workers</div><div class="kv-v">${eng.pool_workers || "--"} threads</div></div>
        </div>
      </article>`;
  }

  /* ---- Live Logs (with reconnect deduplication & reset handling) ---- */
  function appendLogs(data) {
    if (!data) return;
    if (data.instance) logInstanceId = data.instance;
    if (data.reset) {
      lastLogs = [];
      lastLogId = 0;
    }
    const lines = Array.isArray(data.lines) ? data.lines : [];
    if (!lines.length) return;
    for (const l of lines) {
      if (num(l.id) && l.id <= lastLogId) continue;
      if (num(l.id)) lastLogId = l.id;
      lastLogs.push(l);
    }
    if (lastLogs.length > 600) lastLogs = lastLogs.slice(-600);
    const newest = lastLogs[lastLogs.length - 1];
    if (newest) $("#foot-ticker-text").textContent = newest.msg || "";
    if (currentView === "console" && !$("#sub-logs").hidden) renderLogs();
  }

  function renderLogs() {
    const pane = $("#log-stream");
    const filtered = logFilter === "warn" ? lastLogs.filter(l => l.lvl === "warn" || l.lvl === "error") : lastLogs;
    pane.innerHTML = filtered.slice(-300).map(l => {
      const cls = l.lvl === "error" ? "err" : l.lvl === "warn" ? "warn" : "";
      return `<div class="log-line ${cls}"><span class="log-src">${esc(l.src || "srv")}</span><span class="log-msg">${esc(l.msg || "")}</span></div>`;
    }).join("");
    const scroller = $("#sub-logs");
    if (logAutoScroll && !scroller.hidden) scroller.scrollTop = scroller.scrollHeight;
  }

  /* ---- Requests Monitor ---- */
  async function refreshMonitor() {
    try {
      const r = await fetch("api/monitor", { headers: authHeaders() });
      if (!r.ok) return;
      const d = await r.json();
      monList = Array.isArray(d.requests) ? d.requests : [];
      renderMonitorList();
      if (monSelectedId) {
        const active = monList.find(x => x.id === monSelectedId);
        if (active && (!monSelectedDetail || active.state !== monSelectedDetail.state)) {
          await loadMonitorDetail(monSelectedId);
        }
      }
    } catch {}
  }

  function renderMonitorList() {
    const q = ($("#req-search").value || "").trim().toLowerCase();
    const actN = monList.filter(r => r.state !== "completed" && !r.error).length;
    const errN = monList.filter(r => !!r.error || (r.http_status && r.http_status >= 400)).length;
    $("#rc-all").textContent = String(monList.length);
    $("#rc-act").textContent = String(actN);
    $("#rc-err").textContent = String(errN);

    const rows = monList.filter(r => {
      if (monFilter === "active" && (r.state === "completed" || r.error)) return false;
      if (monFilter === "error" && !r.error && !(r.http_status >= 400)) return false;
      if (q && !`${r.id} ${r.path} ${r.model}`.toLowerCase().includes(q)) return false;
      return true;
    });

    $("#req-list").innerHTML = rows.length ? rows.map(r => {
      const tps = r.timings && num(r.timings.predicted_per_second) ? `${r.timings.predicted_per_second.toFixed(1)} t/s` : r.state;
      const errCls = r.error || (r.http_status >= 400) ? ' style="color:var(--coral)"' : "";
      return `<button type="button" class="req-item" data-rid="${esc(r.id)}" aria-selected="${r.id === monSelectedId}">
        <div class="req-item-top mono"><span${errCls}>${esc(r.id)}</span><span style="color:var(--ether-hi)">${esc(tps)}</span></div>
        <div class="req-item-sub mono"><span>${esc(r.path || "")}</span><span>${fmtTime(r.started_at)}</span></div>
      </button>`;
    }).join("") : `<div class="empty-state">No matching requests.</div>`;
  }

  async function loadMonitorDetail(id) {
    monSelectedId = id;
    renderMonitorList();
    try {
      const r = await fetch(`api/monitor?id=${encodeURIComponent(id)}`, { headers: authHeaders() });
      if (!r.ok) return;
      monSelectedDetail = await r.json();
      renderMonitorDetail();
    } catch {}
  }

  function renderMonitorDetail() {
    const el = $("#req-detail");
    const d = monSelectedDetail;
    if (!d) return;
    const t = d.timings || {};
    const u = d.usage || {};
    const tabs = [
      ["output", "Output"],
      ["reasoning", "Reasoning"],
      ["input", "Input"],
      ["meta", "Timings & JSON"],
    ];
    let bodyText = "";
    if (monDetailTab === "output") {
      const outRaw = typeof d.output === "string" ? d.output : (d.output != null ? JSON.stringify(d.output, null, 2) : (d.response != null ? JSON.stringify(d.response, null, 2) : ""));
      bodyText = outRaw && outRaw.trim() ? outRaw : "(No assistant output emitted)";
    }
    else if (monDetailTab === "reasoning") bodyText = d.reasoning || "(No reasoning trace recorded)";
    else if (monDetailTab === "input") bodyText = typeof d.input === "string" ? d.input : JSON.stringify(d.input ?? "", null, 2);
    else bodyText = JSON.stringify({ state: d.state, http_status: d.http_status, wallclock_s: d.wallclock_s, first_token_s: d.first_token_s, usage: u, timings: t, error: d.error }, null, 2);

    el.innerHTML = `
      <div class="card-head tight">
        <div>
          <div class="kicker">${esc(d.path || "")} · HTTP ${d.http_status || "--"}</div>
          <h2 class="card-title mono">${esc(d.id)} <span class="muted small">(${esc(d.state || "")})</span></h2>
        </div>
        <button type="button" class="mini-btn" id="btn-copy-detail">Copy</button>
      </div>
      <div class="kv-grid mono">
        <div class="kv-box"><div class="kv-k">Decode</div><div class="kv-v" style="color:var(--ether-hi)">${num(t.predicted_per_second) ? `${t.predicted_per_second.toFixed(1)} t/s` : "--"}</div></div>
        <div class="kv-box"><div class="kv-k">Prefill</div><div class="kv-v" style="color:var(--violet-hi)">${num(t.prompt_per_second) ? `${Math.round(t.prompt_per_second)} t/s` : "--"}</div></div>
        <div class="kv-box"><div class="kv-k">Tokens</div><div class="kv-v">${fmtInt(u.prompt_tokens || 0)} in / ${fmtInt(u.completion_tokens || 0)} out</div></div>
        <div class="kv-box"><div class="kv-k">Wall / TTFT</div><div class="kv-v">${num(d.wallclock_s) ? `${d.wallclock_s.toFixed(2)}s` : "--"} / ${num(d.first_token_s) ? `${d.first_token_s.toFixed(2)}s` : "--"}</div></div>
      </div>
      <div class="seg" id="mon-detail-tabs">
        ${tabs.map(([k, lbl]) => `<button type="button" data-dt="${k}" aria-pressed="${monDetailTab === k}">${lbl}</button>`).join("")}
      </div>
      <pre class="req-pre">${esc(bodyText)}</pre>`;

    $("#btn-copy-detail").onclick = async e => {
      const ok = await copyText(bodyText);
      flashButton(e.currentTarget, ok ? "Copied" : "Failed");
    };
    $$("#mon-detail-tabs button").forEach(b => b.onclick = () => { monDetailTab = b.dataset.dt; renderMonitorDetail(); });
  }

  /* ---- Chat Persistence (#6), Tune Popover (#7), Vision/File Attachments (#4), Controls (#5) ---- */
  function loadSavedChats() {
    try {
      const raw = JSON.parse(storeGet(KEY_CHATS) || "null");
      if (raw && Array.isArray(raw.chats)) {
        chatSessions = raw.chats
          .filter(c => c && typeof c === "object" && typeof c.id === "string" && Array.isArray(c.messages))
          .slice(0, MAX_SAVED_CHATS);
        activeChatId = typeof raw.activeId === "string" ? raw.activeId : ((chatSessions[0] && chatSessions[0].id) || null);
        const found = chatSessions.find(c => c.id === activeChatId);
        if (found) chatMsgs = found.messages.map(m => ({ ...m, streaming: false, thinkingLive: false }));
      }
    } catch {
      chatSessions = [];
      activeChatId = null;
    }
    try {
      const t = JSON.parse(storeGet(KEY_TUNE) || "null");
      if (t && typeof t === "object") chatTune = { ...chatTune, ...t };
    } catch {}
    const savedEff = storeGet(KEY_EFFORT);
    if (savedEff && ["none", "low", "medium", "high"].includes(savedEff)) {
      const sel = $("#chat-effort");
      if (sel) sel.value = savedEff;
    }
    updateTuneIndicator();
  }

  function cloneMsgsForMemory(msgs) {
    return msgs.filter(m => m && (m.role === "user" || m.role === "assistant")).map(m => ({
      role: m.role,
      content: m.content || "",
      ...(m.reasoning ? { reasoning: m.reasoning } : {}),
      ...(m.stats ? { stats: m.stats } : {}),
      ...(m.toolNotes && m.toolNotes.length ? { toolNotes: [...m.toolNotes] } : {}),
      ...(Array.isArray(m.images) && m.images.length ? { images: m.images.map(i => ({ ...i })) } : {}),
      ...(Array.isArray(m.files) && m.files.length ? { files: m.files.map(f => ({ ...f })) } : {}),
    }));
  }

  function sanitizeMsgsForStorage(msgs) {
    return cloneMsgsForMemory(msgs).map(m => {
      if (Array.isArray(m.images)) {
        m.images = m.images.map(img => (
          img.dataUrl && img.dataUrl.length <= 4096
            ? { name: img.name || "image", dataUrl: img.dataUrl }
            : { name: img.name || "image", stripped: true }
        ));
      }
      return m;
    });
  }

  function persistChats(targetId = activeChatId, targetMsgs = chatMsgs) {
    if (targetMsgs && targetMsgs.length) {
      const firstUser = targetMsgs.find(m => m.role === "user");
      const titleSrc = (firstUser && firstUser.content)
        ? firstUser.content.replace(/\s+/g, " ").trim()
        : (firstUser && firstUser.files && firstUser.files[0] ? firstUser.files[0].name : "New chat");
      const title = titleSrc.slice(0, 48) + (titleSrc.length > 48 ? "..." : "");
      const model = (lastState && lastState.engine && lastState.engine.model) || "";
      if (!targetId) {
        targetId = `chat_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
        if (targetMsgs === chatMsgs) activeChatId = targetId;
      }
      const existing = chatSessions.find(c => c.id === targetId);
      const entry = {
        id: targetId,
        title: title || "New chat",
        updatedAt: Date.now(),
        model: model || (existing && existing.model) || "",
        messages: cloneMsgsForMemory(targetMsgs), // Keep full in-memory images during this session!
      };
      const idx = chatSessions.findIndex(c => c.id === targetId);
      if (idx >= 0) chatSessions.splice(idx, 1);
      chatSessions.unshift(entry);
      if (chatSessions.length > MAX_SAVED_CHATS) chatSessions = chatSessions.slice(0, MAX_SAVED_CHATS);
    }
    // Write a quota-safe stripped copy to localStorage without mutating in-memory chatSessions
    let toStore = chatSessions.map(c => ({ ...c, messages: sanitizeMsgsForStorage(c.messages || []) }));
    while (toStore.length > 0) {
      if (storeSet(KEY_CHATS, JSON.stringify({ activeId: activeChatId, chats: toStore }))) break;
      toStore.pop();
    }
    if (toStore.length === 0 && !chatSessions.length) {
      storeSet(KEY_CHATS, JSON.stringify({ activeId: null, chats: [] }));
    }
    renderChatSidebar();
  }

  function renderChatSidebar() {
    const ws = $("#chat-workspace");
    if (ws) ws.classList.toggle("sb-closed", !chatSidebarOpen);
    const btn = $("#btn-chat-history");
    if (btn) btn.setAttribute("aria-pressed", String(chatSidebarOpen));
    const bd = $("#chat-sb-backdrop");
    if (bd) bd.hidden = !(chatSidebarOpen && window.innerWidth <= 980);

    const listEl = $("#chat-sb-list");
    if (!listEl) return;
    if (!chatSessions.length) {
      listEl.innerHTML = `<div class="empty-state" style="padding:24px 10px;font-size:12px">Saved chats appear here automatically.</div>`;
      return;
    }
    listEl.innerHTML = chatSessions.map(c => {
      const sel = c.id === activeChatId;
      const turns = Math.ceil((c.messages || []).length / 2);
      const confirming = pendingDeleteChatId === c.id;
      return `<div class="chat-sb-item" role="option" tabindex="0" data-chat-id="${esc(c.id)}" aria-selected="${sel}">
        <div class="chat-sb-meta">
          <div class="chat-sb-title">${esc(c.title || "Untitled")}</div>
          <div class="chat-sb-sub mono">${fmtRelTime(c.updatedAt)} · ${turns} turn${turns === 1 ? "" : "s"}</div>
        </div>
        <button type="button" class="chat-sb-del mono" data-del-chat="${esc(c.id)}" title="${confirming ? "Click again to permanently delete" : "Delete chat"}" aria-label="${confirming ? "Confirm delete chat" : "Delete chat"}"${confirming ? ' style="opacity:1;color:var(--coral);font-size:11px"' : ""}>${confirming ? "Del?" : "&times;"}</button>
      </div>`;
    }).join("");
  }

  function resetComposerStreamState() {
    streamGen++;
    if (chatAbort) { chatAbort.abort(); chatAbort = null; }
    if (streamRaf) { cancelAnimationFrame(streamRaf); streamRaf = 0; }
    if (streamMdTimer) { clearTimeout(streamMdTimer); streamMdTimer = 0; }
    chatStreaming = false;
    const sendBtn = $("#btn-chat-send");
    if (sendBtn) {
      sendBtn.textContent = "Send";
      sendBtn.classList.remove("danger");
      sendBtn.classList.add("primary");
    }
  }

  function cancelEditMode(restore = true) {
    if (!editingBackup) return;
    const bk = editingBackup;
    editingBackup = null;
    $("#chat-edit-bar").hidden = true;
    if (restore) {
      chatMsgs = bk.msgs;
      $("#chat-input").value = bk.draft || "";
      $("#chat-input").dispatchEvent(new Event("input"));
      pendingAttachments = bk.attachments || [];
      renderChat();
      renderAttachmentChips();
      updateVisionWarning();
    }
  }

  function startNewChat() {
    if (chatMsgs.length) persistChats(activeChatId, chatMsgs);
    cancelEditMode(false);
    resetComposerStreamState();
    activeChatId = null;
    chatMsgs = [];
    pendingAttachments = [];
    if (window.innerWidth <= 980) chatSidebarOpen = false;
    renderChatSidebar();
    renderChat();
    renderAttachmentChips();
    updateVisionWarning();
    updateTokenEstimate();
    $("#chat-input")?.focus();
  }

  function selectChatSession(id) {
    if (id === activeChatId) {
      if (window.innerWidth <= 980) { chatSidebarOpen = false; renderChatSidebar(); }
      return;
    }
    if (chatMsgs.length) persistChats(activeChatId, chatMsgs);
    cancelEditMode(false);
    resetComposerStreamState();
    const found = chatSessions.find(c => c.id === id);
    if (!found) return;
    activeChatId = found.id;
    chatMsgs = cloneMsgsForMemory(found.messages || []);
    pendingAttachments = [];
    if (window.innerWidth <= 980) chatSidebarOpen = false;
    renderChatSidebar();
    renderChat();
    renderAttachmentChips();
    updateVisionWarning();
    updateTokenEstimate();
  }

  function deleteChatSession(id) {
    if (pendingDeleteChatId !== id) {
      pendingDeleteChatId = id;
      clearTimeout(pendingDeleteTimer);
      pendingDeleteTimer = setTimeout(() => { pendingDeleteChatId = null; renderChatSidebar(); }, 3200);
      renderChatSidebar();
      return;
    }
    pendingDeleteChatId = null;
    clearTimeout(pendingDeleteTimer);
    if (activeChatId === id) {
      cancelEditMode(false);
      resetComposerStreamState();
      activeChatId = null;
      chatMsgs = [];
    }
    chatSessions = chatSessions.filter(c => c.id !== id);
    const toStore = chatSessions.map(c => ({ ...c, messages: sanitizeMsgsForStorage(c.messages || []) }));
    storeSet(KEY_CHATS, JSON.stringify({ activeId: activeChatId, chats: toStore }));
    renderChatSidebar();
    renderChat();
    updateTokenEstimate();
    showToast("Chat deleted.", "info", 2400);
  }

  function exportChatMarkdown(btn) {
    if (!chatMsgs.length) return;
    const active = chatSessions.find(c => c.id === activeChatId);
    const model = (active && active.model) || (lastState && lastState.engine && lastState.engine.model) || "aether";
    const title = (active && active.title) || "Aether Chat";
    const lines = [
      `# ${title}`,
      "",
      `- **Model:** \`${model}\``,
      `- **Exported:** ${new Date().toISOString()}`,
      "",
    ];
    for (const m of chatMsgs) {
      if (m.role !== "user" && m.role !== "assistant") continue;
      lines.push(m.role === "user" ? "## User" : "## Assistant", "");
      if (m.images && m.images.length) {
        lines.push(m.images.map(i => `_[Attached image: ${i.name || "image"}]_`).join(" "), "");
      }
      if (m.reasoning) {
        lines.push("<details><summary>Reasoning</summary>", "", m.reasoning, "", "</details>", "");
      }
      lines.push(m.content || "", "");
      if (m.files && m.files.length) {
        for (const f of m.files) {
          lines.push(`File \`${f.name}\`:`, `\`\`\`${f.ext || ""}`, f.text || "", "```", "");
        }
      }
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || "chat";
    a.href = URL.createObjectURL(blob);
    a.download = `aether-${slug}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    if (btn) flashButton(btn, "Exported");
  }

  /* ---- Tune Popover (#7) ---- */
  const TUNE_PRESETS = {
    default: { label: "Default", temperature: "", top_p: "", resetMax: true },
    coding: { label: "Coding (0.6)", temperature: "0.6", top_p: "0.95", resetMax: false },
    general: { label: "General (1.0)", temperature: "1.0", top_p: "0.95", resetMax: false },
    det: { label: "Deterministic (0.0)", temperature: "0", top_p: "1", resetMax: false },
  };

  function updateTuneIndicator() {
    const parts = [];
    if (chatTune.temperature !== "") parts.push(`temp=${chatTune.temperature}`);
    if (chatTune.top_p !== "") parts.push(`top_p=${chatTune.top_p}`);
    if (chatTune.max_tokens !== "") parts.push(`max_tok=${chatTune.max_tokens}`);
    if ((chatTune.system_prompt || "").trim()) parts.push("system prompt set");
    const dot = $("#tune-dot");
    if (dot) dot.hidden = parts.length === 0;
    const btn = $("#btn-chat-tune");
    if (btn) btn.title = parts.length ? `Active overrides: ${parts.join(", ")}` : "Sampling parameters, presets, and system prompt";
  }

  function saveTune() {
    storeSet(KEY_TUNE, JSON.stringify(chatTune));
    updateTuneIndicator();
  }

  function clampTuneValue(key, raw) {
    const s = String(raw ?? "").trim();
    if (s === "") return "";
    const n = Number(s);
    if (!Number.isFinite(n)) return "";
    if (key === "temperature") return String(Math.max(0, Math.min(2, n)));
    if (key === "top_p") return String(Math.max(0.05, Math.min(1, n)));
    if (key === "max_tokens") return n <= 0 ? "" : String(Math.min(262144, Math.round(n)));
    return s;
  }

  function renderTunePopover() {
    const pop = $("#pop-tune");
    const btnRect = $("#btn-chat-tune")?.getBoundingClientRect();
    pop.classList.toggle("align-left", Boolean(btnRect && btnRect.right < 350));

    pop.innerHTML = `
      <div class="conn-head">
        <span class="kicker">SAMPLING &amp; SYSTEM PROMPT</span>
        <button type="button" class="mini-btn" id="btn-tune-reset">Reset</button>
      </div>
      <div class="tune-presets">
        ${Object.entries(TUNE_PRESETS).map(([k, p]) =>
          `<button type="button" class="tune-preset${chatTune.preset === k ? " active" : ""}" data-preset="${k}">${esc(p.label)}</button>`
        ).join("")}
      </div>
      <div class="tune-grid mono">
        <label class="tune-field">
          <span>Temp</span>
          <input type="number" id="tune-temp" step="0.05" min="0" max="2" placeholder="auto" value="${esc(chatTune.temperature)}">
        </label>
        <label class="tune-field">
          <span>Top-P</span>
          <input type="number" id="tune-topp" step="0.05" min="0.05" max="1" placeholder="auto" value="${esc(chatTune.top_p)}">
        </label>
        <label class="tune-field">
          <span>Max Tok</span>
          <input type="number" id="tune-maxtok" step="256" min="0" max="262144" placeholder="auto" value="${esc(chatTune.max_tokens)}">
        </label>
      </div>
      <label class="tune-field">
        <span class="mono">System Prompt (optional)</span>
        <textarea id="tune-sys" class="tune-sys" placeholder="Prepend custom system instructions to every turn...">${esc(chatTune.system_prompt || "")}</textarea>
      </label>`;

    $$(".tune-preset", pop).forEach(b => b.onclick = () => {
      const k = b.dataset.preset;
      const p = TUNE_PRESETS[k];
      if (!p) return;
      chatTune.preset = k;
      chatTune.temperature = p.temperature;
      chatTune.top_p = p.top_p;
      if (p.resetMax) chatTune.max_tokens = "";
      saveTune();
      renderTunePopover();
    });
    $("#btn-tune-reset", pop).onclick = () => {
      chatTune = { preset: "default", temperature: "", top_p: "", max_tokens: "", system_prompt: "" };
      saveTune();
      renderTunePopover();
    };
    const bindNum = (sel, key) => {
      const inp = $(sel, pop);
      inp.oninput = e => {
        chatTune[key] = e.target.value;
        chatTune.preset = "custom";
        $$(".tune-preset", pop).forEach(x => x.classList.remove("active"));
        saveTune();
      };
      inp.onblur = e => {
        const clamped = clampTuneValue(key, e.target.value);
        chatTune[key] = clamped;
        e.target.value = clamped;
        saveTune();
      };
    };
    bindNum("#tune-temp", "temperature");
    bindNum("#tune-topp", "top_p");
    bindNum("#tune-maxtok", "max_tokens");
    $("#tune-sys", pop).oninput = e => {
      chatTune.system_prompt = e.target.value;
      saveTune();
    };
  }

  /* ---- Vision & File Attachments (#4) + Chat Status / Token Est ---- */
  function renderAttachmentChips() {
    const bar = $("#chat-attach-bar");
    if (!bar) return;
    if (!pendingAttachments.length) {
      bar.hidden = true;
      bar.innerHTML = "";
      updateTokenEstimate();
      return;
    }
    bar.hidden = false;
    bar.innerHTML = pendingAttachments.map((att, i) => {
      if (att.kind === "image") {
        return `<span class="attach-chip mono" title="${esc(att.name)}">
          <img src="${esc(att.dataUrl)}" alt="">
          <span class="attach-name">${esc(att.name)}</span>
          <button type="button" data-rm-att="${i}" aria-label="Remove attachment">&times;</button>
        </span>`;
      }
      const lines = (att.text || "").split("\n").length;
      return `<span class="attach-chip mono" title="${esc(att.name)} (${lines} lines)">
        <span class="attach-name">${esc(att.name)} (${lines}L)</span>
        <button type="button" data-rm-att="${i}" aria-label="Remove attachment">&times;</button>
      </span>`;
    }).join("");
    updateTokenEstimate();
  }

  function updateVisionWarning() {
    const warn = $("#chat-vision-warn");
    if (!warn) return;
    const hasImages = pendingAttachments.some(a => a.kind === "image");
    const eng = (lastState && lastState.engine) || {};
    const hasModel = Boolean(eng.model);
    const hasVision = Boolean(eng.has_vision);
    if (!hasImages || hasVision) {
      warn.hidden = true;
      return;
    }
    warn.hidden = false;
    warn.textContent = hasModel
      ? "Loaded model is text-only (vision off). To send images, open Models -> Load Settings -> Vision Encoder on a vision-capable pack (e.g. Inkling-2)."
      : "No model loaded yet. Open Models to load a vision-capable pack (e.g. Inkling-2) before sending images.";
  }

  function updateChatStatusBanner() {
    const el = $("#chat-status-banner");
    if (!el) return;
    const eng = (lastState && lastState.engine) || {};
    const live = (lastState && lastState.live) || {};
    const isAsleep = Boolean(eng.asleep) || live.state === "asleep";
    if (isAsleep) {
      el.hidden = false;
      el.innerHTML = `<span>Model is asleep (VRAM freed). Wake it to resume chatting.</span><button type="button" class="mini-btn" id="btn-chat-wake">Wake Model</button>`;
      $("#btn-chat-wake", el).onclick = () => triggerSleepWake(true);
    } else if (!eng.model && lastState && lastState.startup && lastState.startup.state === "ready") {
      el.hidden = false;
      el.innerHTML = `<span>No model loaded yet. Load a .aether pack from Models to start chatting.</span><button type="button" class="mini-btn" id="btn-chat-open-models">Open Models</button>`;
      $("#btn-chat-open-models", el).onclick = () => { userPickedView = true; setView("models"); };
    } else {
      el.hidden = true;
    }
  }

  function updateTokenEstimate() {
    const estEl = $("#chat-token-est");
    const miniEl = $("#chat-mini-ctx");
    const eng = (lastState && lastState.engine) || {};
    const maxCtx = eng.max_context || 0;
    let totalChars = (chatTune.system_prompt || "").length;
    for (const m of chatMsgs) {
      totalChars += (m.content || "").length;
      if (Array.isArray(m.files)) {
        for (const f of m.files) totalChars += (f.text || "").length;
      }
    }
    const draftChars = ($("#chat-input")?.value || "").length
      + pendingAttachments.filter(a => a.kind === "text").reduce((acc, f) => acc + (f.text || "").length, 0);
    const estConv = Math.round(totalChars / 4);
    const estDraft = Math.round(draftChars / 4);
    if (estEl) {
      estEl.textContent = estDraft > 0 ? `~${fmtInt(estDraft)} draft tok` : "";
    }
    if (miniEl) {
      if (estConv > 0 && maxCtx > 0) {
        miniEl.textContent = `~${AetherViz.fmtK(estConv)} / ${AetherViz.fmtK(maxCtx)} tok`;
      } else if (maxCtx > 0) {
        miniEl.textContent = `${AetherViz.fmtK(maxCtx)} ctx`;
      } else {
        miniEl.textContent = "";
      }
    }
  }

  async function ingestFiles(fileList) {
    const files = Array.from(fileList || []);
    const rejected = [];
    for (const file of files) {
      if (file.type && file.type.startsWith("image/")) {
        const curImgs = pendingAttachments.filter(a => a.kind === "image").length;
        if (curImgs >= MAX_ATTACH_IMAGES) {
          rejected.push(`${file.name} (max ${MAX_ATTACH_IMAGES} images)`);
          continue;
        }
        if (file.size > MAX_IMAGE_BYTES) {
          rejected.push(`${file.name} (>10 MiB)`);
          continue;
        }
        const dataUrl = await new Promise((resolve, reject) => {
          const fr = new FileReader();
          fr.onload = () => resolve(String(fr.result || ""));
          fr.onerror = () => reject(new Error("read failed"));
          fr.readAsDataURL(file);
        }).catch(() => "");
        if (dataUrl) {
          pendingAttachments.push({ kind: "image", name: file.name || "pasted-image.png", size: file.size, dataUrl });
        }
      } else {
        if (file.size > MAX_TEXT_FILE_BYTES) {
          rejected.push(`${file.name} (>256 KiB)`);
          continue;
        }
        const txt = await file.text().catch(() => null);
        if (txt !== null && !txt.includes("\u0000")) {
          const ext = (file.name.split(".").pop() || "txt").toLowerCase().replace(/[^a-z0-9]/g, "");
          pendingAttachments.push({ kind: "text", name: file.name, size: file.size, text: txt, ext });
        } else {
          rejected.push(`${file.name} (binary file)`);
        }
      }
    }
    if (rejected.length) {
      showToast(`Skipped ${rejected.length} file${rejected.length === 1 ? "" : "s"}: ${rejected.slice(0, 3).join(", ")}`, "err", 4500);
    }
    renderAttachmentChips();
    updateVisionWarning();
  }

  /* ---- Chat Studio Rendering & Streaming ---- */
  const DOCS_SYSTEM = "You are Aether's built-in console assistant for Hadrian Labs' Blackwell inference engine. Use your tools (`live_state`, `search_docs`, `read_doc`) to answer accurately about this server's live state, hardware, flags, and configuration. Keep replies concise.";
  const DOCS_TOOLS = [
    { type: "function", function: { name: "live_state", description: "Return live Aether telemetry: model, GPUs, VRAM, context, decode/prefill TPS, expert residency.", parameters: { type: "object", properties: {} } } },
    { type: "function", function: { name: "search_docs", description: "Search Aether docs/ markdown pages.", parameters: { type: "object", properties: { query: { type: "string" } }, required: ["query"] } } },
    { type: "function", function: { name: "read_doc", description: "Read an Aether doc page relative to docs/ (e.g. quick-start.md, flags.md).", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  ];

  async function probeDocs() {
    try {
      const r = await fetch("api/docs/search?q=aether", { headers: authHeaders() });
      docsAvailable = r.ok;
    } catch { docsAvailable = false; }
    const btn = $("#btn-chat-docs");
    if (btn) btn.hidden = !docsAvailable;
  }

  function renderChat() {
    const feed = $("#chat-feed");
    const exportBtn = $("#btn-chat-export");
    if (exportBtn) exportBtn.disabled = !chatMsgs.length;

    if (!chatMsgs.length) {
      feed.innerHTML = `<div class="chat-empty">
        <img src="web/aether-mark.svg" alt="" width="48" height="48">
        <h2>AETHER</h2>
        <p>Direct streaming chat against your local Blackwell engine with live telemetry, reasoning fold, vision/file drop, and saved chats.</p>
        <div class="prompt-pills">
          <button type="button" class="prompt-pill" data-p="Write a fast Rust function to compute an in-place 16-point Walsh-Hadamard transform.">Fast Rust FWHT-16</button>
          <button type="button" class="prompt-pill" data-p="Explain why Mixture-of-Experts models benefit from dual-GPU peer residency on 16 GB cards in 4 bullets.">MoE Dual-GPU Peer</button>
          <button type="button" class="prompt-pill" data-p="Solve: If 3x + 7 = 2(x + 11), find x^2 - 5x and verify step by step.">Quick Math Check</button>
        </div>
      </div>`;
      $$(".prompt-pill", feed).forEach(b => b.onclick = () => { $("#chat-input").value = b.dataset.p; sendChat(); });
      return;
    }

    const visible = chatMsgs.map((m, idx) => ({ m, idx })).filter(({ m }) => m.role === "user" || m.role === "assistant");
    const lastVisibleIdx = visible.length ? visible[visible.length - 1].idx : -1;

    feed.textContent = "";
    const frag = document.createDocumentFragment();

    for (const { m, idx } of visible) {
      const wrap = document.createElement("div");
      wrap.className = `msg-wrap ${m.role}`;
      wrap.dataset.msgIdx = String(idx);

      if (m.role === "user") {
        const bubble = document.createElement("div");
        bubble.className = "msg-bubble";
        if (Array.isArray(m.images) && m.images.length) {
          const imgRow = document.createElement("div");
          imgRow.className = "msg-images";
          for (const im of m.images) {
            if (im.dataUrl) {
              const img = document.createElement("img");
              img.src = im.dataUrl;
              img.alt = im.name || "attachment";
              imgRow.appendChild(img);
            } else {
              const stub = document.createElement("span");
              stub.className = "msg-img-stub";
              stub.title = "Image payload was not persisted across page reload; re-attach if needed for follow-ups";
              stub.textContent = `[Image not cached across reload: ${im.name || "image"}]`;
              imgRow.appendChild(stub);
            }
          }
          bubble.appendChild(imgRow);
        }
        if (m.content) {
          const txtDiv = document.createElement("div");
          txtDiv.textContent = m.content;
          bubble.appendChild(txtDiv);
        }
        if (Array.isArray(m.files) && m.files.length) {
          const filesDiv = document.createElement("div");
          filesDiv.className = "msg-files";
          for (const f of m.files) {
            const det = document.createElement("details");
            det.className = "msg-file-box";
            const sum = document.createElement("summary");
            const lineCount = (f.text || "").split("\n").length;
            sum.textContent = `${f.name} (${lineCount} lines)`;
            const pre = document.createElement("pre");
            pre.textContent = f.text || "";
            det.appendChild(sum);
            det.appendChild(pre);
            filesDiv.appendChild(det);
          }
          bubble.appendChild(filesDiv);
        }
        wrap.appendChild(bubble);

        const footRow = document.createElement("div");
        footRow.className = "msg-foot-row";
        footRow.innerHTML = `<div class="msg-actions">
          <button type="button" class="msg-act-btn" data-msg-act="copy" data-idx="${idx}">Copy</button>
          <button type="button" class="msg-act-btn" data-msg-act="edit" data-idx="${idx}" ${chatStreaming ? "disabled" : ""}>Edit &amp; Resend</button>
        </div>`;
        wrap.appendChild(footRow);
      } else {
        const bubble = document.createElement("div");
        bubble.className = "msg-bubble";
        if (m.toolNotes && m.toolNotes.length) {
          const tn = document.createElement("div");
          tn.className = "msg-tool-note";
          tn.textContent = m.toolNotes.join(" · ");
          bubble.appendChild(tn);
        }
        if (m.reasoning) {
          const det = document.createElement("details");
          det.className = "think-box";
          if (m.thinkingLive) det.open = true;
          const sum = document.createElement("summary");
          sum.textContent = `${m.thinkingLive ? "Thinking..." : "Reasoning"} (${fmtInt(Math.max(1, Math.round(m.reasoning.length / 4)))} est. tok)`;
          const tb = document.createElement("div");
          tb.className = "think-body";
          tb.textContent = m.reasoning;
          det.appendChild(sum);
          det.appendChild(tb);
          bubble.appendChild(det);
        }
        const bodyDiv = document.createElement("div");
        bodyDiv.className = "msg-body";
        if (m.content) {
          renderMdInto(bodyDiv, m.content);
        } else if (m.streaming) {
          bodyDiv.innerHTML = `<span class="mono muted">Generating...</span>`;
        } else if (m.aborted) {
          bodyDiv.innerHTML = `<span class="mono muted">(Stopped)</span>`;
        }
        bubble.appendChild(bodyDiv);
        wrap.appendChild(bubble);

        const footRow = document.createElement("div");
        footRow.className = "msg-foot-row";
        const statsHtml = m.stats ? `<div class="msg-foot">
          <span>${m.stats.tps ? `${m.stats.tps.toFixed(1)} tok/s` : ""}</span>
          <span>${m.stats.tokens ? `${m.stats.tokens} tok` : ""}</span>
          <span>${m.stats.ttft ? `TTFT ${m.stats.ttft.toFixed(2)}s` : ""}</span>
        </div>` : `<div class="msg-foot"></div>`;
        const canRegen = !chatStreaming && idx === lastVisibleIdx;
        footRow.innerHTML = `${statsHtml}<div class="msg-actions">
          <button type="button" class="msg-act-btn" data-msg-act="copy" data-idx="${idx}">Copy MD</button>
          ${canRegen ? `<button type="button" class="msg-act-btn" data-msg-act="regen" data-idx="${idx}">Regenerate</button>` : ""}
        </div>`;
        wrap.appendChild(footRow);
      }
      frag.appendChild(wrap);
    }

    feed.appendChild(frag);
    feed.scrollTop = feed.scrollHeight;
  }

  let streamRaf = 0;
  let lastMdAt = 0;
  let streamMdTimer = 0;

  function paintStreamingAssistant(assistant, myGen) {
    if (myGen !== streamGen) return;
    const feed = $("#chat-feed");
    const wraps = $$(".msg-wrap.assistant", feed);
    const wrap = wraps[wraps.length - 1];
    if (!wrap) { renderChat(); return; }
    const bubble = $(".msg-bubble", wrap);
    if (!bubble) { renderChat(); return; }
    const stickBottom = (feed.scrollHeight - feed.scrollTop - feed.clientHeight) < 80;

    if (assistant.reasoning) {
      let box = $(".think-box", bubble);
      if (!box) {
        box = document.createElement("details");
        box.className = "think-box";
        box.open = true;
        box.innerHTML = `<summary></summary><div class="think-body"></div>`;
        const bodyEl = $(".msg-body", bubble);
        bubble.insertBefore(box, bodyEl || null);
      }
      if (!assistant.thinkingLive && box.dataset.autoClosed !== "1") {
        box.open = false;
        box.dataset.autoClosed = "1";
      }
      const sum = $("summary", box);
      if (sum) sum.textContent = `${assistant.thinkingLive ? "Thinking..." : "Reasoning"} (${fmtInt(Math.max(1, Math.round(assistant.reasoning.length / 4)))} est. tok)`;
      const tb = $(".think-body", box);
      if (tb) {
        tb.textContent = assistant.reasoning;
        if (assistant.thinkingLive) tb.scrollTop = tb.scrollHeight;
      }
    }

    const bodyEl = $(".msg-body", bubble);
    if (bodyEl && assistant.content) {
      const now = performance.now();
      if (now - lastMdAt >= 85 || assistant.content.length < 400) {
        lastMdAt = now;
        renderMdInto(bodyEl, assistant.content);
      } else if (!streamMdTimer) {
        streamMdTimer = setTimeout(() => {
          streamMdTimer = 0;
          if (myGen === streamGen && assistant.streaming) paintStreamingAssistant(assistant, myGen);
        }, 85);
      }
    }
    if (stickBottom) feed.scrollTop = feed.scrollHeight;
  }

  function scheduleStreamPaint(assistant, myGen) {
    if (myGen !== streamGen || streamRaf) return;
    streamRaf = requestAnimationFrame(() => {
      streamRaf = 0;
      paintStreamingAssistant(assistant, myGen);
    });
  }

  async function execDocTool(name, args, signal) {
    if (name === "live_state") {
      const d = lastState || {};
      return JSON.stringify({
        engine: d.engine,
        live: d.live,
        hardware_static: d.hardware_static,
        gpus: (d.hardware || {}).gpus,
        best: d.best,
      });
    }
    if (name === "search_docs") {
      const r = await fetch(`api/docs/search?q=${encodeURIComponent(args.query || "")}`, { headers: authHeaders(), signal });
      return await r.text();
    }
    if (name === "read_doc") {
      const r = await fetch(`api/docs/read?path=${encodeURIComponent(args.path || "")}`, { headers: authHeaders(), signal });
      return await r.text();
    }
    return `Unknown tool: ${name}`;
  }

  function composeUserTextForApi(m) {
    let txt = m.content || "";
    if (Array.isArray(m.files) && m.files.length) {
      const blocks = m.files.map(f => `File \`${f.name}\`:\n\`\`\`${f.ext || ""}\n${f.text || ""}\n\`\`\``).join("\n\n");
      txt = txt ? `${txt}\n\n${blocks}` : blocks;
    }
    return txt;
  }

  function buildApiMessage(m) {
    if (m.role === "user") {
      const text = composeUserTextForApi(m);
      const liveImgs = Array.isArray(m.images) ? m.images.filter(im => im.dataUrl) : [];
      if (liveImgs.length) {
        const parts = [];
        if (text) parts.push({ type: "text", text });
        for (const im of liveImgs) parts.push({ type: "image_url", image_url: { url: im.dataUrl } });
        return { role: "user", content: parts };
      }
      return { role: "user", content: text };
    }
    return { role: m.role, content: m.content };
  }

  async function runChatGeneration() {
    const myGen = ++streamGen;
    const mySessionId = activeChatId || `chat_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    activeChatId = mySessionId;
    const myMsgs = chatMsgs;

    const assistant = { role: "assistant", content: "", reasoning: "", streaming: true, thinkingLive: false, aborted: false, toolNotes: [], stats: null };
    myMsgs.push(assistant);
    chatStreaming = true;
    $("#btn-chat-send").textContent = "Stop";
    $("#btn-chat-send").classList.replace("primary", "danger");
    persistChats(mySessionId, myMsgs);
    renderChat();

    const ctrl = new AbortController();
    chatAbort = ctrl;
    const model = (lastState && lastState.engine && lastState.engine.model) || "aether";
    const effort = $("#chat-effort").value;
    const useDocs = chatDocsOn && docsAvailable;

    try {
      const apiMsgs = [];
      const sysParts = [];
      if (useDocs) sysParts.push(DOCS_SYSTEM);
      if ((chatTune.system_prompt || "").trim()) sysParts.push(chatTune.system_prompt.trim());
      if (sysParts.length) apiMsgs.push({ role: "system", content: sysParts.join("\n\n") });
      for (const m of myMsgs.slice(0, -1)) apiMsgs.push(buildApiMessage(m));

      for (let round = 0; round < (useDocs ? 4 : 1); round++) {
        if (myGen !== streamGen) return;
        const t0 = performance.now();
        let firstAt = null;
        const payload = {
          model,
          messages: apiMsgs,
          stream: true,
          reasoning_effort: effort,
        };
        const tVal = clampTuneValue("temperature", chatTune.temperature);
        const pVal = clampTuneValue("top_p", chatTune.top_p);
        const mVal = clampTuneValue("max_tokens", chatTune.max_tokens);
        if (tVal !== "") payload.temperature = Number(tVal);
        if (pVal !== "") payload.top_p = Number(pVal);
        if (mVal !== "") payload.max_tokens = Number(mVal);
        if (useDocs && round < 3) payload.tools = DOCS_TOOLS;

        const r = await fetch("v1/chat/completions", {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify(payload),
          signal: ctrl.signal,
        });
        if (!r.ok) {
          const errTxt = await r.text();
          throw new Error(parseErrText(errTxt, r.status));
        }

        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = "", toolCalls = {}, timings = null, usage = null;
        while (true) {
          const { done, value } = await reader.read();
          if (done || myGen !== streamGen) break;
          buf += dec.decode(value, { stream: true });
          let nl;
          while ((nl = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!line.startsWith("data:")) continue;
            const raw = line.slice(5).trim();
            if (raw === "[DONE]") continue;
            let j;
            try { j = JSON.parse(raw); } catch { continue; }
            if (j.error) {
              throw new Error(j.error.message || (typeof j.error === "string" ? j.error : "Stream error"));
            }
            if (j.timings) timings = j.timings;
            if (j.usage) usage = j.usage;
            const ch = j.choices && j.choices[0];
            const delta = ch && ch.delta;
            if (!delta) continue;
            if (delta.reasoning_content) {
              if (!firstAt) firstAt = performance.now();
              assistant.thinkingLive = true;
              assistant.reasoning += delta.reasoning_content;
              scheduleStreamPaint(assistant, myGen);
            }
            if (delta.content) {
              if (!firstAt) firstAt = performance.now();
              assistant.thinkingLive = false;
              assistant.content += delta.content;
              scheduleStreamPaint(assistant, myGen);
            }
            if (Array.isArray(delta.tool_calls)) {
              for (const tc of delta.tool_calls) {
                const slot = toolCalls[tc.index] || (toolCalls[tc.index] = { id: tc.id || `tc_${tc.index}`, type: "function", function: { name: "", arguments: "" } });
                if (tc.id) slot.id = tc.id;
                if (tc.function?.name) slot.function.name += tc.function.name;
                if (tc.function?.arguments) slot.function.arguments += tc.function.arguments;
              }
            }
          }
        }

        if (myGen !== streamGen) return;
        const calls = Object.values(toolCalls);
        if (calls.length && useDocs) {
          apiMsgs.push({ role: "assistant", content: assistant.content || null, tool_calls: calls });
          for (const c of calls) {
            assistant.toolNotes.push(`tool: ${c.function.name}`);
            if (myGen === streamGen) renderChat();
            let args = {};
            try { args = JSON.parse(c.function.arguments || "{}"); } catch {}
            const out = await execDocTool(c.function.name, args, ctrl.signal);
            apiMsgs.push({ role: "tool", tool_call_id: c.id, content: out });
          }
          continue;
        }

        const elapsed = (performance.now() - t0) / 1000;
        const toks = (timings && timings.predicted_n) || (usage && usage.completion_tokens) || 0;
        const tps = (timings && timings.predicted_per_second) || (toks > 0 && elapsed > 0 ? toks / elapsed : 0);
        assistant.stats = { tps, tokens: toks, ttft: firstAt ? (firstAt - t0) / 1000 : null };
        break;
      }
    } catch (e) {
      if (e.name === "AbortError") {
        assistant.aborted = true;
      } else {
        assistant.content += (assistant.content ? "\n\n" : "") + `> **Error:** ${e.message}`;
      }
    } finally {
      assistant.streaming = false;
      assistant.thinkingLive = false;
      if (myGen === streamGen) {
        if (streamRaf) { cancelAnimationFrame(streamRaf); streamRaf = 0; }
        if (streamMdTimer) { clearTimeout(streamMdTimer); streamMdTimer = 0; }
        chatStreaming = false;
        chatAbort = null;
        $("#btn-chat-send").textContent = "Send";
        $("#btn-chat-send").classList.replace("danger", "primary");
        persistChats(mySessionId, myMsgs);
        renderChat();
        updateTokenEstimate();
      }
    }
  }

  async function sendChat() {
    if (chatStreaming) { chatAbort?.abort(); return; }
    const eng = (lastState && lastState.engine) || {};
    const live = (lastState && lastState.live) || {};
    if (!eng.model && lastState && lastState.startup && lastState.startup.state === "ready") {
      showToast("No model loaded yet. Open Models to load a .aether pack first.", "err");
      return;
    }
    if (Boolean(eng.asleep) || live.state === "asleep") {
      showToast("Model is asleep. Click Wake Model before sending a message.", "err");
      return;
    }
    const ta = $("#chat-input");
    const text = ta.value.trim();
    const textFiles = pendingAttachments.filter(a => a.kind === "text").map(f => ({ name: f.name, ext: f.ext || "", text: f.text }));
    const images = pendingAttachments.filter(a => a.kind === "image").map(a => ({ name: a.name, dataUrl: a.dataUrl }));
    if (!text && !textFiles.length && !images.length) return;

    if (editingBackup) {
      chatMsgs = editingBackup.msgs.slice(0, editingBackup.idx);
      editingBackup = null;
      $("#chat-edit-bar").hidden = true;
    }

    ta.value = "";
    ta.style.height = "auto";
    pendingAttachments = [];
    renderAttachmentChips();
    updateVisionWarning();

    const userMsg = { role: "user", content: text };
    if (images.length) userMsg.images = images;
    if (textFiles.length) userMsg.files = textFiles;
    chatMsgs.push(userMsg);
    await runChatGeneration();
  }

  /* ---- Bench & Share Modal ---- */
  async function loadMarkImg() {
    const svg = await (await fetch("web/aether-mark.svg")).text();
    const img = new Image();
    img.src = "data:image/svg+xml;base64," + btoa(unescape(encodeURIComponent(svg)));
    await img.decode();
    return img;
  }

  function hwSummaryStrings() {
    const st = (lastState && lastState.hardware_static) || {};
    const gpus = Array.isArray(st.gpus) ? st.gpus : [];
    const gpuNames = gpus.map(g => (g.name || "").replace(/^NVIDIA GeForce\s+/i, "")).filter(Boolean);
    const gpuStr = gpuNames.length > 1 && gpuNames.every(n => n === gpuNames[0])
      ? `${gpuNames.length}x ${gpuNames[0]}`
      : gpuNames.join(" + ");
    const ram = lastState && lastState.hardware && num(lastState.hardware.ram_total)
      ? `${Math.round(lastState.hardware.ram_total / (1024 ** 3))} GB RAM` : "";
    const cpuStr = [st.cores ? `${st.cores}-Core CPU` : "", ram, st.cuda ? `CUDA ${st.cuda}` : ""].filter(Boolean).join(" · ");
    const eng = (lastState && lastState.engine) || {};
    const build = eng.version ? `Aether v${eng.version}${eng.commit ? ` (${eng.commit.slice(0, 7)})` : ""}` : "Aether";
    return { model: eng.model || "Aether Model", gpu: gpuStr, cpu: cpuStr, build };
  }

  async function openBenchShareModal() {
    const host = $("#ae-modal");
    host.hidden = false;
    let mode = lastBench ? "bench" : "best";
    let running = false;
    let benchAbort = null;
    let curBlob = null;
    let curBlobUrl = null;

    host.innerHTML = `<div class="modal-card wide" role="dialog" aria-modal="true" aria-label="Aether Benchmark and Share Card">
      <div class="modal-head">
        <h3>Bench &amp; Share Card</h3>
        <div style="display:flex;gap:8px;align-items:center">
          <div class="seg" id="sh-mode">
            <button type="button" data-m="best" aria-pressed="${mode === "best"}">Best Session</button>
            <button type="button" data-m="bench" aria-pressed="${mode === "bench"}">Quick Bench</button>
          </div>
          <button type="button" class="mini-btn" id="sh-close">Close</button>
        </div>
      </div>
      <div class="bench-prog" id="sh-bench-prog" ${mode === "bench" ? "" : "hidden"}>
        <div class="bench-cell"><div class="k">Conversation</div><div class="v" id="bp-conv">--</div></div>
        <div class="bench-cell"><div class="k">Structured JSON</div><div class="v" id="bp-struct">--</div></div>
        <div class="bench-cell"><div class="k">Prose</div><div class="v" id="bp-prose">--</div></div>
        <div class="bench-cell"><div class="k">Prefill</div><div class="v" id="bp-prefill">--</div></div>
      </div>
      <canvas id="sh-canvas" class="share-preview" width="1200" height="630"></canvas>
      <div class="modal-actions">
        <span class="mono muted small" id="sh-status">Original Aether 1200x630 PNG export</span>
        <div class="right">
          <button type="button" class="ae-btn" id="sh-run-bench">Run Quick Bench</button>
          <button type="button" class="ae-btn" id="sh-copy">Copy PNG</button>
          <a class="ae-btn primary" id="sh-dl" download="aether-card.png" href="#" style="text-decoration:none">Download PNG</a>
        </div>
      </div>
    </div>`;

    const close = () => {
      benchAbort?.abort();
      if (curBlobUrl) { URL.revokeObjectURL(curBlobUrl); curBlobUrl = null; }
      activeModalClose = null;
      host.hidden = true;
      host.innerHTML = "";
    };
    activeModalClose = close;
    $("#sh-close", host).onclick = close;
    host.onclick = e => { if (e.target === host) close(); };

    const markImg = await loadMarkImg().catch(() => null);
    await Promise.all(['600 44px Geist', '500 32px Geist', '600 26px "Geist Mono"'].map(f => document.fonts.load(f))).catch(() => {});

    const paint = () => {
      const info = hwSummaryStrings();
      const best = (lastState && lastState.best) || {};
      const live = (lastState && lastState.live) || {};
      const reqs = (lastState && lastState.requests) || [];
      const bestDec = (best.decode && best.decode.tok_s) || Math.max(0, ...reqs.map(r => r.decode_tok_s || 0)) || null;
      const bestPre = (best.prefill && best.prefill.tok_s) || live.prefill_tok_s_mean || null;
      const canvas = $("#sh-canvas", host);
      if (!canvas) return;
      AetherViz.drawShareCard(canvas, {
        ...info,
        markImg,
        dec: bestDec,
        pre: bestPre,
        bench: mode === "bench" ? lastBench : null,
        date: new Date().toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }),
      });
      if (lastBench && lastBench.rows) {
        for (const k of ["conv", "struct", "prose", "prefill"]) {
          const el = $(`#bp-${k}`, host);
          if (el && lastBench.rows[k]) el.textContent = `${k === "prefill" ? Math.round(lastBench.rows[k].tps) : lastBench.rows[k].tps.toFixed(1)} t/s`;
        }
      }
      canvas.toBlob(b => {
        if (!b || !$("#sh-dl", host)) return;
        curBlob = b;
        if (curBlobUrl) URL.revokeObjectURL(curBlobUrl);
        curBlobUrl = URL.createObjectURL(b);
        const a = $("#sh-dl", host);
        a.href = curBlobUrl;
        a.download = "aether-" + info.model.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") + ".png";
      }, "image/png");
    };

    $$("#sh-mode button", host).forEach(b => b.onclick = () => {
      mode = b.dataset.m;
      $$("#sh-mode button", host).forEach(x => x.setAttribute("aria-pressed", String(x.dataset.m === mode)));
      $("#sh-bench-prog", host).hidden = mode !== "bench";
      paint();
    });

    $("#sh-copy", host).onclick = async () => {
      try {
        await navigator.clipboard.write([new ClipboardItem({ "image/png": curBlob })]);
        $("#sh-status", host).textContent = "Copied PNG to clipboard.";
      } catch {
        $("#sh-status", host).textContent = "Clipboard image copy unavailable; use Download PNG.";
      }
    };

    $("#sh-run-bench", host).onclick = async () => {
      if (running) { benchAbort?.abort(); return; }
      running = true;
      mode = "bench";
      $$("#sh-mode button", host).forEach(x => x.setAttribute("aria-pressed", String(x.dataset.m === "bench")));
      $("#sh-bench-prog", host).hidden = false;
      $("#sh-run-bench", host).textContent = "Stop Bench";
      benchAbort = new AbortController();
      const info = hwSummaryStrings();
      const rows = {};
      const longCtx = "Blackwell tensor-core scheduling balances NVFP4 weights, MXFP8 expert promotion, and asynchronous DMA across PCIe lanes. ".repeat(140);
      const tests = [
        ["conv", "Summarize how speculative decoding accelerates local LLM generation in 100 words.", 128],
        ["struct", "Return a valid JSON object listing 6 planets with name, radius_km, moons, and rings_bool fields.", 160],
        ["prose", "Write a crisp 140-word technical note describing an orbital observatory orbiting Europa.", 180],
        ["prefill", longCtx + "\nCount the main hardware mechanisms listed above in one sentence.", 32],
      ];
      try {
        for (const [id, prompt, maxTok] of tests) {
          const cell = $(`#bp-${id}`, host);
          if (cell) cell.textContent = "running...";
          const stEl = $("#sh-status", host);
          if (stEl) stEl.textContent = `Running ${id} benchmark...`;
          const r = await fetch("v1/chat/completions", {
            method: "POST",
            headers: authHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ model: info.model, messages: [{ role: "user", content: prompt }], temperature: 0, seed: 42, max_tokens: maxTok, reasoning_effort: "none" }),
            signal: benchAbort.signal,
          });
          if (!r.ok) throw new Error(parseErrText(await r.text(), r.status));
          const j = await r.json();
          const t = j.timings || {};
          const tps = id === "prefill" ? (t.prompt_per_second || 0) : (t.predicted_per_second || 0);
          rows[id] = { tps };
          if ($(`#bp-${id}`, host)) $(`#bp-${id}`, host).textContent = `${id === "prefill" ? Math.round(tps) : tps.toFixed(1)} t/s`;
          lastBench = { model: info.model, at: Date.now(), rows };
          paint();
        }
        storeSet(KEY_BENCH, JSON.stringify(lastBench));
        if ($("#sh-status", host)) $("#sh-status", host).textContent = "Quick bench complete - ready to download or copy.";
      } catch (e) {
        if (e.name !== "AbortError" && $("#sh-status", host)) $("#sh-status", host).textContent = `Bench failed: ${e.message}`;
      } finally {
        running = false;
        if ($("#sh-run-bench", host)) $("#sh-run-bench", host).textContent = "Run Quick Bench";
      }
    };

    paint();
  }

  /* ---- About & Attribution Modal ---- */
  function openAboutModal() {
    const host = $("#ae-modal");
    const eng = (lastState && lastState.engine) || {};
    host.hidden = false;
    host.innerHTML = `<div class="modal-card" role="dialog" aria-modal="true" aria-label="About Aether">
      <div class="modal-head">
        <div style="display:flex;align-items:center;gap:10px">
          <img src="web/aether-mark.svg" alt="" width="28" height="28">
          <div>
            <div class="ae-wordmark" style="font-size:14px">AETHER</div>
            <div class="mono muted" style="font-size:10.5px;letter-spacing:0.14em">A HADRIAN LABS PROJECT · v${esc(eng.version || "1.0.1")}</div>
          </div>
        </div>
        <button type="button" class="mini-btn" id="ab-close">Close</button>
      </div>
      <p style="margin:0;color:var(--text-2);font-size:13px">
        Open-source NVIDIA Blackwell (<code class="mono">sm_120</code>) inference engine by <b>Hadrian Labs</b>. MIT-licensed; see <code class="mono">LICENSE</code> and <code class="mono">THIRD_PARTY_LICENSES</code> for copyright and upstream notices.
      </p>
      <div class="about-links">
        <a class="about-link" href="https://github.com/hadrian-labs/aether" target="_blank" rel="noopener noreferrer"><b>hadrian-labs/aether</b><span>Engine Source (MIT) &nearr;</span></a>
        <a class="about-link" href="https://huggingface.co/HadrianLabs" target="_blank" rel="noopener noreferrer"><b>HadrianLabs on Hugging Face</b><span>Blackwell &amp; GGUF Models &nearr;</span></a>
      </div>
      <p class="mono muted" style="margin:8px 0 0;font-size:11px">Keyboard shortcuts: 1 Console · 2 Models · 3 Chat · 4 Requests · 5 Hardware · Esc Close</p>
    </div>`;
    const close = () => { activeModalClose = null; host.hidden = true; host.innerHTML = ""; };
    activeModalClose = close;
    $("#ab-close", host).onclick = close;
    host.onclick = e => { if (e.target === host) close(); };
  }

  /* ---- Wire DOM Events ---- */
  function init() {
    $("#addr-text").textContent = location.host;
    loadSavedChats();

    $$(".nav-tab, .ae-brand").forEach(el => {
      el.addEventListener("click", e => {
        e.preventDefault();
        userPickedView = true;
        setView(el.dataset.view);
      });
    });

    $$(".subtab").forEach(b => b.onclick = () => {
      const sub = b.dataset.sub;
      $$(".subtab").forEach(x => x.setAttribute("aria-selected", String(x.dataset.sub === sub)));
      $("#sub-recent").hidden = sub !== "recent";
      $("#sub-logs").hidden = sub !== "logs";
      $("#log-filter-seg").hidden = sub !== "logs";
      $("#btn-log-tail").hidden = sub !== "logs" || logAutoScroll;
      if (sub === "logs") renderLogs();
    });

    $$("#log-filter-seg button").forEach(b => b.onclick = () => {
      logFilter = b.dataset.lf;
      $$("#log-filter-seg button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.lf === logFilter)));
      renderLogs();
    });

    $("#sub-logs").addEventListener("scroll", () => {
      const s = $("#sub-logs");
      logAutoScroll = (s.scrollHeight - s.scrollTop - s.clientHeight) < 40;
      $("#btn-log-tail").hidden = logAutoScroll;
    });
    $("#btn-log-tail").onclick = () => {
      logAutoScroll = true;
      const s = $("#sub-logs");
      s.scrollTop = s.scrollHeight;
      $("#btn-log-tail").hidden = true;
    };

    $("#foot-ticker").onclick = () => {
      userPickedView = true;
      setView("console");
      $('.subtab[data-sub="logs"]')?.click();
    };

    $("#sub-recent").addEventListener("click", async e => {
      const tr = e.target.closest("tr[data-jump-req]");
      if (!tr) return;
      const rid = tr.dataset.jumpReq;
      const ridx = Number(tr.dataset.jumpIdx);
      const rtime = Number(tr.dataset.jumpTime);
      userPickedView = true;
      setView("requests");
      await refreshMonitor();
      if (!monList.length) return;
      let hit = monList.find(x => x.id === rid);
      if (!hit && Number.isFinite(rtime) && rtime > 0) {
        let bestD = 15;
        for (const x of monList) {
          const t = x.finished_at || x.started_at || 0;
          const d = Math.abs(t - rtime);
          if (d < bestD) { bestD = d; hit = x; }
        }
      }
      if (!hit && Number.isInteger(ridx) && ridx >= 0 && ridx < monList.length) hit = monList[ridx];
      if (hit) loadMonitorDetail(hit.id);
    });

    // Model Popover
    $("#btn-model").onclick = e => {
      e.stopPropagation();
      const pop = $("#pop-model");
      const open = pop.hidden;
      closeAllPopovers();
      pop.hidden = !open;
      $("#btn-model").setAttribute("aria-expanded", String(open));
      if (open && lastState) renderModelPopover(lastState);
    };
    $("#pop-model").addEventListener("click", async e => {
      const b = e.target.closest("button");
      if (!b || b.disabled) return;
      closeAllPopovers();
      if (b.dataset.act === "open-library") {
        userPickedView = true;
        setView("models");
      } else if (b.dataset.act === "unload") {
        const res = await apiPostJson("unload", {});
        showToast(res.ok ? "Model unloaded (VRAM freed)." : (res.data?.error?.message || "Unload failed"), res.ok ? "ok" : "err");
      } else if (b.dataset.act === "sleep") {
        await triggerSleepWake(false);
      } else if (b.dataset.act === "wake") {
        await triggerSleepWake(true);
      } else if (b.dataset.loadModel) {
        showToast(`Loading ${b.dataset.loadModel}...`, "info");
        const res = await apiPostJson("models/load", { model: b.dataset.loadModel });
        if (!res.ok) showToast(res.data?.error?.message || `Load failed (HTTP ${res.status})`, "err");
      }
    });

    // Connect External Tools Popover
    $("#btn-copy-addr").onclick = e => {
      e.stopPropagation();
      const pop = $("#pop-connect");
      const open = pop.hidden;
      closeAllPopovers();
      pop.hidden = !open;
      $("#btn-copy-addr").setAttribute("aria-expanded", String(open));
      if (open) renderConnectPopover();
    };
    $("#pop-connect").addEventListener("click", e => e.stopPropagation());

    // Tune Popover
    $("#btn-chat-tune").onclick = e => {
      e.stopPropagation();
      const pop = $("#pop-tune");
      const open = pop.hidden;
      closeAllPopovers();
      pop.hidden = !open;
      $("#btn-chat-tune").setAttribute("aria-expanded", String(open));
      if (open) renderTunePopover();
    };
    $("#pop-tune").addEventListener("click", e => e.stopPropagation());

    document.addEventListener("click", e => {
      if (!$("#dd-model").contains(e.target) && !$("#dd-connect").contains(e.target) && !$("#dd-tune").contains(e.target)) {
        closeAllPopovers();
      }
    });

    // Models Library events
    $("#btn-lib-pick").onclick = pickLibraryFolder;
    $("#btn-lib-rescan").onclick = () => { setLibNotice(null); refreshLibrary(); };
    $("#lib-add-form").onsubmit = e => {
      e.preventDefault();
      addLibraryFolder($("#lib-folder-input").value);
    };
    $("#lib-folders").addEventListener("click", e => {
      const b = e.target.closest("button[data-rm-folder]");
      if (b) removeLibraryFolder(b.dataset.rmFolder);
    });
    $("#lib-models-grid").addEventListener("change", e => {
      const sel = e.target.closest("[data-opt]");
      if (!sel) return;
      const card = sel.closest(".lib-card");
      if (!card) return;
      const path = card.dataset.path;
      const pack = libData && (libData.models || []).find(m => m.path === path);
      if (!pack) return;
      const opts = getPackOpts(pack);
      const key = sel.dataset.opt;
      let val = sel.value;
      if (key === "max_context" || key === "spec") val = Number(val);
      opts[key] = val;

      if (key === "gpu") {
        const multi = val === "all" || String(val).includes(",");
        const modeSel = $('[data-opt="gpu_mode"]', card);
        if (modeSel) modeSel.disabled = !multi;
        if (!multi) {
          opts.gpu_mode = "";
          opts.peer_reserve_mib = 0;
        } else if (!opts.gpu_mode) {
          opts.gpu_mode = modeSel ? modeSel.value || "peer" : "peer";
          opts.peer_reserve_mib = opts.gpu_mode === "peer" ? 768 : 0;
        }
      } else if (key === "gpu_mode") {
        opts.peer_reserve_mib = val === "peer" ? 768 : 0;
      } else if (key === "drafter") {
        const specSel = $('[data-opt="spec"]', card);
        if (specSel) specSel.disabled = val === "off";
      }
      schedulePackEstimate(path);
    });
    $("#lib-models-grid").addEventListener("click", async e => {
      const loadBtn = e.target.closest("[data-lib-load]");
      if (loadBtn && !loadBtn.disabled) {
        loadPackFromLibrary(loadBtn.dataset.libLoad);
        return;
      }
      const cliBtn = e.target.closest("[data-lib-cli]");
      if (cliBtn) {
        const path = cliBtn.dataset.libCli;
        if (dirtyOptsPaths.has(path)) {
          await runPackEstimate(path);
        }
        const pack = libData && (libData.models || []).find(m => m.path === path);
        const cmd = (pack && pack.fit && pack.fit.cli) || "";
        const ok = await copyText(cmd);
        flashButton(cliBtn, ok ? "Copied CLI" : "Copy failed");
        return;
      }
      if (e.target.closest("[data-lib-unload]")) {
        const res = await apiPostJson("unload", {});
        const msg = res.ok ? "Model unloaded (VRAM freed)." : (res.data?.error?.message || "Unload failed");
        setLibNotice(msg, !res.ok);
        showToast(msg, res.ok ? "ok" : "err");
        patchLibraryActiveState(true);
        return;
      }
      if (e.target.closest("[data-lib-sleep]")) {
        await triggerSleepWake(false);
        return;
      }
      if (e.target.closest("[data-lib-wake]")) {
        await triggerSleepWake(true);
      }
    });

    $("#btn-share").onclick = openBenchShareModal;
    $("#btn-about").onclick = openAboutModal;

    // Chat events
    $("#btn-chat-send").onclick = sendChat;
    $("#btn-chat-new").onclick = startNewChat;
    $("#btn-sb-new").onclick = startNewChat;
    $("#btn-sb-close").onclick = () => { chatSidebarOpen = false; renderChatSidebar(); };
    $("#chat-sb-backdrop").onclick = () => { chatSidebarOpen = false; renderChatSidebar(); };
    $("#btn-edit-cancel").onclick = () => cancelEditMode(true);
    $("#btn-chat-export").onclick = e => exportChatMarkdown(e.currentTarget);
    $("#btn-chat-history").onclick = () => {
      chatSidebarOpen = !chatSidebarOpen;
      renderChatSidebar();
    };
    $("#chat-effort").addEventListener("change", e => {
      storeSet(KEY_EFFORT, e.target.value);
    });
    $("#chat-sb-list").addEventListener("click", e => {
      const del = e.target.closest("[data-del-chat]");
      if (del) {
        e.stopPropagation();
        deleteChatSession(del.dataset.delChat);
        return;
      }
      const item = e.target.closest("[data-chat-id]");
      if (item) selectChatSession(item.dataset.chatId);
    });
    $("#chat-sb-list").addEventListener("keydown", e => {
      if (e.target.closest("[data-del-chat]")) return; // let native button Enter/Space delete cleanly
      if (e.key === "Enter" || e.key === " ") {
        const item = e.target.closest("[data-chat-id]");
        if (item) { e.preventDefault(); selectChatSession(item.dataset.chatId); }
      }
    });

    $("#btn-chat-docs").onclick = () => {
      chatDocsOn = !chatDocsOn;
      $("#btn-chat-docs").setAttribute("aria-pressed", String(chatDocsOn));
    };

    // Message Action Controls (#5)
    $("#chat-feed").addEventListener("click", async e => {
      const btn = e.target.closest("[data-msg-act]");
      if (!btn || btn.disabled) return;
      const act = btn.dataset.msgAct;
      const idx = Number(btn.dataset.idx);
      const msg = chatMsgs[idx];
      if (!msg) return;
      if (act === "copy") {
        const ok = await copyText(composeUserTextForApi(msg));
        flashButton(btn, ok ? "Copied" : "Failed");
      } else if (act === "edit" && !chatStreaming) {
        if (!editingBackup) {
          editingBackup = {
            idx,
            msgs: cloneMsgsForMemory(chatMsgs),
            draft: $("#chat-input").value,
            attachments: pendingAttachments.map(a => ({ ...a })),
          };
        } else {
          editingBackup.idx = idx;
        }
        $("#chat-edit-bar").hidden = false;
        $("#chat-input").value = msg.content || "";
        $("#chat-input").dispatchEvent(new Event("input"));
        pendingAttachments = [];
        if (Array.isArray(msg.images)) {
          const stripped = msg.images.filter(im => !im.dataUrl).length;
          for (const im of msg.images) {
            if (im.dataUrl) pendingAttachments.push({ kind: "image", name: im.name || "image", size: 0, dataUrl: im.dataUrl });
          }
          if (stripped) showToast("Some images were not cached across reload and must be re-attached.", "info");
        }
        if (Array.isArray(msg.files)) {
          for (const f of msg.files) pendingAttachments.push({ kind: "text", name: f.name, size: (f.text || "").length, text: f.text || "", ext: f.ext || "" });
        }
        renderAttachmentChips();
        updateVisionWarning();
        $("#chat-input").focus();
      } else if (act === "regen" && !chatStreaming) {
        cancelEditMode(false);
        chatMsgs = chatMsgs.slice(0, idx);
        await runChatGeneration();
      }
    });

    // Attach / Paste / Drag-and-Drop (#4)
    $("#btn-chat-attach").onclick = () => $("#chat-file-input").click();
    $("#chat-file-input").addEventListener("change", e => {
      if (e.target.files && e.target.files.length) ingestFiles(e.target.files);
      e.target.value = "";
    });
    $("#chat-attach-bar").addEventListener("click", e => {
      const rm = e.target.closest("[data-rm-att]");
      if (!rm) return;
      const idx = Number(rm.dataset.rmAtt);
      pendingAttachments.splice(idx, 1);
      renderAttachmentChips();
      updateVisionWarning();
    });
    $("#chat-input").addEventListener("paste", e => {
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      const files = [];
      for (const it of items) {
        if (it.kind === "file" && it.type && it.type.startsWith("image/")) {
          const f = it.getAsFile();
          if (f) files.push(f);
        }
      }
      if (files.length) {
        e.preventDefault();
        ingestFiles(files);
      }
    });

    // Prevent browser file-navigation across entire #view-chat, show overlay on #chat-main
    const chatView = $("#view-chat");
    let dragDepth = 0;
    chatView.addEventListener("dragover", e => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) e.preventDefault();
    });
    chatView.addEventListener("drop", e => {
      e.preventDefault();
      dragDepth = 0;
      $("#chat-drop-overlay").hidden = true;
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) ingestFiles(e.dataTransfer.files);
    });
    const chatMain = $("#chat-main");
    chatMain.addEventListener("dragenter", e => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
        e.preventDefault();
        dragDepth++;
        $("#chat-drop-overlay").hidden = false;
      }
    });
    chatMain.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) $("#chat-drop-overlay").hidden = true;
    });
    window.addEventListener("dragend", () => { dragDepth = 0; $("#chat-drop-overlay").hidden = true; });

    $("#chat-input").addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendChat(); }
    });
    $("#chat-input").addEventListener("input", e => {
      e.target.style.height = "auto";
      e.target.style.height = Math.min(180, e.target.scrollHeight) + "px";
      updateTokenEstimate();
    });

    // Requests Monitor events
    $("#req-search").oninput = renderMonitorList;
    $$("#req-filter button").forEach(b => b.onclick = () => {
      monFilter = b.dataset.rf;
      $$("#req-filter button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.rf === monFilter)));
      renderMonitorList();
    });
    $("#req-list").addEventListener("click", e => {
      const item = e.target.closest("[data-rid]");
      if (item) loadMonitorDetail(item.dataset.rid);
    });
    $("#btn-req-clear").onclick = async () => {
      await apiPostJson("api/monitor/clear", {});
      monSelectedId = null; monSelectedDetail = null;
      $("#req-detail").innerHTML = `<div class="empty-state">Cleared recorded requests.</div>`;
      refreshMonitor();
    };

    // API Key Lock
    $("#lock-form").onsubmit = async e => {
      e.preventDefault();
      apiKey = $("#lock-input").value.trim();
      const r = await fetch("v1/models", { headers: authHeaders() }).catch(() => null);
      if (r && r.ok) {
        storeSet(KEY_API, apiKey);
        hideLock();
        location.reload();
      } else {
        $("#lock-err").textContent = "Invalid API key.";
      }
    };

    // Keyboard shortcuts (1-5 outside inputs and when no modal open; Esc closes modals/popovers/edit/mobile sidebar)
    document.addEventListener("keydown", e => {
      if (e.key === "Escape") {
        if (activeModalClose) { activeModalClose(); return; }
        closeAllPopovers();
        if (editingBackup) { cancelEditMode(true); return; }
        if (chatSidebarOpen && window.innerWidth <= 980) { chatSidebarOpen = false; renderChatSidebar(); }
        return;
      }
      if (!$("#ae-modal").hidden || !$("#ae-lock").hidden) return;
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const map = { "1": "console", "2": "models", "3": "chat", "4": "requests", "5": "hardware" };
      if (map[e.key]) {
        userPickedView = true;
        setView(map[e.key]);
      }
    });

    window.addEventListener("resize", () => {
      if (currentView === "console" && lastState) renderConsole(lastState);
      if (currentView === "chat") renderChatSidebar();
    });

    // Start streams + initial silent library badge probe
    setView(currentView, false);
    probeDocs();
    refreshLibrary(true);

    openSSE("api/state/stream", (_ev, data) => {
      lastState = data;
      renderTopbar(data);
      if (currentView === "console") renderConsole(data);
      if (currentView === "hardware") renderHardware(data);
    }, st => {
      $("#sse-dot").classList.toggle("off", st !== "live");
      if (st === "offline") $("#foot-ticker-text").textContent = "Telemetry disconnected - retrying...";
    });

    openSSE(() => {
      const qs = new URLSearchParams();
      if (lastLogId > 0) qs.set("after", String(lastLogId));
      if (logInstanceId) qs.set("instance", String(logInstanceId));
      const q = qs.toString();
      return q ? `api/logs/stream?${q}` : "api/logs/stream";
    }, (_ev, data) => {
      appendLogs(data);
    }, st => {
      $("#log-live-dot").classList.toggle("off", st !== "live");
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
