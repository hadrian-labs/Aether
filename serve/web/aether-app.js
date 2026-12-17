"use strict";
/* Aether Web Console — Hadrian Labs SPA Controller */

(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = v => typeof v === "number" && Number.isFinite(v);
  const gib = b => num(b) ? (b / (1024 ** 3)).toFixed(1) : "—";
  const fmtInt = n => num(n) ? Math.round(n).toLocaleString("en-US") : "0";
  const fmtTime = ts => {
    if (!num(ts)) return "—";
    const d = new Date(ts * 1000);
    return d.toTimeString().slice(0, 8);
  };

  /* ---- Persistent local state ---- */
  const KEY_API = "aether.api_key";
  const KEY_BENCH = "aether.last_bench";
  const storeGet = k => { try { return localStorage.getItem(k); } catch { return null; } };
  const storeSet = (k, v) => { try { localStorage.setItem(k, v); } catch {} };

  let apiKey = storeGet(KEY_API) || "";
  let currentView = /(^|\/)api-monitor\/?$/.test(location.pathname) ? "requests" : "console";
  let lastState = null;
  let lastLogs = [];
  let logFilter = "all";
  let logAutoScroll = true;
  let docsAvailable = false;

  // Chat state
  let chatMsgs = [];
  let chatStreaming = false;
  let chatAbort = null;
  let chatDocsOn = false;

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

  function showLock(msg = "") {
    $("#ae-lock").hidden = false;
    $("#lock-err").textContent = msg;
    $("#lock-input").focus();
  }
  function hideLock() {
    $("#ae-lock").hidden = true;
    $("#lock-err").textContent = "";
  }

  /* ---- Navigation ---- */
  function setView(view, push = true) {
    if (!["console", "chat", "requests", "hardware"].includes(view)) view = "console";
    currentView = view;
    $$(".nav-tab").forEach(b => b.setAttribute("aria-selected", String(b.dataset.view === view)));
    $$(".ae-view").forEach(s => { s.hidden = s.id !== `view-${view}`; });
    if (push) {
      const targetPath = view === "requests" ? "api-monitor" : "./";
      try { history.replaceState(null, "", targetPath); } catch {}
    }
    if (view === "console" && lastState) renderConsole(lastState);
    if (view === "hardware" && lastState) renderHardware(lastState);
    if (view === "chat") {
      renderChat();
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

  /* ---- SSE Stream Reader (supports Bearer Authorization header) ---- */
  function openSSE(url, onEvent, onStatus) {
    let stopped = false;
    let ctrl = null;
    async function loop() {
      while (!stopped) {
        ctrl = new AbortController();
        try {
          const r = await fetch(url, { headers: authHeaders({ Accept: "text/event-stream" }), signal: ctrl.signal });
          if (r.status === 401) {
            onStatus("locked");
            showLock("API key required.");
            await new Promise(res => setTimeout(res, 2500));
            continue;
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
        } catch (e) {
          if (stopped) break;
          onStatus("offline");
        }
        await new Promise(res => setTimeout(res, 1800));
      }
    }
    loop();
    return { stop() { stopped = true; ctrl?.abort(); } };
  }

  /* ---- Render Topbar & Model Popover ---- */
  function renderTopbar(d) {
    const eng = d.engine || {};
    const live = d.live || {};
    const models = Array.isArray(d.models) ? d.models : [];
    const active = models.find(m => m.id === eng.model) || models[0];
    const name = eng.model || (active && active.id) || "No model loaded";
    $("#model-name").textContent = name;
    $("#chat-model-label").textContent = name;

    const tags = [eng.quant, eng.kv ? `${eng.kv.toUpperCase()} KV` : "", eng.max_context ? AetherViz.fmtK(eng.max_context) : ""].filter(Boolean);
    $("#model-meta").textContent = tags.join(" · ");

    const dot = $("#model-dot");
    const st = live.state === "generating" || live.state === "prompt" ? "busy"
             : live.load || (active && active.status?.value === "loading") ? "loading"
             : eng.model ? "ready" : "idle";
    dot.dataset.state = st;

    // Load banner
    const banner = $("#load-banner");
    if (live.load && live.load.percent != null) {
      banner.hidden = false;
      $("#load-title").textContent = live.load.stage || "Loading model weights…";
      $("#load-pct").textContent = `${Math.round(live.load.percent)}%`;
      $("#load-fill").style.width = `${Math.min(100, Math.max(0, live.load.percent))}%`;
    } else {
      banner.hidden = true;
    }

    // Active requests badge
    const activeCount = (live.slots && live.slots.active) || 0;
    const badge = $("#nav-req-badge");
    badge.hidden = activeCount <= 0;
    badge.textContent = String(activeCount);

    // Popover content (when open)
    const pop = $("#pop-model");
    if (!pop.hidden) renderModelPopover(d);
  }

  function renderModelPopover(d) {
    const pop = $("#pop-model");
    const models = Array.isArray(d.models) ? d.models : [];
    const cur = (d.engine || {}).model;
    const rows = models.map(m => {
      const st = m.status?.value || "ready";
      const isCur = m.id === cur;
      return `<button type="button" class="pop-item" data-load-model="${esc(m.id)}">
        <span>${isCur ? "● " : ""}${esc(m.id)}</span>
        <span class="mono muted small">${esc(st)}</span>
      </button>`;
    }).join("") || `<div class="pop-label">No configured models</div>`;

    pop.innerHTML = `<div class="pop-label">Models</div>${rows}<div class="pop-hr"></div>
      <button type="button" class="pop-item danger" data-act="unload">Unload active model</button>`;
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

    // 1. Decode Hero & Chart
    const liveTok = num(live.tok_s) && live.tok_s > 0 ? live.tok_s
                  : num(lastReq.decode_tok_s) ? lastReq.decode_tok_s : null;
    $("#m-decode").textContent = liveTok != null ? liveTok.toFixed(1) : "—";
    const phaseEl = $("#m-decode-phase");
    if (live.phase && (live.state === "generating" || live.state === "prompt")) {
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
      emptyLabel: "Idle — awaiting decode"
    });
    $("#foot-decode").innerHTML = `<span>60s rolling decode window</span><span>${s0.is_processing ? `${fmtInt(s0.generated)} tok generated · ${live.elapsed_s?.toFixed(1) || "0.0"}s` : `${fmtInt(totals.written || 0)} session tokens written`}</span>`;

    // 2. Prefill Hero & Chart
    const preLive = num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0 ? live.prefill_tok_s_mean : null;
    const preLast = num(lastReq.prompt_tokens) && num(lastReq.prompt_ms) && lastReq.prompt_ms > 0
                  ? (lastReq.prompt_tokens / (lastReq.prompt_ms / 1000)) : null;
    const preVal = preLive ?? preLast;
    $("#m-prefill").textContent = preVal != null ? Math.round(preVal).toLocaleString("en-US") : "—";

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
      emptyLabel: "Idle — awaiting prefill"
    });
    const preLabel = preLive != null ? "60s rolling prefill rate" : (preLast != null ? "last prompt prefill rate" : "60s rolling prefill rate");
    $("#foot-prefill").innerHTML = `<span>${preLabel}</span><span>${eng.kv ? `${eng.kv.toUpperCase()} KV` : ""}${eng.max_context ? ` · ${AetherViz.fmtK(eng.max_context)} ctx` : ""}</span>`;

    // 3. Context Core (32x8 Hare-Niemeyer)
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

    // 4. Expert Strata Map & Fit Bars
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
      $("#exp-map-meta").textContent = "Dense or loading expert map…";
      $("#exp-hit-badge").textContent = "—";
    }

    AetherViz.renderFitBars($("#fit-bars"), (d.hardware || {}).gpus, d.hardware_static, em, eng);

    // 5. Recent Requests table
    renderRecentTable(reqs);

    // 6. Session totals strip + Footer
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
      const acc = r.drafts_offered > 0 ? `${Math.round((r.drafts_accepted / r.drafts_offered) * 100)}%` : "—";
      const hit = num(r.hit_rate) ? `${Math.round(r.hit_rate * 100)}%` : "—";
      return `<tr data-jump-req="${esc(r.id)}" data-jump-idx="${idx}" data-jump-time="${num(r.time) ? r.time : ""}">
        <td>${esc(r.id)}</td>
        <td>${fmtTime(r.time)}</td>
        <td>${esc(r.path || "/v1/chat/completions")}</td>
        <td class="num">${fmtInt(r.prompt_tokens)}${r.reused ? ` <span class="muted">(${fmtInt(r.reused)}c)</span>` : ""}</td>
        <td class="num">${fmtInt(r.output_tokens)}</td>
        <td class="num">${num(r.ttft_s) ? `${r.ttft_s.toFixed(2)}s` : "—"}</td>
        <td class="num hi">${num(r.decode_tok_s) ? `${r.decode_tok_s.toFixed(1)} t/s` : "—"}</td>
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
      const pcie = g.pcie_gen ? `Gen ${g.pcie_gen} ×${g.pcie_width || "?"}` : "—";
      const bw = (num(g.pcie_rx_mb) || num(g.pcie_tx_mb)) ? `RX ${Math.round(g.pcie_rx_mb || 0)} / TX ${Math.round(g.pcie_tx_mb || 0)} MB/s` : "—";
      return `<article class="ae-card">
        <div class="card-head tight">
          <div>
            <div class="kicker">GPU ${g.index}${idx > 0 ? " · PEER TIER" : " · PRIMARY"}</div>
            <h2 class="card-title">${esc(meta.name || `CUDA Device ${g.index}`)}</h2>
          </div>
          <span class="mono badge ether">${num(g.util) ? `${g.util}% util` : "—"}</span>
        </div>
        <div class="fit-bars" id="hw-fit-${idx}"></div>
        <div class="kv-grid mono">
          <div class="kv-box"><div class="kv-k">VRAM Used</div><div class="kv-v">${gib(g.mem_used)} / ${gib(g.mem_total)} GiB</div></div>
          <div class="kv-box"><div class="kv-k">Experts / KV</div><div class="kv-v">${gib(vp.experts)} / ${gib(vp.kv)} GiB</div></div>
          <div class="kv-box"><div class="kv-k">Temp / Power</div><div class="kv-v">${num(g.temp) ? `${g.temp}°C` : "—"} · ${num(g.power) ? `${Math.round(g.power)}W` : "—"}</div></div>
          <div class="kv-box"><div class="kv-k">Clocks</div><div class="kv-v">${g.sm_clock || "—"} / ${g.mem_clock || "—"} MHz</div></div>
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
          <div class="kv-box"><div class="kv-k">CPU Load</div><div class="kv-v">${num(hw.cpu) ? `${Math.round(hw.cpu)}%` : "—"} (${st.cores || "?"}C/${st.threads || "?"}T)</div></div>
          <div class="kv-box"><div class="kv-k">Host RAM</div><div class="kv-v">${gib(hw.ram_used)} / ${gib(hw.ram_total)} GiB</div></div>
          <div class="kv-box"><div class="kv-k">Disk Read</div><div class="kv-v">${num(hw.disk_read_mb) ? `${hw.disk_read_mb.toFixed(1)} MB/s` : "0.0 MB/s"}</div></div>
          <div class="kv-box"><div class="kv-k">Driver / CUDA</div><div class="kv-v">${esc(st.driver || "—")} · ${esc(st.cuda || "—")}</div></div>
        </div>
      </article>
      <article class="ae-card">
        <div class="kicker">AETHER ENGINE</div>
        <h2 class="card-title">v${esc(eng.version || "1.0.0")} <span class="mono muted small">${esc(eng.commit || "")}</span></h2>
        <div class="kv-grid mono">
          <div class="kv-box"><div class="kv-k">Context Cap</div><div class="kv-v">${fmtInt(eng.max_context || 0)} tok</div></div>
          <div class="kv-box"><div class="kv-k">KV Precision</div><div class="kv-v">${esc((eng.kv || "—").toUpperCase())}</div></div>
          <div class="kv-box"><div class="kv-k">${expLabel}</div><div class="kv-v">${expVal}</div></div>
          <div class="kv-box"><div class="kv-k">CPU Workers</div><div class="kv-v">${eng.pool_workers || "—"} threads</div></div>
        </div>
      </article>`;
  }

  /* ---- Live Logs ---- */
  function appendLogs(lines) {
    if (!Array.isArray(lines) || !lines.length) return;
    for (const l of lines) lastLogs.push(l);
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
          <div class="kicker">${esc(d.path || "")} · HTTP ${d.http_status || "—"}</div>
          <h2 class="card-title mono">${esc(d.id)} <span class="muted small">(${esc(d.state || "")})</span></h2>
        </div>
        <button type="button" class="mini-btn" id="btn-copy-detail">Copy</button>
      </div>
      <div class="kv-grid mono">
        <div class="kv-box"><div class="kv-k">Decode</div><div class="kv-v" style="color:var(--ether-hi)">${num(t.predicted_per_second) ? `${t.predicted_per_second.toFixed(1)} t/s` : "—"}</div></div>
        <div class="kv-box"><div class="kv-k">Prefill</div><div class="kv-v" style="color:var(--violet-hi)">${num(t.prompt_per_second) ? `${Math.round(t.prompt_per_second)} t/s` : "—"}</div></div>
        <div class="kv-box"><div class="kv-k">Tokens</div><div class="kv-v">${fmtInt(u.prompt_tokens || 0)} in / ${fmtInt(u.completion_tokens || 0)} out</div></div>
        <div class="kv-box"><div class="kv-k">Wall / TTFT</div><div class="kv-v">${num(d.wallclock_s) ? `${d.wallclock_s.toFixed(2)}s` : "—"} / ${num(d.first_token_s) ? `${d.first_token_s.toFixed(2)}s` : "—"}</div></div>
      </div>
      <div class="seg" id="mon-detail-tabs">
        ${tabs.map(([k, lbl]) => `<button type="button" data-dt="${k}" aria-pressed="${monDetailTab === k}">${lbl}</button>`).join("")}
      </div>
      <pre class="req-pre">${esc(bodyText)}</pre>`;

    $("#btn-copy-detail").onclick = () => navigator.clipboard?.writeText(bodyText);
    $$("#mon-detail-tabs button").forEach(b => b.onclick = () => { monDetailTab = b.dataset.dt; renderMonitorDetail(); });
  }

  /* ---- Chat Studio (with Markdown, Reasoning fold, and optional Aether Docs tools) ---- */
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

  function renderMd(txt) {
    if (typeof marked !== "undefined" && marked && typeof marked.parse === "function") {
      return marked.parse(txt || "", { breaks: true, gfm: true });
    }
    return `<p>${esc(txt || "").replace(/\n/g, "<br>")}</p>`;
  }

  function renderChat() {
    const feed = $("#chat-feed");
    if (!chatMsgs.length) {
      feed.innerHTML = `<div class="chat-empty">
        <img src="web/aether-mark.svg" alt="" width="48" height="48">
        <h2>AETHER</h2>
        <p>Direct streaming chat against your local Blackwell engine with live telemetry, reasoning fold, and optional Aether docs lookup.</p>
        <div class="prompt-pills">
          <button type="button" class="prompt-pill" data-p="Write a fast Rust function to compute an in-place 16-point Walsh-Hadamard transform.">Fast Rust FWHT-16</button>
          <button type="button" class="prompt-pill" data-p="Explain why Mixture-of-Experts models benefit from dual-GPU peer residency on 16 GB cards in 4 bullets.">MoE Dual-GPU Peer</button>
          <button type="button" class="prompt-pill" data-p="Solve: If 3x + 7 = 2(x + 11), find x^2 - 5x and verify step by step.">Quick Math Check</button>
        </div>
      </div>`;
      $$(".prompt-pill", feed).forEach(b => b.onclick = () => { $("#chat-input").value = b.dataset.p; sendChat(); });
      return;
    }

    feed.innerHTML = chatMsgs.filter(m => m.role === "user" || m.role === "assistant").map(m => {
      if (m.role === "user") {
        return `<div class="msg-wrap user"><div class="msg-bubble">${esc(m.content)}</div></div>`;
      }
      const think = m.reasoning ? `<details class="think-box"${m.thinkingLive ? " open" : ""}>
        <summary>${m.thinkingLive ? "Thinking…" : "Reasoning"} (${fmtInt(Math.max(1, Math.round(m.reasoning.length / 4)))} est. tok)</summary>
        <div class="think-body">${esc(m.reasoning)}</div>
      </details>` : "";
      const tools = m.toolNotes && m.toolNotes.length ? `<div class="msg-tool-note">${esc(m.toolNotes.join(" · "))}</div>` : "";
      const body = m.content ? renderMd(m.content) : (m.streaming ? `<span class="mono muted">Generating…</span>` : "");
      const foot = m.stats ? `<div class="msg-foot">
        <span>${m.stats.tps ? `${m.stats.tps.toFixed(1)} tok/s` : ""}</span>
        <span>${m.stats.tokens ? `${m.stats.tokens} tok` : ""}</span>
        <span>${m.stats.ttft ? `TTFT ${m.stats.ttft.toFixed(2)}s` : ""}</span>
      </div>` : "";
      return `<div class="msg-wrap assistant"><div class="msg-bubble">${tools}${think}<div class="msg-body">${body}</div></div>${foot}</div>`;
    }).join("");
    feed.scrollTop = feed.scrollHeight;
  }

  let streamRaf = 0;
  let lastMdAt = 0;
  function paintStreamingAssistant(assistant) {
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
      if (sum) sum.textContent = `${assistant.thinkingLive ? "Thinking…" : "Reasoning"} (${fmtInt(Math.max(1, Math.round(assistant.reasoning.length / 4)))} est. tok)`;
      const tb = $(".think-body", box);
      if (tb) {
        tb.textContent = assistant.reasoning;
        if (assistant.thinkingLive) tb.scrollTop = tb.scrollHeight;
      }
    }

    const bodyEl = $(".msg-body", bubble);
    if (bodyEl && assistant.content) {
      const now = performance.now();
      if (now - lastMdAt >= 65 || assistant.content.length < 400) {
        lastMdAt = now;
        bodyEl.innerHTML = renderMd(assistant.content);
      } else if (!streamMdTimer) {
        streamMdTimer = setTimeout(() => {
          streamMdTimer = 0;
          if (assistant.streaming) paintStreamingAssistant(assistant);
        }, 65);
      }
    }
    if (stickBottom) feed.scrollTop = feed.scrollHeight;
  }

  let streamMdTimer = 0;

  function scheduleStreamPaint(assistant) {
    if (streamRaf) return;
    streamRaf = requestAnimationFrame(() => {
      streamRaf = 0;
      paintStreamingAssistant(assistant);
    });
  }

  async function execDocTool(name, args) {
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
      const r = await fetch(`api/docs/search?q=${encodeURIComponent(args.query || "")}`, { headers: authHeaders() });
      return await r.text();
    }
    if (name === "read_doc") {
      const r = await fetch(`api/docs/read?path=${encodeURIComponent(args.path || "")}`, { headers: authHeaders() });
      return await r.text();
    }
    return `Unknown tool: ${name}`;
  }

  async function sendChat() {
    if (chatStreaming) { chatAbort?.abort(); return; }
    const ta = $("#chat-input");
    const text = ta.value.trim();
    if (!text) return;
    ta.value = "";
    ta.style.height = "auto";

    chatMsgs.push({ role: "user", content: text });
    const assistant = { role: "assistant", content: "", reasoning: "", streaming: true, thinkingLive: false, toolNotes: [], stats: null };
    chatMsgs.push(assistant);
    chatStreaming = true;
    $("#btn-chat-send").textContent = "Stop";
    $("#btn-chat-send").classList.replace("primary", "danger");
    renderChat();

    chatAbort = new AbortController();
    const model = (lastState && lastState.engine && lastState.engine.model) || "aether";
    const effort = $("#chat-effort").value;
    const useDocs = chatDocsOn && docsAvailable;

    try {
      const apiMsgs = [];
      if (useDocs) apiMsgs.push({ role: "system", content: DOCS_SYSTEM });
      for (const m of chatMsgs.slice(0, -1)) apiMsgs.push({ role: m.role, content: m.content });

      for (let round = 0; round < (useDocs ? 4 : 1); round++) {
        const t0 = performance.now();
        let firstAt = null;
        const payload = {
          model,
          messages: apiMsgs,
          stream: true,
          reasoning_effort: effort,
        };
        if (useDocs && round < 3) payload.tools = DOCS_TOOLS;

        const r = await fetch("v1/chat/completions", {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify(payload),
          signal: chatAbort.signal,
        });
        if (!r.ok) {
          const errTxt = await r.text();
          throw new Error(`HTTP ${r.status}: ${errTxt.slice(0, 200)}`);
        }

        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = "", toolCalls = {}, timings = null, usage = null;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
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
            if (j.timings) timings = j.timings;
            if (j.usage) usage = j.usage;
            const ch = j.choices && j.choices[0];
            const delta = ch && ch.delta;
            if (!delta) continue;
            if (delta.reasoning_content) {
              if (!firstAt) firstAt = performance.now();
              assistant.thinkingLive = true;
              assistant.reasoning += delta.reasoning_content;
              scheduleStreamPaint(assistant);
            }
            if (delta.content) {
              if (!firstAt) firstAt = performance.now();
              assistant.thinkingLive = false;
              assistant.content += delta.content;
              scheduleStreamPaint(assistant);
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

        const calls = Object.values(toolCalls);
        if (calls.length && useDocs) {
          apiMsgs.push({ role: "assistant", content: assistant.content || null, tool_calls: calls });
          for (const c of calls) {
            assistant.toolNotes.push(`tool: ${c.function.name}`);
            renderChat();
            let args = {};
            try { args = JSON.parse(c.function.arguments || "{}"); } catch {}
            const out = await execDocTool(c.function.name, args);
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
      if (e.name !== "AbortError") {
        assistant.content += (assistant.content ? "\n\n" : "") + `> **Error:** ${e.message}`;
      }
    } finally {
      if (streamRaf) { cancelAnimationFrame(streamRaf); streamRaf = 0; }
      if (streamMdTimer) { clearTimeout(streamMdTimer); streamMdTimer = 0; }
      assistant.streaming = false;
      assistant.thinkingLive = false;
      chatStreaming = false;
      chatAbort = null;
      $("#btn-chat-send").textContent = "Send";
      $("#btn-chat-send").classList.replace("danger", "primary");
      renderChat();
    }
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
      ? `${gpuNames.length}× ${gpuNames[0]}`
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
        <div class="bench-cell"><div class="k">Conversation</div><div class="v" id="bp-conv">—</div></div>
        <div class="bench-cell"><div class="k">Structured JSON</div><div class="v" id="bp-struct">—</div></div>
        <div class="bench-cell"><div class="k">Prose</div><div class="v" id="bp-prose">—</div></div>
        <div class="bench-cell"><div class="k">Prefill</div><div class="v" id="bp-prefill">—</div></div>
      </div>
      <canvas id="sh-canvas" class="share-preview" width="1200" height="630"></canvas>
      <div class="modal-actions">
        <span class="mono muted small" id="sh-status">Original Aether 1200×630 PNG export</span>
        <div class="right">
          <button type="button" class="ae-btn" id="sh-run-bench">Run Quick Bench</button>
          <button type="button" class="ae-btn" id="sh-copy">Copy PNG</button>
          <a class="ae-btn primary" id="sh-dl" download="aether-card.png" href="#" style="text-decoration:none">Download PNG</a>
        </div>
      </div>
    </div>`;

    const close = () => {
      benchAbort?.abort();
      host.hidden = true;
      host.innerHTML = "";
    };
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
        const a = $("#sh-dl", host);
        a.href = URL.createObjectURL(b);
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
        $("#sh-status", host).textContent = "Clipboard image copy unavailable — use Download PNG.";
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
          $(`#bp-${id}`, host).textContent = "running…";
          $("#sh-status", host).textContent = `Running ${id} benchmark…`;
          const r = await fetch("v1/chat/completions", {
            method: "POST",
            headers: authHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ model: info.model, messages: [{ role: "user", content: prompt }], temperature: 0, seed: 42, max_tokens: maxTok, reasoning_effort: "none" }),
            signal: benchAbort.signal,
          });
          const j = await r.json();
          const t = j.timings || {};
          const tps = id === "prefill" ? (t.prompt_per_second || 0) : (t.predicted_per_second || 0);
          rows[id] = { tps };
          $(`#bp-${id}`, host).textContent = `${id === "prefill" ? Math.round(tps) : tps.toFixed(1)} t/s`;
          lastBench = { model: info.model, at: Date.now(), rows };
          paint();
        }
        storeSet(KEY_BENCH, JSON.stringify(lastBench));
        $("#sh-status", host).textContent = "Quick bench complete — ready to download or copy.";
      } catch (e) {
        if (e.name !== "AbortError") $("#sh-status", host).textContent = `Bench failed: ${e.message}`;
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
            <div class="mono muted" style="font-size:10.5px;letter-spacing:0.14em">A HADRIAN LABS PROJECT · v${esc(eng.version || "1.0.0")}</div>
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
      <p class="mono muted" style="margin:8px 0 0;font-size:11px">Keyboard shortcuts: 1 Console · 2 Chat · 3 Requests · 4 Hardware · Esc Close</p>
    </div>`;
    $("#ab-close", host).onclick = () => { host.hidden = true; host.innerHTML = ""; };
    host.onclick = e => { if (e.target === host) { host.hidden = true; host.innerHTML = ""; } };
  }

  /* ---- Wire DOM Events ---- */
  function init() {
    $("#addr-text").textContent = location.host;

    $$(".nav-tab, .ae-brand").forEach(el => {
      el.addEventListener("click", e => {
        e.preventDefault();
        setView(el.dataset.view);
      });
    });

    // Subtabs (Recent Requests / Live Logs)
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

    // Footer ticker jumps straight to Live Logs
    $("#foot-ticker").onclick = () => {
      setView("console");
      $('.subtab[data-sub="logs"]')?.click();
    };

    // Clicking a Recent Request row jumps to Requests Inspector and matches the monitor entry
    $("#sub-recent").addEventListener("click", async e => {
      const tr = e.target.closest("tr[data-jump-req]");
      if (!tr) return;
      const rid = tr.dataset.jumpReq;
      const ridx = Number(tr.dataset.jumpIdx);
      const rtime = Number(tr.dataset.jumpTime);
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
      pop.hidden = !pop.hidden;
      $("#btn-model").setAttribute("aria-expanded", String(!pop.hidden));
      if (!pop.hidden && lastState) renderModelPopover(lastState);
    };
    $("#pop-model").addEventListener("click", async e => {
      const b = e.target.closest("button");
      if (!b) return;
      $("#pop-model").hidden = true;
      if (b.dataset.act === "unload") {
        await fetch("unload", { method: "POST", headers: authHeaders() }).catch(() => {});
      } else if (b.dataset.loadModel) {
        await fetch("load", { method: "POST", headers: authHeaders({ "Content-Type": "application/json" }), body: JSON.stringify({ model: b.dataset.loadModel }) }).catch(() => {});
      }
    });
    document.addEventListener("click", e => {
      if (!$("#dd-model").contains(e.target)) {
        $("#pop-model").hidden = true;
        $("#btn-model").setAttribute("aria-expanded", "false");
      }
    });

    // Copy base URL
    $("#btn-copy-addr").onclick = async () => {
      const url = `${location.origin}/v1`;
      try { await navigator.clipboard.writeText(url); } catch {}
      const btn = $("#btn-copy-addr");
      btn.classList.add("copied");
      $("#addr-text").textContent = "Copied /v1";
      setTimeout(() => { btn.classList.remove("copied"); $("#addr-text").textContent = location.host; }, 1400);
    };

    $("#btn-share").onclick = openBenchShareModal;
    $("#btn-about").onclick = openAboutModal;

    // Chat events
    $("#btn-chat-send").onclick = sendChat;
    $("#btn-chat-new").onclick = () => { chatAbort?.abort(); chatMsgs = []; renderChat(); };
    $("#btn-chat-docs").onclick = () => {
      chatDocsOn = !chatDocsOn;
      $("#btn-chat-docs").setAttribute("aria-pressed", String(chatDocsOn));
    };
    $("#chat-input").addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendChat(); }
    });
    $("#chat-input").addEventListener("input", e => {
      e.target.style.height = "auto";
      e.target.style.height = Math.min(180, e.target.scrollHeight) + "px";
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
      await fetch("api/monitor/clear", { method: "POST", headers: authHeaders() }).catch(() => {});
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

    // Keyboard shortcuts (1-4 outside text inputs, Esc closes modals)
    document.addEventListener("keydown", e => {
      if (e.key === "Escape") {
        $("#ae-modal").hidden = true;
        $("#ae-modal").innerHTML = "";
        $("#pop-model").hidden = true;
        return;
      }
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const map = { "1": "console", "2": "chat", "3": "requests", "4": "hardware" };
      if (map[e.key]) setView(map[e.key]);
    });

    window.addEventListener("resize", () => {
      if (currentView === "console" && lastState) renderConsole(lastState);
    });

    // Start streams
    setView(currentView, false);
    probeDocs();

    openSSE("api/state/stream", (_ev, data) => {
      lastState = data;
      renderTopbar(data);
      if (currentView === "console") renderConsole(data);
      if (currentView === "hardware") renderHardware(data);
    }, st => {
      $("#sse-dot").classList.toggle("off", st !== "live");
      if (st === "offline") $("#foot-ticker-text").textContent = "Telemetry disconnected — retrying…";
    });

    openSSE("api/logs/stream", (_ev, data) => {
      if (data && Array.isArray(data.lines)) appendLogs(data.lines);
    }, st => {
      $("#log-live-dot").classList.toggle("off", st !== "live");
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
