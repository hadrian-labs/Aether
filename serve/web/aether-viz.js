"use strict";
/* Aether Visualization Engine - 100% original Hadrian Labs telemetry visuals:
   - Live Decode & Prefill TPS SVG area/line charts
   - 32x8 Context Core pixel-strata tray with Hare-Niemeyer largest-remainder rounding
   - 36x16 Expert Tier Residency pixel-strata map with live activation shimmer
   - VRAM Fit Bars (Ether GPU / Violet KV / Warm Sand RAM offload)
   - 1200x630 Aether Celestial Orbital PNG Share Card */

const AetherViz = (function () {
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function niceCeiling(v) {
    if (!Number.isFinite(v) || v <= 0) return 100;
    const exp = Math.pow(10, Math.floor(Math.log10(v)));
    const f = v / exp;
    const n = f <= 1.2 ? 1.2 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
    return n * exp;
  }

  function fmtK(n) {
    if (!Number.isFinite(n)) return "0";
    if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, "") + "M";
    if (n >= 1e4) return Math.round(n / 1e3) + "K";
    if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, "") + "K";
    return String(Math.round(n));
  }

  /* ---- 1. Live Throughput SVG Chart ---- */
  function drawSparkChart(el, values, opts) {
    if (!el) return;
    const pts = (Array.isArray(values) ? values : []).map(v => (typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0));
    const n = Math.max(pts.length, 60);
    const data = pts.length < n ? Array(n - pts.length).fill(0).concat(pts) : pts.slice(-n);
    const maxVal = Math.max(...data, 0);
    const ceil = niceCeiling(maxVal > 0 ? maxVal * 1.12 : (opts.fallbackMax || 100));
    const W = 560, H = 132, padL = 8, padR = 46, padT = 14, padB = 14;
    const pw = W - padL - padR, ph = H - padT - padB;
    const stroke = opts.stroke || "#74C7EC";
    const strokeHi = opts.strokeHi || "#B8E6FA";
    const gradId = opts.gradId || "ae-g-dec";

    const xOf = i => padL + (i / (n - 1)) * pw;
    const yOf = v => padT + ph - (Math.min(v, ceil) / ceil) * ph;

    let pathD = "";
    let areaD = "";
    let lastActive = -1;
    for (let i = 0; i < n; i++) {
      const x = xOf(i).toFixed(1), y = yOf(data[i]).toFixed(1);
      pathD += (i === 0 ? `M${x},${y}` : ` L${x},${y}`);
      if (data[i] > 0) lastActive = i;
    }
    areaD = `${pathD} L${xOf(n - 1).toFixed(1)},${(padT + ph).toFixed(1)} L${xOf(0).toFixed(1)},${(padT + ph).toFixed(1)} Z`;

    const gridYs = [0, 0.5, 1].map(frac => {
      const val = ceil * frac;
      const y = yOf(val).toFixed(1);
      const lbl = val >= 1000 ? fmtK(val) : String(Math.round(val));
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1C232E" stroke-dasharray="${frac === 0 ? "" : "3 4"}" stroke-width="1"/>`
           + `<text x="${W - padR + 6}" y="${(+y + 3.5).toFixed(1)}" fill="#5E6A7A" font-family="Geist Mono, monospace" font-size="10">${lbl}</text>`;
    }).join("");

    let dotSvg = "";
    if (lastActive >= 0) {
      const lx = xOf(lastActive).toFixed(1), ly = yOf(data[lastActive]).toFixed(1);
      dotSvg = `<circle cx="${lx}" cy="${ly}" r="5" fill="${stroke}" opacity="0.28"/>`
             + `<circle cx="${lx}" cy="${ly}" r="2.6" fill="${strokeHi}"/>`;
    }

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="${stroke}" stop-opacity="0.30"/>
          <stop offset="100%" stop-color="${stroke}" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      ${gridYs}
      ${maxVal > 0 ? `<path d="${areaD}" fill="url(#${gradId})"/><path d="${pathD}" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>${dotSvg}`
                   : `<text x="${(padL + pw / 2).toFixed(1)}" y="${(padT + ph / 2 + 4).toFixed(1)}" text-anchor="middle" fill="#4E5868" font-family="Geist Mono, monospace" font-size="11">${esc(opts.emptyLabel || "Idle")}</text>`}
    </svg>`;
  }

  /* ---- 2. Hare-Niemeyer Exact Rounding (256 cells = 32x8) ---- */
  function hareNiemeyer(counts, totalCells) {
    const sum = counts.reduce((a, b) => a + b, 0);
    if (sum <= 0) return counts.map(() => 0);
    const exact = counts.map(c => (c / sum) * totalCells);
    const floors = exact.map(e => Math.floor(e));
    // Guarantee any strictly positive category gets at least 1 cell
    for (let i = 0; i < counts.length; i++) {
      if (counts[i] > 0 && floors[i] === 0) floors[i] = 1;
    }
    let used = floors.reduce((a, b) => a + b, 0);
    const rems = exact.map((e, i) => ({ i, r: e - Math.floor(e), c: counts[i] }));
    if (used < totalCells) {
      rems.sort((a, b) => b.r - a.r);
      for (let k = 0; k < rems.length && used < totalCells; k++) {
        if (rems[k].c > 0) { floors[rems[k].i]++; used++; }
      }
    } else if (used > totalCells) {
      rems.sort((a, b) => a.r - b.r);
      for (let k = 0; k < rems.length && used > totalCells; k++) {
        if (floors[rems[k].i] > 1) { floors[rems[k].i]--; used--; }
      }
    }
    return floors;
  }

  /* ---- 3. 32x8 Context Core Pixel-Strata Canvas ---- */
  function drawContextCore(canvas, st) {
    if (!canvas) return;
    const COLS = 32, ROWS = 8, TOTAL = COLS * ROWS;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(320, Math.round(rect.width || 600));
    const H = Math.max(96, Math.round(rect.height || 112));
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#090B0F";
    ctx.fillRect(0, 0, W, H);

    const nCtx = Math.max(1, st.nCtx || 32768);
    const cached = Math.max(0, st.cached || 0);
    const promptFresh = Math.max(0, (st.prompt || 0) - cached);
    const generated = Math.max(0, st.generated || 0);
    const usedTok = Math.min(nCtx, cached + promptFresh + generated);
    // Reserve block at the right end (~12% visual sand cap like Aether brand sheet)
    const reserveCols = 3;
    const reserveCells = reserveCols * ROWS;
    const activeBudget = TOTAL - reserveCells;
    const freeTok = Math.max(0, nCtx - usedTok);

    // Compute exact cells across the 32x8 tray
    const [cCached, cPrompt, cGen, cFree] = hareNiemeyer([cached, promptFresh, generated, freeTok], activeBudget);

    // Build cell color array (left-to-right, bottom-up within each column)
    const cells = new Array(TOTAL).fill("#121720");
    let idx = 0;
    const fill = (count, color) => {
      for (let i = 0; i < count && idx < activeBudget; i++) cells[idx++] = color;
    };
    fill(cCached, "#8D7CF2");    // Violet bedrock (cached prefix)
    fill(cPrompt, "#4B96BC");    // Mid-Ether (prompt tokens)
    fill(cGen, "#B8E6FA");       // Bright-Ether (generating)
    fill(cFree, "#121720");      // Empty slot well

    // Right-end dark sand output reserve block with subtle warm sand flecks
    for (let i = activeBudget; i < TOTAL; i++) {
      cells[i] = "#2B2620";
    }
    // Decorative top/bottom corner markers on reserve block matching Aether concept
    cells[TOTAL - ROWS] = "#6B5E4E";
    cells[TOTAL - 1] = "#6B5E4E";
    cells[activeBudget] = "#52483C";

    // Draw 32x8 grid
    const gap = 2;
    const cellW = (W - gap * (COLS + 1)) / COLS;
    const cellH = (H - gap * (ROWS + 1)) / ROWS;
    const warnCol = Math.floor(COLS * 0.84); // 85% auto-compact / threshold dotted line

    for (let col = 0; col < COLS; col++) {
      for (let r = 0; r < ROWS; r++) {
        // Fill bottom-up inside each column
        const cellIdx = col * ROWS + (ROWS - 1 - r);
        let color = cells[cellIdx];
        if (col === warnCol && r % 2 === 1 && cellIdx >= (cCached + cPrompt + cGen)) {
          color = "#D95F59";
        }
        const x = gap + col * (cellW + gap);
        const y = gap + r * (cellH + gap);
        ctx.fillStyle = color;
        ctx.fillRect(Math.round(x), Math.round(y), Math.max(2, Math.floor(cellW)), Math.max(2, Math.floor(cellH)));
      }
    }
  }

  /* ---- 4. 36x16 Expert Tier Residency Pixel-Strata Map ---- */
  function drawExpertStrata(canvas, expMap) {
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(320, Math.round(rect.width || 600));
    const H = Math.max(96, Math.round(rect.height || 112));
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#090B0F";
    ctx.fillRect(0, 0, W, H);

    const tier = expMap && Array.isArray(expMap.tier) ? expMap.tier : null;
    const recent = expMap && Array.isArray(expMap.recent) ? expMap.recent : [];
    if (!tier || !tier.length) {
      ctx.fillStyle = "#4E5868";
      ctx.font = '11px "Geist Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("Awaiting expert residency map...", W / 2, H / 2 + 4);
      return;
    }

    // 576 cells = 36 cols x 16 rows (grouped in 3 blocks of 12 cols with clean channel gaps)
    const N = tier.length;
    const COLS = N === 576 ? 36 : Math.ceil(Math.sqrt(N * 2.2));
    const ROWS = Math.ceil(N / COLS);
    const maxRec = Math.max(1, ...recent);

    // Base & glowing RGB per tier: 0=VRAM Ether, 1=Peer Violet, 2=RAM Sand, 3=SSD Dark Stone
    const BASE = [
      [78, 166, 208],   // 0 Primary GPU (Ether)
      [126, 108, 224],  // 1 Peer GPU (Violet)
      [156, 141, 120],  // 2 Host RAM / CPU (Warm Sand)
      [74, 67, 60],     // 3 SSD / File (Dark Stone)
    ];
    const HOT = [
      [206, 242, 255],  // 0 Ether flash
      [212, 202, 255],  // 1 Violet flash
      [214, 198, 172],  // 2 Sand flash
      [217, 95, 89],    // 3 SSD active coral
    ];

    const gap = 1.5;
    const groupGap = COLS === 36 ? 6 : 0;
    const groups = COLS === 36 ? 3 : 1;
    const totalW = W - gap * (COLS + 1) - groupGap * (groups - 1);
    const cellW = totalW / COLS;
    const cellH = (H - gap * (ROWS + 1)) / ROWS;

    for (let i = 0; i < N; i++) {
      const r = Math.floor(i / COLS);
      const c = i % COLS;
      const gIdx = COLS === 36 ? Math.floor(c / 12) : 0;
      const x = gap + c * (cellW + gap) + gIdx * groupGap;
      const y = gap + r * (cellH + gap);

      const t = Math.min(3, Math.max(0, tier[i] | 0));
      const act = recent[i] > 0 ? Math.min(1, Math.sqrt(recent[i] / maxRec)) : 0;
      const b = BASE[t], h = HOT[t];
      const R = Math.round(b[0] + (h[0] - b[0]) * act);
      const G = Math.round(b[1] + (h[1] - b[1]) * act);
      const B = Math.round(b[2] + (h[2] - b[2]) * act);
      const alpha = act > 0 ? 1 : (t === 0 ? 0.85 : t === 1 ? 0.78 : 0.72);
      ctx.fillStyle = `rgba(${R},${G},${B},${alpha})`;
      ctx.fillRect(Math.round(x), Math.round(y), Math.max(2, Math.floor(cellW)), Math.max(2, Math.floor(cellH)));
    }
  }

  /* ---- 5. VRAM Fit Bars (Ether Experts + Violet KV + Slate Dense | Sand Spill) ---- */
  function renderFitBars(el, gpus, hwStatic, expMap, engine) {
    if (!el) return;
    const list = Array.isArray(gpus) ? gpus : [];
    const stGpus = (hwStatic && Array.isArray(hwStatic.gpus)) ? hwStatic.gpus : [];
    if (!list.length) {
      el.innerHTML = `<div class="mono muted small">Waiting for GPU memory telemetry...</div>`;
      return;
    }

    const tier = expMap && Array.isArray(expMap.tier) ? expMap.tier : [];
    const nTotal = tier.length || 1;
    const ramFrac = tier.filter(t => t === 2).length / nTotal;
    const ssdFrac = tier.filter(t => t === 3).length / nTotal;
    const ramSpillCells = Math.min(8, Math.round((ramFrac + ssdFrac) * 16));

    const gib = b => (b / (1024 ** 3)).toFixed(1);
    el.innerHTML = list.map((g, idx) => {
      const meta = stGpus.find(s => s.index === g.index) || stGpus[idx] || {};
      const name = (meta.name || `GPU ${g.index}`).replace(/^NVIDIA GeForce\s+/i, "");
      const tot = Math.max(1, g.mem_total || 1);
      const vp = g.vram_parts || {};
      const expP = ((vp.experts || 0) / tot) * 100;
      const kvP = ((vp.kv || 0) / tot) * 100;
      const othP = Math.max(0, (((vp.other != null ? vp.other : (g.mem_used || 0) - (vp.experts || 0) - (vp.kv || 0)) || 0) / tot) * 100);
      const spillHtml = idx === 0 && ramSpillCells > 0
        ? `<span class="fit-line" title="VRAM boundary"></span><div class="fit-spill-cells" title="Host RAM offload (neutral)">${"<span class=\"fit-spill-px\"></span>".repeat(ramSpillCells)}</div>`
        : `<span class="fit-line" title="VRAM capacity"></span>`;
      const note = idx === 0 && ramFrac > 0.01
        ? `${gib(g.mem_used)} / ${gib(tot)} GiB · ${(ramFrac * 100).toFixed(0)}% in RAM`
        : `${gib(g.mem_used)} / ${gib(tot)} GiB · fits`;
      return `<div class="fit-row">
        <div class="fit-head">
          <span><b>GPU ${g.index}</b> ${esc(name)}${idx > 0 ? " (Peer)" : ""}</span>
          <span>${esc(note)}</span>
        </div>
        <div class="fit-track-wrap">
          <div class="fit-track" title="Ether: Experts · Violet: KV Cache · Slate: Dense/Runtime">
            <div class="fit-seg experts" style="width:${expP.toFixed(1)}%"></div>
            <div class="fit-seg kv" style="width:${kvP.toFixed(1)}%"></div>
            <div class="fit-seg other" style="width:${othP.toFixed(1)}%"></div>
          </div>
          ${spillHtml}
        </div>
      </div>`;
    }).join("");
  }

  /* ---- 6. 1200x630 Aether Celestial Orbital PNG Share Card ---- */
  function drawShareCard(canvas, d) {
    const W = 1200, H = 630;
    canvas.width = W;
    canvas.height = H;
    const x = canvas.getContext("2d");

    // Deep cosmic obsidian base
    x.fillStyle = "#090B0F";
    x.fillRect(0, 0, W, H);

    // Subtle Ether + Violet atmospheric halo on the right
    const g1 = x.createRadialGradient(930, 290, 20, 930, 290, 420);
    g1.addColorStop(0, "rgba(116, 199, 236, 0.16)");
    g1.addColorStop(0.55, "rgba(141, 124, 242, 0.07)");
    g1.addColorStop(1, "rgba(9, 11, 15, 0)");
    x.fillStyle = g1;
    x.fillRect(0, 0, W, H);

    // Precision architectural starfield & orbital arcs on right half
    x.save();
    x.strokeStyle = "rgba(116, 199, 236, 0.14)";
    x.lineWidth = 1.2;
    [130, 200, 275].forEach((r, i) => {
      x.beginPath();
      x.arc(960, 295, r, 0, Math.PI * 2);
      x.stroke();
    });
    x.translate(960, 295);
    x.rotate(-0.55);
    x.strokeStyle = "rgba(184, 230, 250, 0.24)";
    x.lineWidth = 1.6;
    x.beginPath();
    x.ellipse(0, 0, 320, 92, 0, 0, Math.PI * 2);
    x.stroke();
    x.strokeStyle = "rgba(141, 124, 242, 0.22)";
    x.lineWidth = 1.2;
    x.beginPath();
    x.ellipse(0, 0, 230, 62, 0, 0, Math.PI * 2);
    x.stroke();
    x.restore();

    // Subtle deterministic pixel stars
    let seed = 0xAE74E2;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
    for (let i = 0; i < 65; i++) {
      const sx = 540 + rnd() * 640, sy = 30 + rnd() * 540, a = 0.12 + rnd() * 0.45;
      x.fillStyle = i % 5 === 0 ? `rgba(184, 230, 250, ${a})` : `rgba(236, 234, 228, ${a * 0.7})`;
      const sz = rnd() > 0.8 ? 2 : 1.5;
      x.fillRect(sx, sy, sz, sz);
    }

    // Center star flare inside the right orbital backdrop
    x.fillStyle = "rgba(214, 243, 255, 0.85)";
    x.beginPath();
    x.moveTo(960, 277); x.lineTo(963, 292); x.lineTo(978, 295); x.lineTo(963, 298);
    x.lineTo(960, 313); x.lineTo(957, 298); x.lineTo(942, 295); x.lineTo(957, 292);
    x.closePath();
    x.fill();

    // Outer hairline frame
    x.strokeStyle = "#1E2530";
    x.lineWidth = 2;
    x.strokeRect(1, 1, W - 2, H - 2);

    const L = 72;
    if (d.markImg) x.drawImage(d.markImg, L, 56, 62, 62);
    x.fillStyle = "#ECEAE4";
    x.textBaseline = "alphabetic";
    x.font = '600 44px Geist';
    // Wide-tracked A E T H E R wordmark
    const letters = "AETHER";
    let cx = L + 84;
    for (const ch of letters) {
      x.fillText(ch, cx, 98);
      cx += x.measureText(ch).width + 12;
    }
    x.font = '500 13px "Geist Mono"';
    x.fillStyle = "#74C7EC";
    x.fillText("A  H A D R I A N  L A B S  P R O J E C T", L + 86, 122);

    // Model title
    x.font = '500 32px Geist';
    x.fillStyle = "#ECEAE4";
    x.fillText(d.model || "Aether Model", L, 198);

    if (d.bench && d.bench.rows) {
      const rows = [
        ["conv", "Conversation"],
        ["struct", "Structured JSON"],
        ["prose", "Prose"],
        ["prefill", "Prefill"],
      ];
      rows.forEach(([id, label], idx) => {
        const r = d.bench.rows[id];
        if (!r) return;
        const y = 286 + idx * 54;
        x.font = '500 22px Geist';
        x.fillStyle = "#9BA5B4";
        x.fillText(label, L, y);
        x.font = '600 26px "Geist Mono"';
        x.fillStyle = id === "prefill" ? "#B8ABFC" : "#B8E6FA";
        x.textAlign = "right";
        const val = r.tps != null ? Number(r.tps).toLocaleString("en-US", { minimumFractionDigits: id === "prefill" ? 0 : 1, maximumFractionDigits: id === "prefill" ? 0 : 1 }) : "--";
        x.fillText(val, L + 390, y);
        x.textAlign = "left";
        x.font = '400 18px "Geist Mono"';
        x.fillStyle = "#677282";
        x.fillText("tok/s", L + 404, y);
      });
    } else {
      const stat = (sx, label, val, color) => {
        x.font = '500 13px "Geist Mono"';
        x.fillStyle = "#677282";
        x.fillText(label, sx, 286);
        x.font = '600 76px "Geist Mono"';
        x.fillStyle = color;
        x.fillText(val, sx, 366);
        const w = x.measureText(val).width;
        x.font = '400 18px "Geist Mono"';
        x.fillStyle = "#677282";
        x.fillText("tok/s", sx + w + 12, 366);
      };
      stat(L, "BEST DECODE", d.dec != null ? d.dec.toFixed(1) : "--", "#B8E6FA");
      stat(L + 360, "BEST PREFILL", d.pre != null ? Math.round(d.pre).toLocaleString("en-US") : "--", "#B8ABFC");
    }

    // Hardware strip
    x.font = '500 21px Geist';
    x.fillStyle = "#9BA5B4";
    if (d.gpu) x.fillText(d.gpu, L, 488);
    x.font = '400 16px "Geist Mono"';
    x.fillStyle = "#677282";
    if (d.cpu) x.fillText(d.cpu, L, 520);

    // Bottom bar
    x.fillStyle = "#1E2530";
    x.fillRect(L, 556, W - 2 * L, 1);
    x.font = '400 15px "Geist Mono"';
    x.fillStyle = "#677282";
    x.fillText(d.build ? `${d.date}  ·  ${d.build}` : d.date, L, 590);
    x.textAlign = "right";
    x.fillStyle = "#74C7EC";
    x.fillText("github.com/hadrian-labs/aether", W - L, 590);
    x.textAlign = "left";
  }

  return { drawSparkChart, drawContextCore, drawExpertStrata, renderFitBars, drawShareCard, fmtK };
})();
