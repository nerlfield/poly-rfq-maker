"""Lightweight, calm, ADHD/BPD-friendly live Web Desk server (`aiohttp`) for the Paper Bot.

Zero external CDN dependencies (pure self-contained HTML/CSS/SVG/JS) so it works immediately
over localhost or SSH port forwarding (`http://127.0.0.1:8787`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from aiohttp import web

log = logging.getLogger("poly_rfq.desk_ui")


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Poly RFQ Paper Desk</title>
  <style>
    :root {
      --bg: #0d1117;
      --card: #161b22;
      --card2: #1c222b;
      --border: #2a313c;
      --text: #e6edf3;
      --muted: #8b949e;
      --green: #3fb950;
      --green-bg: rgba(63, 185, 80, 0.14);
      --amber: #d29922;
      --amber-bg: rgba(210, 153, 34, 0.14);
      --red: #f85149;
      --red-bg: rgba(248, 81, 73, 0.14);
      --blue: #58a6ff;
      --blue-bg: rgba(88, 166, 255, 0.14);
      --purple: #bc8cff;
      --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font);
      font-size: 14px;
      line-height: 1.5;
    }
    .wrap {
      max-width: 1240px;
      margin: 0 auto;
      padding: 16px 20px 40px;
    }
    /* Top calm status strip */
    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      margin-bottom: 14px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 600;
      font-size: 15px;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      font-family: var(--mono);
    }
    .pill.ok { background: var(--green-bg); color: var(--green); }
    .pill.warn { background: var(--amber-bg); color: var(--amber); }
    .pill.bad { background: var(--red-bg); color: var(--red); }
    .pill.info { background: var(--blue-bg); color: var(--blue); }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
    .meta-strip {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
      font-family: var(--mono);
    }
    .chip {
      background: var(--card2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 3px 8px;
      color: var(--text);
    }
    .btn {
      background: var(--card2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 11px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn:hover { border-color: var(--blue); color: var(--blue); }
    .btn.active { background: var(--amber-bg); border-color: var(--amber); color: var(--amber); }
    .btn.primary { background: var(--blue-bg); border-color: var(--blue); color: var(--blue); }

    /* 4 calm KPI cards */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }
    @media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 520px) { .kpi-grid { grid-template-columns: 1fr; } }
    .kpi {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 13px 15px;
    }
    .kpi-label {
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 4px;
    }
    .kpi-val {
      font-size: 22px;
      font-weight: 700;
      font-family: var(--mono);
      margin-bottom: 4px;
    }
    .kpi-sub {
      font-size: 12px;
      color: var(--muted);
      font-family: var(--mono);
    }

    /* Tabs */
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 14px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
    }
    .tab {
      background: transparent;
      color: var(--muted);
      border: 1px solid transparent;
      border-radius: 7px;
      padding: 6px 13px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    .tab:hover { color: var(--text); background: var(--card); }
    .tab.active {
      color: var(--text);
      background: var(--card);
      border-color: var(--border);
    }
    .panel { display: none; }
    .panel.active { display: block; }

    /* Content cards */
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 14px;
    }
    .card h3 {
      margin: 0 0 10px;
      font-size: 14px;
      font-weight: 600;
      color: var(--text);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    @media (max-width: 860px) { .grid-2 { grid-template-columns: 1fr; } }

    .summary-banner {
      background: var(--card2);
      border-left: 3px solid var(--blue);
      border-radius: 6px;
      padding: 10px 14px;
      margin-bottom: 14px;
      font-size: 14px;
      color: var(--text);
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      font-family: var(--mono);
    }
    th, td {
      padding: 7px 8px;
      border-bottom: 1px solid var(--border);
      text-align: right;
    }
    th:first-child, td:first-child { text-align: left; }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    tr:last-child td { border-bottom: none; }
    tr.highlight { background: rgba(88, 166, 255, 0.08); }

    .pos { color: var(--green); }
    .neg { color: var(--red); }
    .warn-txt { color: var(--amber); }
    .muted { color: var(--muted); }

    /* Progress bars */
    .bar-row { margin-bottom: 12px; }
    .bar-head {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      font-family: var(--mono);
      margin-bottom: 4px;
    }
    .bar-track {
      height: 8px;
      background: var(--card2);
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .bar-fill { height: 100%; background: var(--blue); transition: width 0.25s ease; }
    .bar-fill.warn { background: var(--amber); }
    .bar-fill.bad { background: var(--red); }

    /* Quote decision feed */
    .filters { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .feed { display: flex; flex-direction: column; gap: 8px; }
    .q-item {
      background: var(--card2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .q-item.quoted { border-left: 3px solid var(--green); }
    .q-item.filled { border-left: 3px solid var(--blue); }
    .q-item.rejected { border-left: 3px solid var(--muted); }
    .q-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 4px;
      font-family: var(--mono);
      font-size: 12px;
    }
    .q-legs {
      font-size: 13px;
      color: var(--text);
      margin-bottom: 4px;
    }
    .q-expl {
      font-family: var(--mono);
      font-size: 12px;
      color: var(--muted);
      word-break: break-word;
    }

    /* Report viewer */
    .report-pre {
      background: var(--card2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
      font-family: var(--mono);
      font-size: 12.5px;
      line-height: 1.55;
      white-space: pre-wrap;
      overflow-x: auto;
      color: var(--text);
    }
    select {
      background: var(--card2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 12px;
      font-family: var(--mono);
    }
    .svg-box {
      width: 100%;
      height: 165px;
      background: var(--card2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px;
    }
  </style>
</head>
<body>
<div class="wrap">

  <!-- Calm Top Bar -->
  <div class="topbar">
    <div class="brand">
      <span>Poly RFQ Paper Desk</span>
      <span id="statusPill" class="pill warn"><span class="dot"></span>CONNECTING</span>
      <span id="modelPill" class="pill info">M7 4D Physics</span>
    </div>
    <div class="meta-strip">
      <span class="chip" id="uptimeChip">up 0m</span>
      <span class="chip" id="wsChip">RFQ 0 · CLOB 0</span>
      <span class="chip" id="latChip">eval 0.0ms</span>
      <span class="chip" id="sysChip">RAM 0MB · Disk 0GB</span>
      <button id="pauseBtn" class="btn" onclick="togglePause()">Pause UI</button>
    </div>
  </div>

  <!-- 4 Calm KPI Cards -->
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Quotes &amp; Fills</div>
      <div class="kpi-val" id="kpiQuotes">0 / 0</div>
      <div class="kpi-sub" id="kpiQuotesSub">0.0% quoted · 0 fills</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Realized / Expected P&amp;L</div>
      <div class="kpi-val" id="kpiPnl">$0.00</div>
      <div class="kpi-sub" id="kpiPnlSub">Exp $0.00 · MTM $0.00</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Downswing / Upswing</div>
      <div class="kpi-val" id="kpiSwings">$0 / $0</div>
      <div class="kpi-sub" id="kpiSwingsSub">0.00% / 0.00% of $50k</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Reserved Capital</div>
      <div class="kpi-val" id="kpiLocked">$0</div>
      <div class="kpi-sub" id="kpiLockedSub">Corr $0 · Cash $50,000</div>
    </div>
  </div>

  <!-- 5 Single-Focus Tabs -->
  <div class="tabs">
    <button class="tab active" data-tab="overview" onclick="setTab('overview')">Overview</button>
    <button class="tab" data-tab="quotes" onclick="setTab('quotes')">Quotes &amp; Explanations</button>
    <button class="tab" data-tab="risk" onclick="setTab('risk')">Inventory &amp; Risk</button>
    <button class="tab" data-tab="reports" onclick="setTab('reports')">30m Reports</button>
    <button class="tab" data-tab="infra" onclick="setTab('infra')">Infra &amp; Latencies</button>
  </div>

  <!-- TAB 1: OVERVIEW -->
  <div id="tab-overview" class="panel active">
    <div id="headlineBanner" class="summary-banner">Starting up... waiting for Polymarket RFQ &amp; CLOB feeds.</div>

    <div class="grid-2">
      <div class="card">
        <h3>RFQ Funnel &amp; Reject Reasons</h3>
        <div id="funnelTable"></div>
      </div>
      <div class="card">
        <h3>Live Sensitivity to Correlation (Shadow Trackers)</h3>
        <div id="sensTable"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Results by Market Type</h3>
        <div id="mktTable"></div>
      </div>
      <div class="card">
        <h3>Results by Combo Size</h3>
        <div id="sizeTable"></div>
      </div>
    </div>
  </div>

  <!-- TAB 2: QUOTES & EXPLANATIONS -->
  <div id="tab-quotes" class="panel">
    <div class="card">
      <h3>
        <span>Recent Quotes, Fills &amp; Rejects (Newest First)</span>
        <span class="muted" style="font-size:12px;font-family:var(--mono)" id="feedCount">0 items</span>
      </h3>
      <div class="filters">
        <button class="btn primary" data-flt="all" onclick="setFilter('all')">All</button>
        <button class="btn" data-flt="quoted" onclick="setFilter('quoted')">Quoted</button>
        <button class="btn" data-flt="same_game" onclick="setFilter('same_game')">Same-Game</button>
        <button class="btn" data-flt="fills" onclick="setFilter('fills')">Fills Only</button>
        <button class="btn" data-flt="rejected" onclick="setFilter('rejected')">Rejected</button>
      </div>
      <div id="quoteFeed" class="feed"></div>
    </div>
  </div>

  <!-- TAB 3: INVENTORY & RISK -->
  <div id="tab-risk" class="panel">
    <div class="grid-2">
      <div class="card">
        <h3>Risk Limit Utilization ($50k Bankroll)</h3>
        <div id="riskBars"></div>
      </div>
      <div class="card">
        <h3>Exposure Over Time (Exec &amp; Correlated Locked)</h3>
        <div id="expChart" class="svg-box"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3>Top Match-Key Exposures (Cap $3,000)</h3>
        <div id="topMatchesTable"></div>
      </div>
      <div class="card">
        <h3>Open Paper Fills</h3>
        <div id="openFillsTable"></div>
      </div>
    </div>
  </div>

  <!-- TAB 4: 30-MINUTE REPORTS -->
  <div id="tab-reports" class="panel">
    <div class="card">
      <h3>
        <span>Explanatory 30-Minute Reports</span>
        <div style="display:flex;gap:8px;align-items:center">
          <select id="reportSelect" onchange="renderSelectedReport()"></select>
          <button class="btn primary" onclick="triggerReportNow()">Generate Snapshot Now</button>
        </div>
      </h3>
      <div id="reportBody" class="report-pre">No report generated yet. Click "Generate Snapshot Now" or wait for the 30-minute timer.</div>
    </div>
  </div>

  <!-- TAB 5: INFRA & LATENCIES -->
  <div id="tab-infra" class="panel">
    <div class="grid-2">
      <div class="card">
        <h3>Feed Health, Latencies &amp; Anti-Bot Filter</h3>
        <div id="infraMetrics"></div>
      </div>
      <div class="card">
        <h3>Hourly JSONL &rarr; Verified Zstd-3 Parquet Pipeline</h3>
        <div id="storageInfo"></div>
      </div>
    </div>
    <div class="card">
      <h3>Recent Infrastructure &amp; Reconnect Events</h3>
      <div id="infraEvents"></div>
    </div>
  </div>

</div>

<script>
let paused = false;
let activeTab = "overview";
let quoteFilter = "all";
let lastState = null;
let reportsCache = [];

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function fmtUsd(v, signed=false) {
  const n = Number(v || 0);
  const abs = Math.abs(n).toLocaleString("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2});
  if (signed) return (n >= 0 ? "+$" : "-$") + abs;
  return (n < 0 ? "-$" : "$") + abs;
}
function fmtIntUsd(v) {
  const n = Number(v || 0);
  return (n < 0 ? "-$" : "$") + Math.abs(Math.round(n)).toLocaleString("en-US");
}
function pnlCls(v) { return Number(v || 0) > 0.001 ? "pos" : (Number(v || 0) < -0.001 ? "neg" : "muted"); }

function setTab(t) {
  activeTab = t;
  document.querySelectorAll(".tab").forEach(el => el.classList.toggle("active", el.dataset.tab === t));
  document.querySelectorAll(".panel").forEach(el => el.classList.toggle("active", el.id === "tab-" + t));
  if (t === "reports") fetchReports();
}
function setFilter(f) {
  quoteFilter = f;
  document.querySelectorAll("[data-flt]").forEach(el => el.classList.toggle("primary", el.dataset.flt === f));
  if (lastState) renderQuotes(lastState);
}
function togglePause() {
  paused = !paused;
  const btn = document.getElementById("pauseBtn");
  btn.textContent = paused ? "Resume UI" : "Pause UI";
  btn.classList.toggle("active", paused);
}

function makeTable(headers, rows, highlightIdx=-1) {
  let h = "<table><thead><tr>" + headers.map(x => "<th>" + esc(x) + "</th>").join("") + "</tr></thead><tbody>";
  if (!rows.length) {
    h += '<tr><td colspan="' + headers.length + '" class="muted" style="text-align:center">No data yet</td></tr>';
  } else {
    rows.forEach((r, i) => {
      h += '<tr class="' + (i === highlightIdx ? "highlight" : "") + '">' + r.map(c => "<td>" + c + "</td>").join("") + "</tr>";
    });
  }
  return h + "</tbody></table>";
}

function renderSvgChart(series) {
  if (!series || series.length < 2) {
    return '<div class="muted" style="padding:60px 10px;text-align:center;font-family:var(--mono);font-size:12px">Collecting time-series points...</div>';
  }
  const w = 520, h = 148, pad = 22;
  const maxY = Math.max(100, ...series.map(p => Math.max(p.exec_locked || 0, p.corr_locked || 0)));
  const xStep = (w - 2 * pad) / Math.max(1, series.length - 1);
  const toPts = key => series.map((p, i) => {
    const x = pad + i * xStep;
    const y = h - pad - ((p[key] || 0) / maxY) * (h - 2 * pad);
    return x.toFixed(1) + "," + y.toFixed(1);
  }).join(" ");
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">
    <line x1="${pad}" y1="${h-pad}" x2="${w-pad}" y2="${h-pad}" stroke="#2a313c" stroke-width="1"/>
    <line x1="${pad}" y1="${pad}" x2="${w-pad}" y2="${pad}" stroke="#2a313c" stroke-dasharray="3,3" stroke-width="1"/>
    <polyline fill="none" stroke="#58a6ff" stroke-width="2" points="${toPts("exec_locked")}"/>
    <polyline fill="none" stroke="#d29922" stroke-width="2" points="${toPts("corr_locked")}"/>
    <text x="${pad}" y="14" fill="#8b949e" font-size="10" font-family="monospace">Peak $${Math.round(maxY).toLocaleString()} | Blue: Exec Locked · Amber: Correlated Locked</text>
  </svg>`;
}

function renderBar(label, val, cap) {
  const pct = Math.min(100, (val / Math.max(1, cap)) * 100);
  const cls = pct >= 85 ? "bad" : (pct >= 60 ? "warn" : "");
  return `<div class="bar-row">
    <div class="bar-head"><span>${esc(label)}</span><span>${fmtIntUsd(val)} / ${fmtIntUsd(cap)} (${pct.toFixed(1)}%)</span></div>
    <div class="bar-track"><div class="bar-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
  </div>`;
}

function renderQuotes(st) {
  const items = (quoteFilter === "fills") ? (st.recent_fills || []) : (st.recent_decisions || []);
  const filtered = items.filter(x => {
    if (quoteFilter === "all" || quoteFilter === "fills") return true;
    if (quoteFilter === "quoted") return x.accepted === true;
    if (quoteFilter === "same_game") return x.has_se === true;
    if (quoteFilter === "rejected") return x.accepted === false;
    return true;
  });
  document.getElementById("feedCount").textContent = filtered.length + " shown";
  const box = document.getElementById("quoteFeed");
  if (!filtered.length) {
    box.innerHTML = '<div class="muted" style="padding:20px;text-align:center">No matching events yet.</div>';
    return;
  }
  box.innerHTML = filtered.slice(0, 60).map(item => {
    if (quoteFilter === "fills") {
      return `<div class="q-item filled">
        <div class="q-top">
          <span><span class="pill info">FILLED ${esc(item.direction)}</span> <b>${esc(item.market_type)}</b> · ${item.n_legs}-leg ${item.has_se ? "· SAME-GAME" : ""}</span>
          <span class="muted">${esc(item.ts_utc)} · lat ${Number(item.fill_latency_ms||0).toFixed(0)}ms</span>
        </div>
        <div class="q-legs">Quote ${Number(item.quote_p).toFixed(3)} vs Trade ${Number(item.trade_p).toFixed(3)} · Fair ${Number(item.fair_p).toFixed(3)} · ${Number(item.shares).toFixed(0)} sh (${fmtUsd(item.coll)} locked · exp ${fmtUsd(item.exp_edge, true)})</div>
        <div class="q-expl">${esc(item.explanation)}</div>
      </div>`;
    }
    const cls = item.accepted ? "quoted" : "rejected";
    const badge = item.accepted
      ? `<span class="pill ok">QUOTED ${esc(item.direction)}</span>`
      : `<span class="pill warn">REJECT: ${esc(item.reason)}</span>`;
    return `<div class="q-item ${cls}">
      <div class="q-top">
        <span>${badge} <b>${esc(item.market_type || "unknown")}</b> · ${item.n_legs || 0}-leg ${item.has_se ? '<span class="pill info">SAME-GAME</span>' : ""}</span>
        <span class="muted">${esc(item.ts_utc)} · eval ${Number(item.eval_ms||0).toFixed(2)}ms</span>
      </div>
      <div class="q-legs">${esc(item.legs_summary || item.rfq_id)}</div>
      <div class="q-expl">${esc(item.explanation || item.reason)}</div>
    </div>`;
  }).join("");
}

function renderState(st) {
  lastState = st;
  const p = st.primary || {};
  const c = p.counts || {};
  const inf = st.infra || {};

  // Status pill
  const sp = document.getElementById("statusPill");
  const rfqUp = (inf.rfq_ws_conns || 0) > 0;
  if (rfqUp && !inf.disk_paused) {
    sp.className = "pill ok"; sp.innerHTML = '<span class="dot"></span>LIVE PAPER';
  } else if (inf.disk_paused) {
    sp.className = "pill bad"; sp.innerHTML = '<span class="dot"></span>LOW DISK PAUSED';
  } else {
    sp.className = "pill warn"; sp.innerHTML = '<span class="dot"></span>RECONNECTING';
  }

  document.getElementById("uptimeChip").textContent = "up " + (inf.uptime_str || "0m");
  document.getElementById("wsChip").textContent = `RFQ ${inf.rfq_ws_conns||0} (rec ${inf.rfq_reconnects||0}) · CLOB ${inf.clob_books||0} books (rec ${inf.clob_reconnects||0})`;
  document.getElementById("latChip").textContent = `eval p50 ${Number(inf.eval_p50_ms||0).toFixed(2)}ms · p95 ${Number(inf.eval_p95_ms||0).toFixed(2)}ms`;
  document.getElementById("sysChip").textContent = `RAM ${Math.round(inf.ram_mb||0)}MB · Free ${Number(inf.disk_free_gib||0).toFixed(1)}GB · ${inf.compacted_files||0} pq`;

  // KPI cards
  document.getElementById("kpiQuotes").textContent = `${(c.quoted||0).toLocaleString()} / ${(c.received||0).toLocaleString()}`;
  document.getElementById("kpiQuotesSub").textContent = `${Number(p.quote_rate_pct||0).toFixed(1)}% quoted · ${c.executed||0} fills (${Number(p.exec_rate_of_quoted_pct||0).toFixed(1)}%)`;

  const kpiPnl = document.getElementById("kpiPnl");
  kpiPnl.textContent = fmtUsd(p.realized_pnl_usd || 0, true);
  kpiPnl.className = "kpi-val " + pnlCls(p.realized_pnl_usd || 0);
  document.getElementById("kpiPnlSub").textContent = `Exp ${fmtUsd(p.exp_pnl_all_usd||0, true)} (${Number(p.ev_per_share_all_cents||0).toFixed(2)}c/sh) · ROI ${Number(p.roi_realized_bankroll_pct||0).toFixed(2)}% · Sharpe ${Number(p.sharpe_per_fill||0).toFixed(2)}`;

  document.getElementById("kpiSwings").innerHTML = `<span class="neg">${fmtIntUsd(p.max_downswing_usd||0)}</span> / <span class="pos">+${fmtIntUsd(Math.max(0,p.max_upswing_usd||0))}</span>`;
  document.getElementById("kpiSwingsSub").textContent = `${Number(p.max_downswing_pct||0).toFixed(2)}% / +${Number(p.max_upswing_pct||0).toFixed(2)}% of $50k`;

  const execLock = p.exec_locked_usd || 0;
  const reserved = p.reserved_usd ?? (execLock + (p.pend_locked_usd || 0));
  const freeCash = p.free_cash_usd ?? ((p.cash_usd ?? 50000) - (p.pend_locked_usd || 0));
  document.getElementById("kpiLocked").textContent = `${fmtIntUsd(reserved)} / $25k`;
  document.getElementById("kpiLockedSub").textContent = `Executed ${fmtIntUsd(execLock)} · Free ${fmtIntUsd(freeCash)}`;

  // Headline
  document.getElementById("headlineBanner").textContent = st.headline || "Listening to live Polymarket RFQs.";

  // Overview tables
  const rejRows = Object.entries(p.rejects || {}).slice(0, 8).map(([k, v]) => [esc(k), v.toLocaleString()]);
  document.getElementById("funnelTable").innerHTML = makeTable(
    ["Metric / Reject Reason", "Count"],
    [
      ["Received (non-bot)", (c.received||0).toLocaleString()],
      ["Bot Spam Dropped", (inf.bot_dropped||0).toLocaleString()],
      ["Quoted", `${(c.quoted||0).toLocaleString()} (${Number(p.quote_rate_pct||0).toFixed(2)}%)`],
      ["Executed (price-match)", `${(c.executed||0).toLocaleString()} (${Number(p.exec_rate_of_quoted_pct||0).toFixed(4)}% of quoted)`],
      ["Volume (Shares / $ Notional / $ Coll)", `${Number(p.total_volume_shares||0).toLocaleString("en-US",{maximumFractionDigits:1})} sh / ${fmtUsd(p.total_volume_notional_usd||0)} / ${fmtUsd(p.total_collateral_usd||0)}`],
      ["EV/Share · ROI · Sharpe", `${Number(p.ev_per_share_all_cents||0).toFixed(2)}c/sh · ${Number(p.roi_realized_bankroll_pct||0).toFixed(2)}% · ${Number(p.sharpe_per_fill||0).toFixed(2)}/fill`],
      ["Expired / Outbid", (c.expired||0).toLocaleString()],
      ["Rejected Total", (c.rejected||0).toLocaleString()],
      ...rejRows,
    ]
  );

  const sens = st.sensitivity || [];
  let primaryIdx = sens.findIndex(x => x.name === p.name);
  document.getElementById("sensTable").innerHTML = makeTable(
    ["Strategy", "Quoted", "Exec", "Exp P&L", "Realized", "SG P&L"],
    sens.map(r => [
      esc(r.name),
      (r.counts?.quoted||0).toLocaleString(),
      (r.counts?.executed||0).toLocaleString(),
      `<span class="${pnlCls(r.exp_pnl_all_usd)}">${fmtUsd(r.exp_pnl_all_usd, true)}</span>`,
      `<span class="${pnlCls(r.realized_pnl_usd)}">${fmtUsd(r.realized_pnl_usd, true)}</span>`,
      `<span class="${pnlCls(r.same_game_realized_usd)}">${fmtUsd(r.same_game_realized_usd, true)}</span>`,
    ]),
    primaryIdx
  );

  const fmtGrpRows = arr => (arr || []).map(r => [
    esc(r.group), r.exec, r.settled, fmtIntUsd(r.coll_usd),
    `<span class="${pnlCls(r.exp_all_usd)}">${fmtUsd(r.exp_all_usd, true)}</span>`,
    `<span class="${pnlCls(r.realized_pnl_usd)}">${fmtUsd(r.realized_pnl_usd, true)}</span>`,
  ]);
  document.getElementById("mktTable").innerHTML = makeTable(["Type","Exec","Settled","Locked","Exp","Realized"], fmtGrpRows(p.by_market_type));
  document.getElementById("sizeTable").innerHTML = makeTable(["Size","Exec","Settled","Locked","Exp","Realized"], fmtGrpRows(p.by_combo_size));

  // Quotes feed
  renderQuotes(st);

  // Risk tab
  document.getElementById("riskBars").innerHTML =
    renderBar("Executed Capital Locked", execLock, 25000) +
    renderBar("Reserved (Executed + All Pending)", reserved, 25000) +
    renderBar("Peak Executed Match Exposure", p.peak_match_exp_usd || 0, 3000) +
    renderBar("Peak Executed Single-Leg Exposure", p.peak_leg_exp_usd || 0, 1500) +
    renderBar("Same-Game Correlated Locked", p.corr_locked_usd || 0, 15000) +
    `<div class="muted" style="font-size:12px;font-family:var(--mono);margin-top:8px">Raw indicative pending quotes (25s TTL): ${fmtIntUsd(p.pend_locked_usd||0)} · Risk actions: widened=${p.risk_actions?.widened||0} · skewed=${p.risk_actions?.skewed||0} · sized_down=${p.risk_actions?.sized_down||0} · risk_rejected=${p.risk_actions?.risk_rejected||0}</div>`;

  document.getElementById("expChart").innerHTML = renderSvgChart(st.exposure_series || []);

  document.getElementById("topMatchesTable").innerHTML = makeTable(
    ["Match Key", "Exposure"],
    (p.top_matches || []).map(x => [esc(x.match_key), fmtUsd(x.exposure_usd)])
  );

  document.getElementById("openFillsTable").innerHTML = makeTable(
    ["Type", "Dir", "Quote", "Trade", "Locked", "Exp Edge"],
    (st.open_fills || []).slice(0, 12).map(f => [
      esc(f.market_type) + (f.has_se ? " (SG)" : ""),
      esc(f.direction),
      Number(f.quote_p).toFixed(3),
      Number(f.trade_p).toFixed(3),
      fmtUsd(f.coll),
      `<span class="${pnlCls(f.exp_edge)}">${fmtUsd(f.exp_edge, true)}</span>`,
    ])
  );

  // Infra tab
  document.getElementById("infraMetrics").innerHTML = makeTable(
    ["Metric", "Value"],
    [
      ["RFQ WS Active / Reconnects", `${inf.rfq_ws_conns||0} active · ${inf.rfq_reconnects||0} reconnects`],
      ["RFQ Rate / Trades Seen", `${Number(inf.rfq_rate_s||0).toFixed(2)}/s · ${(inf.trades_seen||0).toLocaleString()} trades`],
      ["Bot Filter Dropped / Active Bans", `${(inf.bot_dropped||0).toLocaleString()} dropped · ${inf.bot_bans||0} banned`],
      ["CLOB Shards / Books / Stale", `${inf.clob_shards||0} shards · ${(inf.clob_books||0).toLocaleString()} books · ${inf.clob_stale||0} stale`],
      ["CLOB Frames / Reconnects", `${(inf.clob_frames||0).toLocaleString()} frames · ${inf.clob_reconnects||0} reconnects`],
      ["Catalog Indexed Legs", (inf.catalog_legs||0).toLocaleString()],
      ["Eval Latency (p50 / p95 / p99)", `${Number(inf.eval_p50_ms||0).toFixed(2)} / ${Number(inf.eval_p95_ms||0).toFixed(2)} / ${Number(inf.eval_p99_ms||0).toFixed(2)} ms`],
      ["CPU / Process RAM / Disk Free", `${Number(inf.cpu_pct||0).toFixed(1)}% · ${Math.round(inf.ram_mb||0)} MB · ${Number(inf.disk_free_gib||0).toFixed(1)} GiB`],
    ]
  );

  const actF = (st.storage?.active_files || []).map(f => [esc(f.stream), esc(f.hour), f.records.toLocaleString(), f.size_kb + " KB"]);
  const cmpF = (st.storage?.recent_compactions || []).slice(0, 6).map(e => [esc(e.stream), esc(e.hour_key), e.rows.toLocaleString(), `${(e.parquet_bytes/1024).toFixed(1)} KB (${e.ratio}x)`]);
  document.getElementById("storageInfo").innerHTML =
    `<div class="muted" style="font-size:12px;margin-bottom:6px">Active Hourly JSONL Streams (auto-compressed to Zstd-3 Parquet at UTC hour close):</div>` +
    makeTable(["Stream", "UTC Hour", "Rows", "Size"], actF) +
    `<div class="muted" style="font-size:12px;margin:10px 0 6px">Completed Verified Parquet Compactions (total saved: ${((st.storage?.total_saved_bytes||0)/1024).toFixed(1)} KB):</div>` +
    makeTable(["Stream", "Hour", "Rows", "Parquet"], cmpF);

  document.getElementById("infraEvents").innerHTML = makeTable(
    ["Time (UTC)", "Level", "Event"],
    (st.infra_events || []).slice(0, 20).map(ev => [esc(ev.ts_utc), esc(ev.level), esc(ev.message)])
  );
}

async function fetchReports() {
  try {
    const res = await fetch("/api/reports");
    const data = await res.json();
    reportsCache = data.reports || [];
    const sel = document.getElementById("reportSelect");
    const prev = sel.value;
    sel.innerHTML = reportsCache.map((r, i) => `<option value="${i}">${esc(r.ts_iso)} (${esc(r.label)})</option>`).join("");
    if (prev && Number(prev) < reportsCache.length) sel.value = prev;
    renderSelectedReport();
  } catch (e) {}
}

function renderSelectedReport() {
  const idx = Number(document.getElementById("reportSelect").value || 0);
  const body = document.getElementById("reportBody");
  if (!reportsCache.length || !reportsCache[idx]) {
    body.textContent = 'No report generated yet. Click "Generate Snapshot Now" or wait for the 30-minute timer.';
    return;
  }
  body.textContent = reportsCache[idx].markdown || "";
}

async function triggerReportNow() {
  try {
    await fetch("/api/report_now", {method: "POST"});
    await fetchReports();
  } catch (e) {}
}

async function poll() {
  if (!paused) {
    try {
      const res = await fetch("/api/state");
      if (res.ok) renderState(await res.json());
    } catch (e) {
      const sp = document.getElementById("statusPill");
      sp.className = "pill bad";
      sp.innerHTML = '<span class="dot"></span>DESK OFFLINE';
    }
  }
}

poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


class DeskWebServer:
    """Async aiohttp server hosting the live paper-trading desk UI & JSON APIs."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8787,
        get_state: Callable[[], dict[str, Any]],
        get_reports: Callable[[], list[dict[str, Any]]],
        trigger_report: Callable[[], dict[str, Any]],
    ) -> None:
        self.host = host
        self.port = int(port)
        self._get_state = get_state
        self._get_reports = get_reports
        self._trigger_report = trigger_report
        self._app = web.Application()
        self._app.router.add_get("/", self._handle_index)
        self._app.router.add_get("/health", self._handle_health)
        self._app.router.add_get("/api/state", self._handle_state)
        self._app.router.add_get("/api/reports", self._handle_reports)
        self._app.router.add_post("/api/report_now", self._handle_report_now)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None

    async def _handle_index(self, _req: web.Request) -> web.Response:
        return web.Response(text=DASHBOARD_HTML, content_type="text/html", charset="utf-8")

    async def _handle_health(self, _req: web.Request) -> web.Response:
        st = self._get_state()
        inf = st.get("infra", {})
        return web.json_response(
            {
                "status": "ok",
                "rfq_ws_conns": inf.get("rfq_ws_conns", 0),
                "clob_books": inf.get("clob_books", 0),
                "uptime_s": inf.get("uptime_s", 0),
                "quotes": st.get("primary", {}).get("counts", {}).get("quoted", 0),
            }
        )

    async def _handle_state(self, _req: web.Request) -> web.Response:
        return web.json_response(self._get_state())

    async def _handle_reports(self, _req: web.Request) -> web.Response:
        reps = list(reversed(self._get_reports()))
        return web.json_response({"reports": reps})

    async def _handle_report_now(self, _req: web.Request) -> web.Response:
        rec = self._trigger_report()
        return web.json_response({"ok": True, "filename": rec.get("filename"), "ts_iso": rec.get("ts_iso")})

    async def start(self) -> None:
        self._runner = web.AppRunner(self._app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port, reuse_address=True)
        await self._site.start()
        log.info("Live Desk Panel listening on http://%s:%d", self.host, self.port)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None
