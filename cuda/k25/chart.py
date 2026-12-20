"""Draws the comparison of kernel 25 and cuBLAS from the table that summarize.py writes.

    python3 cuda/k25/chart.py cuda/k25/results/sweep.csv cuda/k25/results/chart.html

The page has two figures and a table. The first figure has one bar for every size: how much faster or slower kernel 25
is than the faster of the two cuBLAS calls (cublasGemmEx and cublasLtMatmul). The second figure shows the throughput
of both on cubes. The page needs no network and no other file.
"""

import csv
import html
import json
import sys
from collections import defaultdict

OURS = "k25:g2"       # kernel 25 with the two lists of clusters from the probe of the L2 cache
OURS_PLAIN = "k25"    # kernel 25 without the probe
CUBLAS = ("blas", "lt")


def load(path):
    sizes = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["layout"], int(r["M"]), int(r["K"]), int(r["N"]))
            sizes[key][r["method"]] = r
    return sizes


def family(layout, M, K, N):
    if layout == "nt":
        if N % 8:
            return 5
        return 3 if M > 128 else 4
    if M == K == N:
        return 0
    if M == 4096 and N == 4096:
        return 1
    return 2


FAMILIES = [
    ("Cubes, M = K = N", "B is K x N"),
    ("4096 x K x 4096", "B is K x N"),
    ("Other shapes", "B is K x N"),
    ("Sizes of a linear layer with 4096 rows of A", "B is N x K, the sizes that DeepGEMM tests"),
    ("Sizes of a linear layer with 128 rows of A", "B is N x K, the sizes that DeepGEMM tests"),
    ("Sizes with N a multiple of 4 and not of 8", "B is N x K"),
]


def rows_of(sizes):
    rows = []
    for (layout, M, K, N), m in sizes.items():
        if OURS not in m and OURS_PLAIN not in m:
            continue
        base = [b for b in CUBLAS if b in m]
        if not base:
            continue
        best = min(base, key=lambda b: float(m[b]["median_us"]))
        ours = m.get(OURS) or m[OURS_PLAIN]
        ratio, lo, hi = float(ours["time_over_cublas"]), float(ours["ratio_min"]), float(ours["ratio_max"])
        row = {
            "fam": family(layout, M, K, N), "layout": layout, "M": M, "K": K, "N": N,
            "label": f"{M} x {K} x {N}",
            "cublas_us": float(m[best]["median_us"]), "cublas_call": "cublasGemmEx" if best == "blas" else "cublasLtMatmul",
            "cublas_tflops": float(m[best]["tflops"]),
            "ours_us": float(ours["median_us"]), "ours_tflops": float(ours["tflops"]),
            # speed of kernel 25 over the speed of cuBLAS, minus one, in percent. The range is over the rounds
            "gain": (1 / ratio - 1) * 100, "gain_lo": (1 / hi - 1) * 100, "gain_hi": (1 / lo - 1) * 100,
            "clock": float(ours["clock_mhz"]), "watts": float(ours["watts"]),
            "plain_us": None, "plain_gain": None, "k22_us": None, "k22_gain": None,
        }
        if OURS in m and OURS_PLAIN in m:
            row["plain_us"] = float(m[OURS_PLAIN]["median_us"])
            row["plain_gain"] = (1 / float(m[OURS_PLAIN]["time_over_cublas"]) - 1) * 100
        if "k22" in m:
            row["k22_us"] = float(m["k22"]["median_us"])
            row["k22_gain"] = (1 / float(m["k22"]["time_over_cublas"]) - 1) * 100
        rows.append(row)
    size = lambda r: r["M"] * r["K"] * r["N"]
    order = {0: lambda r: r["M"], 1: lambda r: r["K"], 2: size, 3: size, 4: size, 5: size}
    rows.sort(key=lambda r: (r["fam"], order[r["fam"]](r)))
    return rows


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kernel 25 and cuBLAS on a B200</title>
<meta name="claude:search" content="A benchmark page that compares a hand-written matrix multiply kernel for NVIDIA B200 tensor cores (kernel 25, BF16 inputs and FP32 output) with cuBLAS over many matrix sizes. It has a bar for every size that shows how much faster or slower the kernel is, a line chart of throughput on cubes, and a table with all the numbers.">
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --faster: #257de0; --slower: #ec4647; --cublas: #f47230; --wash: rgba(11,11,11,0.04);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --faster: #338ced; --slower: #eb6263; --cublas: #e76624; --wash: rgba(255,255,255,0.05);
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --faster: #338ced; --slower: #eb6263; --cublas: #e76624; --wash: rgba(255,255,255,0.05);
}
html, body { margin: 0; }
.viz-root { background: var(--page); color: var(--text-primary); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
  padding: 24px 16px 48px; min-height: 100vh; box-sizing: border-box; }
.wrap { max-width: 920px; margin: 0 auto; }
h1 { font-size: 22px; font-weight: 600; margin: 0 0 6px; }
h2 { font-size: 16px; font-weight: 600; margin: 0 0 4px; }
p { margin: 0 0 10px; }
.sub { color: var(--text-secondary); }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 18px 18px 12px; margin: 16px 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 16px 0 0; }
.tile { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.tile .v { font-size: 24px; font-weight: 600; }
.tile .l { color: var(--text-secondary); font-size: 13px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; color: var(--text-secondary); font-size: 13px; margin: 6px 0 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 14px; height: 10px; border-radius: 2px; display: inline-block; }
.ring { width: 8px; height: 8px; border-radius: 50%; border: 2px solid var(--text-secondary); display: inline-block; box-sizing: border-box; }
.whisk { width: 16px; height: 2px; background: var(--text-primary); display: inline-block; }
.key { width: 16px; height: 2px; display: inline-block; }
svg { display: block; width: 100%; height: auto; overflow: visible; }
svg text { font: 12px system-ui, -apple-system, "Segoe UI", sans-serif; fill: var(--text-secondary); font-variant-numeric: tabular-nums; }
svg text.name { fill: var(--text-primary); }
svg text.val { fill: var(--text-primary); }
svg text.fam { fill: var(--text-primary); font-weight: 600; font-size: 13px; }
.hit { fill: transparent; cursor: default; }
.hit:hover, .hit:focus { fill: var(--wash); outline: none; }
#tip { position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary); border: 1px solid var(--border);
  border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.16); padding: 8px 10px; font-size: 13px; display: none; max-width: 340px; z-index: 5;
  font-variant-numeric: tabular-nums; }
#tip b { font-weight: 600; }
#tip .r { display: flex; justify-content: space-between; gap: 16px; }
#tip .r span:first-child { color: var(--text-secondary); }
table { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 5px 6px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--text-secondary); font-weight: 500; position: sticky; top: 0; background: var(--surface-1); }
tr.famrow td { font-weight: 600; text-align: left; padding-top: 14px; }
.scroll { overflow-x: auto; }
details summary { cursor: pointer; color: var(--text-secondary); margin: 4px 0 10px; }
</style>
</head>
<body>
<div class="viz-root"><div class="wrap">
<h1>Kernel 25 and cuBLAS on one B200</h1>
<p class="sub" id="lede"></p>
<div class="tiles" id="tiles"></div>

<div class="card">
  <h2>Speed of kernel 25 against cuBLAS, for every size</h2>
  <p class="sub">A bar to the right of the line means kernel 25 is faster. The value is the speed of kernel 25 divided by the speed of the faster cuBLAS call, minus one. <span id="cutnote"></span></p>
  <div class="legend">
    <span><i class="sw" style="background:var(--faster)"></i>kernel 25 is faster</span>
    <span><i class="sw" style="background:var(--slower)"></i>kernel 25 is slower</span>
    <span><i class="whisk"></i>lowest and highest round</span>
    <span><i class="ring"></i>kernel 25 without the probe of the L2 cache</span>
  </div>
  <svg id="bars" role="img" aria-label="Speed of kernel 25 against cuBLAS for every size. The table below has the same numbers."></svg>
</div>

<div class="card">
  <h2>Throughput on cubes</h2>
  <p class="sub">Trillions of floating point operations per second (2 M N K divided by the time of a launch), for M = K = N. The sizes are on a log scale.</p>
  <div class="legend">
    <span><i class="key" style="background:var(--faster)"></i>kernel 25</span>
    <span><i class="key" style="background:var(--cublas)"></i>cuBLAS, the faster call</span>
  </div>
  <svg id="lines" role="img" aria-label="Throughput of kernel 25 and cuBLAS on cubes. The table below has the same numbers."></svg>
</div>

<div class="card">
  <h2>The numbers</h2>
  <p class="sub">Times are medians over the rounds, in microseconds for one launch. Speed against cuBLAS is in percent, and positive means faster than cuBLAS.</p>
  <div class="scroll"><table id="table"></table></div>
</div>
<p class="sub" id="foot"></p>
</div>
<div id="tip" role="status"></div>
</div>
<script>
// ?theme=light or ?theme=dark shows the page in that theme, whatever the system is set to
const wanted = new URLSearchParams(location.search).get("theme");
if (wanted === "light" || wanted === "dark") document.documentElement.dataset.theme = wanted;
const ROWS = __ROWS__;
const FAMILIES = __FAMILIES__;
const NOTE = __NOTE__;
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs, parent, text) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
};
const pct = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1) + "%";
const us = v => v >= 100 ? v.toFixed(1) : v.toFixed(2);
const tip = document.getElementById("tip");
function showTip(ev, lines, title) {
  tip.textContent = "";
  const b = document.createElement("b");
  b.textContent = title;
  tip.appendChild(b);
  for (const [k, v] of lines) {
    const r = document.createElement("div");
    r.className = "r";
    const a = document.createElement("span"), c = document.createElement("span");
    a.textContent = k; c.textContent = v;
    r.appendChild(a); r.appendChild(c);
    tip.appendChild(r);
  }
  tip.style.display = "block";
  const box = ev.target.getBoundingClientRect();
  const x = ev.clientX !== undefined && ev.clientX ? ev.clientX : box.left + box.width / 2;
  const y = ev.clientY !== undefined && ev.clientY ? ev.clientY : box.top;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, x + 14)) + "px";
  tip.style.top = Math.max(8, Math.min(window.innerHeight - h - 8, y + 14)) + "px";
}
const hideTip = () => { tip.style.display = "none"; };
function hover(node, title, lines) {
  node.setAttribute("tabindex", "0");
  node.addEventListener("pointermove", ev => showTip(ev, lines, title));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", ev => showTip(ev, lines, title));
  node.addEventListener("blur", hideTip);
}
function rowLines(r) {
  const out = [["kernel 25", us(r.ours_us) + " µs, " + pct(r.gain)], [r.cublas_call, us(r.cublas_us) + " µs"],
               ["range over the rounds", pct(r.gain_lo) + " to " + pct(r.gain_hi)]];
  if (r.plain_us !== null) out.push(["kernel 25 without the probe", us(r.plain_us) + " µs, " + pct(r.plain_gain)]);
  if (r.k22_us !== null) out.push(["kernel 22", us(r.k22_us) + " µs, " + pct(r.k22_gain)]);
  out.push(["SM clock, power", Math.round(r.clock) + " MHz, " + Math.round(r.watts) + " W"]);
  return out;
}

// ---- figure 1: one bar for every size
(function () {
  const svg = document.getElementById("bars");
  const W = 880, left = 190, right = 64, rowH = 22, barH = 12, famH = 38;
  // The axis covers every size but those above LIMIT percent. Their bars are cut off at the edge of the plot
  const LIMIT = 100;
  let lo = 0, hi = 0, cut = 0;
  for (const r of ROWS) {
    lo = Math.min(lo, r.gain_lo, r.plain_gain === null ? 0 : r.plain_gain);
    if (r.gain > LIMIT) { cut++; continue; }
    hi = Math.max(hi, r.gain_hi, r.plain_gain === null ? 0 : r.plain_gain);
  }
  const step = (hi - lo) > 80 ? 20 : 10;
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
  if (hi < 10) hi = 10;
  // room for the value of the longest bar to the left, so that it does not run into the names of the sizes
  const lowest = Math.min(...ROWS.map(r => Math.min(r.gain_lo, r.plain_gain === null ? 0 : r.plain_gain)));
  while ((lowest - lo) / (hi - lo) * (W - left - right) < 64) lo -= step;
  const x = v => left + (Math.min(v, hi) - lo) / (hi - lo) * (W - left - right);
  if (cut) document.getElementById("cutnote").textContent = "A bar that would leave the plot is cut off at its edge, and its label gives the full value.";
  let y = 8;
  const fams = [...new Set(ROWS.map(r => r.fam))];
  const place = [];
  for (const f of fams) {
    place.push({fam: f, y});
    y += famH;
    for (const r of ROWS) if (r.fam === f) { place.push({row: r, y}); y += rowH; }
    y += 6;
  }
  const H = y + 26;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  for (let v = lo; v <= hi + 1e-9; v += step) {
    el("line", {x1: x(v), x2: x(v), y1: 8, y2: H - 24, stroke: v === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1}, svg);
    el("text", {x: x(v), y: H - 8, "text-anchor": "middle"}, svg, v === 0 ? "0%" : pct(v).replace(".0", ""));
  }
  for (const p of place) {
    if (p.row === undefined) {
      el("text", {x: 0, y: p.y + 18, class: "fam"}, svg, FAMILIES[p.fam][0]);
      el("text", {x: 0, y: p.y + 33}, svg, FAMILIES[p.fam][1]);
      continue;
    }
    const r = p.row, cy = p.y + rowH / 2;
    el("text", {x: left - 12, y: cy + 4, "text-anchor": "end", class: "name"}, svg, r.label);
    const x0 = x(0), x1 = x(r.gain), w = Math.max(1, Math.abs(x1 - x0)), pos = r.gain >= 0;
    // rounded at the data end, square at the baseline
    const rr = Math.min(4, w), top = cy - barH / 2, bot = cy + barH / 2;
    const d = pos ? `M${x0},${top} H${x1 - rr} Q${x1},${top} ${x1},${top + rr} V${bot - rr} Q${x1},${bot} ${x1 - rr},${bot} H${x0} Z`
                  : `M${x0},${top} H${x1 + rr} Q${x1},${top} ${x1},${top + rr} V${bot - rr} Q${x1},${bot} ${x1 + rr},${bot} H${x0} Z`;
    el("path", {d, fill: pos ? "var(--faster)" : "var(--slower)"}, svg);
    const off = r.gain > hi; // the bar is cut off: two gaps near its end say so, and the range is left out
    if (off) {
      for (const dx of [10, 16])
        el("line", {x1: x1 - dx - 3, x2: x1 - dx + 3, y1: bot + 2, y2: top - 2, stroke: "var(--surface-1)", "stroke-width": 2.5}, svg);
    } else {
      el("line", {x1: x(r.gain_lo), x2: x(r.gain_hi), y1: cy, y2: cy, stroke: "var(--text-primary)", "stroke-width": 1.5}, svg);
    }
    const ring = r.plain_gain !== null && r.plain_gain <= hi;
    if (ring)
      el("circle", {cx: x(r.plain_gain), cy, r: 4, fill: "var(--surface-1)", stroke: "var(--text-secondary)", "stroke-width": 2}, svg);
    const far = pos ? Math.max(x1, off ? 0 : x(r.gain_hi), ring ? x(r.plain_gain) + 4 : 0) + 6
                    : Math.min(x1, x(r.gain_lo), ring ? x(r.plain_gain) - 4 : W) - 6;
    el("text", {x: far, y: cy + 4, "text-anchor": pos ? "start" : "end", class: "val"}, svg, pct(r.gain));
    const hit = el("rect", {x: 0, y: p.y, width: W, height: rowH, class: "hit", "aria-label": r.label + ": " + pct(r.gain)}, svg);
    hover(hit, r.label + (r.layout === "nt" ? ", B is N x K" : ""), rowLines(r));
  }
})();

// ---- figure 2: throughput on cubes
(function () {
  const svg = document.getElementById("lines");
  const pts = ROWS.filter(r => r.fam === 0);
  if (pts.length < 2) { svg.parentNode.style.display = "none"; return; }
  const W = 880, H = 320, left = 52, right = 120, top = 14, bottom = 34;
  const xs = pts.map(r => r.M), xmin = Math.min(...xs), xmax = Math.max(...xs);
  let ymax = 0;
  for (const r of pts) ymax = Math.max(ymax, r.ours_tflops, r.cublas_tflops);
  const ystep = ymax > 1000 ? 250 : 100;
  ymax = Math.ceil(ymax / ystep) * ystep;
  const x = v => left + Math.log(v / xmin) / Math.log(xmax / xmin) * (W - left - right), y = v => H - bottom - v / ymax * (H - top - bottom);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  for (let v = 0; v <= ymax; v += ystep) {
    el("line", {x1: left, x2: W - right, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1}, svg);
    el("text", {x: left - 8, y: y(v) + 4, "text-anchor": "end"}, svg, v.toLocaleString("en-US"));
  }
  // the names of the sizes, from the largest down. A name that would touch the one after it is left out
  let free = Infinity;
  for (const r of [...pts].reverse()) {
    if (x(r.M) + 18 > free) continue;
    el("text", {x: x(r.M), y: H - 12, "text-anchor": "middle"}, svg, String(r.M));
    free = x(r.M) - 18;
  }
  const series = [["cuBLAS", "cublas_tflops", "var(--cublas)"], ["kernel 25", "ours_tflops", "var(--faster)"]];
  const ends = [];
  for (const [name, key, color] of series) {
    el("path", {d: pts.map((r, i) => (i ? "L" : "M") + x(r.M) + "," + y(r[key])).join(" "), fill: "none", stroke: color, "stroke-width": 2,
                "stroke-linejoin": "round", "stroke-linecap": "round"}, svg);
    for (const r of pts) el("circle", {cx: x(r.M), cy: y(r[key]), r: 4, fill: color, stroke: "var(--surface-1)", "stroke-width": 2}, svg);
    const last = pts[pts.length - 1];
    ends.push({name, v: last[key], y: y(last[key])});
  }
  // the names at the ends of the lines, moved apart if they would touch
  ends.sort((a, b) => a.y - b.y);
  if (ends[1].y - ends[0].y < 16) { const mid = (ends[0].y + ends[1].y) / 2; ends[0].y = mid - 8; ends[1].y = mid + 8; }
  for (const e of ends) el("text", {x: W - right + 10, y: e.y + 4, class: "name"}, svg, e.name + " " + Math.round(e.v).toLocaleString("en-US"));
  const cross = el("line", {y1: top, y2: H - bottom, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden"}, svg);
  const band = (W - left - right) / (pts.length - 1);
  pts.forEach((r, i) => {
    const x0 = i === 0 ? left - 10 : (x(pts[i - 1].M) + x(r.M)) / 2, x1 = i === pts.length - 1 ? W - right + 10 : (x(r.M) + x(pts[i + 1].M)) / 2;
    const hit = el("rect", {x: x0, y: top, width: x1 - x0, height: H - top - bottom, fill: "transparent", "aria-label": r.label}, svg);
    const lines = [["kernel 25", Math.round(r.ours_tflops).toLocaleString("en-US") + " TFLOPS"],
                   ["cuBLAS", Math.round(r.cublas_tflops).toLocaleString("en-US") + " TFLOPS"], ["kernel 25 against cuBLAS", pct(r.gain)],
                   ["SM clock, power", Math.round(r.clock) + " MHz, " + Math.round(r.watts) + " W"]];
    hover(hit, r.label, lines);
    const on = () => { cross.setAttribute("x1", x(r.M)); cross.setAttribute("x2", x(r.M)); cross.setAttribute("visibility", "visible"); };
    const off = () => cross.setAttribute("visibility", "hidden");
    hit.addEventListener("pointermove", on); hit.addEventListener("focus", on);
    hit.addEventListener("pointerleave", off); hit.addEventListener("blur", off);
  });
  void band;
})();

// ---- the table and the tiles
(function () {
  const t = document.getElementById("table");
  const head = ["Size, M x K x N", "cuBLAS µs", "kernel 25 µs", "against cuBLAS", "range over the rounds", "without probe µs", "kernel 22 µs", "clock MHz"];
  const tr = document.createElement("tr");
  for (const h of head) { const th = document.createElement("th"); th.textContent = h; tr.appendChild(th); }
  t.appendChild(tr);
  let fam = -1;
  for (const r of ROWS) {
    if (r.fam !== fam) {
      fam = r.fam;
      const f = document.createElement("tr");
      f.className = "famrow";
      const td = document.createElement("td");
      td.colSpan = head.length;
      td.textContent = FAMILIES[fam][0] + " (" + FAMILIES[fam][1] + ")";
      f.appendChild(td);
      t.appendChild(f);
    }
    const row = document.createElement("tr");
    const cells = [r.label, us(r.cublas_us), us(r.ours_us), pct(r.gain), pct(r.gain_lo) + " to " + pct(r.gain_hi),
                   r.plain_us === null ? "" : us(r.plain_us), r.k22_us === null ? "" : us(r.k22_us), Math.round(r.clock)];
    for (const c of cells) { const td = document.createElement("td"); td.textContent = c; row.appendChild(td); }
    t.appendChild(row);
  }
  const faster = ROWS.filter(r => r.gain > 0).length, big = ROWS.filter(r => r.fam === 0 && r.M === 4096)[0];
  const grid = ROWS.filter(r => r.N % 8 === 0);
  const best = grid.reduce((a, b) => (b.gain > a.gain ? b : a)), worst = ROWS.reduce((a, b) => (b.gain < a.gain ? b : a));
  const tiles = [[faster + " of " + ROWS.length, "sizes where kernel 25 is faster than cuBLAS"]];
  if (big) tiles.push([pct(big.gain), "at 4096 x 4096 x 4096"]);
  tiles.push([pct(best.gain), "largest gain with N a multiple of 8, at " + best.label]);
  tiles.push([pct(worst.gain), "largest loss, at " + worst.label]);
  const box = document.getElementById("tiles");
  for (const [v, l] of tiles) {
    const d = document.createElement("div");
    d.className = "tile";
    const a = document.createElement("div"), b = document.createElement("div");
    a.className = "v"; b.className = "l";
    a.textContent = v; b.textContent = l;
    d.appendChild(a); d.appendChild(b);
    box.appendChild(d);
  }
  document.getElementById("lede").textContent = NOTE.lede;
  document.getElementById("foot").textContent = NOTE.foot;
})();
</script>
</body>
</html>
"""


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rows = rows_of(load(src))
    note = {
        "lede": "C = A B with A and B in BF16 and C in FP32, on one NVIDIA B200. Kernel 25 is one kernel for every size with K a "
                "multiple of 8 and N a multiple of 8. N may be a multiple of 4 when B is stored as N x K. "
                "Every result was checked against a product in FP64 over all of C.",
        "foot": "How it was measured: a sample is the launches of 120 ms in a row, after 40 ms of the same method. In each round every "
                "method of a size is sampled once, in a random order, and a method is compared with cuBLAS in the same round. "
                "The bars use kernel 25 with the two lists of clusters that a probe of the L2 cache gives. "
                "The B200 holds its power at 1000 W by lowering the SM clock, so at large sizes all methods run below the highest clock.",
    }
    page = PAGE.replace("__ROWS__", json.dumps(rows)).replace("__FAMILIES__", json.dumps(FAMILIES)).replace("__NOTE__", json.dumps(note))
    with open(dst, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {dst}: {len(rows)} sizes")
    _ = html


if __name__ == "__main__":
    main()
