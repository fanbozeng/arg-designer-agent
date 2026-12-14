/**
 * Build 100% natively editable vector architecture diagrams (.pptx, .svg, .drawio)
 * for BOTH Work-1 (DAGMA-EGRPO) and Work-2 (DAG-DPO-ARG) in unified Morandi style.
 *
 * Uses topconf-paper-figure-gallery/forge/editable-native.mjs (zero API cost, zero raster crops,
 * every card / arrow / circle / bar / formula is an individually editable native shape).
 */
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import vm from 'node:vm';
import {
  geometrySegments,
  buildNativePptx,
  expandEditableTextPaths,
} from '/Users/caobenhui/Documents/01工作/项目学习/topconf-paper-figure-gallery/forge/editable-native.mjs';

const FORGE_ROOT = '/Users/caobenhui/Documents/01工作/项目学习/topconf-paper-figure-gallery/forge';
const WORK1_OUT = '/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/docs/figures';
const WORK2_OUT = '/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures';

// Load sceneToDrawio & zipStore from FigureForge's verified exporter bundle
const html = await readFile(resolve(FORGE_ROOT, 'index.html'), 'utf8');
const extractSection = (begin, end) => {
  const a = html.indexOf(begin);
  const b = html.indexOf(end, a + begin.length);
  if (a < 0 || b < 0) throw new Error(`Missing section: ${begin}`);
  return html.slice(a, b);
};
const exporterCode = [
  extractSection('function xmlEscape(value)', 'function rasterToExportSvg(src)'),
  extractSection('function exportColor(value, fallback)', '/* ---------- text-free base'),
  'globalThis.exports = { sceneToDrawio, zipStore };',
].join('\n');
const ctx = vm.createContext({
  geometrySegments,
  expandEditableTextPaths,
  TextEncoder,
  Uint8Array,
  Uint32Array,
  DataView,
  Blob,
  Date,
  Math,
  Number,
  String,
  Array,
  Object,
  RegExp,
  atob,
  btoa,
  EXPORT_CANVAS: { w: 1600, h: 900 },
  PT_PER_UNIT: 0.6,
});
vm.runInContext(exporterCode, ctx);
const { sceneToDrawio, zipStore } = ctx.exports;

// Hook fetch so buildNativePptx reads local pptx-template.json
globalThis.fetch = async () => ({
  ok: true,
  json: async () => JSON.parse(await readFile(resolve(FORGE_ROOT, 'pptx-template.json'), 'utf8')),
});

// Unified calm Morandi palette (matching v6_morandi aesthetic)
const C = {
  bg: '#F8F6F0',
  shadow: '#EAE6DC',
  card: '#FFFFFF',
  border: '#D8D3C6',
  divider: '#DFDBD0',
  ivory: '#FBF9F3',
  ivoryBorder: '#DDD6C5',
  ink: '#2A333B',
  muted: '#5A6670',
  arrow: '#4F5D68',
  // Morandi semantic accents
  slate: '#7090A3',
  slateFill: '#E6EEF2',
  sage: '#7FA185',
  sageFill: '#E8F0E8',
  sand: '#CDAE70',
  sandFill: '#F7EFE0',
  rose: '#C57B70',
  roseFill: '#F6E6E3',
  greyNode: '#EAECEB',
  greyStroke: '#B8BFC4',
};

function makeBuilder() {
  const nodes = [];
  const add = (n) => { nodes.push(n); return n; };

  const rect = (x, y, w, h, opts = {}) =>
    add({ type: 'rect', x, y, w, h, fill: opts.fill ?? '#FFFFFF', stroke: opts.stroke ?? 'none', strokeWidth: opts.strokeWidth ?? 1.2, radius: opts.radius ?? 0, ...(opts.dash ? { dash: opts.dash } : {}), ...(opts.gradient ? { gradient: opts.gradient } : {}) });

  const ellipse = (cx, cy, rx, ry, opts = {}) =>
    add({ type: 'ellipse', x: cx - rx, y: cy - ry, w: rx * 2, h: ry * 2, fill: opts.fill ?? '#FFFFFF', stroke: opts.stroke ?? C.arrow, strokeWidth: opts.strokeWidth ?? 1.5, ...(opts.dash ? { dash: opts.dash } : {}) });

  const circle = (cx, cy, r, opts = {}) => ellipse(cx, cy, r, r, opts);

  const line = (x, y, x2, y2, opts = {}) =>
    add({ type: 'line', x, y, x2, y2, stroke: opts.stroke ?? C.arrow, strokeWidth: opts.strokeWidth ?? 1.6, arrow: opts.arrow ?? false, arrowStart: opts.arrowStart ?? false, ...(opts.dash ? { dash: opts.dash } : {}) });

  const path = (d, opts = {}) =>
    add({ type: 'path', d, fill: opts.fill ?? 'none', stroke: opts.stroke ?? C.arrow, strokeWidth: opts.strokeWidth ?? 1.6, arrow: opts.arrow ?? false, ...(opts.dash ? { dash: opts.dash } : {}) });

  const poly = (pts, opts = {}) =>
    add({ type: 'polyline', points: pts.map(([x, y]) => `${x},${y}`).join(' '), closed: opts.closed ?? true, fill: opts.fill ?? 'none', stroke: opts.stroke ?? C.arrow, strokeWidth: opts.strokeWidth ?? 1.4 });

  const text = (x, y, w, h, str, opts = {}) =>
    add({
      type: 'text',
      x,
      y,
      w,
      h,
      text: str,
      fontSize: opts.size ?? 14,
      fontFamily: opts.font ?? 'Arial',
      fill: opts.color ?? C.ink,
      bold: opts.bold ?? false,
      italic: opts.italic ?? false,
      anchor: opts.align ?? 'middle',
      verticalAlign: opts.valign ?? 'middle',
    });

  const card = (x, y, w, h, title) => {
    rect(x + 3, y + 4, w, h, { fill: C.shadow, stroke: 'none', radius: 12 });
    rect(x, y, w, h, { fill: C.card, stroke: C.border, strokeWidth: 1.3, radius: 12 });
    if (title) {
      text(x + 10, y + 11, w - 20, 26, title, { size: 17, bold: true, color: C.ink });
    }
  };

  const pill = (x, y, w, h, label, opts = {}) => {
    rect(x, y, w, h, {
      fill: opts.fill ?? C.ivory,
      stroke: opts.stroke ?? C.ivoryBorder,
      strokeWidth: opts.strokeWidth ?? 1.2,
      radius: opts.radius ?? 8,
      dash: opts.dash,
    });
    text(x + 4, y + 2, w - 8, h - 4, label, {
      size: opts.size ?? 13.5,
      font: opts.font ?? 'Arial',
      color: opts.color ?? C.ink,
      bold: opts.bold ?? false,
      italic: opts.italic ?? false,
    });
  };

  const headerAndCanvas = (titles) => {
    rect(0, 0, 1600, 900, { fill: C.bg, stroke: 'none' });
    rect(0, 0, 1600, 74, {
      gradient: {
        angle: 0,
        stops: [
          { offset: 0.0, color: '#6E8F93' },
          { offset: 0.36, color: '#7D998F' },
          { offset: 0.68, color: '#9DA987' },
          { offset: 1.0, color: '#C8B48B' },
        ],
      },
      stroke: 'none',
    });
    const bounds = [0, 360, 790, 1210, 1600];
    for (let i = 1; i <= 3; i++) {
      line(bounds[i], 14, bounds[i], 60, { stroke: '#E9ECE8', strokeWidth: 1.2 });
      line(bounds[i], 92, bounds[i], 880, { stroke: C.divider, strokeWidth: 1.2 });
    }
    for (let i = 0; i < 4; i++) {
      text(bounds[i] + 8, 18, bounds[i + 1] - bounds[i] - 16, 40, titles[i], {
        size: 23,
        font: 'Georgia',
        color: '#FFFFFF',
        bold: true,
      });
    }
  };

  const nodeCircle = (cx, cy, r, label, fill, stroke, opts = {}) => {
    circle(cx, cy, r, { fill, stroke, strokeWidth: opts.strokeWidth ?? 1.6, dash: opts.dash });
    if (label) {
      text(cx - r, cy - r, r * 2, r * 2, label, {
        size: opts.size ?? 13,
        font: opts.font ?? 'Georgia',
        color: opts.color ?? C.ink,
        bold: opts.bold ?? true,
        italic: opts.italic ?? false,
      });
    }
  };

  const edgeArrow = (x1, y1, x2, y2, r1, r2, opts = {}) => {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const sx = x1 + (dx / len) * (r1 + 2);
    const sy = y1 + (dy / len) * (r1 + 2);
    const ex = x2 - (dx / len) * (r2 + 3);
    const ey = y2 - (dy / len) * (r2 + 3);
    line(sx, sy, ex, ey, { arrow: true, ...opts });
  };

  const matrixGrid = (x, y, rows, cols, cell, vals, paletteFn) => {
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = vals[r][c];
        rect(x + c * cell, y + r * cell, cell, cell, {
          fill: paletteFn(v, r, c),
          stroke: '#B5C2CA',
          strokeWidth: 0.9,
        });
        if (r === c && vals[r][c] === 0) {
          text(x + c * cell, y + r * cell, cell, cell, '0', { size: 11, color: '#5A6770', bold: true });
        }
      }
    }
  };

  return { nodes, rect, ellipse, circle, line, path, poly, text, card, pill, headerAndCanvas, nodeCircle, edgeArrow, matrixGrid };
}

/* ============================================================================
 * WORK-1: DAGMA-EGRPO (1600 x 900, 100% Pure Methodology, Zero Typos)
 * ========================================================================== */
function buildWork1Scene() {
  const b = makeBuilder();
  b.headerAndCanvas(['Task & Encoding', 'Acyclic Topology Design', 'Edge-GRPO Optimization', 'Pruning & Execution']);

  // ---------------- COLUMN 1 (x=20, w=320) ----------------
  // Card 1: Task Query Q
  b.card(20, 94, 320, 158, 'Task Query Q');
  b.pill(38, 146, 284, 86, 'Given task query Q:\nAnalyze, reason, and synthesize\na verified collaborative solution...', {
    fill: '#FAF8F2', stroke: '#E1DCCE', size: 13.5, align: 'start',
  });

  // Card 2: Agent Set V
  b.card(20, 272, 320, 210, 'Agent Set V = {v₁, ..., vₙ}');
  const agCols = [
    [C.slateFill, C.slate, 'v₁', 'c₁'],
    [C.roseFill, C.rose, 'v₂', 'c₂'],
    [C.sandFill, C.sand, 'v₃', 'c₃'],
    [C.sageFill, C.sage, 'vₙ', 'cₙ'],
  ];
  const agXs = [68, 134, 200, 290];
  agCols.forEach(([f, s, v, c], idx) => {
    b.nodeCircle(agXs[idx], 358, 25, v, f, s, { size: 15, italic: true });
    b.pill(agXs[idx] - 24, 398, 48, 28, c, { fill: f, stroke: s, size: 13, font: 'Georgia', italic: true, radius: 7 });
  });
  b.text(228, 344, 36, 28, '···', { size: 22, bold: true, color: C.muted });
  b.text(36, 440, 288, 26, 'Heterogeneous expert roles & prompts', { size: 12.5, color: C.muted });

  // Card 3: Sentence Encoder
  b.card(20, 502, 320, 368, 'Sentence Encoder');
  b.pill(36, 560, 86, 40, 'Query Q', { fill: C.slateFill, stroke: C.slate, size: 13, bold: true });
  b.pill(36, 676, 86, 52, 'Agent\nProfiles', { fill: C.sageFill, stroke: C.sage, size: 13, bold: true });
  b.pill(138, 608, 86, 68, 'MiniLM\nEncoder', { fill: C.ivory, stroke: C.slate, strokeWidth: 1.5, size: 13.5, bold: true });
  b.line(122, 580, 152, 608, { arrow: true });
  b.line(122, 702, 152, 676, { arrow: true });

  // Output q vector
  b.text(240, 542, 86, 24, 'q ∈ ℝᵈ⁰', { size: 14, font: 'Georgia', italic: true, bold: true });
  for (let i = 0; i < 4; i++) {
    b.rect(242 + i * 20, 570, 20, 24, { fill: i % 2 === 0 ? '#D9E4EA' : '#C4D6DF', stroke: C.slate, strokeWidth: 1 });
  }
  b.line(224, 622, 240, 584, { arrow: true });

  // Output H^(0) matrix
  b.text(236, 674, 92, 24, 'H⁽⁰⁾ ∈ ℝᴺˣᵈ⁰', { size: 13.5, font: 'Georgia', italic: true, bold: true });
  b.matrixGrid(244, 704, 4, 4, 19, [
    [1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 2, 1], [2, 1, 1, 2],
  ], (v) => (v === 1 ? '#E1EBEF' : '#C9DCE4'));
  b.line(224, 660, 242, 718, { arrow: true });
  b.text(36, 818, 288, 36, 'Task & role embeddings in shared\nsemantic representation space', { size: 12.5, color: C.muted });

  // ---------------- COLUMN 2 (x=380, w=390) ----------------
  // Card 1: Task-Conditioned GATv2 + FiLM
  b.card(380, 94, 390, 224, 'Task-Conditioned GATv2 + FiLM');
  b.rect(396, 144, 174, 154, { fill: '#FAF8F3', stroke: C.border, radius: 10 });
  b.text(402, 150, 162, 24, 'Zero-Init FiLM', { size: 14, bold: true });
  b.text(400, 178, 166, 24, 'γ(q) = 1 + MLP(q)', { size: 13, font: 'Georgia', italic: true });
  b.text(400, 204, 166, 24, 'H̃⁽⁰⁾ = γ(q) ⊙ H⁽⁰⁾', { size: 13, font: 'Georgia', italic: true });
  b.pill(424, 244, 118, 30, 'Identity Start', { fill: C.sageFill, stroke: C.sage, size: 12.5, bold: true, radius: 14 });

  // 2-Layer GATv2 blocks
  b.line(570, 212, 596, 212, { arrow: true });
  b.rect(600, 160, 56, 98, { fill: C.slateFill, stroke: C.slate, strokeWidth: 1.4, radius: 6 });
  b.text(602, 194, 52, 32, 'GATv2\nL1', { size: 12, bold: true });
  b.rect(666, 160, 56, 98, { fill: C.sandFill, stroke: C.sand, strokeWidth: 1.4, radius: 6 });
  b.text(668, 194, 52, 32, 'GATv2\nL2', { size: 12, bold: true });
  b.line(656, 209, 666, 209, { arrow: true });
  b.text(598, 266, 130, 24, '2-Layer Multi-Head', { size: 12, color: C.muted });
  b.pill(730, 186, 30, 46, 'Z', { fill: C.sageFill, stroke: C.sage, size: 15, font: 'Georgia', bold: true, italic: true });
  b.line(722, 209, 730, 209, { arrow: true });

  // Cross-column arrows into FiLM (from Q & Sentence Encoder)
  b.path('M 340 174 L 368 174 L 368 188 L 396 188', { arrow: true });
  b.path('M 340 622 L 368 622 L 368 232 L 396 232', { arrow: true });

  // Arrow from Card 1 (Z) strictly down into Card 2
  b.line(575, 318, 575, 342, { arrow: true, strokeWidth: 1.8 });

  // Card 2: Asymmetric Dual-Projection
  b.card(380, 344, 390, 232, 'Asymmetric Dual-Projection');
  b.pill(396, 394, 92, 46, 'W_src\n(Sender uᵢ)', { fill: C.slateFill, stroke: C.slate, size: 12, bold: true });
  b.pill(396, 464, 92, 46, 'W_dst\n(Receiver vⱼ)', { fill: C.sageFill, stroke: C.sage, size: 12, bold: true });
  b.pill(502, 404, 152, 92, 'Pᵢⱼ = σ(uᵢᵀvⱼ / √dₕ + bᵢⱼ)\n· 𝟙[i ≠ j]', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 11.2, font: 'Georgia', italic: true,
  });
  b.line(488, 417, 502, 434, { arrow: true });
  b.line(488, 487, 502, 470, { arrow: true });

  // Asymmetric matrix P
  b.text(666, 384, 94, 22, 'P ∈ [0,1]ᴺˣᴺ', { size: 12.5, font: 'Georgia', italic: true, bold: true });
  b.matrixGrid(668, 410, 4, 4, 22, [
    [0, 3, 1, 2],
    [1, 0, 3, 1],
    [2, 1, 0, 3],
    [1, 2, 1, 0],
  ], (v) => (v === 0 ? '#F4F2EC' : v === 3 ? '#7B9EB0' : v === 2 ? '#AFC7D4' : '#DCE7ED'));
  b.line(654, 452, 668, 452, { arrow: true });
  b.text(440, 526, 270, 28, 'Asymmetric edge logits: Pᵢⱼ ≠ Pⱼᵢ', { size: 13, bold: true, color: C.slate });

  // Arrow down to Card 3 (DAGMA)
  b.line(575, 576, 575, 598, { arrow: true, strokeWidth: 1.8 });

  // Card 3: DAGMA Acyclicity Constraint
  b.card(380, 600, 390, 270, 'DAGMA Acyclicity Constraint');
  b.pill(398, 646, 354, 38, 'h_DAGMA(P) = −log det(sI − P ∘ P) + N log s', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 13.5, font: 'Georgia', italic: true, bold: true,
  });

  // Left: Cyclic Echo-Chamber (1..5)
  const cycPos = [[478, 720], [430, 754], [526, 754], [446, 804], [510, 804]];
  b.edgeArrow(478, 720, 430, 754, 14, 14, { stroke: C.rose, dash: true });
  b.edgeArrow(430, 754, 478, 720, 14, 14, { stroke: C.rose, dash: true });
  b.edgeArrow(478, 720, 526, 754, 14, 14, { stroke: C.rose, dash: true });
  b.edgeArrow(526, 754, 510, 804, 14, 14, { stroke: C.rose, dash: true });
  b.edgeArrow(510, 804, 446, 804, 14, 14, { stroke: C.rose, dash: true });
  b.edgeArrow(446, 804, 430, 754, 14, 14, { stroke: C.rose, dash: true });
  cycPos.forEach(([x, y], i) => b.nodeCircle(x, y, 14, String(i + 1), C.roseFill, C.rose, { size: 12 }));
  b.pill(408, 828, 142, 28, 'Cyclic (h(P) > 0 ✕)', { fill: C.roseFill, stroke: C.rose, size: 12, bold: true, color: '#8F3E35' });

  // Center arrow
  b.line(554, 762, 594, 762, { arrow: true, strokeWidth: 2.2, stroke: C.slate });

  // Right: Sparse Causal DAG (1..5)
  const dagPos = [[674, 720], [626, 754], [722, 754], [642, 804], [706, 804]];
  b.edgeArrow(674, 720, 626, 754, 14, 14, { stroke: C.sage });
  b.edgeArrow(674, 720, 722, 754, 14, 14, { stroke: C.sage });
  b.edgeArrow(626, 754, 642, 804, 14, 14, { stroke: C.sage });
  b.edgeArrow(722, 754, 706, 804, 14, 14, { stroke: C.sage });
  b.edgeArrow(642, 804, 706, 804, 14, 14, { stroke: C.sage });
  dagPos.forEach(([x, y], i) => b.nodeCircle(x, y, 14, String(i + 1), C.sageFill, C.sage, { size: 12 }));
  b.pill(604, 828, 148, 28, 'Sparse DAG (h(P) = 0 ✓)', { fill: C.sageFill, stroke: C.sage, size: 12, bold: true, color: '#395C3F' });

  // Arrow from Col 2 (P) into Col 3 (Rollout)
  b.path('M 770 452 L 796 452 L 796 196 L 810 196', { arrow: true, strokeWidth: 1.8 });

  // ---------------- COLUMN 3 (x=810, w=380) ----------------
  // Card 1: Same-Query Group Rollout (K DAGs)
  b.card(810, 94, 380, 232, 'Same-Query Group Rollout (K DAGs)');
  b.text(826, 134, 348, 24, 'Aᵢⱼ⁽ᵏ⁾ ~ Bernoulli(Pᵢⱼ),   k = 1, ..., K', { size: 13.5, font: 'Georgia', italic: true });

  // 3 mini candidate DAGs A^(1), A^(2), A^(K)
  const miniCenters = [878, 990, 1126];
  const miniLabels = ['A⁽¹⁾', 'A⁽²⁾', 'A⁽ᴷ⁾'];
  miniCenters.forEach((cx, idx) => {
    b.rect(cx - 42, 162, 84, 72, { fill: '#FAF8F3', stroke: '#E1DCCE', radius: 8 });
    const pts = [[cx, 178], [cx - 24, 212], [cx + 24, 212]];
    b.edgeArrow(pts[0][0], pts[0][1], pts[1][0], pts[1][1], 8, 8, { strokeWidth: 1.2 });
    b.edgeArrow(pts[0][0], pts[0][1], pts[2][0], pts[2][1], 8, 8, { strokeWidth: 1.2 });
    if (idx !== 1) b.edgeArrow(pts[1][0], pts[1][1], pts[2][0], pts[2][1], 8, 8, { strokeWidth: 1.2 });
    b.circle(pts[0][0], pts[0][1], 8, { fill: C.slateFill, stroke: C.slate, strokeWidth: 1.2 });
    b.circle(pts[1][0], pts[1][1], 8, { fill: C.sageFill, stroke: C.sage, strokeWidth: 1.2 });
    b.circle(pts[2][0], pts[2][1], 8, { fill: C.sandFill, stroke: C.sand, strokeWidth: 1.2 });
    b.text(cx - 30, 236, 60, 22, miniLabels[idx], { size: 13, font: 'Georgia', italic: true, bold: true });
  });
  b.text(1042, 184, 36, 26, '···', { size: 20, bold: true, color: C.muted });

  b.pill(826, 264, 348, 46, 'Rₖ = Acc(ŷₖ, y*) − λ_cost · ‖A⁽ᵏ⁾‖₁ / [N(N−1)]', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 13.5, font: 'Georgia', italic: true, bold: true,
  });

  // Card 2: Cost-Aware Edge-GRPO (Critic-Free)
  b.card(810, 348, 380, 340, 'Cost-Aware Edge-GRPO (Critic-Free)');
  b.text(826, 388, 220, 22, 'Edge Marginal Advantage Δᵢⱼ', { size: 13, bold: true, color: C.ink });

  // Mini zero-baseline advantage bar chart
  const baseY = 468;
  b.line(834, baseY, 1020, baseY, { stroke: '#6E7A84', strokeWidth: 1.4 });
  b.line(834, 414, 834, 514, { stroke: '#6E7A84', strokeWidth: 1.2 });
  b.rect(850, baseY - 22, 24, 22, { fill: C.sageFill, stroke: C.sage, strokeWidth: 1.3 });
  b.rect(882, baseY - 46, 24, 46, { fill: '#97B89C', stroke: C.sage, strokeWidth: 1.3 });
  b.rect(914, baseY - 14, 24, 14, { fill: C.sageFill, stroke: C.sage, strokeWidth: 1.3 });
  b.rect(948, baseY, 24, 42, { fill: '#DA9B91', stroke: C.rose, strokeWidth: 1.3 });
  b.rect(980, baseY, 24, 24, { fill: C.roseFill, stroke: C.rose, strokeWidth: 1.3 });

  // Legend right of bar chart
  b.rect(1038, 422, 16, 16, { fill: '#97B89C', stroke: C.sage, strokeWidth: 1.2, radius: 3 });
  b.text(1060, 418, 120, 34, 'Key Causal\nEdges (Δᵢⱼ > 0)', { size: 11.5, align: 'start', color: C.ink });
  b.rect(1038, 474, 16, 16, { fill: '#DA9B91', stroke: C.rose, strokeWidth: 1.2, radius: 3 });
  b.text(1060, 470, 120, 34, 'Redundant\nEdges (Δᵢⱼ < 0)', { size: 11.5, align: 'start', color: C.ink });

  b.pill(826, 534, 348, 56, 'Δᵢⱼ = [ R̄(Aᵢⱼ=1) − R̄(Aᵢⱼ=0) ] / (σ_R + ε)', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 13.5, font: 'Georgia', italic: true,
  });
  b.pill(826, 606, 348, 56, 'Aₖ,ᵢⱼᵉᵈᵍᵉ = (1 − α) Aₖᵍʳᵃᵖʰ + α · sₖ,ᵢⱼ Δᵢⱼ', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 13.5, font: 'Georgia', italic: true, bold: true,
  });

  // Card 3: Joint End-to-End Objective
  b.card(810, 710, 380, 134, 'Joint End-to-End Objective');
  b.pill(824, 762, 352, 56, 'L_total = L_Edge-GRPO + λ_dagma · h_DAGMA(P)', {
    fill: C.sandFill, stroke: C.sand, strokeWidth: 1.5, size: 12.5, font: 'Georgia', italic: true, bold: true,
  });

  // Clean dashed gradient feedback loop ONLY from Col 3 back to Col 2!
  b.path('M 950 844 L 950 874 L 782 874 L 782 518 L 770 518', { stroke: C.slate, strokeWidth: 1.7, dash: true, arrow: true });
  b.text(814, 850, 114, 22, '∇_θ L_total', { size: 13.5, font: 'Georgia', italic: true, bold: true, color: C.slate });

  // ---------------- COLUMN 4 (x=1230, w=350) ----------------
  // Card 1: Physical Isolated-Node Pruning
  b.card(1230, 94, 350, 276, 'Physical Isolated-Node Pruning');
  // 3 active solid nodes + 2 dashed isolated nodes
  const pActive = [[1376, 174], [1310, 218], [1348, 278]];
  b.edgeArrow(pActive[0][0], pActive[0][1], pActive[1][0], pActive[1][1], 19, 19, { strokeWidth: 1.8 });
  b.edgeArrow(pActive[0][0], pActive[0][1], pActive[2][0], pActive[2][1], 19, 19, { strokeWidth: 1.8 });
  b.edgeArrow(pActive[1][0], pActive[1][1], pActive[2][0], pActive[2][1], 19, 19, { strokeWidth: 1.8 });
  b.nodeCircle(pActive[0][0], pActive[0][1], 19, 'v₁', C.sageFill, C.sage, { size: 14, italic: true });
  b.nodeCircle(pActive[1][0], pActive[1][1], 19, 'v₂', C.slateFill, C.slate, { size: 14, italic: true });
  b.nodeCircle(pActive[2][0], pActive[2][1], 19, 'v₃', C.sandFill, C.sand, { size: 14, italic: true });
  b.pill(1406, 150, 128, 28, 'Anchor v_anchor', { fill: C.sandFill, stroke: C.sand, size: 12, bold: true, radius: 12 });

  // Isolated dashed nodes
  b.nodeCircle(1466, 218, 19, 'v₄', C.greyNode, C.greyStroke, { size: 13, italic: true, color: '#8E99A2', dash: true });
  b.nodeCircle(1430, 278, 19, 'v₅', C.greyNode, C.greyStroke, { size: 13, italic: true, color: '#8E99A2', dash: true });
  b.pill(1456, 260, 108, 30, 'Isolated: Skipped', { fill: C.roseFill, stroke: C.rose, size: 11.5, bold: true, color: '#8F3E35' });

  // EXACT typo-free active set equation!
  b.pill(1240, 314, 330, 40, 'V_active = {vᵢ | deg_in(vᵢ) + deg_out(vᵢ) > 0} ∪ {v_anchor}', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 10.2, font: 'Georgia', italic: true, bold: true,
  });

  // Card 2: Spatio-Temporal Sparse Execution
  b.card(1230, 392, 350, 232, 'Spatio-Temporal Sparse Execution');
  // Mini graph t=1 -> ... -> t=T -> Decision Node -> Final Answer
  const drawSmallSub = (ox, oy, label) => {
    b.edgeArrow(ox, oy, ox - 20, oy + 28, 9, 9, { strokeWidth: 1.2 });
    b.edgeArrow(ox, oy, ox + 20, oy + 28, 9, 9, { strokeWidth: 1.2 });
    b.circle(ox, oy, 9, { fill: C.sageFill, stroke: C.sage, strokeWidth: 1.3 });
    b.circle(ox - 20, oy + 28, 9, { fill: C.slateFill, stroke: C.slate, strokeWidth: 1.3 });
    b.circle(ox + 20, oy + 28, 9, { fill: C.sandFill, stroke: C.sand, strokeWidth: 1.3 });
    b.text(ox - 26, oy + 42, 52, 22, label, { size: 12.5, font: 'Georgia', italic: true });
  };
  drawSmallSub(1286, 456, 't = 1');
  b.line(1316, 476, 1344, 476, { arrow: true, dash: true });
  drawSmallSub(1380, 456, 't = T');
  b.line(1414, 476, 1456, 476, { arrow: true, strokeWidth: 1.6 });
  b.pill(1460, 448, 102, 56, 'Decision\nNode v_dec', { fill: C.slateFill, stroke: C.slate, size: 12.5, bold: true });
  b.line(1511, 504, 1511, 550, { arrow: true, strokeWidth: 1.6 });
  b.pill(1248, 552, 184, 52, 'Active Agents V_active:\nSpatial E_s & Temporal E_t', { fill: C.ivory, stroke: C.ivoryBorder, size: 11.5 });
  b.line(1432, 578, 1450, 578, { arrow: true });
  b.pill(1452, 554, 114, 48, 'Final Answer ŷ ✓', { fill: C.sageFill, stroke: C.sage, size: 12.5, bold: true, color: '#2F5236' });

  // Card 3: Two-Phase Lifecycle (100% logically ordered!)
  b.card(1230, 646, 350, 198, 'Two-Phase Lifecycle');
  // Train row
  b.pill(1246, 696, 54, 34, 'Train', { fill: C.slate, stroke: C.slate, color: '#FFFFFF', size: 12.5, bold: true, radius: 8 });
  const trSteps = ['Encode', 'DAGMA\nDecode', 'Edge-\nGRPO'];
  trSteps.forEach((lbl, i) => {
    const cx = 1336 + i * 86;
    b.nodeCircle(cx, 712, 13, String(i + 1), C.slate, C.slate, { size: 12, color: '#FFFFFF', font: 'Arial' });
    b.text(cx - 38, 730, 76, 34, lbl, { size: 11.5, bold: true });
    if (i < 2) b.line(cx + 15, 712, cx + 71, 712, { arrow: true, stroke: C.slate });
  });
  // Infer row
  b.pill(1246, 774, 54, 34, 'Infer', { fill: C.sage, stroke: C.sage, color: '#FFFFFF', size: 12.5, bold: true, radius: 8 });
  const inSteps = ['Freeze\nθ', 'Sample\nDAG', 'Physical\nPrune', 'Execute'];
  inSteps.forEach((lbl, i) => {
    const cx = 1330 + i * 68;
    b.nodeCircle(cx, 790, 13, String(i + 1), C.sage, C.sage, { size: 12, color: '#FFFFFF', font: 'Arial' });
    b.text(cx - 32, 806, 64, 32, lbl, { size: 11, bold: true });
    if (i < 3) b.line(cx + 15, 790, cx + 53, 790, { arrow: true, stroke: C.sage });
  });

  return { canvas: { width: 1600, height: 900 }, nodes: b.nodes };
}

/* ============================================================================
 * WORK-2: DAG-DPO-ARG (1600 x 900, Matching Morandi Sister Figure, Zero Typos)
 * ========================================================================== */
function buildWork2Scene() {
  const b = makeBuilder();
  b.headerAndCanvas(['Inputs & Preference Pool', 'StructDec Prefix Decoder', 'Cost-Aware Graph-DPO', 'Orthogonal Execution']);

  // ---------------- COLUMN 1 (x=20, w=320) ----------------
  // Card 1: Task Query Q & Role Pool R
  b.card(20, 94, 320, 232, 'Task Query Q & Role Pool R');
  b.pill(36, 138, 288, 62, 'Given task query Q: Decompose,\nreason, verify, and synthesize solution...', {
    fill: '#FAF8F2', stroke: '#E1DCCE', size: 12.5, align: 'start',
  });
  const roleSpec = [
    [C.slateFill, C.slate, 'r₁'],
    [C.roseFill, C.rose, 'r₂'],
    [C.sandFill, C.sand, 'r₃'],
    [C.sageFill, C.sage, 'r_|R|'],
  ];
  const rXs = [66, 132, 198, 290];
  roleSpec.forEach(([f, s, lbl], i) => {
    b.nodeCircle(rXs[i], 246, 22, lbl, f, s, { size: i === 3 ? 12 : 14, italic: true });
  });
  b.text(226, 232, 36, 26, '···', { size: 22, bold: true, color: C.muted });
  b.text(36, 284, 288, 26, 'Extensible orthogonal role pool R', { size: 12.5, color: C.muted });

  // Card 2: Sentence Encoder
  b.card(20, 344, 320, 174, 'Sentence Encoder');
  b.pill(36, 392, 62, 34, 'Q', { fill: C.slateFill, stroke: C.slate, size: 14, font: 'Georgia', bold: true, italic: true });
  b.pill(36, 448, 62, 34, 'R', { fill: C.sageFill, stroke: C.sage, size: 14, font: 'Georgia', bold: true, italic: true });
  b.pill(118, 408, 84, 56, 'MiniLM\nEncoder', { fill: C.ivory, stroke: C.slate, strokeWidth: 1.4, size: 13, bold: true });
  b.line(98, 409, 118, 426, { arrow: true });
  b.line(98, 465, 118, 446, { arrow: true });
  b.text(220, 378, 102, 22, 'q ∈ ℝᵈ', { size: 13.5, font: 'Georgia', italic: true, bold: true });
  for (let i = 0; i < 4; i++) {
    b.rect(226 + i * 20, 402, 20, 20, { fill: i % 2 === 0 ? '#D9E4EA' : '#C4D6DF', stroke: C.slate, strokeWidth: 1 });
  }
  b.text(218, 434, 110, 22, 'E_R ∈ ℝ^|R|×d', { size: 12.5, font: 'Georgia', italic: true, bold: true });
  b.matrixGrid(236, 458, 2, 4, 18, [[1, 2, 1, 2], [2, 1, 2, 1]], (v) => (v === 1 ? '#E1EBEF' : '#C9DCE4'));
  b.line(202, 424, 224, 412, { arrow: true });
  b.line(202, 448, 234, 470, { arrow: true });

  // Card 3: Same-Query Preference Pool (M3a)
  b.card(20, 536, 320, 334, 'Same-Query Preference Pool (M3a)');
  b.pill(34, 582, 88, 38, 'Base\nTemplates', { fill: C.slateFill, stroke: C.slate, size: 11.5, bold: true });
  b.pill(134, 582, 88, 38, 'Semantic\nAnchor', { fill: C.sageFill, stroke: C.sage, size: 11.5, bold: true });
  b.pill(234, 582, 92, 38, 'Multi-Temp\nRollout', { fill: C.sandFill, stroke: C.sand, size: 11.5, bold: true });
  b.pill(34, 636, 292, 40, 'U(G, Q) = Score(G, Q) − λ_cost · Cost(G)', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 12.5, font: 'Georgia', italic: true, bold: true,
  });

  // Winner G+ > Loser G-
  b.rect(34, 692, 126, 116, { fill: '#F3F8F3', stroke: C.sage, radius: 10 });
  b.text(40, 698, 114, 24, '✓ Winner G⁺', { size: 13, bold: true, color: '#395C3F' });
  b.edgeArrow(97, 742, 68, 782, 11, 11, { strokeWidth: 1.3 });
  b.edgeArrow(97, 742, 126, 782, 11, 11, { strokeWidth: 1.3 });
  b.circle(97, 742, 11, { fill: C.slateFill, stroke: C.slate, strokeWidth: 1.4 });
  b.circle(68, 782, 11, { fill: C.sageFill, stroke: C.sage, strokeWidth: 1.4 });
  b.circle(126, 782, 11, { fill: C.sandFill, stroke: C.sand, strokeWidth: 1.4 });

  b.text(164, 734, 32, 32, '≻', { size: 28, font: 'Georgia', bold: true, color: C.ink });

  b.rect(200, 692, 126, 116, { fill: '#FCF4F2', stroke: C.rose, radius: 10 });
  b.text(206, 698, 114, 24, '✕ Loser G⁻', { size: 13, bold: true, color: '#8F3E35' });
  b.edgeArrow(263, 742, 234, 782, 11, 11, { strokeWidth: 1.3, stroke: C.rose });
  b.edgeArrow(263, 742, 292, 782, 11, 11, { strokeWidth: 1.3, stroke: C.rose });
  b.circle(263, 742, 11, { fill: C.roseFill, stroke: C.rose, strokeWidth: 1.4 });
  b.circle(234, 782, 11, { fill: C.roseFill, stroke: C.rose, strokeWidth: 1.4 });
  b.circle(292, 782, 11, { fill: C.roseFill, stroke: C.rose, strokeWidth: 1.4 });

  b.pill(34, 822, 292, 34, 'Dual-Track: w_main (Accuracy), w_aux (Cost)', {
    fill: C.sageFill, stroke: C.sage, size: 11.5, bold: true,
  });

  // Cross-column flow from Col 1 Encoder into Col 2
  b.path('M 340 430 L 368 430 L 368 206 L 380 206', { arrow: true, strokeWidth: 1.6 });

  // ---------------- COLUMN 2 (x=380, w=390) ----------------
  // Card 1: F-DAGNN: Topological Prefix Encoder
  b.card(380, 94, 390, 212, 'F-DAGNN: Topological Prefix Encoder');
  b.text(398, 140, 62, 22, 'Prefix G_<i', { size: 12.5, font: 'Georgia', italic: true, bold: true });
  b.edgeArrow(432, 214, 496, 174, 15, 15, { strokeWidth: 1.5 });
  b.edgeArrow(432, 214, 496, 250, 15, 15, { strokeWidth: 1.5 });
  b.nodeCircle(432, 214, 15, 'v₁', C.slateFill, C.slate, { size: 13, italic: true });
  b.nodeCircle(496, 174, 15, 'v₂', C.sageFill, C.sage, { size: 13, italic: true });
  b.nodeCircle(496, 250, 15, 'v₃', C.sandFill, C.sand, { size: 13, italic: true });
  b.text(440, 170, 44, 20, 'α₁→₂', { size: 11.5, font: 'Georgia', italic: true });
  b.text(440, 236, 44, 20, 'α₁→₃', { size: 11.5, font: 'Georgia', italic: true });

  b.pill(534, 146, 220, 82, 'h_t^dag = GRUCell(e_{r_t},\nΣ_{u∈N⁻(v_t)} α_{u→t} h_u^dag)', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 12.5, font: 'Georgia', italic: true,
  });
  b.pill(572, 246, 150, 38, 'Readout h_dag⁽ⁱ⁾', {
    fill: C.sageFill, stroke: C.sage, size: 13, font: 'Georgia', bold: true, italic: true,
  });
  b.line(644, 228, 644, 246, { arrow: true });

  // Card 2: OrthoCov: Gram-Schmidt Residual
  b.card(380, 326, 390, 218, 'OrthoCov: Gram-Schmidt Residual');
  // 3D subspace parallelogram span(Q_<i)
  b.poly([[400, 492], [442, 444], [556, 444], [514, 492]], { fill: '#E5EDF1', stroke: C.slate, strokeWidth: 1.3 });
  b.text(426, 498, 108, 22, 'span(Q_<i)', { size: 12.5, font: 'Georgia', italic: true, bold: true });
  // Origin at (448, 474), projection at (502, 466), tip of q at (502, 392)
  b.line(448, 474, 502, 392, { stroke: C.sage, strokeWidth: 2.2, arrow: true });
  b.line(448, 474, 514, 466, { stroke: C.slate, strokeWidth: 2.0, arrow: true });
  b.line(502, 466, 502, 392, { stroke: C.rose, strokeWidth: 2.4, arrow: true });
  b.rect(492, 456, 10, 10, { fill: 'none', stroke: C.rose, strokeWidth: 1.1 });
  b.text(460, 382, 26, 22, 'q', { size: 14, font: 'Georgia', italic: true, bold: true, color: '#395C3F' });
  b.text(522, 456, 28, 22, 'u₁', { size: 13, font: 'Georgia', italic: true, bold: true, color: C.slate });
  b.text(404, 404, 88, 24, 'r_uncov⁽ⁱ⁾', { size: 13, font: 'Georgia', italic: true, bold: true, color: '#A3483D' });

  b.pill(568, 378, 186, 58, 'r_uncov⁽ⁱ⁾ = q − Σₖ (uₖᵀ q) uₖ', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 11.8, font: 'Georgia', italic: true,
  });
  b.pill(568, 450, 186, 58, 'γ_cov⁽ⁱ⁾ = 1 − ‖r_uncov⁽ⁱ⁾‖ / ‖q‖', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 11.8, font: 'Georgia', italic: true,
  });

  // Card 3: Autoregressive Role & Edge Decoding
  b.card(380, 564, 390, 306, 'Autoregressive Role & Edge Decoding');
  b.pill(428, 608, 294, 42, 'ℓᵢ(r) = zᵢᵀ e_r / √d   (O(1) w.r.t. |R|)', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 12.2, font: 'Georgia', italic: true, bold: true,
  });
  b.text(398, 658, 354, 22, 'Orthogonal Mask (M3b: −∞ on Selected V_<i)', { size: 12.5, bold: true, color: C.ink });

  // Horizontal probability bars
  const maskRows = [
    ['r₁', 64, C.roseFill, C.rose, '✕'],
    ['r₂', 64, C.roseFill, C.rose, '✕'],
    ['r₃', 200, '#97B89C', C.sage, '✓'],
    ['r₄', 96, C.slateFill, C.slate, ''],
    ['STOP', 62, C.sandFill, C.sand, ''],
  ];
  maskRows.forEach(([lbl, bw, fill, st, mark], idx) => {
    const ry = 686 + idx * 24;
    b.text(398, ry - 1, 48, 20, lbl, { size: 12, font: lbl === 'STOP' ? 'Arial' : 'Georgia', italic: lbl !== 'STOP', bold: true, align: 'end' });
    b.rect(456, ry + 1, bw, 16, { fill, stroke: st, strokeWidth: 1.1, radius: 3 });
    if (mark) {
      b.text(456 + bw + 6, ry - 2, 24, 22, mark, { size: 13, bold: true, color: mark === '✓' ? '#395C3F' : '#A3483D' });
    }
  });

  // Step transition G_<i -> e_{j->i}? -> G_i (Until STOP)
  b.pill(416, 816, 76, 30, 'G_<i', { fill: C.slateFill, stroke: C.slate, size: 13, font: 'Georgia', italic: true, bold: true });
  b.line(492, 831, 526, 831, { arrow: true });
  b.pill(528, 816, 94, 30, 'e_{j→i} ?', { fill: C.ivory, stroke: C.ivoryBorder, size: 13, font: 'Georgia', italic: true, bold: true });
  b.line(622, 831, 656, 831, { arrow: true });
  b.pill(658, 816, 76, 30, 'G_i', { fill: C.sageFill, stroke: C.sage, size: 13, font: 'Georgia', italic: true, bold: true });
  b.text(516, 847, 118, 20, '↺ Until STOP', { size: 11.5, italic: true, color: C.muted });

  // ---------------- COLUMN 3 (x=810, w=380) ----------------
  // Card 1: Two-Stage Offline Alignment
  b.card(810, 94, 380, 260, 'Two-Stage Offline Alignment');
  b.pill(826, 144, 152, 48, 'Stage 1:\nSFT Warm-Start (G⁺)', { fill: C.slateFill, stroke: C.slate, size: 12, bold: true });
  b.line(978, 168, 1010, 168, { arrow: true });
  b.pill(1012, 144, 162, 48, 'Frozen Reference\nPolicy π_ref', { fill: C.ivory, stroke: C.slate, size: 12, bold: true });

  b.pill(826, 208, 152, 48, 'Stage 2: Dual-Track\nDPOP-cDPO', { fill: C.sageFill, stroke: C.sage, size: 12, bold: true });
  b.line(978, 232, 1010, 232, { arrow: true });
  b.pill(1012, 208, 162, 48, 'Align π_θ vs. π_ref\non (Q, G⁺, G⁻, w)', { fill: C.ivory, stroke: C.sage, size: 12, font: 'Georgia', italic: true });

  b.pill(826, 272, 348, 64, 'L_DPO = −w [ (1−ε) log σ(δ_θ)\n+ ε log σ(−δ_θ) + α_mle log π_θ(G⁺ | Q) ]', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 12.5, font: 'Georgia', italic: true, bold: true,
  });

  // Card 2: 50-50 Node/Edge Gradient Balance
  b.card(810, 376, 380, 232, '50-50 Node/Edge Gradient Balance');
  b.pill(828, 422, 344, 36, 'log π_θ(G | Q) = 0.5 L_node + 0.5 L_edge', {
    fill: C.sandFill, stroke: C.sand, size: 13.5, font: 'Georgia', italic: true, bold: true,
  });

  // Unbalanced vs Balanced bars
  b.text(820, 472, 92, 34, 'Unbalanced\n(α ≪ 0.5)', { size: 11.5, bold: true, color: C.ink });
  b.text(916, 468, 38, 18, 'Node', { size: 11, color: C.muted, align: 'end' });
  b.rect(960, 470, 44, 14, { fill: C.slateFill, stroke: C.slate, strokeWidth: 1.1, radius: 2 });
  b.text(916, 490, 38, 18, 'Edge', { size: 11, color: C.muted, align: 'end' });
  b.rect(960, 492, 128, 14, { fill: '#DA9B91', stroke: C.rose, strokeWidth: 1.1, radius: 2 });
  b.pill(1096, 470, 82, 38, 'Edge\nDominance', { fill: C.roseFill, stroke: C.rose, size: 11, bold: true, color: '#8F3E35' });

  b.text(820, 540, 92, 34, 'Balanced\n(α = 0.5)', { size: 11.5, bold: true, color: C.ink });
  b.text(916, 536, 38, 18, 'Node', { size: 11, color: C.muted, align: 'end' });
  b.rect(960, 538, 102, 14, { fill: '#97B4C4', stroke: C.slate, strokeWidth: 1.1, radius: 2 });
  b.text(916, 558, 38, 18, 'Edge', { size: 11, color: C.muted, align: 'end' });
  b.rect(960, 560, 102, 14, { fill: '#97B89C', stroke: C.sage, strokeWidth: 1.1, radius: 2 });
  b.pill(1096, 538, 82, 38, 'Stable\nSTOP ✓', { fill: C.sageFill, stroke: C.sage, size: 11, bold: true, color: '#2F5236' });

  // Card 3: Graph Likelihood Decomposition
  b.card(810, 630, 380, 214, 'Graph Likelihood Decomposition');
  b.pill(824, 680, 352, 62, 'L_node = − Σ_{i=1}^{n+1} log π_θ(rᵢ | G_<i, Q)', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 12.5, font: 'Georgia', italic: true,
  });
  b.pill(824, 758, 352, 62, 'L_edge = − Σ_{(u,v)∈E} log π_θ(e_{u→v} | G_<v, Q)', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 12.5, font: 'Georgia', italic: true,
  });

  // Clean dashed gradient feedback loop ONLY from Col 3 back to Col 2!
  b.path('M 950 844 L 950 874 L 782 874 L 782 680 L 770 680', { stroke: C.slate, strokeWidth: 1.7, dash: true, arrow: true });
  b.text(814, 850, 114, 22, '∇_θ L_DPO', { size: 13.5, font: 'Georgia', italic: true, bold: true, color: C.slate });

  // ---------------- COLUMN 4 (x=1230, w=350) ----------------
  // Card 1: Autoregressive Zero-Duplicate DAG (ZERO TYPO!)
  b.card(1230, 94, 350, 260, 'Autoregressive Zero-Duplicate DAG');
  b.edgeArrow(1268, 204, 1326, 160, 17, 17, { strokeWidth: 1.6 });
  b.edgeArrow(1268, 204, 1326, 204, 17, 17, { strokeWidth: 1.6 });
  b.edgeArrow(1268, 204, 1326, 248, 17, 17, { strokeWidth: 1.6 });
  b.nodeCircle(1268, 204, 17, 'v₁', C.slateFill, C.slate, { size: 13.5, italic: true });
  b.nodeCircle(1326, 160, 17, 'v₂', C.sageFill, C.sage, { size: 13.5, italic: true });
  b.nodeCircle(1326, 204, 17, 'v₃', C.sandFill, C.sand, { size: 13.5, italic: true });
  b.nodeCircle(1326, 248, 17, 'v₄', C.roseFill, C.rose, { size: 13.5, italic: true });

  b.line(1344, 160, 1384, 194, { arrow: true });
  b.line(1344, 204, 1384, 204, { arrow: true });
  b.line(1344, 248, 1384, 214, { arrow: true });
  b.pill(1386, 176, 82, 56, 'Decision\nNode v_dec', { fill: C.slateFill, stroke: C.slate, size: 11.5, bold: true });
  b.line(1468, 204, 1488, 204, { arrow: true });
  b.pill(1490, 178, 76, 52, 'Final\nAnswer ŷ ✓', { fill: C.sageFill, stroke: C.sage, size: 11.5, bold: true, color: '#2F5236' });

  b.pill(1250, 294, 310, 38, 'Distinct Complementary Roles (0 Duplicates ✓)', {
    fill: C.sageFill, stroke: C.sage, size: 12.5, bold: true, color: '#2F5236',
  });

  // Card 2: K-Round Message Passing
  b.card(1230, 376, 350, 248, 'K-Round Message Passing');
  const drawMsgDAG = (ox, oy, lbl) => {
    b.edgeArrow(ox, oy, ox - 24, oy + 32, 10, 10, { strokeWidth: 1.3 });
    b.edgeArrow(ox, oy, ox + 24, oy + 32, 10, 10, { strokeWidth: 1.3 });
    b.edgeArrow(ox - 24, oy + 32, ox + 24, oy + 32, 10, 10, { strokeWidth: 1.3 });
    b.circle(ox, oy, 10, { fill: C.sageFill, stroke: C.sage, strokeWidth: 1.3 });
    b.circle(ox - 24, oy + 32, 10, { fill: C.slateFill, stroke: C.slate, strokeWidth: 1.3 });
    b.circle(ox + 24, oy + 32, 10, { fill: C.sandFill, stroke: C.sand, strokeWidth: 1.3 });
    b.text(ox - 30, oy + 48, 60, 22, lbl, { size: 13, font: 'Georgia', italic: true });
  };
  drawMsgDAG(1288, 444, 'h_u⁽ᵗ⁾');
  b.text(1332, 464, 30, 24, '···', { size: 20, bold: true, color: C.muted });
  drawMsgDAG(1396, 444, 'h_v⁽ᵗ⁾');
  b.line(1434, 474, 1470, 474, { arrow: true, strokeWidth: 1.6 });
  b.pill(1472, 452, 92, 44, 'Aggregator', { fill: C.slateFill, stroke: C.slate, size: 12.5, bold: true });
  b.pill(1250, 540, 310, 62, 'Active distinct agents exchange\ncomplementary analyses across K rounds', {
    fill: C.ivory, stroke: C.ivoryBorder, size: 12.5,
  });

  // Card 3: Two-Phase Lifecycle (exact mirror of Work-1!)
  b.card(1230, 646, 350, 198, 'Two-Phase Lifecycle');
  b.pill(1246, 696, 54, 34, 'Train', { fill: C.slate, stroke: C.slate, color: '#FFFFFF', size: 12.5, bold: true, radius: 8 });
  ['Pref.\nPool', 'SFT\n(π_ref)', 'Balanced\nDPO'].forEach((lbl, i) => {
    const cx = 1336 + i * 86;
    b.nodeCircle(cx, 712, 13, String(i + 1), C.slate, C.slate, { size: 12, color: '#FFFFFF', font: 'Arial' });
    b.text(cx - 38, 730, 76, 34, lbl, { size: 11.5, bold: true });
    if (i < 2) b.line(cx + 15, 712, cx + 71, 712, { arrow: true, stroke: C.slate });
  });

  b.pill(1246, 774, 54, 34, 'Infer', { fill: C.sage, stroke: C.sage, color: '#FFFFFF', size: 12.5, bold: true, radius: 8 });
  ['Freeze\nπ_θ', 'StructDec\n+ Mask', 'Ortho\nDAG', 'Execute'].forEach((lbl, i) => {
    const cx = 1330 + i * 68;
    b.nodeCircle(cx, 790, 13, String(i + 1), C.sage, C.sage, { size: 12, color: '#FFFFFF', font: 'Arial' });
    b.text(cx - 34, 806, 68, 32, lbl, { size: 10.8, bold: true });
    if (i < 3) b.line(cx + 15, 790, cx + 53, 790, { arrow: true, stroke: C.sage });
  });

  return { canvas: { width: 1600, height: 900 }, nodes: b.nodes };
}

/* ============================================================================
 * Clean standalone SVG serializer (supports linearGradient + crisp arrowheads)
 * ========================================================================== */
const svgEsc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function sceneToCleanSvg(scene) {
  const { width, height } = scene.canvas;
  const defs = [];
  const body = [];
  let gid = 0;

  // Reusable crisp arrowheads per stroke color
  const markerMap = new Map();
  const ensureMarker = (color) => {
    const key = color || '#4F5D68';
    if (markerMap.has(key)) return markerMap.get(key);
    const id = `arr_${markerMap.size}`;
    markerMap.set(key, id);
    defs.push(`<marker id="${id}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="${svgEsc(key)}"/></marker>`);
    return id;
  };

  for (const n of scene.nodes) {
    let fillAttr = n.fill || 'none';
    if (n.gradient?.stops?.length) {
      const id = `grad_${gid++}`;
      const stops = n.gradient.stops.map((s) => `<stop offset="${Math.round(s.offset * 100)}%" stop-color="${s.color}"/>`).join('');
      defs.push(`<linearGradient id="${id}" x1="0%" y1="0%" x2="100%" y2="0%">${stops}</linearGradient>`);
      fillAttr = `url(#${id})`;
    }
    const dashAttr = n.dash ? ' stroke-dasharray="6,4"' : '';
    const strokeAttr = n.stroke && n.stroke !== 'none' ? ` stroke="${svgEsc(n.stroke)}" stroke-width="${n.strokeWidth ?? 1.2}"` : ' stroke="none"';

    if (n.type === 'rect') {
      const rx = n.radius ? ` rx="${n.radius}" ry="${n.radius}"` : '';
      body.push(`  <rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}"${rx} fill="${fillAttr}"${strokeAttr}${dashAttr}/>`);
    } else if (n.type === 'ellipse') {
      body.push(`  <ellipse cx="${n.x + n.w / 2}" cy="${n.y + n.h / 2}" rx="${n.w / 2}" ry="${n.h / 2}" fill="${fillAttr}"${strokeAttr}${dashAttr}/>`);
    } else if (n.type === 'polyline') {
      const tag = n.closed ? 'polygon' : 'polyline';
      body.push(`  <${tag} points="${n.points}" fill="${fillAttr}"${strokeAttr}${dashAttr}/>`);
    } else if (n.type === 'line') {
      const m = n.arrow ? ` marker-end="url(#${ensureMarker(n.stroke)})"` : '';
      body.push(`  <line x1="${n.x}" y1="${n.y}" x2="${n.x2}" y2="${n.y2}"${strokeAttr}${dashAttr}${m}/>`);
    } else if (n.type === 'path') {
      const m = n.arrow ? ` marker-end="url(#${ensureMarker(n.stroke)})"` : '';
      body.push(`  <path d="${n.d}" fill="${fillAttr}"${strokeAttr}${dashAttr}${m}/>`);
    } else if (n.type === 'text') {
      const lines = String(n.text).split('\n');
      const anchor = n.anchor === 'start' ? 'start' : n.anchor === 'end' ? 'end' : 'middle';
      const tx = anchor === 'start' ? n.x + 6 : anchor === 'end' ? n.x + n.w - 4 : n.x + n.w / 2;
      const lineH = (n.fontSize || 14) * 1.22;
      const startY = n.y + (n.h - (lines.length - 1) * lineH) / 2 + (n.fontSize || 14) * 0.34;
      const fw = n.bold ? ' font-weight="700"' : '';
      const fi = n.italic ? ' font-style="italic"' : '';
      const fam = svgEsc(n.fontFamily || 'Arial');
      const tspans = lines.map((ln, idx) => `<tspan x="${tx.toFixed(1)}" y="${(startY + idx * lineH).toFixed(1)}">${svgEsc(ln)}</tspan>`).join('');
      body.push(`  <text text-anchor="${anchor}" font-family="${fam}, -apple-system, sans-serif" font-size="${n.fontSize}" fill="${svgEsc(n.fill)}"${fw}${fi}>${tspans}</text>`);
    }
  }

  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">\n  <defs>\n    ${defs.join('\n    ')}\n  </defs>\n${body.join('\n')}\n</svg>\n`;
}

async function exportAll(name, scene, outDir, stem) {
  await mkdir(outDir, { recursive: true });
  const svgStr = sceneToCleanSvg(scene);
  const drawioStr = sceneToDrawio(scene);
  const pptxBlob = await buildNativePptx(scene, zipStore);
  const pptxBuf = Buffer.from(await pptxBlob.arrayBuffer());

  const svgPath = resolve(outDir, `${stem}.svg`);
  const pptxPath = resolve(outDir, `${stem}.pptx`);
  const drawioPath = resolve(outDir, `${stem}.drawio`);

  await Promise.all([
    writeFile(svgPath, svgStr, 'utf8'),
    writeFile(pptxPath, pptxBuf),
    writeFile(drawioPath, drawioStr, 'utf8'),
  ]);
  console.log(`[${name}] Exported ${scene.nodes.length} native editable objects:`);
  console.log(`  SVG   : ${svgPath} (${(svgStr.length / 1024).toFixed(1)} KB)`);
  console.log(`  PPTX  : ${pptxPath} (${(pptxBuf.length / 1024).toFixed(1)} KB)`);
  console.log(`  Drawio: ${drawioPath} (${(drawioStr.length / 1024).toFixed(1)} KB)`);
}

await exportAll('Work-1 DAGMA-EGRPO', buildWork1Scene(), WORK1_OUT, 'architecture_diagram_editable');
await exportAll('Work-2 DAG-DPO-ARG', buildWork2Scene(), WORK2_OUT, 'fig_framework_architecture_editable');
