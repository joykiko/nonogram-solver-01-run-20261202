// Final candidate: exact DP propagation + search for small puzzles;
// two-replica divide-and-concur with a stagnation-driven lambda cycle for the
// rest. All budgets counted in work units (sweeps / nodes), never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- shared line automaton ----------
const machineCache = new Map();
function machine(clue) {
  const key = clue.join(',');
  let mc = machineCache.get(key);
  if (mc) return mc;
  const m = clue.length;
  const trans = [];
  const gapIdx = [];
  const inIdx = [];
  let idx = 0;
  for (let b = 0; b <= m; b++) { gapIdx.push(idx++); trans.push(null); }
  for (let b = 0; b < m; b++) {
    inIdx.push([]);
    for (let r = 1; r <= clue[b]; r++) { inIdx[b].push(idx++); trans.push(null); }
  }
  for (let b = 0; b <= m; b++) trans[gapIdx[b]] = [gapIdx[b], b < m ? inIdx[b][0] : -1];
  for (let b = 0; b < m; b++) {
    for (let r = 1; r <= clue[b]; r++) {
      const s = inIdx[b][r - 1];
      if (r < clue[b]) trans[s] = [-1, inIdx[b][r]];
      else trans[s] = [gapIdx[b + 1], -1];
    }
  }
  const accept = new Set([gapIdx[m]]);
  if (m > 0) accept.add(inIdx[m - 1][clue[m - 1] - 1]);
  const transE = new Int16Array(idx), transF = new Int16Array(idx);
  for (let s = 0; s < idx; s++) { transE[s] = trans[s][0]; transF[s] = trans[s][1]; }
  mc = { trans, transE, transF, start: gapIdx[0], accept, nStates: idx, acceptList: [...accept], reachCache: new Map() };
  machineCache.set(key, mc);
  return mc;
}

// ---------- projection (min-cost DP) ----------
const MAXN = 80, MAXS = 320;
let _ctr = 1;
function reachList(mc, n) {
  let rl = mc.reachCache.get(n);
  if (rl) return rl;
  const { transE, transF, start, nStates } = mc;
  rl = new Array(n + 1);
  let curSet = new Uint8Array(nStates); curSet[start] = 1;
  const toList = (set) => { const out = []; for (let s = 0; s < nStates; s++) if (set[s]) out.push(s); return Int16Array.from(out); };
  rl[0] = toList(curSet);
  for (let i = 0; i < n; i++) {
    const nxtSet = new Uint8Array(nStates);
    for (let s = 0; s < nStates; s++) if (curSet[s]) {
      if (transE[s] >= 0) nxtSet[transE[s]] = 1;
      if (transF[s] >= 0) nxtSet[transF[s]] = 1;
    }
    rl[i + 1] = toList(nxtSet);
    curSet = nxtSet;
  }
  mc.reachCache.set(n, rl);
  return rl;
}

const _layer = new Float64Array((MAXN + 1) * MAXS);
function project(xs, clue, out) {
  const n = xs.length;
  const mc = machine(clue);
  const { transE, transF, start, acceptList, nStates } = mc;
  const rl = reachList(mc, n);
  const INF = Infinity;
  for (let s = 0; s < nStates; s++) _layer[s] = INF;
  _layer[start] = 0;
  for (let i = 0; i < n; i++) {
    const xi = xs[i];
    const c0 = xi * xi, c1 = (1 - xi) * (1 - xi);
    const curOff = i * MAXS, nxtOff = (i + 1) * MAXS;
    for (let s = 0; s < nStates; s++) _layer[nxtOff + s] = INF;
    const states = rl[i];
    for (let k = 0; k < states.length; k++) {
      const s = states[k];
      const base = _layer[curOff + s];
      if (base === INF) continue;
      const e = transE[s], f = transF[s];
      if (e >= 0) { const v = base + c0; if (v < _layer[nxtOff + e]) _layer[nxtOff + e] = v; }
      if (f >= 0) { const v = base + c1; if (v < _layer[nxtOff + f]) _layer[nxtOff + f] = v; }
    }
  }
  let best = INF, bs = -1;
  for (const s of acceptList) if (_layer[n * MAXS + s] < best) { best = _layer[n * MAXS + s]; bs = s; }
  let s = bs;
  for (let i = n - 1; i >= 0; i--) {
    const xi = xs[i];
    const c0 = xi * xi, c1 = (1 - xi) * (1 - xi);
    const curOff = i * MAXS;
    const target = _layer[(i + 1) * MAXS + s];
    let done = false;
    const states = rl[i];
    for (let k = 0; k < states.length; k++) {
      const p = states[k];
      const base = _layer[curOff + p];
      if (base === INF) continue;
      if (transE[p] === s && Math.abs(base + c0 - target) < 1e-9) { out[i] = 0; s = p; done = true; break; }
      if (transF[p] === s && Math.abs(base + c1 - target) < 1e-9) { out[i] = 1; s = p; done = true; break; }
    }
    if (!done) out[i] = 0;
  }
  return out;
}

// min number of flips to make binary line `cells` satisfy `clue`
const _edA = new Float64Array(MAXS);
const _edB = new Float64Array(MAXS);
function editDist(cells, clue) {
  const n = cells.length;
  const mc = machine(clue);
  const { transE, transF, start, acceptList, nStates } = mc;
  const rl = reachList(mc, n);
  const INF = Infinity;
  for (let s = 0; s < nStates; s++) _edA[s] = INF;
  _edA[start] = 0;
  let curA = _edA, nxtA = _edB;
  for (let i = 0; i < n; i++) {
    const ci = cells[i];
    for (let s = 0; s < nStates; s++) nxtA[s] = INF;
    const states = rl[i];
    for (let k = 0; k < states.length; k++) {
      const s = states[k];
      const base = curA[s];
      if (base === INF) continue;
      const e = transE[s], f = transF[s];
      if (e >= 0) { const v = base + ci; if (v < nxtA[e]) nxtA[e] = v; }
      if (f >= 0) { const v = base + (1 - ci); if (v < nxtA[f]) nxtA[f] = v; }
    }
    const t = curA; curA = nxtA; nxtA = t;
  }
  let best = INF;
  for (const s of acceptList) if (curA[s] < best) best = curA[s];
  return best;
}

// count violated lines without allocating
function violations(W, H, rowClues, colClues, bin) {
  let v = 0;
  for (let y = 0; y < H; y++) {
    const clue = rowClues[y];
    let ci = 0, run = 0, ok = true;
    for (let x = 0; x < W; x++) {
      if (bin[y * W + x]) run++;
      else if (run > 0) { if (clue[ci++] !== run) { ok = false; break; } run = 0; }
    }
    if (ok && run > 0) { if (clue[ci++] !== run) ok = false; }
    if (!ok || ci !== clue.length) v++;
  }
  for (let x = 0; x < W; x++) {
    const clue = colClues[x];
    let ci = 0, run = 0, ok = true;
    for (let y = 0; y < H; y++) {
      if (bin[y * W + x]) run++;
      else if (run > 0) { if (clue[ci++] !== run) { ok = false; break; } run = 0; }
    }
    if (ok && run > 0) { if (clue[ci++] !== run) ok = false; }
    if (!ok || ci !== clue.length) v++;
  }
  return v;
}

// ---------- divide and concur ----------
function dnc(W, H, rowClues, colClues, sweepCap, noise, lam, seed) {
  const N = W * H;
  const a = new Float64Array(N);
  const b = new Float64Array(N);
  const rowDen = rowClues.map((c) => c.reduce((s, v) => s + v, 0) / W);
  const colDen = colClues.map((c) => c.reduce((s, v) => s + v, 0) / H);
  let rngState = (seed * 2654435761) >>> 0 || 1;
  const rnd = () => {
    rngState ^= rngState << 13; rngState >>>= 0;
    rngState ^= rngState >> 17;
    rngState ^= rngState << 5; rngState >>>= 0;
    return rngState / 4294967296;
  };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const d = (rowDen[y] + colDen[x]) / 2;
    a[y * W + x] = d + (noise ? (rnd() - 0.5) * noise : 0);
    b[y * W + x] = d + (noise ? (rnd() - 0.5) * noise : 0);
  }
  const lineX = new Float64Array(Math.max(W, H));
  const proj = new Int8Array(Math.max(W, H));
  const prB = new Int8Array(N);
  const pcA = new Int8Array(N);
  const projectRows = (srcG, dst) => {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) lineX[x] = srcG[y * W + x];
      project(lineX, rowClues[y], proj);
      for (let x = 0; x < W; x++) dst[y * W + x] = proj[x];
    }
  };
  const projectCols = (srcG, dst) => {
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lineX[y] = srcG[y * W + x];
      project(lineX, colClues[x], proj);
      for (let y = 0; y < H; y++) dst[y * W + x] = proj[y];
    }
  };
  let bestViol = Infinity, bestGrid = null;
  for (let sweep = 0; sweep < sweepCap; sweep++) {
    projectRows(b, prB);
    let v = violations(W, H, rowClues, colClues, prB);
    if (v === 0) return { grid: prB, sweeps: sweep, bestGrid: prB, bestViol: 0 };
    if (v < bestViol) { bestViol = v; bestGrid = Int8Array.from(prB); }
    projectCols(a, pcA);
    v = violations(W, H, rowClues, colClues, pcA);
    if (v === 0) return { grid: pcA, sweeps: sweep, bestGrid: pcA, bestViol: 0 };
    if (v < bestViol) { bestViol = v; bestGrid = Int8Array.from(pcA); }
    for (let i = 0; i < N; i++) {
      const m = (a[i] + b[i]) / 2;
      const na = a[i] + lam * (prB[i] - m);
      const nb = b[i] + lam * (pcA[i] - m);
      a[i] = na; b[i] = nb;
    }
  }
  const mean = new Float64Array(N);
  for (let i = 0; i < N; i++) mean[i] = (a[i] + b[i]) / 2;
  return { grid: null, sweeps: sweepCap, bestGrid, bestViol, mean };
}

// ---------- annealing repair from a near-solution ----------
function anneal(W, H, rowClues, colClues, startGrid, stepBudget, seed) {
  const N = W * H;
  const g = Int8Array.from(startGrid);
  let rngState = (seed * 2246822519) >>> 0 || 1;
  const rnd = () => {
    rngState ^= rngState << 13; rngState >>>= 0;
    rngState ^= rngState >> 17;
    rngState ^= rngState << 5; rngState >>>= 0;
    return rngState / 4294967296;
  };
  const rowCost = new Int32Array(H);
  const colCost = new Int32Array(W);
  const line = new Int8Array(Math.max(W, H));
  let total = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = g[y * W + x];
    rowCost[y] = editDist(line.subarray(0, W), rowClues[y]);
    total += rowCost[y];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = g[y * W + x];
    colCost[x] = editDist(line.subarray(0, H), colClues[x]);
    total += colCost[x];
  }
  if (total === 0) return g;
  // violated-line lists for direct picking (index into rows / cols)
  const badRows = [], badCols = [];
  for (let y = 0; y < H; y++) if (rowCost[y] > 0) badRows.push(y);
  for (let x = 0; x < W; x++) if (colCost[x] > 0) badCols.push(x);
  const dropFrom = (arr, v) => { const i = arr.indexOf(v); if (i >= 0) { arr[i] = arr[arr.length - 1]; arr.pop(); } };
  let best = Int8Array.from(g), bestTotal = total;
  let sinceBest = 0;
  for (let step = 0; step < stepBudget; step++) {
    if (total === 0) return g;
    if (!badRows.length && !badCols.length) return g;
    let y = -1, x = -1;
    const pickRow = badCols.length === 0 || (badRows.length > 0 && rnd() < 0.5);
    if (pickRow) { y = badRows[(rnd() * badRows.length) | 0]; x = (rnd() * W) | 0; }
    else { x = badCols[(rnd() * badCols.length) | 0]; y = (rnd() * H) | 0; }
    const idx = y * W + x;
    g[idx] ^= 1;
    for (let xx = 0; xx < W; xx++) line[xx] = g[y * W + xx];
    const nr = editDist(line.subarray(0, W), rowClues[y]);
    for (let yy = 0; yy < H; yy++) line[yy] = g[yy * W + x];
    const nc = editDist(line.subarray(0, H), colClues[x]);
    const delta = (nr - rowCost[y]) + (nc - colCost[x]);
    const T = 0.7 * Math.pow(0.03 / 0.7, step / stepBudget) + 0.002;
    if (delta <= 0 || rnd() < Math.exp(-delta / T)) {
      if (rowCost[y] === 0 && nr > 0) badRows.push(y);
      if (rowCost[y] > 0 && nr === 0) dropFrom(badRows, y);
      if (colCost[x] === 0 && nc > 0) badCols.push(x);
      if (colCost[x] > 0 && nc === 0) dropFrom(badCols, x);
      rowCost[y] = nr; colCost[x] = nc; total += delta;
      if (total < bestTotal) { bestTotal = total; best = Int8Array.from(g); sinceBest = 0; } else sinceBest++;
    } else {
      g[idx] ^= 1;
      sinceBest++;
    }
    if (sinceBest > 20000) {
      // restart from best with a small kick
      g.set(best);
      total = bestTotal;
      for (let k = 0; k < 4; k++) { const yy = (rnd() * H) | 0, xx = (rnd() * W) | 0; g[yy * W + xx] ^= 1; }
      total = 0; badRows.length = 0; badCols.length = 0;
      for (let yy = 0; yy < H; yy++) { for (let xx = 0; xx < W; xx++) line[xx] = g[yy * W + xx]; rowCost[yy] = editDist(line.subarray(0, W), rowClues[yy]); total += rowCost[yy]; if (rowCost[yy] > 0) badRows.push(yy); }
      for (let xx = 0; xx < W; xx++) { for (let yy = 0; yy < H; yy++) line[yy] = g[yy * W + xx]; colCost[xx] = editDist(line.subarray(0, H), colClues[xx]); total += colCost[xx]; if (colCost[xx] > 0) badCols.push(xx); }
      if (total < bestTotal) { bestTotal = total; best = Int8Array.from(g); }
      sinceBest = 0;
    }
  }
  return bestTotal === 0 ? best : null;
}

// ---------- exact solver (propagation + marginal DFS) for small puzzles ----------
const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
const WAY_CAP = 1e15;
function analyzeLine(cells, clue) {
  const n = cells.length;
  const { trans, start, accept, nStates } = machine(clue);
  const fwdB = new Array(n + 1);
  const fwdC = new Array(n + 1);
  fwdB[0] = new Uint8Array(nStates); fwdB[0][start] = 1;
  fwdC[0] = new Float64Array(nStates); fwdC[0][start] = 1;
  for (let i = 0; i < n; i++) {
    const curB = fwdB[i], nxtB = new Uint8Array(nStates);
    const curC = fwdC[i], nxtC = new Float64Array(nStates);
    const known = cells[i];
    for (let s = 0; s < nStates; s++) if (curB[s]) {
      const [onEmpty, onFilled] = trans[s];
      if (known !== FILLED && onEmpty >= 0) { nxtB[onEmpty] = 1; nxtC[onEmpty] = Math.min(WAY_CAP, nxtC[onEmpty] + curC[s]); }
      if (known !== EMPTY && onFilled >= 0) { nxtB[onFilled] = 1; nxtC[onFilled] = Math.min(WAY_CAP, nxtC[onFilled] + curC[s]); }
    }
    fwdB[i + 1] = nxtB; fwdC[i + 1] = nxtC;
  }
  const cnt = new Array(n + 1);
  cnt[n] = new Float64Array(nStates);
  for (const s of accept) cnt[n][s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = new Float64Array(nStates), below = cnt[i + 1];
    const known = cells[i];
    for (let s = 0; s < nStates; s++) {
      const [onEmpty, onFilled] = trans[s];
      let c = 0;
      if (known !== FILLED && onEmpty >= 0) c += below[onEmpty];
      if (known !== EMPTY && onFilled >= 0) c += below[onFilled];
      row[s] = c > WAY_CAP ? WAY_CAP : c;
    }
    cnt[i] = row;
  }
  const totalWays = cnt[0][start];
  if (totalWays === 0) return { contra: true, cells, count: 0, frac: null };
  const out = Int8Array.from(cells);
  const frac = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let fillWays = 0;
    const curB = fwdB[i], curC = fwdC[i], below = cnt[i + 1];
    for (let s = 0; s < nStates; s++) if (curB[s]) {
      const onFilled = trans[s][1];
      if (onFilled >= 0 && below[onFilled] > 0) fillWays += curC[s] * below[onFilled];
    }
    frac[i] = fillWays / totalWays;
    if (cells[i] === UNKNOWN) {
      if (frac[i] >= 1) out[i] = FILLED;
      else if (frac[i] <= 0) out[i] = EMPTY;
    }
  }
  return { contra: false, cells: out, count: Math.min(256, totalWays), frac };
}

function exactSolve(W, H, rowClues, colClues, nodeBudget, preset) {
  let nodes = 0;
  const lineCells = new Int8Array(Math.max(W, H));
  const rowFrac = new Float64Array(W * H);
  const colFrac = new Float64Array(W * H);
  function propagate(grid, seedRows, seedCols) {
    const dirtyRows = new Set(seedRows), dirtyCols = new Set(seedCols);
    while (dirtyRows.size || dirtyCols.size) {
      while (dirtyRows.size) {
        const y = dirtyRows.values().next().value; dirtyRows.delete(y);
        for (let x = 0; x < W; x++) lineCells[x] = grid[y * W + x];
        const r = analyzeLine(lineCells.subarray(0, W), rowClues[y]);
        if (r.contra) return { contra: true };
        for (let x = 0; x < W; x++) if (r.cells[x] !== grid[y * W + x]) { grid[y * W + x] = r.cells[x]; dirtyCols.add(x); }
      }
      while (dirtyCols.size) {
        const x = dirtyCols.values().next().value; dirtyCols.delete(x);
        for (let y = 0; y < H; y++) lineCells[y] = grid[y * W + x];
        const r = analyzeLine(lineCells.subarray(0, H), colClues[x]);
        if (r.contra) return { contra: true };
        for (let y = 0; y < H; y++) if (r.cells[y] !== grid[y * W + x]) { grid[y * W + x] = r.cells[y]; dirtyRows.add(y); }
      }
    }
    let solved = true;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { solved = false; break; }
    return { contra: false, solved, grid };
  }
  function search(grid, seedRows, seedCols) {
    if (nodes++ > nodeBudget) return null;
    const p = propagate(grid, seedRows, seedCols);
    if (p.contra) return null;
    if (p.solved) return p.grid;
    const g = p.grid;
    for (let y = 0; y < H; y++) {
      let has = false;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) { has = true; break; }
      if (!has) continue;
      for (let x = 0; x < W; x++) lineCells[x] = g[y * W + x];
      const r = analyzeLine(lineCells.subarray(0, W), rowClues[y]);
      if (r.contra) return null;
      for (let x = 0; x < W; x++) rowFrac[y * W + x] = r.frac[x];
    }
    for (let x = 0; x < W; x++) {
      let has = false;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) { has = true; break; }
      if (!has) continue;
      for (let y = 0; y < H; y++) lineCells[y] = g[y * W + x];
      const r = analyzeLine(lineCells.subarray(0, H), colClues[x]);
      if (r.contra) return null;
      for (let y = 0; y < H; y++) colFrac[y * W + x] = r.frac[y];
    }
    let cell = -1, bestCert = -1, bestF = 0.5;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== UNKNOWN) continue;
      const av = rowFrac[i], bv = colFrac[i];
      const num = av * bv, den = num + (1 - av) * (1 - bv);
      const f = den === 0 ? 0.5 : num / den;
      const cert = Math.abs(f - 0.5);
      if (cert > bestCert) { bestCert = cert; cell = i; bestF = f; }
    }
    if (cell < 0) return null;
    const cx = cell % W, cy = (cell / W) | 0;
    const order = bestF >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const next = Int8Array.from(g);
      next[cell] = v;
      const r = search(next, [cy], [cx]);
      if (r) return r;
      if (nodes > nodeBudget) return null;
    }
    return null;
  }
  const allRows = Array.from({ length: H }, (_, i) => i);
  const allCols = Array.from({ length: W }, (_, i) => i);
  const solved = search(preset ? Int8Array.from(preset) : new Int8Array(W * H), allRows, allCols);
  if (!solved) return null;
  const out = new Int8Array(W * H);
  for (let i = 0; i < out.length; i++) out[i] = solved[i] === FILLED ? 1 : 0;
  return out;
}


// ---------- driver ----------
// Two phases under one global work budget (counted in sweep*cells, never the
// clock, so both grader executions agree byte for byte): phase A gives every
// puzzle a bounded first attempt; phase B serves the still-unsolved puzzles
// nearest to a solution first (fewest violated lines), each with its own
// attempt queue and per-puzzle cap, so one hard puzzle cannot starve the
// others. A puzzle that never solves still gets a well-formed answer grid.
const WORK_BUDGET = 32000000;
const JOB_BUDGET = 12000000;
let workUsed = 0;
const jobs = [];
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rowClues = lines.slice(1, 1 + H).map(clue);
  const colClues = lines.slice(1 + H, 1 + H + W).map(clue);
  jobs.push({ id, W, H, rowClues, colClues, area: W * H, grid: null, bestGrid: null, bestViol: Infinity, seedBase: W * 31 + H * 7, spent: 0, attempts: 0 });
}
function runDnc(job, cap, noise, lam, seed) {
  const r = dnc(job.W, job.H, job.rowClues, job.colClues, cap, noise, lam, seed);
  const cost = r.sweeps * job.area;
  workUsed += cost; job.spent += cost;
  if (r.grid) job.grid = r.grid;
  else if (r.bestGrid && r.bestViol < job.bestViol) { job.bestGrid = r.bestGrid; job.bestViol = r.bestViol; }
  return r;
}
// phase A
for (const job of jobs) {
  if (job.area <= 900) {
    job.grid = exactSolve(job.W, job.H, job.rowClues, job.colClues, 3000 + job.area * 4);
    if (job.grid) continue;
  }
  runDnc(job, 2000, 0, 0.95, job.seedBase);
}
// phase B: nearest-miss first, per-job attempt queue
function phaseBAttempt(job) {
  const k = job.attempts++;
  const sb = job.seedBase;
  if (k === 0) runDnc(job, 2600, 0, 0.9, sb + 2);
  else if (k === 1) {
    if (job.bestGrid && job.bestViol <= 6) {
      const g = anneal(job.W, job.H, job.rowClues, job.colClues, job.bestGrid, 80000, sb + 1);
      workUsed += 3600000; job.spent += 3600000;
      if (g) job.grid = g;
    } else runDnc(job, 2600, 0, 0.85, sb + 4);
  }
  else if (k === 2) runDnc(job, 2600, 0, 0.85, sb + 4);
  else if (k === 3) { if (job.area <= 2000) job.grid = exactSolve(job.W, job.H, job.rowClues, job.colClues, 1200); if (!job.grid) runDnc(job, 2600, 0, 0.95, sb + 21); }
  else runDnc(job, 2600, k % 2 ? 0.5 : 0, [0.9, 0.85, 0.95, 0.8][k % 4], sb + 6 + k * 19);
}
while (workUsed < WORK_BUDGET) {
  const open = jobs.filter((j) => !j.grid && j.spent < JOB_BUDGET);
  if (!open.length) break;
  open.sort((a, b) => a.bestViol - b.bestViol);
  let any = false;
  for (const job of open) {
    if (workUsed >= WORK_BUDGET) break;
    phaseBAttempt(job);
    any = true;
  }
  if (!any) break;
}
for (const job of jobs) {
  const g = job.grid ?? job.bestGrid ?? new Int8Array(job.W * job.H);
  const rows = [];
  for (let y = 0; y < job.H; y++) {
    let row = '';
    for (let x = 0; x < job.W; x++) row += g[y * job.W + x] ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, job.id), { recursive: true });
  writeFileSync(join(O, job.id, 'solution.txt'), rows.join('\n') + '\n');
}
