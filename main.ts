// Nonogram solver for make.fun nonogram-solver-01: exact line solving (bitset DFA
// forward/backward), full probing (each unknown cell tried both ways, agreements and
// contradictions deduced), depth-first search branching on the cell whose trials
// determine the most, line-solve results cached. Work is budgeted in line solves,
// never by the clock, so two runs write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Optimized nonogram solver prototype: exact line DP + probing + DFS branching on probe score.
const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

function makePuzzle(W, H, rows, cols) {
  const lines = [];
  for (let y = 0; y < H; y++) {
    const cells = new Int32Array(W);
    for (let x = 0; x < W; x++) cells[x] = y * W + x;
    lines.push({ cells, clue: Int32Array.from(rows[y]), perp: null });
  }
  for (let x = 0; x < W; x++) {
    const cells = new Int32Array(H);
    for (let y = 0; y < H; y++) cells[y] = y * W + x;
    lines.push({ cells, clue: Int32Array.from(cols[x]), perp: null });
  }
  // perp[i] for line li = perpendicular line index of its i-th cell
  for (let y = 0; y < H; y++) {
    const p = new Int32Array(W);
    for (let x = 0; x < W; x++) p[x] = H + x;
    lines[y].perp = p;
  }
  for (let x = 0; x < W; x++) {
    const p = new Int32Array(H);
    for (let y = 0; y < H; y++) p[y] = y;
    lines[H + x].perp = p;
  }
  for (const line of lines) line.masks = lineMasks(line.clue);
  return { W, H, rows, cols, lines, nLines: H + W };
}

// Bitset line solver: DFA states A_j / B_{j,t} / C_j / A_k in index order; transitions are
// shifts/self-loops on BigInt masks. Forward/backward reachable sets give forced cells.
function lineMasks(clue) {
  let idx = 0;
  let aMask = 0n, cMask = 0n, filledAllowed = 0n;
  const bit = i => 1n << BigInt(i);
  for (let j = 0; j < clue.length; j++) {
    aMask |= bit(idx); filledAllowed |= bit(idx); idx++;
    for (let t = 1; t < clue[j]; t++) { filledAllowed |= bit(idx); idx++; }
    cMask |= bit(idx); idx++;
  }
  aMask |= bit(idx);
  let accept = bit(idx);
  if (clue.length > 0) accept |= bit(idx - 1);
  return { aMask, cMask, filledAllowed, accept };
}

const MAXL = 256;
const lineBuf = new Int8Array(MAXL);
const outBuf = new Int8Array(MAXL);
const F = new Array(MAXL + 1), B = new Array(MAXL + 1);

// Exact line solve: reads grid cells of line, writes forced values into outBuf[0..L).
// Returns false on contradiction.
const cacheStats = { hit: 0, miss: 0 };
const lineCache = new Map();
function clearLineCache() { lineCache.clear(); cacheStats.hit = 0; cacheStats.miss = 0; }
function solveLine(puzzle, li, grid) {
  const line = puzzle.lines[li];
  const cells = line.cells;
  const L = cells.length;
  let hash = 2166136261 >>> 0;
  for (let i = 0; i < L; i++) { const v = grid[cells[i]]; lineBuf[i] = v; hash = Math.imul(hash ^ (v + 1), 16777619); }
  const key = li * 4294967296 + (hash >>> 0);
  const ent = lineCache.get(key);
  if (ent !== undefined) {
    let same = ent.pattern.length === L;
    if (same) for (let i = 0; i < L; i++) if (ent.pattern[i] !== lineBuf[i]) { same = false; break; }
    if (same) {
      cacheStats.hit++;
      if (ent.ok) outBuf.set(ent.out);
      return ent.ok;
    }
  }
  cacheStats.miss++;
  const result = solveLineRaw(puzzle, li, grid, L);
  if (lineCache.size > 400000) lineCache.clear();
  lineCache.set(key, { pattern: lineBuf.slice(0, L), out: result ? outBuf.slice(0, L) : null, ok: result });
  return result;
}
function solveLineRaw(puzzle, li, grid, L) {
  const line = puzzle.lines[li];
  const { aMask, cMask, filledAllowed, accept } = line.masks;
  F[0] = 1n;
  for (let i = 0; i < L; i++) {
    const m = F[i], v = lineBuf[i];
    let next = 0n;
    if (v !== EMPTY) next |= (m & filledAllowed) << 1n;
    if (v !== FILLED) next |= (m & aMask) | ((m & cMask) << 1n);
    F[i + 1] = next;
    if (next === 0n) return false;
  }
  if ((F[L] & accept) === 0n) return false;
  B[L] = accept;
  for (let i = L - 1; i >= 0; i--) {
    const s = B[i + 1], v = lineBuf[i];
    let prev = 0n;
    if (v !== EMPTY) prev |= (s >> 1n) & filledAllowed;
    if (v !== FILLED) prev |= (s & aMask) | ((s >> 1n) & cMask);
    B[i] = prev;
  }
  for (let i = 0; i < L; i++) {
    const m = F[i] & B[i], bn = B[i + 1], v = lineBuf[i];
    const canF = v !== EMPTY && (((m & filledAllowed) << 1n) & bn) !== 0n;
    const canE = v !== FILLED && (((m & aMask) | ((m & cMask) << 1n)) & bn) !== 0n;
    if (!canF && !canE) return false;
    outBuf[i] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  return true;
}

const inQScratch = new Uint8Array(512);
const queueScratch = new Int32Array(8192);

// Line-solve propagation from initial dirty lines (array of line indices, or null = all).
// Mutates grid; records changed cells into `changed` array if given.
// Returns {status, work}. work counts line solves; stops when work > budget.
function lineSolve(puzzle, grid, budget, initDirty, changed) {
  const n = puzzle.nLines;
  const inQ = inQScratch; inQ.fill(0, 0, n);
  const queue = queueScratch;
  let qh = 0, qt = 0;
  const push = (li) => { if (!inQ[li]) { inQ[li] = 1; queue[qt++] = li; if (qt === queue.length) { queue.copyWithin(0, qh); qt -= qh; qh = 0; } } };
  if (initDirty === null) for (let i = 0; i < n; i++) push(i);
  else for (const li of initDirty) push(li);
  let work = 0;
  while (qh < qt) {
    const li = queue[qh++];
    inQ[li] = 0;
    const line = puzzle.lines[li];
    const cells = line.cells;
    let unknown = 0;
    for (let i = 0; i < cells.length; i++) if (grid[cells[i]] === UNKNOWN) unknown++;
    if (unknown === 0) {
      if (++work > budget) return { status: 'stuck', work };
      // cheap clue check
      const clue = line.clue;
      let ci = 0, run = 0, bad = false;
      for (let i = 0; i <= cells.length; i++) {
        if (i < cells.length && grid[cells[i]] === FILLED) run++;
        else if (run > 0) { if (clue[ci++] !== run) { bad = true; break; } run = 0; }
      }
      if (bad || ci !== clue.length) return { status: 'contradiction', work };
      continue;
    }
    if (++work > budget) return { status: 'stuck', work };
    if (!solveLine(puzzle, li, grid)) return { status: 'contradiction', work };
    for (let i = 0; i < cells.length; i++) {
      const v = outBuf[i];
      if (v !== UNKNOWN && grid[cells[i]] === UNKNOWN) {
        grid[cells[i]] = v;
        if (changed) changed.push(cells[i]);
        push(line.perp[i]);
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

function verify(puzzle, grid) {
  const { W, H, rows, cols } = puzzle;
  const clueOf = (get, len) => {
    const out = []; let run = 0;
    for (let i = 0; i < len; i++) { if (get(i) === FILLED) run++; else if (run) { out.push(run); run = 0; } }
    if (run) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(i => grid[y * W + i], W), rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(clueOf(i => grid[i * W + x], H), cols[x])) return false;
  return true;
}

// Probing. Mutates grid. opts: {initCells:Set|null, cap: max work for probing part}.
// Returns {status, work, scores, remaining:Set of unprobed unknown cells}
function probe(puzzle, grid, budget, opts = {}) {
  const { W, H } = puzzle;
  const cap = opts.cap ?? Infinity;
  const trialCap = opts.trialCap ?? Infinity;
  const maxCells = opts.maxCells ?? Infinity;
  let probedCells = 0;
  let work = 0;
  const initChanged = [];
  let r = lineSolve(puzzle, grid, budget, null, initChanged);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work, scores: null, remaining: new Set() };
  const markA = new Int32Array(grid.length);
  const markB = new Int32Array(grid.length);
  let stamp = 0;
  const scores = new Map();
  let toProbe = new Set();
  if (opts.initCells == null) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) toProbe.add(i);
  } else {
    for (const c of opts.initCells) if (grid[c] === UNKNOWN) toProbe.add(c);
    const linesDirty = new Set();
    for (const c of initChanged) { linesDirty.add((c / W) | 0); linesDirty.add(H + (c % W)); }
    for (const li of linesDirty) for (const c of puzzle.lines[li].cells) if (grid[c] === UNKNOWN) toProbe.add(c);
  }
  const remaining = new Set();
  while (toProbe.size > 0) {
    // order batch: cells in lines with fewest unknowns first
    const rowUnk = new Int32Array(H), colUnk = new Int32Array(W);
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { rowUnk[(i / W) | 0]++; colUnk[i % W]++; }
    const batch = [...toProbe].sort((a, b) =>
      Math.min(rowUnk[(a / W) | 0], colUnk[a % W]) - Math.min(rowUnk[(b / W) | 0], colUnk[b % W]));
    toProbe = new Set();
    let anyChange = false;
    for (let bi = 0; bi < batch.length; bi++) {
      const cell = batch[bi];
      if (grid[cell] !== UNKNOWN) continue;
      if (work > cap || probedCells >= maxCells) {
        for (let j = bi; j < batch.length; j++) if (grid[batch[j]] === UNKNOWN) remaining.add(batch[j]);
        for (const c of toProbe) if (grid[c] === UNKNOWN) remaining.add(c);
        return { status: 'stuck', work, scores, remaining };
      }
      const y = (cell / W) | 0, x = cell % W;
      const trials = [];
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const changed = [cell];
        const tr = lineSolve(puzzle, g, Math.min(budget - work, trialCap), [y, H + x], changed);
        work += tr.work;
        trials.push({ g, status: tr.status, changed });
        if (work > budget) return { status: 'stuck', work, scores, remaining };
      }
      probedCells++;
      const [a, b] = trials;
      if (a.status === 'solved') { grid.set(a.g); return { status: 'solved', work, scores, remaining }; }
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.g); return { status: 'solved', work, scores, remaining }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work, scores, remaining };
      scores.set(cell, [Math.min(a.changed.length, b.changed.length),
        a.changed.length, b.changed.length]);
      let changedCells = null;
      if (a.status === 'contradiction') { grid.set(b.g); changedCells = b.changed; }
      else if (b.status === 'contradiction') { grid.set(a.g); changedCells = a.changed; }
      else {
        stamp++;
        for (const c of a.changed) markA[c] = stamp;
        for (const c of b.changed) markB[c] = stamp;
        changedCells = [];
        for (const c of a.changed) {
          if (markB[c] === stamp && grid[c] === UNKNOWN && a.g[c] === b.g[c] && a.g[c] !== UNKNOWN) {
            grid[c] = a.g[c];
            changedCells.push(c);
          }
        }
        if (changedCells.length > 0) {
          const more = [];
          const dirty = new Set();
          for (const c of changedCells) { dirty.add((c / W) | 0); dirty.add(H + (c % W)); }
          r = lineSolve(puzzle, grid, budget - work, [...dirty], more);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work, scores, remaining };
          changedCells = changedCells.concat(more);
        }
      }
      if (changedCells && changedCells.length > 0) {
        anyChange = true;
        const linesDirty = new Set();
        for (const c of changedCells) { linesDirty.add((c / W) | 0); linesDirty.add(H + (c % W)); }
        for (const li of linesDirty) {
          for (const c of puzzle.lines[li].cells) if (grid[c] === UNKNOWN) toProbe.add(c);
        }
      }
    }
    if (!anyChange) break;
  }
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  return { status: unknown === 0 ? (verify(puzzle, grid) ? 'solved' : 'contradiction') : 'stuck', work, scores, remaining };
}

function search(puzzle, opts = {}) {
  const { budget = Infinity, probeCap = Infinity, valueOrder = 'more', branchMode = 'score', rng = null, nodeCap = Infinity, trialCap = Infinity, maxCells = Infinity, fullProbe = false, scoreMode = 'min', topK = 1 } = opts;
  const { W, H } = puzzle;
  let work = 0, nodes = 0, out = false;
  let solution = null;
  const visit = (grid, depth, initCells) => {
    if (out || solution) return;
    if (++nodes > nodeCap) { out = true; return; }
    const r = probe(puzzle, grid, budget - work, { initCells: fullProbe ? null : initCells, cap: probeCap, trialCap, maxCells });
    work += r.work;
    if (work > budget) { out = true; return; }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') { solution = grid; return; }
    let cell = -1, best = -1, bestInfo = null;
    if (branchMode === 'score' && r.scores) {
      const cand = [];
      for (const [c, info] of r.scores) {
        if (grid[c] !== UNKNOWN) continue;
        const s = scoreMode === 'min' ? info[0] * 100000 + info[1] + info[2]
          : scoreMode === 'sum' ? info[1] + info[2]
          : scoreMode === 'prod' ? info[1] * info[2]
          : info[0];
        cand.push([s, c, info]);
      }
      cand.sort((a, b) => b[0] - a[0]);
      if (cand.length > 0) {
        const pick = (rng && topK > 1) ? cand[Math.floor(rng() * Math.min(topK, cand.length))] : cand[0];
        cell = pick[1]; bestInfo = pick[2];
      }
    }
    if (cell < 0) {
      let bestCount = Infinity;
      for (const line of puzzle.lines) {
        let n = 0, first = -1;
        for (const c of line.cells) if (grid[c] === UNKNOWN) { n++; if (first < 0) first = c; }
        if (n > 0 && n < bestCount) { bestCount = n; cell = first; }
      }
    }
    let order = [FILLED, EMPTY];
    if (bestInfo && valueOrder === 'more') order = bestInfo[1] >= bestInfo[2] ? [FILLED, EMPTY] : [EMPTY, FILLED];
    if (bestInfo && valueOrder === 'less') order = bestInfo[1] <= bestInfo[2] ? [FILLED, EMPTY] : [EMPTY, FILLED];
    if (rng && rng() < (opts.randValue ?? 0)) order = [order[1], order[0]];
    const y = (cell / W) | 0, x = cell % W;
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const childInit = new Set(r.remaining);
      for (const c of puzzle.lines[y].cells) if (g[c] === UNKNOWN) childInit.add(c);
      for (const c of puzzle.lines[H + x].cells) if (g[c] === UNKNOWN) childInit.add(c);
      visit(g, depth + 1, childInit);
      if (out || solution) return;
    }
  };
  visit(new Int8Array(W * H), 0, null);
  return { solution, work, nodes, complete: !out };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map(id => {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const parse = s => s === '0' ? [] : s.split(' ').map(Number);
  return { id, puzzle: makePuzzle(w, h, lines.slice(1, 1 + h).map(parse), lines.slice(1 + h, 1 + h + w).map(parse)) };
});
// Smallest first; one work budget (line solves) shared across the set, unused
// budget carries over to the puzzles after it.
let remaining = 5200000;
const order = puzzles.map((p, i) => i).sort((a, b) =>
  puzzles[a].puzzle.W * puzzles[a].puzzle.H - puzzles[b].puzzle.W * puzzles[b].puzzle.H);
const answers = new Array(puzzles.length);
for (let oi = 0; oi < order.length; oi++) {
  const { id, puzzle } = puzzles[order[oi]];
  const area = puzzle.W * puzzle.H;
  const share = Math.floor(remaining / (order.length - oi));
  const cap = area < 1000 ? 250000 : area < 2500 ? 700000 : Infinity;
  const budget = Math.max(50000, Math.min(share, cap));
  clearLineCache();
  const r = search(puzzle, { budget, fullProbe: true });
  remaining -= Math.min(r.work, budget);
  const grid = r.solution ?? new Int8Array(area);
  const rows = [];
  for (let y = 0; y < puzzle.H; y++) {
    let row = '';
    for (let x = 0; x < puzzle.W; x++) row += grid[y * puzzle.W + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  answers[order[oi]] = rows.join('\n') + '\n';
}
for (let i = 0; i < puzzles.length; i++) {
  mkdirSync(join(O, puzzles[i].id), { recursive: true });
  writeFileSync(join(O, puzzles[i].id, 'solution.txt'), answers[i]);
}
