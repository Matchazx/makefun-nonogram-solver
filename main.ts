// Nonogram solver v2: exact line solving (forward/backward DP over block
// placements), selective probing, and depth-first search with balanced
// branching, line-pattern branching, and deterministic multi-strategy
// restarts. Fully assigned lines are validated the moment they complete (a
// wrongly completed line is a contradiction at once, not only at the final
// verify). Probing runs in full at the root and sparingly deeper (only when
// under 200 unknowns remain, with a small work cap); other DFS nodes
// propagate only, re-solving just the lines the last branch changed
// (incremental dirty flags). Deterministic: every budget is a count of line solves,
// never the clock, so two runs write the same bytes. One run answers all 10
// instances in /input/<id>/puzzle.txt, writing /output/<id>/solution.txt
// for each.
//
// Usage (local practice run):
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---- scratch buffers for the line solver (reused; solveLine is not reentrant) ----
let scrL = 0;
let scrK = 0;
let preE = new Int32Array(0);
let preF = new Int32Array(0);
let fwd = new Uint8Array(0);
let bwd = new Uint8Array(0);
let canE = new Uint8Array(0);
let fillMark = new Int32Array(0);

function ensureScratch(L: number, k: number): void {
  if (L > scrL || k > scrK) {
    scrL = Math.max(scrL, L);
    scrK = Math.max(scrK, k);
    preE = new Int32Array(scrL + 1);
    preF = new Int32Array(scrL + 1);
    fwd = new Uint8Array((scrK + 1) * (scrL + 1));
    bwd = new Uint8Array((scrK + 1) * (scrL + 2));
    canE = new Uint8Array(scrL);
    fillMark = new Int32Array(scrL + 1);
  }
}

/**
 * One line solved exactly: every arrangement of `clue` consistent with the known
 * cells of `line` is weighed; cells all arrangements agree on are written to `out`.
 * Returns false when no arrangement fits (contradiction).
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const W1 = L + 1;
  const W2 = L + 2;
  // The buffers are reused across calls: zero the region this call reads
  // (entries such as fwd[j][0] and bwd[j][L] are never written by the DP loops).
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
  const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) canE[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canE[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---- placement counting for branching (scratch; counts capped at 65535) ----
let cntF = new Uint32Array(0);
let cntB = new Uint32Array(0);
let cntPreE = new Int32Array(0);
let cntPreF = new Int32Array(0);
const CAPN = 65535;

function ensureCountScratch(L: number, k: number): void {
  if ((k + 1) * (L + 1) > cntF.length) {
    cntF = new Uint32Array((k + 1) * (L + 1));
    cntB = new Uint32Array((k + 1) * (L + 1));
  }
  if (L + 1 > cntPreE.length) {
    cntPreE = new Int32Array(L + 1);
    cntPreF = new Int32Array(L + 1);
  }
}

/**
 * Count the feasible placements of `clue` on `line`, capped at 65535, and (when
 * `fillOut` is given) the per-cell filled-support counts: how many placements
 * have that cell filled. Counts respect the line's known cells. Used only for
 * branching heuristics; a wrong count can only mislead the search, never
 * produce a wrong answer (both values are always tried, and solutions are
 * verified before they are written).
 */
export function countLine(line: Int8Array, clue: number[], fillOut: Uint32Array | null): number {
  const L = line.length;
  const k = clue.length;
  ensureCountScratch(L, k);
  const W = L + 1;
  for (let i = 0; i < L; i++) {
    cntPreE[i + 1] = cntPreE[i] + (line[i] === EMPTY ? 1 : 0);
    cntPreF[i + 1] = cntPreF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => cntPreE[b] - cntPreE[a] === 0;
  const noFilled = (a: number, b: number): boolean => cntPreF[b] - cntPreF[a] === 0;
  // F[j][i]: ways to place the first j blocks within the first i cells.
  for (let i = 0; i <= L; i++) cntF[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && line[i - 1] !== FILLED) v += cntF[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cntF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cntF[prev + s - 1];
      }
      cntF[base + i] = v > CAPN ? CAPN : v;
    }
  }
  const total = cntF[k * W + L]!;
  if (fillOut) {
    // B[j][i]: ways to place blocks j..k-1 within cells [i, L).
    for (let i = 0; i <= L; i++) cntB[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L; i >= 0; i--) {
        let v = 0;
        if (i < L && line[i] !== FILLED) v += cntB[base + i + 1];
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += cntB[k * W + e];
          else if (e < L && line[e] !== FILLED) v += cntB[next + e + 1];
        }
        cntB[base + i] = v > CAPN ? CAPN : v;
      }
    }
    for (let c = 0; c < L; c++) fillOut[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        let before: number;
        if (j === 0) before = cntF[s]!;
        else {
          if (s < 1 || line[s - 1] === FILLED) continue;
          before = cntF[j * W + s - 1]!;
        }
        if (before === 0) continue;
        const e = s + len;
        let after: number;
        if (j === k - 1) after = cntB[k * W + e]!;
        else {
          if (e >= L || line[e] === FILLED) continue;
          after = cntB[(j + 1) * W + e + 1]!;
        }
        if (after === 0) continue;
        const add = Math.min(CAPN, before * after);
        for (let c = s; c < e; c++) {
          const nv = fillOut[c]! + add;
          fillOut[c] = nv > CAPN ? CAPN : nv;
        }
      }
    }
  }
  return total;
}

/**
 * Enumerate the feasible complete patterns of `line` under `clue` (at most
 * `maxPat` of them). Returns null when the step cap is hit. Patterns agree
 * with the line's known cells. Only called when the placement count is small.
 */
export function enumPatterns(line: Int8Array, clue: number[], maxPat: number): Int8Array[] | null {
  const L = line.length;
  const k = clue.length;
  const pats: Int8Array[] = [];
  const cur = new Int8Array(L);
  let steps = 0;
  const MAX_STEPS = 20000;
  const rec = (j: number, i: number): boolean => {
    if (++steps > MAX_STEPS) return false;
    if (pats.length > maxPat) return true;
    if (j === k) {
      for (let t = i; t < L; t++) {
        if (line[t] === FILLED) return true;
        cur[t] = EMPTY;
      }
      pats.push(cur.slice());
      return true;
    }
    if (i < L && line[i] !== FILLED) {
      cur[i] = EMPTY;
      if (!rec(j, i + 1)) return false;
    }
    const len = clue[j]!;
    if (i + len <= L) {
      let ok = true;
      for (let t = i; t < i + len; t++) {
        if (line[t] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (ok) {
        if (j === k - 1) {
          for (let t = i + len; t < L; t++) {
            if (line[t] === FILLED) {
              ok = false;
              break;
            }
          }
        } else if (i + len >= L || line[i + len] === FILLED) ok = false;
      }
      if (ok) {
        for (let t = i; t < i + len; t++) cur[t] = FILLED;
        if (j < k - 1) cur[i + len] = EMPTY;
        if (!rec(j + 1, j === k - 1 ? i + len : i + len + 1)) return false;
      }
    }
    return true;
  };
  if (!rec(0, 0)) return null;
  return pats;
}

function lineClue(cells: Int8Array | number[]): number[] {
  const out: number[] = [];
  let n = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) n++;
    else if (n > 0) {
      out.push(n);
      n = 0;
    }
  }
  if (n > 0) out.push(n);
  return out;
}

/** True when the fully assigned cells of `cells` form exactly the runs of `clue`. */
function clueMatches(cells: Int8Array, clue: number[]): boolean {
  let j = 0;
  let n = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) n++;
    else if (n > 0) {
      if (j >= clue.length || clue[j] !== n) return false;
      j++;
      n = 0;
    }
  }
  if (n > 0) {
    if (j >= clue.length || clue[j] !== n) return false;
    j++;
  }
  return j === clue.length;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++)
    if (!same(lineClue(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]!)) return false;
  const col = new Int8Array(p.height);
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x]!;
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction';

/**
 * Line solving to a fixed point on `grid` (changed in place), from the dirty
 * lines given (all of them by default). Work counts the line solves spent; it
 * stops at `budget` with status 'stuck'.
 */
// Reused lineSolve buffers (calls are sequential, never reentrant).
let lsRowBuf = new Int8Array(0);
let lsRowOut = new Int8Array(0);
let lsColBuf = new Int8Array(0);
let lsColOut = new Int8Array(0);

function lineSolve(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  work: { n: number },
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): Status {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  if (lsRowBuf.length < W) {
    lsRowBuf = new Int8Array(W);
    lsRowOut = new Int8Array(W);
  }
  if (lsColBuf.length < H) {
    lsColBuf = new Int8Array(H);
    lsColOut = new Int8Array(H);
  }
  // Exact-length views: the scratch buffers are sized to the largest puzzle
  // seen, but solveLine/clueMatches read line.length, so a shorter puzzle
  // must never see stale cells past its own width/height.
  const rowBuf = lsRowBuf.subarray(0, W);
  const rowOut = lsRowOut.subarray(0, W);
  const colBuf = lsColBuf.subarray(0, H);
  const colOut = lsColOut.subarray(0, H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        // Fully assigned by a column solve: validate at once, or a wrongly
        // completed row would only be caught by the final verify().
        if (!clueMatches(rowBuf, p.rows[y]!)) return 'contradiction';
        continue;
      }
      if (++work.n > budget) return 'stuck';
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      let done = true;
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
        if (rowOut[x] === UNKNOWN) done = false;
      }
      // Completed by its own solve: validate at once.
      if (done && !clueMatches(rowOut, p.rows[y]!)) return 'contradiction';
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!clueMatches(colBuf, p.cols[x]!)) return 'contradiction';
        continue;
      }
      if (++work.n > budget) return 'stuck';
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 'contradiction';
      let done = true;
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
        if (colOut[y] === UNKNOWN) done = false;
      }
      if (done && !clueMatches(colOut, p.cols[x]!)) return 'contradiction';
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(
  p: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: number,
  work: { n: number },
): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.height);
  const dc = new Uint8Array(p.width);
  dr[(cell / p.width) | 0] = 1;
  dc[cell % p.width] = 1;
  const status = lineSolve(p, g, budget, work, dr, dc);
  return { grid: g, status };
}

/** Scratch dirty flags rebuilt by probe merges (lineSolve consumes them). */
let mgDr = new Uint8Array(0);
let mgDc = new Uint8Array(0);

function ensureMg(H: number, W: number): void {
  if (mgDr.length < H) mgDr = new Uint8Array(H);
  if (mgDc.length < W) mgDc = new Uint8Array(W);
}

/** Copy `src` into `grid`, marking rows/cols of changed cells dirty. Returns whether anything changed. */
function mergeGrid(p: Puzzle, grid: Int8Array, src: Int8Array): boolean {
  ensureMg(p.height, p.width);
  mgDr.fill(0);
  mgDc.fill(0);
  let changed = false;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== src[i]!) {
      grid[i] = src[i]!;
      mgDr[(i / p.width) | 0] = 1;
      mgDc[i % p.width] = 1;
      changed = true;
    }
  }
  return changed;
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell
 * tried filled and empty; a value that contradicts is ruled out (the other
 * set), the cells both trials agree on are set, until a full pass moves nothing.
 * `budget` is this call's work cap, not the global one: callers pass a small
 * cap for deeper probes so one node cannot eat the whole budget. A trial that
 * returns 'stuck' only ran out of work; it is never treated as a deduction.
 * Merged deductions are re-propagated from their own dirty lines, so nothing
 * sits unpropagated.
 */
function probe(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  work: { n: number },
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): Status {
  let r = lineSolve(p, grid, budget, work, dirtyRows, dirtyCols);
  if (r !== 'stuck' || work.n > budget) return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED, budget, work);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(p, grid, cell, EMPTY, budget, work);
      if (work.n > budget) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        changed = mergeGrid(p, grid, b.grid);
      } else if (b.status === 'contradiction') {
        changed = mergeGrid(p, grid, a.grid);
      } else {
        ensureMg(p.height, p.width);
        mgDr.fill(0);
        mgDc.fill(0);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            mgDr[(i / p.width) | 0] = 1;
            mgDc[i % p.width] = 1;
            changed = true;
          }
        }
      }
      if (changed) {
        r = lineSolve(p, grid, budget, work, mgDr, mgDc);
        if (r !== 'stuck') return r;
        moved = true;
      }
    }
  }
  return 'stuck';
}

/** One restart strategy: branch on whole line patterns or single cells, and try the majority or minority value first. */
interface Strat {
  pattern: boolean;
  minority: boolean;
}

let lineScratch = new Int8Array(0);
let fillScratch = new Uint32Array(0);

type Branch =
  | { kind: 'cell'; cell: number; first: number }
  | { kind: 'patterns'; isRow: boolean; idx: number; patterns: Int8Array[] };

/**
 * Pick the branch at a settled node. Ranks a few most-constrained lines by
 * feasible-placement count and takes the smallest; on it, either branch on a
 * whole line pattern (2-16 feasible patterns) or on the cell whose
 * filled-support fraction is closest to 1/2, trying the majority value first
 * (minority first when the strategy says so). Falls back to the old
 * tightest-line first-unknown rule if counting ever disagrees with reality.
 */
function chooseBranch(p: Puzzle, grid: Int8Array, strat: Strat): Branch | null {
  const W = p.width;
  const H = p.height;
  const need = Math.max(W, H);
  if (lineScratch.length < need) {
    lineScratch = new Int8Array(need);
    fillScratch = new Uint32Array(need);
  }
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    rowU[y] = n;
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    colU[x] = n;
  }
  const cands: { isRow: boolean; idx: number; unk: number }[] = [];
  const rowIdx = [...Array(H).keys()]
    .filter((y) => rowU[y]! > 0)
    .sort((a, b) => rowU[a]! - rowU[b]! || a - b)
    .slice(0, 4);
  const colIdx = [...Array(W).keys()]
    .filter((x) => colU[x]! > 0)
    .sort((a, b) => colU[a]! - colU[b]! || a - b)
    .slice(0, 4);
  for (const y of rowIdx) cands.push({ isRow: true, idx: y, unk: rowU[y]! });
  for (const x of colIdx) cands.push({ isRow: false, idx: x, unk: colU[x]! });
  if (cands.length === 0) return null;
  let best: { isRow: boolean; idx: number; unk: number; total: number } | null = null;
  let bestLine: Int8Array | null = null;
  for (const c of cands) {
    const L = c.isRow ? W : H;
    const clue = c.isRow ? p.rows[c.idx]! : p.cols[c.idx]!;
    if (c.isRow) lineScratch.set(grid.subarray(c.idx * W, (c.idx + 1) * W));
    else for (let y = 0; y < H; y++) lineScratch[y] = grid[y * W + c.idx]!;
    const total = countLine(lineScratch.subarray(0, L), clue, null);
    if (total === 0) continue; // counting says infeasible; never prune on it
    if (!best || total < best.total || (total === best.total && c.unk < best.unk)) {
      best = { ...c, total };
      bestLine = lineScratch.slice(0, L);
    }
  }
  if (!best || !bestLine) {
    let cell = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      if (rowU[y]! > 0 && rowU[y]! < bestCount) {
        bestCount = rowU[y]!;
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] === UNKNOWN) {
            cell = y * W + x;
            break;
          }
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (colU[x]! > 0 && colU[x]! < bestCount) {
        bestCount = colU[x]!;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] === UNKNOWN) {
            cell = y * W + x;
            break;
          }
        }
      }
    }
    return cell < 0 ? null : { kind: 'cell', cell, first: FILLED };
  }
  const L = best.isRow ? W : H;
  const clue = best.isRow ? p.rows[best.idx]! : p.cols[best.idx]!;
  if (strat.pattern && best.total >= 2 && best.total <= 16) {
    const pats = enumPatterns(bestLine, clue, 16);
    if (pats && pats.length >= 2 && pats.length <= 16) {
      return { kind: 'patterns', isRow: best.isRow, idx: best.idx, patterns: pats };
    }
  }
  const total = countLine(bestLine, clue, fillScratch);
  let cell = -1;
  let bestI = -1;
  let bestScore = Infinity;
  const mid = (L - 1) / 2;
  for (let i = 0; i < L; i++) {
    if (bestLine[i] !== UNKNOWN) continue;
    const f = fillScratch[i]! / Math.max(1, total);
    const score = Math.abs(f - 0.5) + (Math.abs(i - mid) / Math.max(1, L)) * 0.05;
    if (score < bestScore) {
      bestScore = score;
      bestI = i;
      cell = best.isRow ? best.idx * W + i : i * W + best.idx;
    }
  }
  if (cell < 0 || bestI < 0) return null;
  const filledFirst = total > 0 && fillScratch[bestI]! * 2 >= total;
  const first = strat.minority ? (filledFirst ? EMPTY : FILLED) : filledFirst ? FILLED : EMPTY;
  return { kind: 'cell', cell, first };
}

interface SearchResult {
  solution: Int8Array | null;
  work: number;
  complete: boolean;
}

/** Probe a DFS node whenever fewer unknowns remain than this. */
const PROBE_SMALL = 200;
/** Max extra line solves a deeper probe may spend (the root probe gets more). */
const PROBE_CAP = 500;
/** Root probe cap = budget / ROOT_FRACTION (at least 5000 line solves). */
const ROOT_FRACTION = 1;

interface DfsState {
  hit: boolean;
}

/** Debug counters (NG_DEBUG=1 prints them to stderr): nodes, pattern branches, cell branches, max depth. */
let dbgNodes = 0;
let dbgPat = 0;
let dbgCell = 0;
let dbgMaxDepth = 0;
const NG_DEBUG = process.env.NG_DEBUG === '1';

/**
 * Settle one DFS node: propagate from the dirty lines only (a branch changes
 * one cell or one line, so most lines need no re-solving), or run a capped
 * probe near the leaves, where few unknowns remain. `dirtyRows/dirtyCols`
 * name the lines changed since the parent settled; null means all lines.
 */
function settle(
  p: Puzzle,
  grid: Int8Array,
  depth: number,
  limit: number,
  work: { n: number },
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): Status {
  let unknowns = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
  if (unknowns < PROBE_SMALL) {
    const cap = Math.min(limit, work.n + PROBE_CAP);
    return probe(p, grid, cap, work, dirtyRows, dirtyCols);
  }
  return lineSolve(p, grid, limit, work, dirtyRows, dirtyCols);
}

/** Scratch dirty flags for the child of a branch (consumed by its settle). */
let dfsDr = new Uint8Array(0);
let dfsDc = new Uint8Array(0);

function ensureDfs(H: number, W: number): void {
  if (dfsDr.length < H) dfsDr = new Uint8Array(H);
  if (dfsDc.length < W) dfsDc = new Uint8Array(W);
}

/** Depth-first search under one strategy. Returns a solved grid or null. */
function dfs(
  p: Puzzle,
  grid: Int8Array,
  depth: number,
  limit: number,
  work: { n: number },
  strat: Strat,
  st: DfsState,
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): Int8Array | null {
  if (NG_DEBUG) {
    dbgNodes++;
    if (depth > dbgMaxDepth) dbgMaxDepth = depth;
  }
  if (work.n >= limit) {
    st.hit = true;
    return null;
  }
  const status = settle(p, grid, depth, limit, work, dirtyRows, dirtyCols);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid.slice();
  if (work.n >= limit) {
    st.hit = true;
    return null;
  }
  const br = chooseBranch(p, grid, strat);
  if (!br) return null;
  if (NG_DEBUG) {
    if (br.kind === 'patterns') dbgPat++;
    else dbgCell++;
  }
  if (br.kind === 'cell') {
    const other = br.first === FILLED ? EMPTY : FILLED;
    const y = (br.cell / p.width) | 0;
    const x = br.cell % p.width;
    for (const v of [br.first, other]) {
      const g = grid.slice();
      g[br.cell] = v;
      ensureDfs(p.height, p.width);
      dfsDr.fill(0);
      dfsDc.fill(0);
      dfsDr[y] = 1;
      dfsDc[x] = 1;
      const sol = dfs(p, g, depth + 1, limit, work, strat, st, dfsDr, dfsDc);
      if (sol) return sol;
      if (st.hit) return null;
    }
    return null;
  }
  for (const pat of br.patterns) {
    const g = grid.slice();
    ensureDfs(p.height, p.width);
    dfsDr.fill(0);
    dfsDc.fill(0);
    if (br.isRow) {
      dfsDr[br.idx] = 1;
      for (let x = 0; x < p.width; x++) {
        if (g[br.idx * p.width + x] !== pat[x]) {
          g[br.idx * p.width + x] = pat[x]!;
          dfsDc[x] = 1;
        }
      }
    } else {
      dfsDc[br.idx] = 1;
      for (let y = 0; y < p.height; y++) {
        if (g[y * p.width + br.idx] !== pat[y]) {
          g[y * p.width + br.idx] = pat[y]!;
          dfsDr[y] = 1;
        }
      }
    }
    const sol = dfs(p, g, depth + 1, limit, work, strat, st, dfsDr, dfsDc);
    if (sol) return sol;
    if (st.hit) return null;
  }
  return null;
}

/**
 * Search one puzzle under a total line-solve budget. The root is settled once
 * (line solving + full probing, capped), then deterministic restart strategies
 * share the remaining budget equally: balanced cell majority/minority first,
 * and line-pattern branching majority/minority first. Big puzzles get all
 * four; small ones get the first only. Each restart starts from the same root
 * deductions.
 */
function search(p: Puzzle, budget: number): SearchResult {
  const work = { n: 0 };
  const big = Math.max(p.width, p.height) > 50;
  const root = new Int8Array(p.width * p.height);
  const rootCap = Math.max(5000, (budget / ROOT_FRACTION) | 0);
  const rs = probe(p, root, Math.min(budget, rootCap), work);
  if (NG_DEBUG) console.error('root', 'status=' + rs, 'work=' + work.n);
  if (rs === 'solved') return { solution: root, work: work.n, complete: true };
  if (rs === 'contradiction') return { solution: null, work: work.n, complete: true };
  const strats: Strat[] = big
    ? [
        { pattern: false, minority: false },
        { pattern: false, minority: true },
        { pattern: true, minority: false },
        { pattern: true, minority: true },
      ]
    : [{ pattern: false, minority: false }];
  const st: DfsState = { hit: false };
  const nStrat = strats.length;
  let exhausted = false;
  for (let si = 0; si < nStrat; si++) {
    if (work.n >= budget) break;
    const strat = strats[si]!;
    const slice = ((budget - work.n) / (nStrat - si)) | 0;
    const limit = work.n + Math.max(0, slice);
    st.hit = false;
    dbgNodes = 0;
    dbgPat = 0;
    dbgCell = 0;
    dbgMaxDepth = 0;
    const sol = dfs(p, root.slice(), 1, limit, work, strat, st);
    if (NG_DEBUG) {
      console.error('strat', si, 'work=' + work.n, 'limit=' + limit, 'hit=' + st.hit, 'nodes=' + dbgNodes, 'pat=' + dbgPat, 'cell=' + dbgCell, 'maxdepth=' + dbgMaxDepth);
    }
    if (sol) return { solution: sol, work: work.n, complete: true };
    if (!st.hit) {
      exhausted = true;
      break;
    }
  }
  return { solution: null, work: work.n, complete: exhausted };
}

/** Per-puzzle line-solve budget by size: the hard puzzles get the most. */
function budgetFor(p: Puzzle): number {
  const m = Math.max(p.width, p.height);
  if (m <= 30) return 50000;
  if (m <= 50) return 100000;
  return 200000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { solution, work } = search(puzzle, budgetFor(puzzle));
  // A solved grid is verified before it is written; otherwise the partial
  // grid (unknown cells empty) is written: valid format, worth 0 points.
  const grid =
    solution && verify(puzzle, solution) ? solution : (() => {
      const g = new Int8Array(puzzle.width * puzzle.height);
      if (solution) g.set(solution);
      return g;
    })();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  if (process.env.MAKEFUN_VERBOSE) console.error(id, 'solved=' + (solution !== null), 'work=' + work);
}
