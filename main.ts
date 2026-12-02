// Nonogram solver v6: full CDCL/SAT encoding.
// Each cell is one Boolean variable. Each row/column clue is encoded with a
// unary block-start encoding: for block j, U[j][t] means "block j starts at
// or before t" (monotone thresholds, so no quadratic at-most-one clauses),
// F[j][p] means "block j covers cell p", and each cell is filled iff some
// block covers it. Every propagated literal then has a small, precise reason
// (a few U/F literals), which is exactly what 1-UIP clause learning needs —
// the thing all previous versions lacked (their line-solver reasons were
// whole lines, so learned clauses stayed 17+ literals and never fired).
// On top of the CNF runs a real CDCL solver: watched literals, VSIDS,
// 1-UIP learning, restarts, phase saving. Deterministic: every budget is a
// count (conflicts), never the clock, so two runs write the same bytes.
// One run answers all 10 instances in /input/<id>/puzzle.txt, writing
// /output/<id>/solution.txt for each.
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

// ---- literals: lit = (var << 1) | neg; neg(l) = l ^ 1. TRUE/FALSE sentinels ----
const LIT_TRUE = -1;
const LIT_FALSE = -2;
const pos = (v: number): number => v << 1;
const neg = (v: number): number => (v << 1) | 1;

interface Cnf {
  nVars: number;
  clauses: Int32Array[];
  nBase: number;
}

/**
 * Encode one puzzle as CNF. Cell vars are 0..W*H-1 (row-major). Aux vars
 * follow. Returns the clause list (Int32Arrays of literals).
 */
function buildCnf(p: Puzzle): Cnf {
  const W = p.width;
  const H = p.height;
  const cellVar = (r: number, c: number): number => r * W + c;
  let nVars = W * H;
  const raw: number[][] = [];
  let unsat = false;

  function add(lits: number[]): void {
    const out: number[] = [];
    for (const l of lits) {
      if (l === LIT_TRUE) return; // clause satisfied
      if (l === LIT_FALSE) continue;
      out.push(l);
    }
    if (out.length === 0) {
      unsat = true;
      return;
    }
    raw.push(out);
  }

  function encodeLine(cells: number[], clue: number[]): void {
    const L = cells.length;
    const k = clue.length;
    if (k === 0) {
      for (const cv of cells) add([neg(cv)]);
      return;
    }
    const lo: number[] = new Array(k);
    const hi: number[] = new Array(k);
    let pre = 0;
    for (let j = 0; j < k; j++) {
      lo[j] = pre;
      pre += clue[j]! + 1;
    }
    let suf = 0;
    for (let j = k - 1; j >= 0; j--) {
      hi[j] = L - suf - clue[j]!;
      suf += clue[j]! + 1;
    }
    // U[j][t] for t in [lo[j], hi[j]-1]: var meaning start_j <= t.
    const U: number[][] = [];
    for (let j = 0; j < k; j++) {
      const row: number[] = [];
      for (let t = lo[j]!; t < hi[j]!; t++) row.push(nVars++);
      U.push(row);
    }
    const uLit = (j: number, t: number): number => {
      if (t < lo[j]!) return LIT_FALSE;
      if (t >= hi[j]!) return LIT_TRUE;
      return pos(U[j]![t - lo[j]!]);
    };
    // Monotonicity: U[j][t] -> U[j][t+1].
    for (let j = 0; j < k; j++)
      for (let t = lo[j]!; t < hi[j]! - 1; t++)
        add([neg(U[j]![t - lo[j]!]), pos(U[j]![t + 1 - lo[j]!])]);
    // Ordering: start_{j+1} >= start_j + b_j + 1.
    for (let j = 0; j < k - 1; j++)
      for (let t = lo[j + 1]!; t < hi[j + 1]!; t++)
        add([neg(U[j + 1]![t - lo[j + 1]!]), uLit(j, t - clue[j]! - 1)]);
    // F[j][p] for p in [lo[j], hi[j]+b_j-1]: block j covers cell p.
    // F <-> U[j][p] AND NOT U[j][p-b_j].
    const F: number[][] = [];
    for (let j = 0; j < k; j++) {
      const row: number[] = [];
      for (let pp = lo[j]!; pp < hi[j]! + clue[j]!; pp++) row.push(nVars++);
      F.push(row);
    }
    for (let j = 0; j < k; j++) {
      for (let pp = lo[j]!; pp < hi[j]! + clue[j]!; pp++) {
        const f = F[j]![pp - lo[j]!];
        const a = uLit(j, pp);
        const b = uLit(j, pp - clue[j]!);
        add([neg(f), a]);
        add([neg(f), b ^ 1]);
        add([pos(f), a ^ 1, b]);
      }
    }
    // Cell p is filled iff some block covers it.
    for (let pp = 0; pp < L; pp++) {
      const covering: number[] = [];
      for (let j = 0; j < k; j++) {
        if (pp >= lo[j]! && pp < hi[j]! + clue[j]!) {
          const f = F[j]![pp - lo[j]!];
          covering.push(f);
          add([neg(f), pos(cells[pp]!)]);
        }
      }
      const long: number[] = [neg(cells[pp]!)];
      for (const f of covering) long.push(pos(f));
      add(long);
    }
  }

  for (let y = 0; y < H; y++) {
    const cells: number[] = [];
    for (let x = 0; x < W; x++) cells.push(cellVar(y, x));
    encodeLine(cells, p.rows[y]!);
  }
  for (let x = 0; x < W; x++) {
    const cells: number[] = [];
    for (let y = 0; y < H; y++) cells.push(cellVar(y, x));
    encodeLine(cells, p.cols[x]!);
  }
  const clauses = raw.map((a) => Int32Array.from(a));
  if (unsat) clauses.push(new Int32Array(0));
  return { nVars, clauses, nBase: clauses.length };
}

// ---- CDCL solver (MiniSat-style, deterministic) ----
class Cdcl {
  nVars: number;
  cls: Int32Array[] = [];
  clsLearnt: boolean[] = [];
  clsAct: number[] = [];
  clsAlive: boolean[] = [];
  watches: number[][] = [];
  binByFalse: number[][] = [];
  assign: Int8Array;
  level: Int32Array;
  reason: Int32Array;
  trail: number[] = [];
  trailLim: number[] = [];
  qhead = 0;
  activity: Float64Array;
  varInc = 1;
  phase: Int8Array;
  // Max-heap of [activity, var], lazy (stale entries discarded on pop).
  heapAct: number[] = [];
  heapVar: number[] = [];
  seen: Uint8Array;
  seenList: number[] = [];
  conflicts = 0;
  decisions = 0;
  propagations = 0;
  learntTotal = 0;
  learntSmall = 0; // learned clauses of size <= 8
  learntHits = 0; // learned clauses that propagated or took part in a conflict
  conflictBudget: number;
  restartCount = 0;
  nextRestart = 100;
  reduceAt = 2000;

  constructor(nVars: number, clauses: Int32Array[], conflictBudget: number, cellVars: number) {
    this.nVars = nVars;
    this.conflictBudget = conflictBudget;
    this.assign = new Int8Array(nVars);
    this.level = new Int32Array(nVars);
    this.reason = new Int32Array(nVars).fill(-1);
    this.activity = new Float64Array(nVars);
    this.phase = new Int8Array(nVars);
    this.seen = new Uint8Array(nVars);
    for (let v = 0; v < nVars; v++) {
      this.watches.push([]);
      this.watches.push([]);
      this.binByFalse.push([]);
      this.binByFalse.push([]);
    }
    for (let v = 0; v < nVars; v++) {
      if (v < cellVars) {
        this.activity[v] = 1;
        this.phase[v] = 1; // cells: try filled first (matches v2 branching)
      }
      this.heapPush(this.activity[v], v);
    }
    for (let i = 0; i < clauses.length; i++) this.addClause(clauses[i]!, false);
  }

  addClause(c: Int32Array, learnt: boolean): number {
    const id = this.cls.length;
    this.cls.push(c);
    this.clsLearnt.push(learnt);
    this.clsAct.push(0);
    this.clsAlive.push(true);
    if (learnt) this.learntTotal++;
    if (c.length === 0) return id;
    if (c.length === 1) {
      // Unit clause: not watched; the caller enqueues it directly.
      return id;
    }
    if (c.length === 2) {
      // Binary fast path: implied directly, no watch swapping/scanning.
      // Clause stays in cls[] so conflict analysis can read it as a reason.
      // (Binary clauses are never removed by reduceDb, so no liveness
      // check is needed on this path.)
      this.binByFalse[c[0]!]!.push(c[1]!, id);
      this.binByFalse[c[1]!]!.push(c[0]!, id);
      return id;
    }
    this.watches[c[0]!]!.push(id);
    this.watches[c[1]!]!.push(id);
    return id;
  }

  litVal(l: number): number {
    const a = this.assign[l >> 1];
    if (a === 0) return 0;
    return a === ((l & 1) ? -1 : 1) ? 1 : -1;
  }

  decisionLevel(): number {
    return this.trailLim.length;
  }

  enqueue(l: number, reason: number): boolean {
    const v = l >> 1;
    const val = (l & 1) ? -1 : 1;
    if (this.assign[v] === 0) {
      this.assign[v] = val;
      this.level[v] = this.decisionLevel();
      this.reason[v] = reason;
      this.trail.push(l);
      return true;
    }
    return this.assign[v] === val;
  }

  // ---- VSIDS heap (max-heap, lazy staleness) ----
  heapPush(act: number, v: number): void {
    let i = this.heapAct.length;
    this.heapAct.push(act);
    this.heapVar.push(v);
    while (i > 0) {
      const par = (i - 1) >> 1;
      if (this.heapAct[par]! >= this.heapAct[i]!) break;
      const ta = this.heapAct[par]!;
      const tv = this.heapVar[par]!;
      this.heapAct[par] = this.heapAct[i]!;
      this.heapVar[par] = this.heapVar[i]!;
      this.heapAct[i] = ta;
      this.heapVar[i] = tv;
      i = par;
    }
  }

  heapPop(): number {
    const n = this.heapAct.length;
    if (n === 0) return -1;
    const topVar = this.heapVar[0]!;
    const lastAct = this.heapAct.pop()!;
    const lastVar = this.heapVar.pop()!;
    if (n > 1) {
      this.heapAct[0] = lastAct;
      this.heapVar[0] = lastVar;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < this.heapAct.length && this.heapAct[l]! > this.heapAct[m]!) m = l;
        if (r < this.heapAct.length && this.heapAct[r]! > this.heapAct[m]!) m = r;
        if (m === i) break;
        const ta = this.heapAct[m]!;
        const tv = this.heapVar[m]!;
        this.heapAct[m] = this.heapAct[i]!;
        this.heapVar[m] = this.heapVar[i]!;
        this.heapAct[i] = ta;
        this.heapVar[i] = tv;
        i = m;
      }
    }
    return topVar;
  }

  bumpActivity(v: number): void {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    this.heapPush(this.activity[v], v);
  }

  pickVar(): number {
    for (;;) {
      if (this.heapAct.length === 0) {
        // Rebuild: heap drained (all entries stale/consumed).
        for (let v = 0; v < this.nVars; v++)
          if (this.assign[v] === 0) this.heapPush(this.activity[v], v);
        if (this.heapAct.length === 0) return -1;
      }
      const act = this.heapAct[0]!;
      const v = this.heapPop();
      if (v < 0) continue;
      if (this.assign[v] !== 0) continue;
      if (this.activity[v] !== act) continue; // stale entry
      return v;
    }
  }

  // ---- unit propagation (2-watched literals). Returns conflicting clause id or -1. ----
  // Hot loop: litVal is inlined and array refs are cached in locals.
  propagate(): number {
    const assign = this.assign;
    const watches = this.watches;
    const cls = this.cls;
    const clsAlive = this.clsAlive;
    const clsLearnt = this.clsLearnt;
    const level = this.level;
    const reason = this.reason;
    const trail = this.trail;
    const trailLim = this.trailLim;
    let qhead = this.qhead;
    let props = 0;
    while (qhead < trail.length) {
      const p = trail[qhead++]!;
      const falseLit = p ^ 1;
      // Binary fast path: 83% of clauses are binary. Each entry is
      // (otherLit, clauseId); the other literal is implied directly.
      const bl = this.binByFalse[falseLit]!;
      for (let k = 0; k < bl.length; k += 2) {
        const other = bl[k]!;
        const oa = assign[other >> 1]!;
        if (oa === 0) {
          props++;
          // Keep MiniSat's invariant: the propagated literal is cl[0], so
          // analyze() (which skips cl[0] for reason clauses) processes the
          // falsified literal instead of re-adding the propagated one.
          const cid = bl[k + 1]!;
          const cl = cls[cid]!;
          if (cl[0] !== other) {
            cl[0] = other;
            cl[1] = falseLit;
          }
          const ov = other >> 1;
          assign[ov] = other & 1 ? -1 : 1;
          level[ov] = trailLim.length;
          reason[ov] = cid;
          trail.push(other);
        } else if (oa !== (other & 1 ? -1 : 1)) {
          // Conflict on a binary clause. The general watch list for this
          // falseLit has not been touched yet in this round, so no
          // compaction is needed before returning.
          this.qhead = qhead;
          this.propagations += props;
          return bl[k + 1]!;
        }
      }
      const ws = watches[falseLit]!;
      let i = 0;
      let j = 0;
      while (i < ws.length) {
        const c = ws[i]!;
        const cl = cls[c]!;
        if (!clsAlive[c]) {
          i++;
          continue;
        }
        // Ensure the falsified literal sits at index 1.
        if (cl[0] === falseLit) {
          cl[0] = cl[1]!;
          cl[1] = falseLit;
        }
        const first = cl[0]!;
        // litVal(first): assign[v] 0=unassigned, 1=true, -1=false;
        // literal l is true iff assign == (l odd ? -1 : 1).
        const fa = assign[first >> 1]!;
        if (fa !== 0 && fa === (first & 1 ? -1 : 1)) {
          ws[j++] = c;
          i++;
          continue;
        }
        // Look for a replacement literal to watch.
        let found = -1;
        for (let k = 2; k < cl.length; k++) {
          const lk = cl[k]!;
          const a = assign[lk >> 1]!;
          // non-false iff unassigned or true
          if (a === 0 || a === (lk & 1 ? -1 : 1)) {
            found = k;
            break;
          }
        }
        if (found >= 0) {
          cl[1] = cl[found]!;
          cl[found] = falseLit;
          watches[cl[1]!]!.push(c);
          i++;
        } else {
          ws[j++] = c;
          if (fa !== 0 && fa !== (first & 1 ? -1 : 1)) {
            // Conflict: copy the remaining watches and truncate BEFORE
            // returning, or clauses whose watch moved earlier in this scan
            // stay behind as stale entries in this list (MiniSat does the
            // same copy+shrink on conflict). Without this, a stale entry is
            // later visited with a falseLit that is no longer watched and
            // wrongly propagates, producing invalid learnt clauses.
            i++;
            while (i < ws.length) ws[j++] = ws[i++]!;
            ws.length = j;
            this.qhead = qhead;
            this.propagations += props;
            return c;
          }
          props++;
          if (clsLearnt[c]) this.learntHits++;
          // Inline enqueue(first, c): reaching here means first is
          // unassigned (true case continued above, false case conflicted).
          const fv = first >> 1;
          assign[fv] = first & 1 ? -1 : 1;
          level[fv] = trailLim.length;
          reason[fv] = c;
          trail.push(first);
          i++;
        }
      }
      ws.length = j;
    }
    this.qhead = qhead;
    this.propagations += props;
    return -1;
  }

  cancelUntil(level: number): void {
    while (this.decisionLevel() > level) {
      const lim = this.trailLim.pop()!;
      for (let i = this.trail.length - 1; i >= lim; i--) {
        const v = this.trail[i]! >> 1;
        const wasDecision = this.reason[v] === -1;
        this.assign[v] = 0;
        this.phase[v] = (this.trail[i]! & 1) ? 0 : 1;
        this.reason[v] = -1;
        // Re-insert decision vars into the heap so they stay decidable.
        if (wasDecision) this.heapPush(this.activity[v], v);
      }
      this.trail.length = lim;
      this.qhead = Math.min(this.qhead, lim);
    }
  }

  // ---- 1-UIP conflict analysis. Returns the backjump level, or -1 if UNSAT. ----
  analyze(confl: number): number {
    const learnt: number[] = [0];
    let index = this.trail.length - 1;
    let pathC = 0;
    let p = -1;
    let c = confl;
    for (;;) {
      const cl = this.cls[c]!;
      if (this.clsLearnt[c]) {
        this.clsAct[c] = (this.clsAct[c] || 0) + 1;
        this.learntHits++;
      }
      for (let j = p === -1 ? 0 : 1; j < cl.length; j++) {
        const q = cl[j]!;
        const v = q >> 1;
        if (this.seen[v] === 0 && this.level[v] > 0) {
          this.bumpActivity(v);
          this.seen[v] = 1;
          this.seenList.push(v);
          if (this.level[v] >= this.decisionLevel()) pathC++;
          else learnt.push(q);
        }
      }
      // Select the most recent seen literal on the trail.
      while (this.seen[this.trail[index]! >> 1] === 0) index--;
      p = this.trail[index]!;
      index--;
      const pv = p >> 1;
      const reason = this.reason[pv];
      this.seen[pv] = 0;
      pathC--;
      if (pathC <= 0) break;
      // The decision literal is the earliest at this level, so the reverse
      // trail walk only reaches it when it is the last current-level literal
      // left (pathC == 1 -> 0 above). Unreachable with pathC > 0 in a
      // correct run; kept as a safety net so a decision literal is the UIP.
      if (reason === -1) break;
      c = reason;
    }
    learnt[0] = p ^ 1;
    // Clear seen flags.
    for (const v of this.seenList) this.seen[v] = 0;
    this.seenList.length = 0;
    // Backjump level = max level among learnt[1..].
    let bt = 0;
    for (let i = 1; i < learnt.length; i++) {
      const lv = this.level[learnt[i]! >> 1];
      if (lv > bt) bt = lv;
    }
    // Order learnt[1] as the max-level literal (so it gets watched).
    if (learnt.length > 2) {
      let mi = 1;
      for (let i = 2; i < learnt.length; i++)
        if (this.level[learnt[i]! >> 1] > this.level[learnt[mi]! >> 1]) mi = i;
      const tmp = learnt[1]!;
      learnt[1] = learnt[mi]!;
      learnt[mi] = tmp;
    }
    const learntArr = Int32Array.from(learnt);
    if (learntArr.length <= 8) this.learntSmall++;
    const id = this.addClause(learntArr, true);
    this.cancelUntil(bt);
    this.enqueue(learnt[0]!, id);
    return bt;
  }

  luby(i: number): number {
    // Standard Luby sequence.
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(i - (1 << (k - 1)) + 1);
  }

  reduceDb(): void {
    // Only called at decision level 0, so no learned clause with length > 2
    // is a reason for a currently assigned var. Remove the lower-activity
    // half of the learned clauses (keep binary/unit clauses).
    const cand: number[] = [];
    for (let i = 0; i < this.cls.length; i++) {
      if (this.clsLearnt[i] && this.clsAlive[i] && this.cls[i]!.length > 2) cand.push(i);
    }
    cand.sort((a, b) => (this.clsAct[a] || 0) - (this.clsAct[b] || 0));
    const remove = Math.floor(cand.length / 2);
    for (let i = 0; i < remove; i++) {
      this.clsAlive[cand[i]!] = false;
      this.learntTotal--;
    }
  }

  solve(): string {
    // Enqueue unit clauses.
    for (let i = 0; i < this.cls.length; i++) {
      const cl = this.cls[i]!;
      if (cl.length === 0) return 'unsat';
      if (cl.length === 1 && !this.enqueue(cl[0]!, i)) return 'unsat';
    }
    if (this.propagate() !== -1) return 'unsat';
    for (;;) {
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++;
        if (this.decisionLevel() === 0) return 'unsat';
        if (this.conflicts > this.conflictBudget) return 'unknown';
        this.varInc /= 0.95;
        this.analyze(confl);
        if (this.conflicts >= this.reduceAt) {
          this.reduceAt = this.conflicts + 2000;
          // reduceDB only at level 0; force a restart to get there.
          this.cancelUntil(0);
          this.reduceDb();
          this.restartCount++;
          this.nextRestart = this.conflicts + this.luby(this.restartCount) * 100;
        } else if (this.conflicts >= this.nextRestart) {
          this.cancelUntil(0);
          this.restartCount++;
          this.nextRestart = this.conflicts + this.luby(this.restartCount) * 100;
        }
      } else {
        if (this.trail.length === this.nVars) return 'sat';
        const v = this.pickVar();
        if (v < 0) return 'sat';
        this.decisions++;
        this.trailLim.push(this.trail.length);
        this.enqueue(this.phase[v] === 1 ? pos(v) : neg(v), -1);
      }
    }
  }
}

// ---- driver ----
interface SatStats {
  solved: boolean;
  vars: number;
  clauses: number;
  conflicts: number;
  decisions: number;
  propagations: number;
  learntSmall: number;
  learntHits: number;
  learntTotal: number;
}

function conflictBudgetFor(p: Puzzle): number {
  const env = process.env.SAT_CONFLICTS;
  if (env) return parseInt(env, 10);
  const m = Math.max(p.width, p.height);
  if (m <= 30) return 20000;
  if (m <= 50) return 50000;
  return 200000;
}

function solvePuzzle(p: Puzzle, budget?: number): { grid: Int8Array | null; stats: SatStats } {
  const cnf = buildCnf(p);
  const solver = new Cdcl(cnf.nVars, cnf.clauses, budget ?? conflictBudgetFor(p), p.width * p.height);
  const t0 = Date.now();
  const res = solver.solve();
  const stats: SatStats = {
    solved: res === 'sat',
    vars: cnf.nVars,
    clauses: cnf.nBase,
    conflicts: solver.conflicts,
    decisions: solver.decisions,
    propagations: solver.propagations,
    learntSmall: solver.learntSmall,
    learntHits: solver.learntHits,
    learntTotal: solver.learntTotal,
  };
  if (process.env.MAKEFUN_VERBOSE) {
    console.error(
      `sat ${p.width}x${p.height} vars=${stats.vars} clauses=${stats.clauses} ` +
        `res=${res} conflicts=${stats.conflicts} decisions=${stats.decisions} ` +
        `props=${stats.propagations} learntSmall=${stats.learntSmall} ` +
        `learntHits=${stats.learntHits} learntTotal=${stats.learntTotal} ms=${Date.now() - t0}`,
    );
  }
  if (res !== 'sat') return { grid: null, stats };
  const grid = new Int8Array(p.width * p.height);
  for (let i = 0; i < grid.length; i++) grid[i] = solver.assign[i] === 1 ? FILLED : EMPTY;
  if (!verify(p, grid)) return { grid: null, stats };
  return { grid, stats };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Big-puzzle budget scheme (all counts, never the clock — deterministic).
// Small/medium puzzles are cheap and always solved first. The big puzzles
// (max dim > 50) are the time sink: only ~1 of 4 is solvable within a
// realistic budget, and a full budget on each would blow the 60s limit.
// So: probe each big puzzle cheaply (PROBE_BUDGET conflicts), order them by
// decisions/conflict ascending (the most constrained puzzle reaches
// conflicts with the fewest decisions — on the practice set the solvable
// i009 is clearly lowest: 2.05 vs 2.99-3.64 at 2k conflicts), then spend
// the real budget on the most promising one first and stop after the first
// big solve (one extra big puzzle = +100,000; the rest are unsolved
// anyway, so there is nothing to gain by burning budget on them).
const PROBE_BUDGET = 1000;
const BIG_BUDGET = 65000;
const BIG_PHASE_CAP = 75000; // probe + real solves, total conflicts

const ids = readdirSync(I).sort();
const puzzles = new Map<string, Puzzle>();
for (const id of ids) puzzles.set(id, readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const isBig = (id: string): boolean => {
  const p = puzzles.get(id)!;
  return Math.max(p.width, p.height) > 50;
};
const small = ids.filter((id) => !isBig(id));
const big = ids.filter((id) => isBig(id));

const results = new Map<string, Int8Array | null>();
for (const id of small) {
  const { grid } = solvePuzzle(puzzles.get(id)!);
  results.set(id, grid);
}

let bigSpent = 0;
if (big.length > 0) {
  // Probe: cheap ordering signal.
  const scored: { id: string; dpc: number }[] = [];
  for (const id of big) {
    const p = puzzles.get(id)!;
    const cnf = buildCnf(p);
    const solver = new Cdcl(cnf.nVars, cnf.clauses, PROBE_BUDGET, p.width * p.height);
    solver.solve();
    bigSpent += solver.conflicts;
    const dpc = solver.decisions / Math.max(1, solver.conflicts);
    scored.push({ id, dpc });
    if (process.env.MAKEFUN_VERBOSE)
      console.error(`probe ${id} dpc=${dpc.toFixed(3)} conf=${solver.conflicts} dec=${solver.decisions}`);
  }
  scored.sort((a, b) => a.dpc - b.dpc || (a.id < b.id ? -1 : 1));
  if (process.env.MAKEFUN_VERBOSE)
    console.error('big order: ' + scored.map((x) => `${x.id}(${x.dpc.toFixed(2)})`).join(' '));
  // Real solves in probe order; stop after the first big solve.
  for (const { id } of scored) {
    if (bigSpent >= BIG_PHASE_CAP) break;
    const budget = Math.min(BIG_BUDGET, BIG_PHASE_CAP - bigSpent);
    const { grid, stats } = solvePuzzle(puzzles.get(id)!, budget);
    bigSpent += stats.conflicts;
    results.set(id, grid);
    if (grid !== null) break;
  }
  for (const id of big) if (!results.has(id)) results.set(id, null);
}

for (const id of ids) {
  const p = puzzles.get(id)!;
  const grid = results.get(id) ?? null;
  const out = grid ?? new Int8Array(p.width * p.height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, out));
  if (process.env.MAKEFUN_VERBOSE) console.error(id, 'solved=' + (grid !== null));
}
