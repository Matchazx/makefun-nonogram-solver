// Nonogram solver v6.1 (sat14-fix): sat13 + memory/time guards.
// WHY: sat13 (800,000 practice) was REJECTED by the server: run_completes
// failed, exit code 134 (SIGABRT = V8 heap OOM). Reproduced locally:
// practice set, 1 CPU, --max-old-space-size=384 -> SIGABRT at 23.9 s.
// Measured: one 61x66 puzzle's CNF+Cdcl alone peaks ~248 MB RSS
// (71,288 vars, 201,659 clauses); the driver held FOUR big-probe solvers
// at once, so the full run peaked at 931 MB RSS and took 77.8 s on 1 CPU
// (grader: 512 MB, 60 s, 1 CPU) -- over BOTH limits.
// FIX: (1) AT MOST ONE big CNF is alive at any time. The first attempt
// kept only the max-dpc probe solver -- still fatal: Node's default heap
// limit in a 512 MB container is 259 MB (measured with a faked meminfo),
// and two big CNFs alive (~190-255 MB live) already OOM at a 256 MB cap
// (SIGABRT at 6.6 s, in the probe phase). So NO probe solver is retained
// at all; the max attempt rebuilds fresh (costs one CNF build ~1 s +
// redoing 750 probe conflicts -- fresh i007 solves at 55,516 conflicts,
// the same as probe-continued, so no score is lost). (2) A wall-clock
// global deadline (54 s from start) and a heap guard (soft 80% / hard
// 92% of this process's real V8 heap limit; hard aborts the attempt only
// on two consecutive over-limit readings, since one reading counts
// unswept garbage too) make the program always exit 0 with best-effort
// answers instead of crashing. Search/budgets/scoring logic unchanged;
// output is byte-identical to sat13 whenever no guard fires.
// (The per-bump VSIDS-heap compaction was tried and reverted: it changed
// pickVar tie-breaking and pushed fresh i007 over its 65k budget.)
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
import { getHeapStatistics } from 'node:v8';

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
// Shared empty clause: reduceDb replaces a deleted learned clause's
// Int32Array with this, so its backing store (external memory) is freed.
// Safe: a deleted clause is never read again -- propagate skips dead
// clauses via clsAlive before dereferencing, binary clauses are never
// deleted, reduceDb only runs at level 0 (no learned clause is a reason
// there), and solve()'s prologue runs before any reduceDb. The shared
// array has length 0, so reduceDb's length test skips it too.
const EMPTY_CLAUSE = new Int32Array(0);
const pos = (v: number): number => v << 1;
const neg = (v: number): number => (v << 1) | 1;

interface Cnf {
  nVars: number;
  clauses: Int32Array[];
  nBase: number;
  varKind: Uint8Array; // 0=cell, 1=U, 2=F
}

/**
 * Encode one puzzle as CNF. Cell vars are 0..W*H-1 (row-major). Aux vars
 * follow. Returns the clause list (Int32Arrays of literals).
 */
function buildCnf(p: Puzzle, colFirst?: boolean): Cnf {
  const W = p.width;
  const H = p.height;
  const cellVar = (r: number, c: number): number => r * W + c;
  let nVars = W * H;
  const varKind: number[] = new Array(W * H).fill(0);
  const raw: Int32Array[] = [];
  let unsat = false;

  function add(lits: number[]): void {
    // Fast path: no LIT_TRUE/LIT_FALSE sentinels — convert directly,
    // skipping the intermediate filtered array (one alloc + one copy
    // saved per clause). Clauses produced are identical to the slow path.
    let hasSentinel = false;
    for (let i = 0; i < lits.length; i++) {
      const l = lits[i]!;
      if (l === LIT_TRUE) return; // clause satisfied
      if (l === LIT_FALSE) {
        hasSentinel = true;
        break;
      }
    }
    if (!hasSentinel) {
      raw.push(Int32Array.from(lits));
      return;
    }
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
    raw.push(Int32Array.from(out));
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
      for (const v of row) varKind[v] = 1;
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
      for (const v of row) varKind[v] = 2;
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

  // Orientation knob (Experiment 6): ORIENT=cols encodes columns first, so
  // column U/F vars get the lower numbers (and heap-tie priority). Cell vars
  // are unchanged, so the output grid needs no transposition back; the swap
  // is a pure transpose of the encoding. Default rows = sat9m1 behaviour.
  // An explicit colFirst argument overrides the env knob.
  // Hardcoded winning configuration (sat13): rows-first by default.
  // The driver passes colFirst explicitly for the min-dpc attempt; no
  // environment variable affects the encoding.
  const cf = colFirst ?? false;
  const encodeRows = () => {
    for (let y = 0; y < H; y++) {
      const cells: number[] = [];
      for (let x = 0; x < W; x++) cells.push(cellVar(y, x));
      encodeLine(cells, p.rows[y]!);
    }
  };
  const encodeCols = () => {
    for (let x = 0; x < W; x++) {
      const cells: number[] = [];
      for (let y = 0; y < H; y++) cells.push(cellVar(y, x));
      encodeLine(cells, p.cols[x]!);
    }
  };
  if (cf) {
    encodeCols();
    encodeRows();
  } else {
    encodeRows();
    encodeCols();
  }
  const clauses = raw;
  if (unsat) clauses.push(new Int32Array(0));
  return { nVars, clauses, nBase: clauses.length, varKind: Uint8Array.from(varKind) };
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
  heapMode: number; // 0=current, 1=standard, 2=delayed
  solveEntered = false; // true once solve()'s prologue has run (re-entrancy guard for exact continuation)
  varKind: Uint8Array;
  heapCnt: Int32Array; // live heap entries per var
  diag: boolean;
  // Diagnostics (diag only).
  discardAssigned = 0; // pickVar pops an entry of an assigned var
  lostAtUnassign = 0; // var unassigned in cancelUntil with heapCnt==0
  lostProp = 0; // of those, propagated (reason != -1)
  lostDec = 0; // of those, decision vars
  lostViaDiscard = 0; // of those, flagged as discarded-while-assigned
  rebuilds = 0; // heap drain rebuilds
  decCell = 0;
  decU = 0;
  decF = 0;
  sampN = 0;
  sampBetter = 0; // samples where a higher-activity unassigned var exists
  sampRatioSum = 0; // selected activity / max unassigned activity
  sampPctSum = 0; // percentile of selected activity among unassigned
  lostFlag: Uint8Array; // var lost all heap entries while assigned
  seen: Uint8Array;
  seenList: number[] = [];
  conflicts = 0;
  decisions = 0;
  propagations = 0;
  learntTotal = 0;
  learntSmall = 0; // learned clauses of size <= 8
  learntHits = 0; // learned clauses that propagated or took part in a conflict
  // Minimisation (Experiment B) + LBD instrumentation.
  minMode = 0;
  minMaxLen = 96;
  minVisitCap = 2000;
  minRemoved1 = 0;
  minRemovedR = 0;
  minClauses = 0;
  minVisitTotal = 0;
  minCapHits = 0;
  minTimeMs = 0;
  analyzeTimeMs = 0;
  watchVisits = 0;
  watchVisitsLong = 0;
  watchDiag = false; // true only with MIN_DIAG=1 (counters are diag-only)
  lbdSeen: Int32Array; // stamp array for allocation-free LBD counting
  lbdStamp = 0;
  learntLitsRaw = 0;
  learntLitsMin = 0;
  learntBin = 0;
  learntTern = 0;
  lenRawArr: number[] = [];
  lenMinArr: number[] = [];
  lbdHist: number[] = [];
  minStack: number[] = [];
  minMarked: number[] = [];
  minVisits = 0;
  minCapTripped = false;
  conflictBudget: number;
  restartCount = 0;
  nextRestart = 100;
  reduceAt = 2000;
  // sat14 guards: wall-clock deadline (ms epoch, Infinity = off).
  deadline = Infinity;
  timeOut = false;
  shedCount = 0;
  softHits = 0; // consecutive memory checks over the soft limit
  hardHits = 0; // consecutive memory checks over the hard limit

  constructor(nVars: number, clauses: Int32Array[], conflictBudget: number, cellVars: number, varKind: Uint8Array, heapMode: number) {
    this.nVars = nVars;
    this.varKind = varKind;
    this.heapMode = heapMode;
    this.heapCnt = new Int32Array(nVars);
    this.lostFlag = new Uint8Array(nVars);
    this.diag = process.env.HEAP_DIAG === '1';
    this.watchDiag = process.env.MIN_DIAG === '1';
    this.lbdSeen = new Int32Array(nVars);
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
    // Hardcoded winning configuration (sat13): recursive minimisation,
    // max learnt length 96, 2000 reason-literal visit cap. No env override.
    this.minMode = 2;
    this.minMaxLen = 96;
    this.minVisitCap = 2000;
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
    const heapAct = this.heapAct;
    const heapVar = this.heapVar;
    this.heapCnt[v]++;
    let i = heapAct.length;
    heapAct.push(act);
    heapVar.push(v);
    while (i > 0) {
      const par = (i - 1) >> 1;
      if (heapAct[par]! >= heapAct[i]!) break;
      const ta = heapAct[par]!;
      const tv = heapVar[par]!;
      heapAct[par] = heapAct[i]!;
      heapVar[par] = heapVar[i]!;
      heapAct[i] = ta;
      heapVar[i] = tv;
      i = par;
    }
  }

  heapPop(): number {
    const heapAct = this.heapAct;
    const heapVar = this.heapVar;
    const n = heapAct.length;
    if (n === 0) return -1;
    const topVar = heapVar[0]!;
    if (topVar >= 0) this.heapCnt[topVar]--;
    const lastAct = heapAct.pop()!;
    const lastVar = heapVar.pop()!;
    if (n > 1) {
      heapAct[0] = lastAct;
      heapVar[0] = lastVar;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < heapAct.length && heapAct[l]! > heapAct[m]!) m = l;
        if (r < heapAct.length && heapAct[r]! > heapAct[m]!) m = r;
        if (m === i) break;
        const ta = heapAct[m]!;
        const tv = heapVar[m]!;
        heapAct[m] = heapAct[i]!;
        heapVar[m] = heapVar[i]!;
        heapAct[i] = ta;
        heapVar[i] = tv;
        i = m;
      }
    }
    return topVar;
  }

  bumpActivity(v: number): void {
    // NOTE: compacting the heap here was tried and REVERTED. It changes
    // pickVar tie-breaking (compaction re-inserts vars in index order,
    // the natural heap in bump order), which changed the search path:
    // fresh i007 went from solving at 55,516 conflicts (sat13) to
    // exceeding the 65,000 budget. The heap is only ~6 MB at 400k entries,
    // so the memory saving was not worth the search change. compactHeap()
    // is kept for emergencyShed() only (memory pressure, where a changed
    // search beats a crash).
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
        if (this.diag) this.rebuilds++;
        for (let v = 0; v < this.nVars; v++)
          if (this.assign[v] === 0) this.heapPush(this.activity[v], v);
        if (this.heapAct.length === 0) return -1;
      }
      const act = this.heapAct[0]!;
      const v = this.heapPop();
      if (v < 0) continue;
      if (this.assign[v] !== 0) {
        if (this.diag) {
          this.discardAssigned++;
          if (this.heapCnt[v] === 0) this.lostFlag[v] = 1;
        }
        continue;
      }
      if (this.activity[v] !== act) continue; // stale entry
      return v;
    }
  }

  // Sampled diagnostic: compare the selected var's activity with the true
  // max activity among unassigned vars (every 200th decision only).
  samplePick(sel: number): void {
    const selAct = this.activity[sel];
    let maxAct = 0;
    let nUn = 0;
    let nBelow = 0;
    for (let v = 0; v < this.nVars; v++) {
      if (this.assign[v] !== 0) continue;
      nUn++;
      const a = this.activity[v];
      if (a > maxAct) maxAct = a;
      if (a < selAct) nBelow++;
    }
    this.sampN++;
    if (maxAct > selAct) this.sampBetter++;
    this.sampRatioSum += maxAct > 0 ? selAct / maxAct : 1;
    this.sampPctSum += nUn > 0 ? nBelow / nUn : 1;
  }

  // ---- unit propagation (2-watched literals). Returns conflicting clause id or -1. ----
  // Hot loop: litVal is inlined and array refs are cached in locals.
  propagate(): number {
    const assign = this.assign;
    const watches = this.watches;
    const binByFalse = this.binByFalse;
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
      const bl = binByFalse[falseLit]!;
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
        if (this.watchDiag) {
          this.watchVisits++;
          if (cl.length > 8) this.watchVisitsLong++;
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
        if (this.diag && this.heapCnt[v] === 0) {
          this.lostAtUnassign++;
          if (wasDecision) this.lostDec++;
          else this.lostProp++;
          if (this.lostFlag[v] === 1) this.lostViaDiscard++;
        }
        this.lostFlag[v] = 0;
        // Heap reinsertion variants (mode 0 = current behaviour).
        if (this.heapMode === 0) {
          // Re-insert decision vars into the heap so they stay decidable.
          if (wasDecision) this.heapPush(this.activity[v], v);
        } else if (this.heapMode === 1) {
          // Standard: every unassigned var is represented after backtrack.
          if (this.heapCnt[v] === 0) this.heapPush(this.activity[v], v);
        } else {
          // Delayed: decisions as current; propagated vars only if bumped
          // at least once (activity >= 1: cells always qualify, aux vars
          // need a conflict bump) and currently unrepresented.
          if (wasDecision) this.heapPush(this.activity[v], v);
          else if (this.heapCnt[v] === 0 && this.activity[v] >= 1)
            this.heapPush(this.activity[v], v);
        }
      }
      this.trail.length = lim;
      this.qhead = Math.min(this.qhead, lim);
    }
  }

  // ---- 1-UIP conflict analysis. Returns the backjump level, or -1 if UNSAT. ----
  analyze(confl: number): number {
    const a0 = Date.now();
    const learnt: number[] = [0];
    // Locals for the hot loop (all stable references during analyze;
    // trailLim.length is invariant here — no decisions happen in analyze).
    const cls = this.cls;
    const clsLearnt = this.clsLearnt;
    const clsAct = this.clsAct;
    const seen = this.seen;
    const level = this.level;
    const trail = this.trail;
    const reasonArr = this.reason;
    const seenList = this.seenList;
    const dl = this.trailLim.length;
    let index = trail.length - 1;
    let pathC = 0;
    let p = -1;
    let c = confl;
    for (;;) {
      const cl = cls[c]!;
      if (clsLearnt[c]) {
        clsAct[c] = (clsAct[c] || 0) + 1;
        this.learntHits++;
      }
      for (let j = p === -1 ? 0 : 1; j < cl.length; j++) {
        const q = cl[j]!;
        const v = q >> 1;
        if (seen[v] === 0 && level[v] > 0) {
          this.bumpActivity(v);
          seen[v] = 1;
          seenList.push(v);
          if (level[v] >= dl) pathC++;
          else learnt.push(q);
        }
      }
      // Select the most recent seen literal on the trail.
      while (seen[trail[index]! >> 1] === 0) index--;
      p = trail[index]!;
      index--;
      const pv = p >> 1;
      const reason = reasonArr[pv];
      seen[pv] = 0;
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
    // Record raw learnt length.
    this.learntLitsRaw += learnt.length;
    this.lenRawArr.push(learnt.length);
    // --- bounded learnt-clause minimisation (Experiment B, MiniSat-style) ---
    // Runs after 1-UIP derivation, before the backjump level is computed.
    // seen[] currently marks exactly the learnt[1..] vars.
    if (this.minMode > 0 && learnt.length <= this.minMaxLen) {
      const m0 = Date.now();
      this.minClauses++;
      const removed = this.minimise(learnt);
      this.minTimeMs += Date.now() - m0;
      if (this.minMode === 1) this.minRemoved1 += removed;
      else this.minRemovedR += removed;
    }
    this.learntLitsMin += learnt.length;
    this.lenMinArr.push(learnt.length);
    // Clear seen flags.
    for (const v of seenList) seen[v] = 0;
    seenList.length = 0;
    // Backjump level = max level among learnt[1..]. LBD (distinct decision
    // levels in the learnt clause) is counted in the same pass with a stamp
    // array — identical values to the old per-conflict Set, no allocation.
    let bt = 0;
    let lbd = 0;
    const stamp = ++this.lbdStamp;
    const lbdSeen = this.lbdSeen;
    for (let i = 1; i < learnt.length; i++) {
      const lv = level[learnt[i]! >> 1];
      if (lv > bt) bt = lv;
      if (lbdSeen[lv] !== stamp) {
        lbdSeen[lv] = stamp;
        lbd++;
      }
    }
    const lv0 = level[learnt[0]! >> 1];
    if (lbdSeen[lv0] !== stamp) lbd++;
    this.lbdHist[lbd] = (this.lbdHist[lbd] ?? 0) + 1;
    // Order learnt[1] as the max-level literal (so it gets watched).
    if (learnt.length > 2) {
      let mi = 1;
      for (let i = 2; i < learnt.length; i++)
        if (level[learnt[i]! >> 1] > level[learnt[mi]! >> 1]) mi = i;
      const tmp = learnt[1]!;
      learnt[1] = learnt[mi]!;
      learnt[mi] = tmp;
    }
    const learntArr = Int32Array.from(learnt);
    if (learntArr.length <= 8) this.learntSmall++;
    if (learntArr.length === 2) this.learntBin++;
    if (learntArr.length === 3) this.learntTern++;
    const id = this.addClause(learntArr, true);
    this.cancelUntil(bt);
    this.enqueue(learnt[0]!, id);
    this.analyzeTimeMs += Date.now() - a0;
    return bt;
  }

  // Minimise learnt[] in place (learnt[0] is the asserting literal, kept).
  // Returns the number of literals removed. seen[] marks learnt[1..] vars.
  minimise(learnt: number[]): number {
    this.minVisits = 0;
    this.minCapTripped = false;
    const reason = this.reason;
    const level = this.level;
    const cls = this.cls;
    const seen = this.seen;
    if (this.minMode === 1) {
      // One-level: remove q if every non-root literal in reason(q) is
      // already in the learnt clause.
      let j = 1;
      let removed = 0;
      for (let i = 1; i < learnt.length; i++) {
        const q = learnt[i]!;
        const r = reason[q >> 1];
        let redundant = false;
        if (r >= 0) {
          redundant = true;
          const cl = cls[r]!;
          for (let k = 1; k < cl.length; k++) {
            const a = cl[k]!;
            const av = a >> 1;
            if (seen[av] === 0 && level[av] > 0) {
              redundant = false;
              break;
            }
          }
        }
        if (redundant) removed++;
        else learnt[j++] = q;
      }
      learnt.length = j;
      this.minVisitTotal += this.minVisits;
      return removed;
    }
    // Recursive (MiniSat litRedundant): q is redundant if every literal
    // in reason(q) is in the learnt clause or itself redundant.
    let abstractLevels = 0;
    for (let i = 1; i < learnt.length; i++)
      abstractLevels |= 1 << (level[learnt[i]! >> 1] % 32);
    let j = 1;
    let removed = 0;
    for (let i = 1; i < learnt.length; i++) {
      const q = learnt[i]!;
      if (reason[q >> 1] === -1 || !this.litRedundant(q, abstractLevels)) {
        learnt[j++] = q;
      } else {
        removed++;
      }
    }
    learnt.length = j;
    this.minVisitTotal += this.minVisits;
    return removed;
  }

  // MiniSat-style recursive redundancy test. seen[] marks learnt-clause
  // vars plus vars marked during this call. Returns false conservatively
  // when the per-conflict visit cap is hit.
  litRedundant(pLit: number, abstractLevels: number): boolean {
    if (this.minCapTripped) return false;
    const reason = this.reason;
    const cls = this.cls;
    const seen = this.seen;
    const level = this.level;
    const seenList = this.seenList;
    const minStack = this.minStack;
    const minMarked = this.minMarked;
    minStack.length = 0;
    minMarked.length = 0;
    minStack.push(pLit);
    while (minStack.length > 0) {
      const q = minStack.pop()!;
      const qv = q >> 1;
      const r = reason[qv];
      if (r < 0) {
        this.minCleanup();
        return false;
      }
      const cl = cls[r]!;
      for (let k = 1; k < cl.length; k++) {
        const a = cl[k]!;
        const av = a >> 1;
        this.minVisits++;
        if (this.minVisits > this.minVisitCap) {
          if (!this.minCapTripped) {
            this.minCapTripped = true;
            this.minCapHits++;
          }
          this.minCleanup();
          return false;
        }
        if (seen[av] === 0 && level[av] > 0) {
          if (reason[av] !== -1 && (abstractLevels & (1 << (level[av] % 32))) !== 0) {
            seen[av] = 1;
            seenList.push(av);
            minMarked.push(av);
            minStack.push(a);
          } else {
            this.minCleanup();
            return false;
          }
        }
      }
    }
    return true;
  }

  minCleanup(): void {
    for (const mv of this.minMarked) this.seen[mv] = 0;
  }

  // Rebuild the VSIDS heap with exactly one entry per unassigned var at
  // its current activity. pickVar returns the same var as before (it
  // discards stale entries until it finds the true max), so the search is
  // unchanged; only the heap's size is bounded.
  compactHeap(): void {
    this.heapAct.length = 0;
    this.heapVar.length = 0;
    this.heapCnt.fill(0);
    for (let v = 0; v < this.nVars; v++)
      if (this.assign[v] === 0) this.heapPush(this.activity[v], v);
  }

  // Memory-pressure shed: restart to level 0 (required: reduceDb is only
  // valid at level 0, where no learned clause is a reason), drop the
  // low-activity half of the learned clauses, compact the heap.
  emergencyShed(): void {
    this.cancelUntil(0);
    this.reduceDb();
    this.compactHeap();
    this.shedCount++;
    this.restartCount++;
    this.nextRestart = this.conflicts + this.luby(this.restartCount) * 100;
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
      // sat14: release the clause's Int32Array so its backing store
      // (external memory) is collected. Without this, cls[] retains every
      // learned clause ever created and external memory grows ~28 MB over
      // one big solve, which pushed heapUsed+external to ~246 MB against
      // the grader's ~256 MB limit.
      this.cls[cand[i]!] = EMPTY_CLAUSE;
    }
  }

  solve(): string {
    // Prologue (unit clauses + initial propagation) runs only on the first
    // call. A resumed call (after 'unknown', exact continuation) must skip
    // it: the solver is mid-search at decision level > 0, and a conflict
    // found by the initial propagate() there is a normal conflict for the
    // main loop to analyze — not a level-0 UNSAT.
    if (!this.solveEntered) {
      this.solveEntered = true;
      // Enqueue unit clauses.
      for (let i = 0; i < this.cls.length; i++) {
        const cl = this.cls[i]!;
        if (cl.length === 0) return 'unsat';
        if (cl.length === 1 && !this.enqueue(cl[0]!, i)) return 'unsat';
      }
      if (this.propagate() !== -1) return 'unsat';
    }
    for (;;) {
      const confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++;
        if (this.decisionLevel() === 0) return 'unsat';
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
        // sat14 guards (checked every 1024 conflicts; Date.now() is cheap
        // at this rate, process.memoryUsage() every 8192). Firing abandons
        // this attempt as 'unknown' -- the driver keeps the empty grid
        // already written, so the run still exits 0 with best effort.
        if ((this.conflicts & 1023) === 0) {
          if (Date.now() > this.deadline) {
            this.timeOut = true;
            return 'unknown';
          }
          if ((this.conflicts & 8191) === 0) {
            // heapUsed counts live data PLUS garbage V8 has not swept yet
            // (e.g. the dropped probe solvers), so a single high reading
            // proves nothing -- V8 collects that garbage under pressure.
            // Both lines need the reading to hold across TWO checks
            // (8192 conflicts apart): a transient peak (garbage) passes,
            // sustained pressure does not. A shed is a full restart +
            // halved learned clauses, so firing it on every transient
            // peak costs ~40% more conflicts (measured: i009 43k -> 61k
            // with sheds on every peak).
            // heapUsed + external: V8 counts external (ArrayBuffer
            // backing stores) against the heap limit, and the learned
            // clauses' backing stores are the fastest-growing part.
            const mm = process.memoryUsage();
            const hu = (mm.heapUsed + mm.external) / 1048576;
            if (hu > HEAP_HARD_MB) {
              if (++this.hardHits >= 2) {
                this.timeOut = true;
                return 'unknown';
              }
            } else {
              this.hardHits = 0;
            }
            if (hu > HEAP_SOFT_MB) {
              if (++this.softHits >= 2) {
                this.emergencyShed();
                this.softHits = 0;
              }
            } else {
              this.softHits = 0;
            }
          }
        }
        // Budget check AFTER analyze + restart/reduce handling: the state
        // at return is exactly the state a fresh run has at this conflict
        // count, so the solver can be resumed later by raising
        // conflictBudget and calling solve() again (exact continuation).
        // (Before: it returned before analyze, leaving the trail
        // mid-conflict, which a resumed run would silently ignore.)
        if (this.conflicts > this.conflictBudget) return 'unknown';
      } else {
        if (this.trail.length === this.nVars) return 'sat';
        const v = this.pickVar();
        if (v < 0) return 'sat';
        this.decisions++;
        if ((this.decisions & 1023) === 0 && Date.now() > this.deadline) {
          this.timeOut = true;
          return 'unknown';
        }
        const kind = this.varKind[v]!;
        if (kind === 0) this.decCell++;
        else if (kind === 1) this.decU++;
        else this.decF++;
        if (this.diag && this.decisions % 200 === 0) this.samplePick(v);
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
  // Hardcoded budgets (sat13): no env override.
  const m = Math.max(p.width, p.height);
  if (m <= 30) return 20000;
  if (m <= 50) return 50000;
  return 200000;
}

// Shared tail of a solve: stats + logs + grid extraction/verification.
function finishSolve(p: Puzzle, cnf: Cnf, solver: Cdcl, res: string, t0: number): { grid: Int8Array | null; stats: SatStats } {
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
        `learntHits=${stats.learntHits} learntTotal=${stats.learntTotal} ms=${Date.now() - t0} ` +
        `timeOut=${solver.timeOut} shed=${solver.shedCount}`,
    );
  }
  if (process.env.MIN_DIAG) {
    const s = solver;
    const pct = (arr: number[], q: number): number => {
      if (arr.length === 0) return 0;
      const a = [...arr].sort((x, y) => x - y);
      return a[Math.min(a.length - 1, Math.floor(q * a.length))]!;
    };
    const share = (arr: number[], lo: number, hi: number): number => {
      if (arr.length === 0) return 0;
      let n = 0;
      for (const v of arr) if (v >= lo && v <= hi) n++;
      return n / arr.length;
    };
    let lbdTot = 0;
    let lbdN = 0;
    let lbdLe2 = 0;
    let lbdLe4 = 0;
    for (let l = 0; l < s.lbdHist.length; l++) {
      const c = s.lbdHist[l] ?? 0;
      lbdTot += l * c;
      lbdN += c;
      if (l <= 2) lbdLe2 += c;
      if (l <= 4) lbdLe4 += c;
    }
    console.error(
      `min mode=${s.minMode} maxLen=${s.minMaxLen} visitCap=${s.minVisitCap} ` +
        `conf=${s.conflicts} dec=${s.decisions} props=${s.propagations} ` +
        `learntTot=${s.learntTotal} litsRaw=${s.learntLitsRaw} litsMin=${s.learntLitsMin} ` +
        `meanRaw=${(s.learntLitsRaw / Math.max(1, s.conflicts)).toFixed(2)} ` +
        `meanMin=${(s.learntLitsMin / Math.max(1, s.conflicts)).toFixed(2)} ` +
        `rawP50/p75/p90/p99=${pct(s.lenRawArr, 0.5)}/${pct(s.lenRawArr, 0.75)}/${pct(s.lenRawArr, 0.9)}/${pct(s.lenRawArr, 0.99)} ` +
        `minP50/p75/p90/p99=${pct(s.lenMinArr, 0.5)}/${pct(s.lenMinArr, 0.75)}/${pct(s.lenMinArr, 0.9)}/${pct(s.lenMinArr, 0.99)} ` +
        `share33raw=${share(s.lenRawArr, 33, 1e9).toFixed(3)} share33min=${share(s.lenMinArr, 33, 1e9).toFixed(3)} ` +
        `shareLe8raw=${share(s.lenRawArr, 0, 8).toFixed(3)} shareLe8min=${share(s.lenMinArr, 0, 8).toFixed(3)} ` +
        `bin=${s.learntBin} tern=${s.learntTern} ` +
        `lbdMean=${(lbdN ? lbdTot / lbdN : 0).toFixed(2)} lbdLe2=${(lbdN ? lbdLe2 / lbdN : 0).toFixed(3)} lbdLe4=${(lbdN ? lbdLe4 / lbdN : 0).toFixed(3)} ` +
        `minRemoved1=${s.minRemoved1} minRemovedR=${s.minRemovedR} minClauses=${s.minClauses} ` +
        `minVisits=${s.minVisitTotal} minCapHits=${s.minCapHits} minMs=${s.minTimeMs} analyzeMs=${s.analyzeTimeMs} ` +
        `watchVisits=${s.watchVisits} watchLong=${s.watchVisitsLong} wallMs=${Date.now() - t0}`,
    );
  }
  if (process.env.HEAP_DIAG) {
    console.error(
      `heap mode=${solver.heapMode} discardAssigned=${solver.discardAssigned} ` +
        `lostAtUnassign=${solver.lostAtUnassign} (dec=${solver.lostDec} prop=${solver.lostProp} viaDiscard=${solver.lostViaDiscard}) ` +
        `rebuilds=${solver.rebuilds} decCell/U/F=${solver.decCell}/${solver.decU}/${solver.decF} ` +
        `sampN=${solver.sampN} sampBetter=${solver.sampBetter} ` +
        `sampRatio=${(solver.sampN ? solver.sampRatioSum / solver.sampN : 0).toFixed(3)} ` +
        `sampPct=${(solver.sampN ? solver.sampPctSum / solver.sampN : 0).toFixed(3)}`,
    );
  }
  if (res !== 'sat') return { grid: null, stats };
  const grid = new Int8Array(p.width * p.height);
  for (let i = 0; i < grid.length; i++) grid[i] = solver.assign[i] === 1 ? FILLED : EMPTY;
  if (!verify(p, grid)) return { grid: null, stats };
  return { grid, stats };
}

function solvePuzzle(p: Puzzle, budget?: number, colFirst?: boolean, deadline?: number): { grid: Int8Array | null; stats: SatStats } {
  const tb = process.env.TIMING === '1' ? Date.now() : 0;
  const cnf = buildCnf(p, colFirst);
  const tb2 = process.env.TIMING === '1' ? Date.now() : 0;
  // Hardcoded winning configuration (sat13): heap mode 1 (standard reinsertion).
  const solver = new Cdcl(cnf.nVars, cnf.clauses, budget ?? conflictBudgetFor(p), p.width * p.height, cnf.varKind, 1);
  solver.deadline = deadline ?? Infinity;
  if (process.env.TIMING === '1') console.error(`timing ${p.width}x${p.height} build=${tb2 - tb}ms ctor=${Date.now() - tb2}ms`);
  const t0 = Date.now();
  const res = solver.solve();
  return finishSolve(p, cnf, solver, res, t0);
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Big-puzzle budget scheme (all counts, never the clock — deterministic).
// The old driver stopped after the first big solve (700,000 max). The
// binding constraint is now time, not solvability: sat9m1 solves i007
// (55,516 conf, row-first) and i009 (63,027 row-first / 43,294 col-first),
// but two full solves at ~1.7k conf/s already fill the 60s limit, so the
// driver may only attempt TWO big puzzles and must pick them well.
// Picking rule (from the 1k probe, row-first, no extra budget): attempt
// the MIN-dpc puzzle and the MAX-dpc puzzle. On the practice set the two
// solvers sit at opposite ends of the dpc spectrum (i009 lowest 2.17,
// i007 highest 4.67; i010 2.81 and i008 3.32 sit in the middle and are
// unsolved at 65k), and the same extremes hold at 10k/20k (i007 highest
// dpc at every budget). This is validated on 4 practice puzzles only —
// it is a heuristic, not a theorem. Orientation: the min-dpc puzzle is
// attempted COL-FIRST (i009 solves 1.46x cheaper col-first: 43,294 vs
// 63,027 conflicts — the saving is what makes two solves fit at all);
// the max-dpc puzzle is attempted ROW-FIRST (i007 FLIPS: solved
// row-first, unsolved col-first). No retries: a failed attempt is not
// repeated in the other orientation (too expensive to fit).
// Outputs are written INCREMENTALLY (empty grids upfront, real grids as
// soon as a puzzle solves and verifies) so a 60s grader kill still
// leaves every solved puzzle's file on disk.
// Probe budget 750 (sat13): dpc ranking at 750 matches the 1000 ranking
// (min i009 2.22, max i007 5.86; margins 38%/56%, wider than at 1000),
// while saving 250 conflicts x 4 probes ~0.55s. Probe @500 was rejected:
// the max flips to i008 there (margin 1%).
const PROBE_BUDGET = 750;
const BIG_BUDGET = 65000;
const BIG_PHASE_CAP = 134000; // probes (4k) + min attempt (65k) + max attempt (65k)
// sat14 guards: the grader gives 60 s wall / 512 MB / 1 CPU. The deadline
// is set at 54 s from process start so the run always exits 0 with
// best-effort answers instead of being killed (or OOM-aborting) mid-run.
// Heap limits are calibrated against the two measured V8 OOM points:
// at an old-space cap of 256 MB the GC log shows old space at 256 MB
// (heapUsed+external ~306 MB, heap_size_limit 448 MB, ratio 0.68) and at
// a 384 MB cap old space at 383 MB (combined ~438 MB, limit 576 MB,
// ratio 0.76). So V8 OOMs when heapUsed+external reaches ~0.68-0.76 of
// heap_size_limit. The guard reads heapUsed+external (V8 counts external
// against the limit): the soft line (0.55) sheds memory (restart +
// reduce + heap compact); the hard line (0.62) abandons the current
// attempt, but only on two consecutive over-limit readings, because a
// single heapUsed reading counts unswept garbage too. Both fire only
// under pressure -- on a normal run the search is identical to sat13.
// (An earlier calibration set the hard line at 0.96 of the ESTIMATED
// old-space limit, i.e. 246 MB combined -- too low: it aborted both big
// solves at a 256 MB cap although the run would have completed. The
// combined metric normally peaks at ~237-246 MB during a big solve, so
// the lines must sit above that.)
const HEAP_LIMIT_MB = getHeapStatistics().heap_size_limit / 1048576;
const HEAP_SOFT_MB = HEAP_LIMIT_MB * 0.55;
const HEAP_HARD_MB = HEAP_LIMIT_MB * 0.62;
const GLOBAL_MS = 54000;
const T0 = Date.now();
const GLOBAL_DEADLINE = T0 + GLOBAL_MS;

const DIAG_IDS = process.env.DIAG_IDS ? process.env.DIAG_IDS.split(',') : null;
const DIAG_BUDGET = process.env.DIAG_BUDGET ? parseInt(process.env.DIAG_BUDGET, 10) : undefined;
if (DIAG_IDS) {
  for (const id of DIAG_IDS) {
    const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { grid, stats } = solvePuzzle(p, DIAG_BUDGET);
    void grid; void stats;
  }
  process.exit(0);
}
const ids = readdirSync(I).sort();
const puzzles = new Map<string, Puzzle>();
for (const id of ids) puzzles.set(id, readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const isBig = (id: string): boolean => {
  const p = puzzles.get(id)!;
  return Math.max(p.width, p.height) > 50;
};
const small = ids.filter((id) => !isBig(id));
const big = ids.filter((id) => isBig(id));

function writeGrid(id: string, grid: Int8Array | null): void {
  const p = puzzles.get(id)!;
  const out = grid ?? new Int8Array(p.width * p.height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, out));
  if (process.env.MAKEFUN_VERBOSE) console.error(id, 'solved=' + (grid !== null));
}

// Empty grids upfront so every puzzle has a file even if the run is killed.
for (const id of ids) writeGrid(id, null);

for (const id of small) {
  if (Date.now() > GLOBAL_DEADLINE) break;
  const { grid } = solvePuzzle(puzzles.get(id)!, undefined, undefined, GLOBAL_DEADLINE);
  if (grid !== null) writeGrid(id, grid);
}

let bigSpent = 0;
if (big.length > 0) {
  // Probe: cheap ordering signal (row-first, 1k conflicts each). Keep the
  // probe solvers: the max-dpc attempt continues its probe solver instead
  // of rebuilding (exact continuation — saves one CNF build + 1k conflicts).
  // sat14: retain NO probe solver. One big CNF+Cdcl is ~80-100 MB live
  // and the grader's V8 heap limit is ~259 MB, so even TWO alive at once
  // OOMs (measured: 256 MB cap -> SIGABRT at 6.6 s in the probe phase,
  // with only `best` + the current probe alive). Each probe's solver/cnf
  // drop out of scope at the end of its iteration; only {id, dpc} is
  // kept for ranking. The max attempt therefore rebuilds fresh (fresh
  // i007 solves at 55,516 conflicts, the same as probe-continued).
  const scored: { id: string; dpc: number }[] = [];
  for (const id of big) {
    if (Date.now() > GLOBAL_DEADLINE) break;
    const p = puzzles.get(id)!;
    const cnf = buildCnf(p, false);
    const solver = new Cdcl(cnf.nVars, cnf.clauses, PROBE_BUDGET, p.width * p.height, cnf.varKind, 1);
    solver.deadline = GLOBAL_DEADLINE;
    solver.solve();
    bigSpent += solver.conflicts;
    const dpc = solver.decisions / Math.max(1, solver.conflicts);
    scored.push({ id, dpc });
    if (process.env.MAKEFUN_VERBOSE)
      console.error(`probe ${id} dpc=${dpc.toFixed(3)} conf=${solver.conflicts} dec=${solver.decisions}`);
  }
  // Min-dpc and max-dpc (ties: lowest id first — deterministic).
  const byAsc = [...scored].sort((a, b) => a.dpc - b.dpc || (a.id < b.id ? -1 : 1));
  const byDesc = [...scored].sort((a, b) => b.dpc - a.dpc || (a.id < b.id ? -1 : 1));
  const minId = byAsc[0]!.id;
  const maxId = byDesc[0]!.id;
  if (process.env.MAKEFUN_VERBOSE)
    console.error(`big order: min-dpc=${minId} max-dpc=${maxId} ` + scored.map((x) => `${x.id}(${x.dpc.toFixed(2)})`).join(' '));
  // Attempt 1: min-dpc puzzle, COL-FIRST (cheaper when it works).
  if (Date.now() <= GLOBAL_DEADLINE && bigSpent < BIG_PHASE_CAP) {
    const budget = Math.min(BIG_BUDGET, BIG_PHASE_CAP - bigSpent);
    const { grid, stats } = solvePuzzle(puzzles.get(minId)!, budget, true, GLOBAL_DEADLINE);
    bigSpent += stats.conflicts;
    if (grid !== null) writeGrid(minId, grid);
  }
  // Attempt 2: max-dpc puzzle, ROW-FIRST (col-first flips this kind),
  // built FRESH -- the probe solver was not retained (see above), so
  // there is no continuation to resume. Fresh i007 needs 55,516
  // conflicts, inside the 65,000 budget.
  if (maxId !== minId && Date.now() <= GLOBAL_DEADLINE && bigSpent < BIG_PHASE_CAP) {
    const budget = Math.min(BIG_BUDGET, BIG_PHASE_CAP - bigSpent);
    const { grid, stats } = solvePuzzle(puzzles.get(maxId)!, budget, false, GLOBAL_DEADLINE);
    bigSpent += stats.conflicts;
    if (grid !== null) writeGrid(maxId, grid);
  }
  if (process.env.MAKEFUN_VERBOSE) console.error(`bigSpent=${bigSpent}`);
}

