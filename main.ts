// GridSense — an exact nonogram solver.
//
// Solves every instance of a set in one run: reads /input/<id>/puzzle.txt and
// writes /output/<id>/solution.txt for each instance id.
//
// Method: an exact dynamic-programming line solver (every placement of a line's
// blocks that is consistent with the cells known so far; a cell is forced when
// all consistent placements agree on it), propagated over rows and columns to
// a fixed point, plus depth-first search when propagation stalls. The search
// branches on whole lines — it enumerates the consistent placements of the
// most constrained line and tries each in turn, falling back to branching on
// a single cell when no line has few enough placements. Placement order is
// shuffled with a fixed-seed generator, and a search that spends its node
// budget without solving restarts from a fresh seed, so the solver samples
// different regions of a solution space that is dense with solutions. All
// randomness is seeded and fixed, and the work is budgeted by deterministic
// counters, never by the wall clock, so two executions always agree.
//
// Usage: node main.ts  (Node 22; the file uses erasable TypeScript syntax only)
//   MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the default /input and
//   /output directories.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Propagation outcomes.
const PROP_SOLVED = 0;
const PROP_STUCK = 1;
const PROP_CONTRADICTION = 2;

// Search outcomes.
const SEARCH_SOLVED = 0;
const SEARCH_FAIL = 1;
const SEARCH_ABORT = 2;

// Counts of line placements are capped so they stay exact small integers.
const COUNT_CAP = 1e12;

// A line is branched on as a whole only while it has at most this many
// consistent placements; more than that, and a single cell is branched on.
const MAX_LINE_PLACEMENTS = 256;
// How many most-constrained lines are considered for whole-line branching.
const BRANCH_CANDIDATES = 5;

// Deterministic work budget, shared by every puzzle of the run and counted in
// line solves. The search also stops at a recursion-depth guard so a hostile
// puzzle cannot overflow the call stack; both bounds are work-based, never
// clock-based, which keeps the two graded executions identical. The limits
// are calibrated so the whole set finishes well inside the 60 s wall: a
// single puzzle may spend at most PER_PUZZLE_WORK_LIMIT line solves (about
// two seconds here), and the run at most TOTAL_WORK_LIMIT overall.
const TOTAL_WORK_LIMIT = 500000;
const PER_PUZZLE_WORK_LIMIT = 60000;
const MAX_DEPTH = 300;

// Nodes a single search attempt may spend before restarting with a fresh
// seed; attempts per puzzle before giving up and writing a partial grid.
const NODES_PER_ATTEMPT = 20000;
const MAX_ATTEMPTS = 40;
const SEED_BASE = 0x9e3779b9;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line: string): number[] => {
    const t = line.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** Deterministic generator (mulberry32); the state object is shared by a search tree. */
interface Rng {
  s: number;
}

function nextRandom(rng: Rng): number {
  rng.s = (rng.s + 0x6d2b79f5) | 0;
  let t = rng.s;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

/** In-place Fisher-Yates shuffle driven by the shared generator. */
function shuffle<T>(items: T[], rng: Rng): void {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(nextRandom(rng) * (i + 1));
    const tmp = items[i];
    items[i] = items[j];
    items[j] = tmp;
  }
}

/**
 * Scratch space for one line's dynamic program. `fw[i][k]` says whether the
 * first k blocks fit inside cells [0..i); `bw[i][k]` says whether blocks
 * k..m-1 fit inside cells [i..n). `cf` / `cb` count the same placements
 * (capped at COUNT_CAP). `preF` / `preE` are prefix counts of cells that
 * cannot be filled / cannot be empty, so a range test is O(1).
 */
class LineWork {
  fw: Uint8Array;
  bw: Uint8Array;
  cf: Float64Array;
  cb: Float64Array;
  preF: Int32Array;
  preE: Int32Array;

  constructor(maxN: number, maxM: number) {
    const cells = (maxN + 1) * (maxM + 1);
    this.fw = new Uint8Array(cells);
    this.bw = new Uint8Array(cells);
    this.cf = new Float64Array(cells);
    this.cb = new Float64Array(cells);
    this.preF = new Int32Array(maxN + 1);
    this.preE = new Int32Array(maxN + 1);
  }

  /**
   * Fill the tables for `clue` against `cells` (length n). Returns false when
   * no placement is consistent with the known cells.
   */
  compute(clue: number[], cells: Int8Array, n: number): boolean {
    const m = clue.length;
    const W = m + 1;
    const { fw, bw, cf, cb, preF, preE } = this;
    preF[0] = 0;
    preE[0] = 0;
    for (let i = 0; i < n; i++) {
      preF[i + 1] = preF[i] + (cells[i] === EMPTY ? 1 : 0);
      preE[i + 1] = preE[i] + (cells[i] === FILLED ? 1 : 0);
    }
    const fillOk = (a: number, b: number): boolean => preF[b] - preF[a] === 0;

    // Forward pass.
    fw.fill(0, 0, (n + 1) * W);
    cf.fill(0, 0, (n + 1) * W);
    fw[0] = 1;
    cf[0] = 1;
    for (let i = 1; i <= n; i++) {
      const ok = cells[i - 1] !== FILLED;
      fw[i * W] = ok && fw[(i - 1) * W] ? 1 : 0;
      cf[i * W] = ok ? cf[(i - 1) * W] : 0;
    }
    for (let k = 1; k <= m; k++) {
      const len = clue[k - 1];
      for (let i = 1; i <= n; i++) {
        let f = 0;
        let c = 0;
        if (cells[i - 1] !== FILLED && fw[(i - 1) * W + k]) {
          f = 1;
          c = cf[(i - 1) * W + k];
        }
        if (i >= len) {
          const s = i - len;
          const starts =
            s === 0 ? k === 1 : fw[(s - 1) * W + k - 1] && cells[s - 1] !== FILLED;
          if (starts && fillOk(s, i)) {
            f = 1;
            c += s === 0 ? 1 : cf[(s - 1) * W + k - 1];
            if (c > COUNT_CAP) c = COUNT_CAP;
          }
        }
        fw[i * W + k] = f;
        cf[i * W + k] = c;
      }
    }
    if (!fw[n * W + m]) return false;

    // Backward pass.
    bw.fill(0, 0, (n + 1) * W);
    cb.fill(0, 0, (n + 1) * W);
    bw[n * W + m] = 1;
    cb[n * W + m] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const ok = cells[i] !== FILLED;
      bw[i * W + m] = ok && bw[(i + 1) * W + m] ? 1 : 0;
      cb[i * W + m] = ok ? cb[(i + 1) * W + m] : 0;
    }
    for (let k = m - 1; k >= 0; k--) {
      const len = clue[k];
      for (let i = n - 1; i >= 0; i--) {
        let f = 0;
        let c = 0;
        if (cells[i] !== FILLED && bw[(i + 1) * W + k]) {
          f = 1;
          c = cb[(i + 1) * W + k];
        }
        if (i + len <= n) {
          const e = i + len;
          const ends =
            e === n ? k === m - 1 : bw[(e + 1) * W + k + 1] && cells[e] !== FILLED;
          if (ends && fillOk(i, e)) {
            f = 1;
            c += e === n ? 1 : cb[(e + 1) * W + k + 1];
            if (c > COUNT_CAP) c = COUNT_CAP;
          }
        }
        bw[i * W + k] = f;
        cb[i * W + k] = c;
      }
    }
    return true;
  }

  /** Number of consistent placements (capped). Call after compute(). */
  placements(clue: number[], n: number): number {
    return this.cf[n * (clue.length + 1) + clue.length];
  }

  /**
   * For each cell, how many consistent placements fill it. Call after
   * compute(); `out` is filled with the per-cell counts (capped).
   */
  fillCounts(clue: number[], cells: Int8Array, n: number, out: Float64Array): void {
    const m = clue.length;
    const W = m + 1;
    const { cf, cb } = this;
    out.fill(0, 0, n);
    for (let k = 0; k < m; k++) {
      const len = clue[k];
      for (let s = 0; s + len <= n; s++) {
        if (this.preF[s + len] - this.preF[s] !== 0) continue;
        let before: number;
        if (s === 0) {
          if (k !== 0) continue;
          before = 1;
        } else {
          if (cells[s - 1] === FILLED) continue;
          before = cf[(s - 1) * W + k];
        }
        if (before === 0) continue;
        let after: number;
        const e = s + len;
        if (e === n) {
          if (k !== m - 1) continue;
          after = 1;
        } else {
          if (cells[e] === FILLED) continue;
          after = cb[(e + 1) * W + k + 1];
        }
        if (after === 0) continue;
        const ways = Math.min(before * after, COUNT_CAP);
        for (let i = s; i < e; i++) {
          out[i] = Math.min(out[i] + ways, COUNT_CAP);
        }
      }
    }
  }
}

/**
 * Solve one line in place: set every cell all consistent placements agree on.
 * Returns -1 on contradiction, 0 when nothing changed, 1 when cells changed.
 */
function solveLine(
  clue: number[],
  cells: Int8Array,
  n: number,
  work: LineWork,
): number {
  const m = clue.length;
  const W = m + 1;
  if (!work.compute(clue, cells, n)) return -1;
  const { fw, bw } = work;
  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    let canEmpty = false;
    let canFill = false;
    for (let k = 0; k <= m; k++) {
      if (fw[i * W + k] && bw[(i + 1) * W + k]) {
        canEmpty = true;
        break;
      }
    }
    if (!canEmpty) {
      cells[i] = FILLED;
      changed = 1;
      continue;
    }
    for (let k = 0; k < m; k++) {
      const len = clue[k];
      const lo = Math.max(0, i - len + 1);
      const hi = Math.min(i, n - len);
      for (let s = lo; s <= hi; s++) {
        if (work.preF[s + len] - work.preF[s] !== 0) continue;
        const beforeOk =
          s === 0 ? k === 0 : fw[(s - 1) * W + k] && cells[s - 1] !== FILLED;
        if (!beforeOk) continue;
        const e = s + len;
        const afterOk =
          e === n ? k === m - 1 : bw[(e + 1) * W + k + 1] && cells[e] !== FILLED;
        if (afterOk) {
          canFill = true;
          break;
        }
      }
      if (canFill) break;
    }
    if (!canFill) {
      cells[i] = EMPTY;
      changed = 1;
    }
  }
  return changed;
}

/**
 * Enumerate every placement of `clue` consistent with `cells` (length n),
 * as masks over the line (1 = filled). Appends to `out`. Returns false when
 * the count exceeds `cap` (then `out` is incomplete and must be ignored).
 */
function enumeratePlacements(
  clue: number[],
  cells: Int8Array,
  n: number,
  cap: number,
  out: Int8Array[],
): boolean {
  const m = clue.length;
  const cur = new Int8Array(n);
  let count = 0;
  const rec = (k: number, minStart: number): boolean => {
    if (k === m) {
      for (let i = minStart; i < n; i++) if (cells[i] === FILLED) return true;
      out.push(cur.slice());
      count++;
      return count <= cap;
    }
    const len = clue[k];
    for (let s = minStart; s + len <= n; s++) {
      let ok = true;
      for (let i = minStart; i < s; i++) {
        if (cells[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (cells[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (s + len < n && cells[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      if (!rec(k + 1, s + len + 1)) return false;
      for (let i = s; i < s + len; i++) cur[i] = 0;
      if (count > cap) return false;
    }
    return true;
  };
  rec(0, 0);
  return count <= cap;
}

interface Budget {
  used: number;
  limit: number;
  nodes: number;
  nodeLimit: number;
  puzzleStart: number;
  puzzleLimit: number;
}

interface Scratch {
  work: LineWork;
  line: Int8Array;
  fillBuf: Float64Array;
}

/** One puzzle's solver state; cheap to clone for a search branch. */
class Nonogram {
  puzzle: Puzzle;
  grid: Int8Array;
  unknown: number;
  budget: Budget;
  rng: Rng;
  scratch: Scratch;

  constructor(puzzle: Puzzle, budget: Budget, rng: Rng, scratch?: Scratch) {
    this.puzzle = puzzle;
    const { width, height } = puzzle;
    this.grid = new Int8Array(width * height).fill(UNKNOWN);
    this.unknown = width * height;
    this.budget = budget;
    this.rng = rng;
    if (scratch) {
      this.scratch = scratch;
    } else {
      const maxM = Math.max(
        1,
        ...puzzle.rows.map((c) => c.length),
        ...puzzle.cols.map((c) => c.length),
      );
      this.scratch = {
        work: new LineWork(Math.max(width, height), maxM),
        line: new Int8Array(Math.max(width, height)),
        fillBuf: new Float64Array(Math.max(width, height)),
      };
    }
  }

  /** Reset to a blank grid (for a fresh attempt with a new seed). */
  reset(): void {
    this.grid.fill(UNKNOWN);
    this.unknown = this.grid.length;
  }

  clone(): Nonogram {
    // The scratch buffers are shared: a parent never uses them while a child
    // search is running, and every use refills them before reading.
    const copy = new Nonogram(this.puzzle, this.budget, this.rng, this.scratch);
    copy.grid.set(this.grid);
    copy.unknown = this.unknown;
    return copy;
  }

  private enqueue(id: number, queue: number[], inQueue: Uint8Array): void {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  }

  /** True when the run's total budget or this puzzle's share is spent. */
  overBudget(): boolean {
    return (
      this.budget.used > this.budget.limit ||
      this.budget.used - this.budget.puzzleStart > this.budget.puzzleLimit
    );
  }

  /**
   * Propagate the lines in `initial` (and every line their changes touch) to
   * a fixed point. A child node only re-solves the lines its branch touched,
   * since its parent was already at a fixed point.
   */
  propagate(initial: number[]): number {
    const { width, height, rows, cols } = this.puzzle;
    const { work, line } = this.scratch;
    const queue: number[] = [];
    const inQueue = new Uint8Array(width + height);
    for (const id of initial) this.enqueue(id, queue, inQueue);
    let head = 0;
    while (head < queue.length) {
      if (this.overBudget()) return PROP_STUCK;
      const id = queue[head++];
      inQueue[id] = 0;
      if (id < height) {
        // Row id.
        const y = id;
        const base = y * width;
        for (let x = 0; x < width; x++) line[x] = this.grid[base + x];
        this.budget.used++;
        const r = solveLine(rows[y], line, width, work);
        if (r < 0) return PROP_CONTRADICTION;
        if (r > 0) {
          for (let x = 0; x < width; x++) {
            if (line[x] !== this.grid[base + x]) {
              this.grid[base + x] = line[x];
              this.unknown--;
              this.enqueue(height + x, queue, inQueue);
            }
          }
        }
      } else {
        // Column id - height.
        const x = id - height;
        for (let y = 0; y < height; y++) line[y] = this.grid[y * width + x];
        this.budget.used++;
        const r = solveLine(cols[x], line, height, work);
        if (r < 0) return PROP_CONTRADICTION;
        if (r > 0) {
          for (let y = 0; y < height; y++) {
            if (line[y] !== this.grid[y * width + x]) {
              this.grid[y * width + x] = line[y];
              this.unknown--;
              this.enqueue(y, queue, inQueue);
            }
          }
        }
      }
    }
    return this.unknown === 0 ? PROP_SOLVED : PROP_STUCK;
  }

  /** Line ids of every row and column. */
  allLines(): number[] {
    const { width, height } = this.puzzle;
    const out: number[] = [];
    for (let i = 0; i < width + height; i++) out.push(i);
    return out;
  }

  /**
   * The most constrained unsolved lines, most constrained first: fewest
   * unknown cells, rows before columns, lower index first.
   */
  branchCandidates(): { isRow: boolean; idx: number; unknowns: number }[] {
    const { width, height } = this.puzzle;
    const found: { isRow: boolean; idx: number; unknowns: number }[] = [];
    for (let y = 0; y < height; y++) {
      let u = 0;
      const base = y * width;
      for (let x = 0; x < width; x++) if (this.grid[base + x] === UNKNOWN) u++;
      if (u > 0) found.push({ isRow: true, idx: y, unknowns: u });
    }
    for (let x = 0; x < width; x++) {
      let u = 0;
      for (let y = 0; y < height; y++) if (this.grid[y * width + x] === UNKNOWN) u++;
      if (u > 0) found.push({ isRow: false, idx: x, unknowns: u });
    }
    found.sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    return found.slice(0, BRANCH_CANDIDATES);
  }

  /** Copy a line's current cells into the scratch line; returns its length. */
  readLine(isRow: boolean, idx: number): number {
    const { width, height } = this.puzzle;
    const { line } = this.scratch;
    if (isRow) {
      const base = idx * width;
      for (let x = 0; x < width; x++) line[x] = this.grid[base + x];
      return width;
    }
    for (let y = 0; y < height; y++) line[y] = this.grid[y * width + idx];
    return height;
  }

  /**
   * Write a placement mask into a line, returning the crossing line ids whose
   * cells changed (so the child can propagate from them).
   */
  writeLine(isRow: boolean, idx: number, mask: Int8Array, n: number): number[] {
    const { width, height } = this.puzzle;
    const dirty: number[] = [];
    if (isRow) {
      const base = idx * width;
      for (let x = 0; x < n; x++) {
        const value = mask[x] === 1 ? FILLED : EMPTY;
        if (this.grid[base + x] === UNKNOWN) {
          this.grid[base + x] = value;
          this.unknown--;
          dirty.push(height + x);
        }
      }
    } else {
      for (let y = 0; y < n; y++) {
        const value = mask[y] === 1 ? FILLED : EMPTY;
        if (this.grid[y * width + idx] === UNKNOWN) {
          this.grid[y * width + idx] = value;
          this.unknown--;
          dirty.push(y);
        }
      }
    }
    return dirty;
  }

  /**
   * Pick a single cell to branch on inside a line: the unknown cell whose
   * placements split most evenly. Returns the grid index and the value to try
   * first (the more likely one).
   */
  pickCell(isRow: boolean, idx: number): { index: number; value: number } | null {
    const { width } = this.puzzle;
    const { work, line, fillBuf } = this.scratch;
    const clue = isRow ? this.puzzle.rows[idx] : this.puzzle.cols[idx];
    const n = this.readLine(isRow, idx);
    if (!work.compute(clue, line, n)) return null;
    const total = work.placements(clue, n);
    work.fillCounts(clue, line, n, fillBuf);
    let bestCell = -1;
    let bestBalance = Infinity;
    let bestFill = 0;
    for (let i = 0; i < n; i++) {
      if (line[i] !== UNKNOWN) continue;
      const fill = fillBuf[i];
      const balance = Math.max(fill, total - fill);
      if (balance < bestBalance) {
        bestBalance = balance;
        bestCell = i;
        bestFill = fill;
      }
    }
    if (bestCell < 0) return null;
    return {
      index: isRow ? idx * width + bestCell : bestCell * width + idx,
      value: bestFill * 2 >= total ? FILLED : EMPTY,
    };
  }

  /**
   * Depth-first search; returns SEARCH_SOLVED / SEARCH_FAIL / SEARCH_ABORT.
   * `initial` holds the lines to propagate from: the root passes every line,
   * a child only the lines its branch touched.
   */
  searchFrom(initial: number[], depth: number): number {
    this.budget.nodes++;
    const prop = this.propagate(initial);
    if (prop === PROP_CONTRADICTION) return SEARCH_FAIL;
    if (prop === PROP_SOLVED) return SEARCH_SOLVED;
    if (
      this.overBudget() ||
      this.budget.nodes > this.budget.nodeLimit ||
      depth >= MAX_DEPTH
    ) {
      return SEARCH_ABORT;
    }
    const candidates = this.branchCandidates();
    if (candidates.length === 0) return SEARCH_FAIL;

    // Whole-line branching: among the most constrained lines, take the one
    // with the fewest consistent placements, and try each placement in a
    // seeded random order.
    const { work, line } = this.scratch;
    let branchLine: { isRow: boolean; idx: number } | null = null;
    let branchCount = Infinity;
    for (const cand of candidates) {
      const clue = cand.isRow ? this.puzzle.rows[cand.idx] : this.puzzle.cols[cand.idx];
      const n = this.readLine(cand.isRow, cand.idx);
      if (!work.compute(clue, line, n)) return SEARCH_FAIL;
      const count = work.placements(clue, n);
      if (count < branchCount) {
        branchCount = count;
        branchLine = cand;
      }
    }
    if (branchLine !== null && branchCount <= MAX_LINE_PLACEMENTS) {
      const clue = branchLine.isRow
        ? this.puzzle.rows[branchLine.idx]
        : this.puzzle.cols[branchLine.idx];
      const n = this.readLine(branchLine.isRow, branchLine.idx);
      const placements: Int8Array[] = [];
      if (enumeratePlacements(clue, line, n, MAX_LINE_PLACEMENTS, placements)) {
        shuffle(placements, this.rng);
        for (const mask of placements) {
          const child = this.clone();
          const dirty = child.writeLine(branchLine.isRow, branchLine.idx, mask, n);
          const result = child.searchFrom(dirty, depth + 1);
          if (result === SEARCH_SOLVED) {
            this.grid.set(child.grid);
            this.unknown = child.unknown;
            return SEARCH_SOLVED;
          }
          if (result === SEARCH_ABORT) return SEARCH_ABORT;
        }
        return SEARCH_FAIL;
      }
    }

    // No line had few enough placements: branch on one cell of the most
    // constrained line instead.
    const cand = candidates[0];
    const cell = this.pickCell(cand.isRow, cand.idx);
    if (cell === null) return SEARCH_FAIL;
    const first = cell.value;
    const second = first === FILLED ? EMPTY : FILLED;
    for (const value of [first, second]) {
      const child = this.clone();
      child.grid[cell.index] = value;
      child.unknown--;
      const { width, height } = this.puzzle;
      const y = Math.floor(cell.index / width);
      const x = cell.index % width;
      const result = child.searchFrom([y, height + x], depth + 1);
      if (result === SEARCH_SOLVED) {
        this.grid.set(child.grid);
        this.unknown = child.unknown;
        return SEARCH_SOLVED;
      }
      if (result === SEARCH_ABORT) return SEARCH_ABORT;
    }
    return SEARCH_FAIL;
  }

  /**
   * Solve the puzzle, restarting the search with a fresh seed whenever an
   * attempt spends its node budget. True when a grid satisfying every clue
   * was found.
   */
  solve(): boolean {
    this.budget.puzzleStart = this.budget.used;
    for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
      this.reset();
      this.rng.s = (SEED_BASE + attempt * 0x9e3779b9) | 0;
      this.budget.nodes = 0;
      const result = this.searchFrom(this.allLines(), 0);
      if (result === SEARCH_SOLVED) return true;
      if (this.overBudget()) return false;
    }
    return false;
  }

  gridText(): string {
    const { width, height } = this.puzzle;
    const out: string[] = [];
    for (let y = 0; y < height; y++) {
      let row = '';
      const base = y * width;
      for (let x = 0; x < width; x++) {
        row += this.grid[base + x] === FILLED ? '#' : '.';
      }
      out.push(row);
    }
    return out.join('\n') + '\n';
  }
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const budget: Budget = {
    used: 0,
    limit: TOTAL_WORK_LIMIT,
    nodes: 0,
    nodeLimit: NODES_PER_ATTEMPT,
    puzzleStart: 0,
    puzzleLimit: PER_PUZZLE_WORK_LIMIT,
  };
  for (const id of readdirSync(inputDir).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const rng: Rng = { s: SEED_BASE };
    const solver = new Nonogram(puzzle, budget, rng);
    solver.solve();
    // An unsolved puzzle still gets a well-formed answer (unknown cells as
    // empty); it earns nothing, but the run stays valid for the other
    // instances.
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), solver.gridText());
  }
}

main();
