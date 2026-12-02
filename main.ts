/**
 * Nonogram solver for Node 22 — memory-light, exact line solver.
 *
 * Input  (MAKEFUN_INPUT_DIR, default /input):  <id>/puzzle.txt
 *   line 1: width height
 *   next height lines: space separated row block lengths (may be empty)
 *   next width  lines: space separated column block lengths (may be empty)
 *
 * Output (MAKEFUN_OUTPUT_DIR, default /output): <id>/solution.txt
 *   height lines, one per row, '#' filled and '.' empty.
 *
 * Line solver: exact DP over block/cell positions. For a line of length L
 * with k blocks, suffix feasibility table F[b][s] = "blocks b..k-1 can fill
 * cells s..L-1 consistently with the known cells". A forward reach pass
 * marks, per cell, whether it can be FILL and/or EMPTY in some completion.
 * Memory: O(k*L) per line, never materializes placements.
 *
 * Search: propagation to fixed point, then backtracking branching on the
 * unknown cell whose row+column have the fewest unknowns. Grid is a
 * flat Int8Array; the search stack holds cheap typed-array copies.
 * Global 60s wall budget split across puzzles by area (largest first).
 * Deterministic: fixed-seed LCG for tie-breaking only.
 */

import * as fs from "node:fs";
import * as path from "node:path";

const FILL = 1;
const EMPTY = 0;
const UNKNOWN = -1;

type Blocks = number[];
type Grid = Int8Array;

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: Blocks[];
  cols: Blocks[];
  workBudget?: number;
}

/** Deterministic 32-bit LCG (Numerical Recipes constants). */
class Rng {
  private state: number;
  constructor(seed: number) {
    this.state = seed >>> 0;
  }
  next(): number {
    this.state = (Math.imul(this.state, 1664525) + 1013904223) >>> 0;
    return this.state;
  }
  int(n: number): number {
    return n <= 0 ? 0 : this.next() % n;
  }
}

/**
 * Exact, memory-light line solver.
 * known: current cell values (UNKNOWN allowed). Returns null on contradiction.
 * Result per cell: FILL / EMPTY / UNKNOWN (both possible).
 */
function solveLine(
  blocks: Blocks,
  len: number,
  known: ArrayLike<number>,
): Int8Array | null {
  const k = blocks.length;

  // suffix[b * (len + 1) + s] = blocks b..k-1 can occupy cells s..len-1.
  const W = len + 1;
  const suffix = new Uint8Array((k + 1) * W);
  // Base: no blocks left => rest must contain no known FILL.
  for (let s = len; s >= 0; s--) {
    let ok = true;
    for (let i = s; i < len; i++) {
      if (known[i] === FILL) {
        ok = false;
        break;
      }
    }
    suffix[k * W + s] = ok ? 1 : 0;
    if (!ok) break; // once false for larger s, stays false for smaller? No — smaller s includes MORE cells, so if false at s it is false for all s' < s.
  }
  // (The loop above already breaks correctly: falseness only accumulates
  // as s decreases because more cells are checked. But to stay exact we
  // recompute anyway — len <= 70, cost trivial.)
  for (let s = len; s >= 0; s--) {
    let ok = true;
    for (let i = s; i < len; i++) {
      if (known[i] === FILL) {
        ok = false;
        break;
      }
    }
    suffix[k * W + s] = ok ? 1 : 0;
  }

  for (let b = k - 1; b >= 0; b--) {
    const bl = blocks[b];
    for (let s = len; s >= 0; s--) {
      let ok = false;
      // Option 1: cell s empty, block b starts at s+1 or later.
      if (s < len && known[s] !== FILL && suffix[b * W + (s + 1)]) ok = true;
      // Option 2: block b occupies s..s+bl-1.
      if (!ok && s + bl <= len) {
        let fits = true;
        for (let i = s; i < s + bl; i++) {
          if (known[i] === EMPTY) {
            fits = false;
            break;
          }
        }
        if (fits) {
          const after = s + bl;
          if (after === len) {
            ok = b === k - 1 ? suffix[k * W + len] === 1 : false;
          } else if (known[after] !== FILL) {
            ok = suffix[(b + 1) * W + (after + 1)] === 1;
          }
        }
      }
      suffix[b * W + s] = ok ? 1 : 0;
    }
  }

  if (!suffix[0]) return null; // No feasible arrangement at all.

  // Forward reach marking.
  const canFill = new Uint8Array(len);
  const canEmpty = new Uint8Array(len);
  // reach[b][s]: a partial arrangement of blocks 0..b-1 ending at s is
  // consistent AND extendable (suffix feasible).
  const reach = new Uint8Array((k + 1) * W);
  reach[0] = 1;
  for (let b = 0; b <= k; b++) {
    for (let s = 0; s <= len; s++) {
      if (!reach[b * W + s]) continue;
      if (b === k) {
        // All blocks placed: cells s..len-1 must be empty (no FILL) —
        // already guaranteed by suffix[k][s].
        for (let i = s; i < len; i++) canEmpty[i] = 1;
        continue;
      }
      const bl = blocks[b];
      // Option 1: leave cell s empty (only if the skip is extendable).
      if (s < len && known[s] !== FILL && suffix[b * W + (s + 1)]) {
        canEmpty[s] = 1;
        reach[b * W + (s + 1)] = 1;
      }
      // Option 2: place block b at s.
      if (s + bl <= len) {
        let fits = true;
        for (let i = s; i < s + bl; i++) {
          if (known[i] === EMPTY) {
            fits = false;
            break;
          }
        }
        if (fits) {
          const after = s + bl;
          if (after === len) {
            if (b === k - 1 && suffix[k * W + len]) {
              for (let i = s; i < s + bl; i++) canFill[i] = 1;
              reach[k * W + len] = 1;
            }
          } else if (known[after] !== FILL && suffix[(b + 1) * W + (after + 1)]) {
            for (let i = s; i < s + bl; i++) canFill[i] = 1;
            canEmpty[after] = 1;
            reach[(b + 1) * W + (after + 1)] = 1;
          }
        }
      }
    }
  }

  const out = new Int8Array(len);
  for (let i = 0; i < len; i++) {
    if (canFill[i] && canEmpty[i]) out[i] = UNKNOWN;
    else if (canFill[i]) out[i] = FILL;
    else if (canEmpty[i]) out[i] = EMPTY;
    else return null; // Neither possible => contradiction.
  }
  return out;
}

/** Propagate all row and column constraints to a fixed point. */
function propagate(
  puzzle: Puzzle,
  grid: Grid,
  lineBuf: Int8Array,
): boolean {
  const { width, height } = puzzle;
  let changed = true;

  while (changed) {
    changed = false;

    for (let y = 0; y < height; y++) {
      const off = y * width;
      const res = solveLine(puzzle.rows[y], width, grid.subarray(off, off + width));
      if (res === null) return false;
      for (let x = 0; x < width; x++) {
        if (res[x] !== UNKNOWN && grid[off + x] !== res[x]) {
          grid[off + x] = res[x];
          changed = true;
        }
      }
    }

    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) lineBuf[y] = grid[y * width + x];
      const res = solveLine(puzzle.cols[x], height, lineBuf);
      if (res === null) return false;
      for (let y = 0; y < height; y++) {
        const idx = y * width + x;
        if (res[y] !== UNKNOWN && grid[idx] !== res[y]) {
          grid[idx] = res[y];
          changed = true;
        }
      }
    }
  }
  return true;
}

function isSolved(grid: Grid): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

/**
 * Most constrained line = smallest slack (cells not fixed by block lengths).
 * Returns {line, cells} where cells are its unknown indices, or null.
 */
/**
 * Work-accounted search. The kit requires byte-identical output across two
 * executions, so the budget is spent by WORK (line-solve invocations), never
 * by the wall clock. A global work counter is shared by all puzzles.
 */

let WORK_USED = 0;
let WORK_CAP = 2_200_000; // ~35 s lokal pada ~106k unit/s; aman di bawah 60 s

function workLeft(): boolean {
  return WORK_USED < WORK_CAP;
}

/** Propagate to fixed point, counting every line solve as work. */
function propagateW(
  puzzle: Puzzle,
  grid: Grid,
  lineBuf: Int8Array,
  trail: number[] | null,
): boolean {
  const { width, height } = puzzle;
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < height; y++) {
      WORK_USED++;
      const off = y * width;
      const res = solveLine(puzzle.rows[y], width, grid.subarray(off, off + width));
      if (res === null) return false;
      for (let x = 0; x < width; x++) {
        if (res[x] !== UNKNOWN && grid[off + x] !== res[x]) {
          if (trail) trail.push(off + x);
          grid[off + x] = res[x];
          changed = true;
        }
      }
    }
    for (let x = 0; x < width; x++) {
      WORK_USED++;
      for (let y = 0; y < height; y++) lineBuf[y] = grid[y * width + x];
      const res = solveLine(puzzle.cols[x], height, lineBuf);
      if (res === null) return false;
      for (let y = 0; y < height; y++) {
        const idx = y * width + x;
        if (res[y] !== UNKNOWN && grid[idx] !== res[y]) {
          if (trail) trail.push(idx);
          grid[idx] = res[y];
          changed = true;
        }
      }
    }
  }
  return true;
}

/** Unknown cell with the smallest row+col slack; adjacency breaks ties. */
function pickBranchCell(puzzle: Puzzle, grid: Grid): number {
  const { width, height } = puzzle;
  const rowSlack = new Int32Array(height);
  const colSlack = new Int32Array(width);
  for (let y = 0; y < height; y++) {
    const b = puzzle.rows[y];
    let sum = 0;
    for (const v of b) sum += v;
    rowSlack[y] = width - sum - Math.max(0, b.length - 1);
  }
  for (let x = 0; x < width; x++) {
    const b = puzzle.cols[x];
    let sum = 0;
    for (const v of b) sum += v;
    colSlack[x] = height - sum - Math.max(0, b.length - 1);
  }
  let best = -1;
  let bestScore = Number.MAX_SAFE_INTEGER;
  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      const idx = off + x;
      if (grid[idx] !== UNKNOWN) continue;
      let adj = 0;
      if (x > 0 && grid[idx - 1] !== UNKNOWN) adj++;
      if (x < width - 1 && grid[idx + 1] !== UNKNOWN) adj++;
      if (y > 0 && grid[idx - width] !== UNKNOWN) adj++;
      if (y < height - 1 && grid[idx + width] !== UNKNOWN) adj++;
      const score = (rowSlack[y] + colSlack[x]) * 8 - adj;
      if (score < bestScore) {
        bestScore = score;
        best = idx;
      }
    }
  }
  return best;
}

/**
 * Depth-first search: propagate, then at each node try failed-literal
 * reduction on the branch cell (a value that contradicts is assigned
 * directly), otherwise branch on both values. All assignments ride the
 * trail and are undone on failure; a successful node keeps its trail.
 */
function dfs(
  puzzle: Puzzle,
  grid: Grid,
  trail: number[],
  lineBuf: Int8Array,
): boolean {
  if (!workLeft()) return false;

  const mark = trail.length;
  let consistent = propagateW(puzzle, grid, lineBuf, trail);

  if (consistent && isSolved(grid)) return true; // keep the solution

  if (consistent) {
    // Failed-literal loop on the branch cell.
    for (;;) {
      if (!workLeft()) break;
      const cell = pickBranchCell(puzzle, grid);
      if (cell < 0) break;
      // Probe FILL.
      let g = grid.slice() as Grid;
      g[cell] = FILL;
      WORK_USED += 2;
      const fillOk = propagateW(puzzle, g, lineBuf, null);
      if (!fillOk) {
        trail.push(cell);
        grid[cell] = EMPTY;
        consistent = propagateW(puzzle, grid, lineBuf, trail);
        if (!consistent) break;
        if (isSolved(grid)) return true;
        continue;
      }
      // Probe EMPTY.
      g = grid.slice() as Grid;
      g[cell] = EMPTY;
      const emptyOk = propagateW(puzzle, g, lineBuf, null);
      if (!emptyOk) {
        trail.push(cell);
        grid[cell] = FILL;
        consistent = propagateW(puzzle, grid, lineBuf, trail);
        if (!consistent) break;
        if (isSolved(grid)) return true;
        continue;
      }
      // Both feasible: real branch (FILL first).
      let solved = false;
      for (const val of [FILL, EMPTY]) {
        trail.push(cell);
        grid[cell] = val;
        if (dfs(puzzle, grid, trail, lineBuf)) return true; // keep the solution
        trail.pop();
        grid[cell] = UNKNOWN;
      }
      if (!solved) break;
    }
  }

  // Failure: undo everything this node changed.
  while (trail.length > mark) {
    grid[trail.pop() as number] = UNKNOWN;
  }
  return false;
}

function solvePuzzle(puzzle: Puzzle, grid: Grid, lineBuf: Int8Array): boolean {
  if (!propagateW(puzzle, grid, lineBuf, null)) return false;
  if (isSolved(grid)) return true;
  const trail: number[] = [];
  return dfs(puzzle, grid, trail, lineBuf);
}

/** Parse one puzzle file. Returns null when malformed. */
function parsePuzzle(id: string, text: string): Puzzle | null {
  // Keep empty lines: a blank line is a legitimate clue line (a row or
  // column with no blocks). Only trailing blank lines are dropped.
  const raw = text.split(/\r?\n/);
  while (raw.length > 0 && raw[raw.length - 1].trim() === "") raw.pop();
  if (raw.length === 0) return null;

  let start = 0;
  while (start < raw.length && raw[start].trim() === "") start++;
  if (start >= raw.length) return null;

  const head = raw[start].trim().split(/\s+/).map((v) => Number.parseInt(v, 10));
  if (head.length < 2 || !Number.isFinite(head[0]) || !Number.isFinite(head[1])) {
    return null;
  }
  const width = head[0];
  const height = head[1];
  if (width <= 0 || height <= 0) return null;

  const need = start + 1 + height + width;
  if (raw.length < need) return null;

  const parseBlocks = (line: string): Blocks => {
    const t = line.trim();
    if (t.length === 0) return [];
    return t
      .split(/\s+/)
      .map((v) => Number.parseInt(v, 10))
      .filter((v) => Number.isFinite(v) && v > 0);
  };

  const rows: Blocks[] = [];
  for (let y = 0; y < height; y++) rows.push(parseBlocks(raw[start + 1 + y]));
  const cols: Blocks[] = [];
  for (let x = 0; x < width; x++) cols.push(parseBlocks(raw[start + 1 + height + x]));

  for (const r of rows) {
    let sum = 0;
    for (const b of r) sum += b;
    if (sum + Math.max(0, r.length - 1) > width) return null;
  }
  for (const c of cols) {
    let sum = 0;
    for (const b of c) sum += b;
    if (sum + Math.max(0, c.length - 1) > height) return null;
  }

  return { id, width, height, rows, cols };
}

function render(puzzle: Puzzle, grid: Grid): string {
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = "";
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === FILL ? "#" : ".";
    }
    lines.push(line);
  }
  return lines.join("\n") + "\n";
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";

  let entries: fs.Dirent[] = [];
  try {
    entries = fs.readdirSync(inputDir, { withFileTypes: true });
  } catch {
    return;
  }

  const ids = entries
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();

  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    const file = path.join(inputDir, id, "puzzle.txt");
    try {
      const text = fs.readFileSync(file, "utf8");
      const parsed = parsePuzzle(id, text);
      if (parsed) puzzles.push(parsed);
    } catch {
      // Skip unreadable puzzle directories.
    }
  }
  if (puzzles.length === 0) return;

  // Deterministic two-round work budget (work, never wall clock — the kit
  // requires byte-identical output across executions).
  // Smallest first: bank cheap answers, then spend what is left.
  puzzles.sort((a, b) => a.width * a.height - b.width * b.height);
  const solved = new Map<string, boolean>();
  const grids = new Map<string, Int8Array>();
  const runPuzzle = (p: Puzzle, budget: number): void => {
    WORK_CAP = WORK_USED + budget;
    const grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
    const lineBuf = new Int8Array(Math.max(p.width, p.height));
    let ok = false;
    try {
      ok = solvePuzzle(p, grid, lineBuf);
    } catch {
      ok = false;
    }
    solved.set(p.id, ok);
    grids.set(p.id, grid);
  };
  const writeOut = (p: Puzzle): void => {
    const dir = path.join(outputDir, p.id);
    fs.mkdirSync(dir, { recursive: true });
    const g = grids.get(p.id) ?? new Int8Array(p.width * p.height).fill(UNKNOWN);
    fs.writeFileSync(path.join(dir, "solution.txt"), render(p, g), "utf8");
  };

  // Round 1: a small equal slice each.
  for (const p of puzzles) runPuzzle(p, 200_000);
  // Round 2: unsolved puzzles share what is left, equally.
  const unsolved = puzzles.filter((p) => !solved.get(p.id));
  if (unsolved.length > 0) {
    const left = Math.max(0, 2_200_000 - WORK_USED);
    const each = Math.floor(left / unsolved.length);
    if (each > 0) for (const p of unsolved) runPuzzle(p, each);
  }
  // Write answers for every puzzle (sorted order, deterministic).
  for (const p of puzzles) writeOut(p);
}

main();
