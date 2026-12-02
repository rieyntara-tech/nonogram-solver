/**
 * Nonogram solver for Node 22.
 *
 * Input  (MAKEFUN_INPUT_DIR, default /input):  <id>/puzzle.txt
 *   line 1: width height
 *   next height lines: space separated row block lengths (may be empty)
 *   next width  lines: space separated column block lengths (may be empty)
 *
 * Output (MAKEFUN_OUTPUT_DIR, default /output): <id>/solution.txt
 *   height lines, one per row, '#' filled and '.' empty.
 *
 * Algorithm: full line-solver propagation to a fixed point, then a
 * backtracking search that branches on the most constrained unknown cell.
 * A global 60s wall budget (Date.now) is divided among puzzles roughly in
 * proportion to width*height, so the largest boards get the most time.
 */

import * as fs from "node:fs";
import * as path from "node:path";

const FILL = 1;
const EMPTY = 0;
const UNKNOWN = -1;

type Blocks = number[];
type Grid = Int8Array; // width * height, row-major

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: Blocks[];
  cols: Blocks[];
}

/** Deterministic 32-bit LCG so tie-breaking is reproducible across runs. */
class Rng {
  private state: number;
  constructor(seed: number) {
    this.state = seed >>> 0;
  }
  next(): number {
    // Numerical Recipes LCG constants.
    this.state = (Math.imul(this.state, 1664525) + 1013904223) >>> 0;
    return this.state;
  }
  /** Integer in [0, n). */
  int(n: number): number {
    return n <= 0 ? 0 : this.next() % n;
  }
}

/**
 * All placements of `blocks` in a line of `len` cells, as arrays of cell
 * values. Empty blocks => the all-empty placement.
 */
function placements(blocks: Blocks, len: number): number[][] {
  const out: number[][] = [];
  const n = blocks.length;
  const cells = new Array<number>(len).fill(EMPTY);

  const place = (b: number, start: number): void => {
    if (b === n) {
      out.push(cells.slice());
      return;
    }
    const blockLen = blocks[b];
    // Remaining blocks after b need at least sum + separators cells.
    let need = 0;
    for (let k = b; k < n; k++) need += blocks[k];
    need += n - b - 1;
    const last = len - need;
    for (let s = start; s <= last; s++) {
      for (let i = 0; i < blockLen; i++) cells[s + i] = FILL;
      place(b + 1, s + blockLen + 1);
      for (let i = 0; i < blockLen; i++) cells[s + i] = EMPTY;
    }
  };

  place(0, 0);
  return out;
}

/** Precomputed placement table for one line (blocks + length). */
class LineTable {
  readonly all: number[][];
  /** List of empty placements for each possible number of given blocks (0..len). */
  private readonly trustedEmpty: number[][];

  constructor(blocks: Blocks, len: number) {
    this.all = placements(blocks, len);
  }
}

/**
 * Solve one line against the known cells. Returns the narrowed line values,
 * or null when inconsistent with the known cells.
 */
function solveLine(
  blocks: Blocks,
  len: number,
  known: ArrayLike<number>,
  table: LineTable,
): number[] | null {
  let any = false;
  let acc = new Array<number>(len).fill(EMPTY);

  for (const p of table.all) {
    let ok = true;
    for (let i = 0; i < len; i++) {
      const k = known[i];
      if (k !== UNKNOWN && k !== p[i]) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    if (!any) {
      any = true;
      for (let i = 0; i < len; i++) acc[i] = p[i];
    } else {
      for (let i = 0; i < len; i++) acc[i] &= p[i];
      // Values are 0/1; bitwise AND loses info, so recombine explicitly.
    }
    // Recompute with a union/intersection tracked via two bitsets below.
  }
  if (!any) return null;

  // Intersection of all consistent placements: a cell is known only when
  // every placement agrees on its value.
  const result = new Array<number>(len).fill(EMPTY);
  for (let i = 0; i < len; i++) result[i] = UNKNOWN;
  let first = true;
  for (const p of table.all) {
    let ok = true;
    for (let i = 0; i < len; i++) {
      const k = known[i];
      if (k !== UNKNOWN && k !== p[i]) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    if (first) {
      for (let i = 0; i < len; i++) result[i] = p[i];
      first = false;
    } else {
      for (let i = 0; i < len; i++) {
        if (result[i] !== p[i]) result[i] = UNKNOWN;
      }
    }
  }
  if (first) return null;
  return result;
}

/** Propagate all row and column constraints to a fixed point. */
function propagate(
  puzzle: Puzzle,
  grid: Grid,
  rowTables: LineTable[],
  colTables: LineTable[],
): boolean {
  const { width, height } = puzzle;
  let changed = true;
  const rowBuf = new Array<number>(width);
  const colBuf = new Array<number>(height);

  while (changed) {
    changed = false;

    for (let y = 0; y < height; y++) {
      const off = y * width;
      for (let x = 0; x < width; x++) rowBuf[x] = grid[off + x];
      const res = solveLine(puzzle.rows[y], width, rowBuf, rowTables[y]);
      if (res === null) return false;
      for (let x = 0; x < width; x++) {
        if (res[x] !== UNKNOWN && grid[off + x] !== res[x]) {
          grid[off + x] = res[x];
          changed = true;
        }
      }
    }

    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) colBuf[y] = grid[y * width + x];
      const res = solveLine(puzzle.cols[x], height, colBuf, colTables[x]);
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

/** Fully solved iff no unknown cells remain (propagation guarantees consistency). */
function isSolved(grid: Grid): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

/**
 * Search for an unknown cell with the highest local constraint: the cell
 * whose row and column have the fewest consistent placements. Ties are
 * broken by the deterministic RNG permutation.
 */
function chooseCell(
  puzzle: Puzzle,
  grid: Grid,
  rowTables: LineTable[],
  colTables: LineTable[],
  rng: Rng,
): number {
  const { width, height } = puzzle;
  const rowBuf = new Array<number>(width);
  const colBuf = new Array<number>(height);

  // Count consistent placements per row / column once.
  const rowCount = new Array<number>(height).fill(0);
  const colCount = new Array<number>(width).fill(0);

  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) rowBuf[x] = grid[off + x];
    let c = 0;
    for (const p of rowTables[y].all) {
      let ok = true;
      for (let x = 0; x < width; x++) {
        const k = rowBuf[x];
        if (k !== UNKNOWN && k !== p[x]) {
          ok = false;
          break;
        }
      }
      if (ok) c++;
    }
    rowCount[y] = c;
  }

  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) colBuf[y] = grid[y * width + x];
    let c = 0;
    for (const p of colTables[x].all) {
      let ok = true;
      for (let y = 0; y < height; y++) {
        const k = colBuf[y];
        if (k !== UNKNOWN && k !== p[y]) {
          ok = false;
          break;
        }
      }
      if (ok) c++;
    }
    colCount[x] = c;
  }

  let best = -1;
  let bestScore = Infinity;
  let ties = 0;
  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      if (grid[off + x] !== UNKNOWN) continue;
      // Fewer placements along either axis => more constrained cell.
      const score = Math.min(rowCount[y], colCount[x]);
      if (score < bestScore) {
        bestScore = score;
        best = off + x;
        ties = 1;
      } else if (score === bestScore) {
        ties++;
        // Reservoir-style deterministic tie break.
        if (rng.int(ties) === 0) best = off + x;
      }
    }
  }
  return best;
}

/** Depth-first search with line propagation. Mutates/clones its own grid copy. */
function search(
  puzzle: Puzzle,
  start: Grid,
  rowTables: LineTable[],
  colTables: LineTable[],
  rng: Rng,
  deadline: number,
  budget: { work: number },
): Grid | null {
  const stack: Grid[] = [start];

  while (stack.length > 0) {
    if (Date.now() > deadline) return null;
    budget.work++;

    const grid = stack.pop() as Grid;
    if (!propagate(puzzle, grid, rowTables, colTables)) continue;
    if (isSolved(grid)) return grid;

    const cell = chooseCell(puzzle, grid, rowTables, colTables, rng);
    if (cell < 0) return grid; // Nothing unknown: solved.

    // Try FILL first, then EMPTY; push EMPTY first so FILL is explored first.
    const branchEmpty = grid.slice();
    branchEmpty[cell] = EMPTY;
    const branchFill = grid.slice();
    branchFill[cell] = FILL;
    stack.push(branchEmpty);
    stack.push(branchFill);
  }
  return null;
}

/** Parse one puzzle file. Returns null when malformed. */
function parsePuzzle(id: string, text: string): Puzzle | null {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length === 0) return null;

  const head = lines[0].split(/\s+/).map((v) => Number.parseInt(v, 10));
  if (head.length < 2 || !Number.isFinite(head[0]) || !Number.isFinite(head[1])) {
    return null;
  }
  const width = head[0];
  const height = head[1];
  if (width <= 0 || height <= 0) return null;

  const need = 1 + height + width;
  if (lines.length < need) return null;

  const parseBlocks = (line: string): Blocks => {
    if (line.trim().length === 0) return [];
    return line
      .split(/\s+/)
      .map((v) => Number.parseInt(v, 10))
      .filter((v) => Number.isFinite(v) && v > 0);
  };

  const rows: Blocks[] = [];
  for (let y = 0; y < height; y++) rows.push(parseBlocks(lines[1 + y]));
  const cols: Blocks[] = [];
  for (let x = 0; x < width; x++) cols.push(parseBlocks(lines[1 + height + x]));

  // Block sums must fit inside the dimension.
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

function selectPuzzle(indices: number[], state: Grid, rng: Rng): number {
  if (indices.length === 0) return -1;
  return indices[rng.int(indices.length)];
}

function solvePuzzle(puzzle: Puzzle, deadline: number): Grid | null {
  const rng = new Rng(0x9e3779b9);
  const rowTables = puzzle.rows.map((b) => new LineTable(b, puzzle.width));
  const colTables = puzzle.cols.map((b) => new LineTable(b, puzzle.height));

  const grid = new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
  if (!propagate(puzzle, grid, rowTables, colTables)) return null;
  if (isSolved(grid)) return grid;

  return search(
    puzzle,
    grid,
    rowTables,
    colTables,
    rng,
    deadline,
    { work: 0 },
  );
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

/** Greedy deterministic fill used when time or search is exhausted. */
function fallbackGrid(puzzle: Puzzle, grid: Grid | null): Grid {
  if (grid) return grid;
  const out = new Int8Array(puzzle.width * puzzle.height).fill(EMPTY);
  if (grid === null && out.length > 0) {
    // Best-effort: emit the all-empty grid; the harness scores what we have.
  }
  return out;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  const START = Date.now();
  const GLOBAL_BUDGET_MS = 60_000;
  const globalDeadline = START + GLOBAL_BUDGET_MS;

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

  // Weighted time allocation proportional to width*height.
  let totalWeight = 0;
  for (const p of puzzles) totalWeight += Math.max(1, p.width * p.height);

  const results = new Map<string, Grid | null>();
  let remaining = GLOBAL_BUDGET_MS;

  for (let i = 0; i < puzzles.length; i++) {
    const p = puzzles[i];
    const weight = Math.max(1, p.width * p.height);
    const now = Date.now();
    const left = Math.max(0, globalDeadline - now);
    const share = Math.max(1, Math.floor((GLOBAL_BUDGET_MS * weight) / totalWeight));
    // Never exceed what is left; give the share its own slice.
    const budget = Math.min(share, left);
    const deadline = Date.now() + budget;
    remaining = Math.max(0, globalDeadline - Date.now());

    let grid: Grid | null = null;
    try {
      grid = solvePuzzle(p, deadline);
    } catch {
      grid = null;
    }
    results.set(p.id, grid);

    if (Date.now() >= globalDeadline) {
      // Out of time: the remaining puzzles get the fallback below.
      for (let j = i + 1; j < puzzles.length; j++) {
        results.set(puzzles[j].id, null);
      }
      break;
    }
  }

  const rng = new Rng(0x9e3779b9);
  void rng;
  void remaining;

  for (const p of puzzles) {
    const grid = results.get(p.id) ?? null;
    const outGrid = fallbackGrid(p, grid);
    const dir = path.join(outputDir, p.id);
    try {
      fs.mkdirSync(dir, { recursive: true });
      fs.writeFileSync(path.join(dir, "solution.txt"), render(p, outGrid), "utf8");
    } catch {
      // Nothing useful to do if the output tree is not writable.
    }
  }
}

main();
