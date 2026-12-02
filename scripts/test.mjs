// Local test harness: generates 10 planted nonograms that require search
// (2 of 15-25, 2 of 20-30, 2 of 40-50, 4 of 60-70), runs ../main.ts against
// them, and reports per-instance time and validity.
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';

const ROOT = new URL('..', import.meta.url).pathname;
const WORK = join(ROOT, '.testwork');
const SIZES = [
  [2, 15, 25], [2, 20, 30], [2, 40, 50], [4, 60, 70],
];

let seed = 0x9e3779b9 | 0;
function rnd(n) {
  // xorshift for determinism
  seed ^= seed << 13; seed |= 0;
  seed ^= seed >>> 17;
  seed ^= seed << 5; seed |= 0;
  return ((seed >>> 0) % n);
}

function cluesOf(grid, w, h) {
  const line = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c) run++; else if (run) { out.push(run); run = 0; }
    }
    if (run) out.push(run);
    return out.length ? out : [0];
  };
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) rows.push(line(Array.from({ length: w }, (_, x) => grid[y * w + x])));
  for (let x = 0; x < w; x++) cols.push(line(Array.from({ length: h }, (_, y) => grid[y * w + x])));
  return { rows, cols };
}

// line solving to a fixed point; returns grid with -1 unknown, 0 empty, 1 filled.
function lineSolve(w, h, rows, cols) {
  const UNKNOWN = -1;
  const g = Array(w * h).fill(UNKNOWN);
  const linePoss = (n, clues) => {
    // generate all placements via DP, intersect results
    const res = [];
    const rec = (i, pos, cur) => {
      if (res.length > 4000) return; // cap
      if (i === clues.length) {
        const tail = Array(n - pos).fill(0);
        res.push(cur.concat(tail));
        return;
      }
      const len = clues[i];
      const rem = clues.slice(i + 1).reduce((a, b) => a + b + 1, 0);
      const maxPos = n - rem - len;
      for (let p = pos; p <= maxPos; p++) {
        const seg = Array(p - pos).fill(0).concat(Array(len).fill(1), p + len < n ? [0] : []);
        rec(i + 1, p + len + 1, cur.concat(seg));
      }
    };
    rec(0, 0, []);
    return res;
  };
  const lines = [];
  for (let y = 0; y < h; y++) lines.push({ cells: Array.from({ length: w }, (_, x) => y * w + x), clues: rows[y] });
  for (let x = 0; x < w; x++) lines.push({ cells: Array.from({ length: h }, (_, y) => y * w + x), clues: cols[x] });
  let changed = true;
  while (changed) {
    changed = false;
    for (const L of lines) {
      const cells = L.cells;
      const known = cells.map((c) => g[c]);
      const poss = linePoss(cells.length, L.clues).filter((p) =>
        p.every((v, i) => known[i] === UNKNOWN || known[i] === v));
      if (poss.length === 0) return null; // contradiction
      for (let i = 0; i < cells.length; i++) {
        if (known[i] !== UNKNOWN) continue;
        const all0 = poss.every((p) => p[i] === 0);
        const all1 = poss.every((p) => p[i] === 1);
        if (all0) { g[cells[i]] = 0; changed = true; }
        else if (all1) { g[cells[i]] = 1; changed = true; }
      }
    }
  }
  return g;
}

function planted(w, h, density) {
  for (;;) {
    const grid = Array.from({ length: w * h }, () => (rnd(100) < density ? 1 : 0));
    const { rows, cols } = cluesOf(grid, w, h);
    const s = lineSolve(w, h, rows, cols);
    // keep only puzzles line-solving alone cannot finish (needs search)
    if (s === null) continue;
    if (s.some((v) => v === -1)) return { w, h, rows, cols };
    rnd(2); // fully line-solved; try again
  }
}

function writePuzzle(dir, p) {
  mkdirSync(dir, { recursive: true });
  const text = [`${p.w} ${p.h}`,
    ...p.rows.map((c) => c.join(' ')),
    ...p.cols.map((c) => c.join(' '))].join('\n') + '\n';
  writeFileSync(join(dir, 'puzzle.txt'), text);
}

function checkSolution(p, text) {
  const lines = text.trim().split('\n');
  if (lines.length !== p.h) return false;
  for (const l of lines) if (l.length !== p.w || /[^#.]/.test(l)) return false;
  const grid = Array.from({ length: p.w * p.h }, (_, i) =>
    lines[Math.floor(i / p.w)][i % p.w] === '#' ? 1 : 0);
  const { rows, cols } = cluesOf(grid, p.w, p.h);
  return JSON.stringify(rows) === JSON.stringify(p.rows) &&
         JSON.stringify(cols) === JSON.stringify(p.cols);
}

rmSync(WORK, { recursive: true, force: true });
const INPUT = join(WORK, 'input');
let i = 0;
const meta = [];
for (const [count, lo, hi] of SIZES) {
  for (let k = 0; k < count; k++) {
    const w = lo + rnd(hi - lo + 1), h = lo + rnd(hi - lo + 1);
    const density = 0.45 + rnd(20) / 100;
    const p = planted(w, h, density);
    const id = `i${String(++i).padStart(3, '0')}`;
    writePuzzle(join(INPUT, id), p);
    meta.push({ id, p });
  }
}
console.error('generated', i, 'puzzles:', meta.map((m) => `${m.id}:${m.p.w}x${m.p.h}`).join(' '));

const t0 = Date.now();
const r = spawnSync('node', [join(ROOT, 'main.ts')], {
  env: { ...process.env, MAKEFUN_INPUT_DIR: INPUT, MAKEFUN_OUTPUT_DIR: join(WORK, 'output') },
  encoding: 'utf8', timeout: 60_000,
});
const wall = (Date.now() - t0) / 1000;
if (r.error) { console.error('RUN ERROR', r.error); process.exit(1); }

let ok = 0;
for (const m of meta) {
  let valid = false, missing = false;
  try {
    valid = checkSolution(m.p, readFileSync(join(WORK, 'output', m.id, 'solution.txt'), 'utf8'));
  } catch { missing = true; }
  console.log(`${m.id} ${m.p.w}x${m.p.h} ${valid ? 'VALID' : missing ? 'MISSING' : 'INVALID'}`);
  if (valid) ok++;
}
console.log(`solved ${ok}/${i}  wall ${wall.toFixed(1)}s`);
process.exit(ok === i ? 0 : 1);
