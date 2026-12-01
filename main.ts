// Two-phase (Kociemba-style) Rubik's Cube solver with deterministic, node-counted search.
// Phase 1 brings the cube into <U,D,R2,L2,F2,B2>; phase 2 solves it inside that group.
// It keeps searching (shorter total lengths only) until a fixed node budget is spent, never the clock.
// cube.mjs is the kit's cubie model (MIT, derived from cubejs, see its header).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, moveName } from './cube.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// Work budget in search nodes per cube, split across six views. Never the clock, so two runs give the same bytes.
const BUDGET = 42000000;

// ---------- move cubies ----------
const MV = [];
for (let m = 0; m < 18; m++) { const c = new Cube().turn(m); MV.push({ cp: c.cp, co: c.co, ep: c.ep, eo: c.eo }); }
const G2MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const G2FACE = [0, 0, 0, 3, 3, 3, 1, 2, 4, 5];

// ---------- coordinates ----------
const NT = 2187, NF = 2048, NS = 495, NP = 40320, NSP = 24;
const masks = [0xF00];
for (let m = 0; m < 4096; m++) { let b = 0; for (let k = 0; k < 12; k++) b += (m >> k) & 1; if (b === 4 && m !== 0xF00) masks.push(m); }
const maskIdx = new Int16Array(4096).fill(-1);
masks.forEach((m, i) => { maskIdx[m] = i; });

const twistMove = new Uint16Array(18 * NT);
const flipMove = new Uint16Array(18 * NF);
const sliceMove = new Uint16Array(18 * NS);
const cpMove = new Uint16Array(10 * NP);
const epMove = new Uint16Array(10 * NP);
const spMove = new Uint8Array(10 * NSP);

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function permRank(a, off, n) { // Lehmer rank of a[off..off+n)
  let r = 0;
  for (let i = 0; i < n - 1; i++) { let c = 0; for (let j = i + 1; j < n; j++) if (a[off + j] < a[off + i]) c++; r += c * FACT[n - 1 - i]; }
  return r;
}
function permUnrank(r, n, out, off) {
  const used = [];
  for (let i = 0; i < n; i++) used.push(i);
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; const q = (r / f) | 0; r -= q * f; out[off + i] = used.splice(q, 1)[0]; }
}

function buildTables() {
  const co = new Array(8), eo = new Array(12), ep = new Array(12), cp = new Array(8);
  for (let m = 0; m < 18; m++) {
    const M = MV[m];
    for (let t = 0; t < NT; t++) {
      let x = t, s = 0;
      for (let i = 6; i >= 0; i--) { co[i] = x % 3; x = (x / 3) | 0; s += co[i]; }
      co[7] = (3 - (s % 3)) % 3;
      let nt = 0;
      for (let i = 0; i < 7; i++) nt = nt * 3 + ((co[M.cp[i]] + M.co[i]) % 3);
      twistMove[m * NT + t] = nt;
    }
    for (let f = 0; f < NF; f++) {
      let x = f, s = 0;
      for (let i = 10; i >= 0; i--) { eo[i] = x & 1; x >>= 1; s += eo[i]; }
      eo[11] = s & 1;
      let nf = 0;
      for (let i = 0; i < 11; i++) nf = nf * 2 + ((eo[M.ep[i]] + M.eo[i]) & 1);
      flipMove[m * NF + f] = nf;
    }
    for (let s = 0; s < NS; s++) {
      const mask = masks[s];
      let a = 0, b = 8;
      for (let i = 0; i < 12; i++) ep[i] = (mask >> i) & 1 ? b++ : a++;
      let nm = 0;
      for (let i = 0; i < 12; i++) if (ep[M.ep[i]] >= 8) nm |= 1 << i;
      sliceMove[m * NS + s] = maskIdx[nm];
    }
  }
  const tmp = new Array(8), tmp2 = new Array(8), t12 = new Array(12);
  for (let g = 0; g < 10; g++) {
    const M = MV[G2MOVES[g]];
    for (let p = 0; p < NP; p++) {
      permUnrank(p, 8, cp, 0);
      for (let i = 0; i < 8; i++) tmp[i] = cp[M.cp[i]];
      cpMove[g * NP + p] = permRank(tmp, 0, 8);
      for (let i = 0; i < 8; i++) tmp2[i] = cp[i];
      for (let i = 0; i < 8; i++) t12[i] = cp[M.ep[i]];
      epMove[g * NP + p] = permRank(t12, 0, 8);
    }
    for (let p = 0; p < NSP; p++) {
      permUnrank(p, 4, t12, 0);
      const nw = [0, 0, 0, 0];
      for (let i = 0; i < 4; i++) nw[i] = t12[M.ep[8 + i] - 8];
      spMove[g * NSP + p] = permRank(nw, 0, 4);
    }
  }
}

function bfs(size, nMoves, tabA, nA, tabB, nB, moveMapA, moveMapB, moveCount) {
  // generic BFS over (a, b) with a in [0,nA), b in [0,nB); returns depth table, index a*nB+b
  const d = new Uint8Array(size).fill(255);
  d[0] = 0;
  let level = 0, filled = 1;
  while (filled < size) {
    let added = 0;
    for (let idx = 0; idx < size; idx++) {
      if (d[idx] !== level) continue;
      const a = (idx / nB) | 0, b = idx - a * nB;
      for (let m = 0; m < moveCount; m++) {
        const ni = tabA[m * nA + a] * nB + tabB[m * nB + b];
        if (d[ni] === 255) { d[ni] = level + 1; added++; }
      }
    }
    if (added === 0) break;
    filled += added;
    level++;
  }
  return d;
}

let pTS, pFS, pCS, pES;
function buildPrune() {
  pTS = bfs(NT * NS, 18, twistMove, NT, sliceMove, NS, null, null, 18);
  pFS = bfs(NF * NS, 18, flipMove, NF, sliceMove, NS, null, null, 18);
  pCS = bfs(NP * NSP, 10, cpMove, NP, spMove, NSP, null, null, 10);
  pES = bfs(NP * NSP, 10, epMove, NP, spMove, NSP, null, null, 10);
}

// ---------- search ----------
let nodes = 0, nodeLimit = 0, aborted = false;
let bestLen = 99, bestSol = null;
const path = new Int8Array(40);
let p1Len = 0;
const cpA = new Int8Array(8), epA = new Int8Array(12);
let start = null; // {co, eo, cp, ep} of the cube being solved

function applyPath(n) {
  const cp = [...start.cp], ep = [...start.ep];
  for (let k = 0; k < n; k++) {
    const M = MV[path[k]];
    const ncp = new Array(8), nep = new Array(12);
    for (let i = 0; i < 8; i++) ncp[i] = cp[M.cp[i]];
    for (let i = 0; i < 12; i++) nep[i] = ep[M.ep[i]];
    for (let i = 0; i < 8; i++) cp[i] = ncp[i];
    for (let i = 0; i < 12; i++) ep[i] = nep[i];
  }
  return { cp, ep };
}

function phase2(cpI, epI, spI, limit, lastFace, depth) {
  // depth = moves used so far in phase 2
  if (++nodes > nodeLimit) { aborted = true; return false; }
  const h = Math.max(pCS[cpI * NSP + spI], pES[epI * NSP + spI]);
  if (h === 0) return true;
  if (depth + h > limit) return false;
  for (let g = 0; g < 10; g++) {
    const f = G2FACE[g];
    if (f === lastFace || f === lastFace - 3) continue;
    path[p1Len + depth] = G2MOVES[g];
    if (phase2(cpMove[g * NP + cpI], epMove[g * NP + epI], spMove[g * NSP + spI], limit, f, depth + 1)) return true;
    if (aborted) return false;
  }
  return false;
}

function leaf(d1, lastMove) {
  const st = applyPath(d1);
  for (let i = 8; i < 12; i++) if (st.ep[i] < 8) return;
  const cpI = permRank(st.cp, 0, 8);
  const epI = permRank(st.ep, 0, 8);
  const sp = [st.ep[8] - 8, st.ep[9] - 8, st.ep[10] - 8, st.ep[11] - 8];
  const spI = permRank(sp, 0, 4);
  p1Len = d1;
  const lastFace = d1 > 0 ? (lastMove / 3) | 0 : -9;
  const maxD2 = bestLen - 1 - d1;
  if (maxD2 < 0) return;
  const h = Math.max(pCS[cpI * NSP + spI], pES[epI * NSP + spI]);
  for (let lim = h; lim <= maxD2; lim++) {
    if (phase2(cpI, epI, spI, lim, lastFace, 0)) {
      bestLen = d1 + lim;
      bestSol = Array.from(path.subarray(0, bestLen));
      return;
    }
    if (aborted) return;
  }
}

function phase1(t, f, s, rem, d1, lastFace) {
  if (++nodes > nodeLimit) { aborted = true; return; }
  const h = Math.max(pTS[t * NS + s], pFS[f * NS + s]);
  if (h > rem) return;
  if (rem === 0) {
    // h === 0 here: in G1
    const lm = path[d1 - 1];
    const lf = (lm / 3) | 0, lp = lm % 3;
    if (d1 > 0 && (lf === 0 || lf === 3 || lp === 1)) return;
    leaf(d1, d1 > 0 ? lm : 0);
    return;
  }
  for (let m = 0; m < 18; m++) {
    const fc = (m / 3) | 0;
    if (fc === lastFace || fc === lastFace - 3) continue;
    path[d1] = m;
    phase1(twistMove[m * NT + t], flipMove[m * NF + f], sliceMove[m * NS + s], rem - 1, d1 + 1, fc);
    if (aborted) return;
  }
}

function cubeCoords(c) {
  let t = 0, f = 0, mask = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + c.co[i];
  for (let i = 0; i < 11; i++) f = f * 2 + c.eo[i];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) mask |= 1 << i;
  return [t, f, maskIdx[mask]];
}

function searchCube(c, budget, bound) {
  start = { cp: c.cp.slice(), ep: c.ep.slice() };
  const [t, f, s] = cubeCoords(c);
  nodes = 0; nodeLimit = budget; aborted = false;
  bestLen = bound; bestSol = null;
  for (let d1 = 0; d1 < bestLen && !aborted; d1++) phase1(t, f, s, d1, 0, -9);
  return bestSol;
}

// ---------- views: the cube, its inverse, and three axis orientations ----------
const FACE_LETTERS = 'URFDLB';
const NORMAL = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function faceletKey(i) {
  const f = (i / 9) | 0, k = i % 9, r = (k / 3) | 0, c = k % 3;
  let p;
  if (f === 0) p = [c - 1, 1, r - 1];
  else if (f === 1) p = [1, 1 - r, 1 - c];
  else if (f === 2) p = [c - 1, 1 - r, 1];
  else if (f === 3) p = [c - 1, -1, 1 - r];
  else if (f === 4) p = [-1, 1 - r, c - 1];
  else p = [1 - c, 1 - r, -1];
  return [...p, ...NORMAL[f]].join(',');
}
const KEY_TO_FACELET = new Map();
for (let i = 0; i < 54; i++) KEY_TO_FACELET.set(faceletKey(i), i);
const faceOfNormal = (n) => NORMAL.findIndex((q) => q[0] === n[0] && q[1] === n[1] && q[2] === n[2]);

function makeRotation(fn) { // fn maps a 3D vector to its rotated vector
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const [x, y, z, nx, ny, nz] = faceletKey(i).split(',').map(Number);
    const p = fn([x, y, z]), n = fn([nx, ny, nz]);
    perm[i] = KEY_TO_FACELET.get([...p, ...n].join(','));
  }
  const faceMap = FACE_LETTERS.split('').map((_, f) => faceOfNormal(fn(NORMAL[f])));
  const inv = [];
  faceMap.forEach((g, f) => { inv[g] = f; });
  return { perm, faceMap, inv };
}
const ROTATIONS = [
  null,
  makeRotation(([x, y, z]) => [-y, x, z]),
  makeRotation(([x, y, z]) => [x, -z, y]),
];

function rotateCube(c, rot) {
  if (rot === null) return c;
  const s = c.toFacelets();
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[rot.perm[i]] = FACE_LETTERS[rot.faceMap[FACE_LETTERS.indexOf(s[i])]];
  return Cube.fromFacelets(out.join(''));
}
function mapMovesBack(moves, rot) {
  if (rot === null) return moves;
  return moves.map((m) => rot.inv[(m / 3) | 0] * 3 + (m % 3));
}
function inverseCube(c) {
  const r = new Cube();
  for (let i = 0; i < 8; i++) { r.cp[c.cp[i]] = i; r.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { r.ep[c.ep[i]] = i; r.eo[c.ep[i]] = c.eo[i]; }
  return r;
}
const invertMoves = (ms) => ms.slice().reverse().map((m) => ((m / 3) | 0) * 3 + (2 - (m % 3)));

function solveAll(cube, perView, order) {
  let best = null, bound = 23;
  const inv = inverseCube(cube);
  for (const [useInv, ri] of order) {
    const base = useInv ? inv : cube;
    const rot = ROTATIONS[ri];
    const view = rotateCube(base, rot);
    const sol = searchCube(view, perView, bound);
    if (sol === null) continue;
    let moves = mapMovesBack(sol, rot);
    if (useInv) moves = invertMoves(moves);
    if (!cube.clone().apply(moves).isSolved()) continue; // never trust a view's answer unchecked
    best = moves; bound = moves.length;
  }
  return best;
}

// ---------- main ----------
buildTables();
buildPrune();
const VIEWS = [[false, 0], [true, 0], [false, 1], [true, 1], [false, 2], [true, 2]];
const PER_VIEW = Math.floor(BUDGET / VIEWS.length);
for (const id of readdirSync(I).sort()) {
  const cube = Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  let sol = solveAll(cube, PER_VIEW, VIEWS);
  if (sol === null) sol = searchCube(cube, 20000000, 30) ?? [];
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), sol.map(moveName).join(' ') + '\n');
}
