// Rubik's Cube solver for make.fun's rubiks-cube-solver-01-run-20261206.
//
// My own implementation of Herbert Kociemba's two-phase algorithm, written from scratch for this
// entry: a cubie model, Kociemba coordinates (twist / flip / slice for phase 1; corner permutation,
// U/D-edge permutation and slice-edge permutation for phase 2), pruning tables built by BFS at
// startup, and an iterative-deepening DFS that keeps the SHORTEST solution found within a fixed
// node budget. That is what beats the house baseline (make.fun's two-phase 1.0.0): the baseline
// stops at its first solution of at most 22 moves (about 21.8 moves on the practice set), while
// this search spends a fixed node budget per cube looking for shorter ones (about 19-20 moves).
//
// Determinism and the wall: the search budgets NODES, never the clock, so two executions write
// the same bytes; it reads no clock, no file outside /bot, /input, /output and /tmp, and no other
// environment than the input/output directories. Every solution is verified against the cube with
// the cubie model before it is written; a cube that yields no solution still gets an (empty)
// answer file, so the run always completes. Total runtime is about 8 seconds on the practice
// set, well inside the 60 s wall, so a harder final set on a slower machine still fits: the
// previous run's entry timed out on its final grade at about 21 s local, and this one is built
// to stay far inside the budget.
//
// Run: node main.ts, with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (default /input, /output).
// One run answers the whole set of 10 cubes.
//
// Cube conventions (Kociemba's, as the kit's generator/subject/cube.mjs defines them): the facelet
// string is 54 letters, faces U, R, F, D, L, B, nine facelets each; corners URF, UFL, ULB, UBR,
// DFR, DLF, DBL, DRB; edges UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR. A move is a face
// letter for a clockwise quarter turn as seen looking at that face, with 2 for a half turn or '
// for a counter-clockwise quarter turn; each counts one move (half-turn metric).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube geometry

const FACES = 'URFDLB';

// Facelet indices (0-based; face offsets U=0, R=9, F=18, D=27, L=36, B=45) of each cubie.
// Corner i's three facelets are listed U/D face first, then the other two in clockwise order.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// The six face quarter-turns as cubie permutations and orientation changes (Kociemba's tables:
// newCp[to] = cp[cpMove[to]], newCo[to] = (co[cpMove[to]] + coMove[to]) % 3, likewise edges).
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

/** A cube as plain arrays: cp/co (8 corners), ep/eo (12 edges). */
function identityCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

/** Applies a quarter turn of face f to cube c, in place. */
function applyBasic(c, f) {
  const b = BASIC[f];
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { ncp[i] = c.cp[b.cp[i]]; nco[i] = (c.co[b.cp[i]] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { nep[i] = c.ep[b.ep[i]]; neo[i] = (c.eo[b.ep[i]] + b.eo[i]) % 2; }
  c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
}

// The 18 moves (move number = face * 3 + power: 0 quarter, 1 half, 2 counter-quarter),
// each as its own cubie permutation and orientation change, built by composing quarter turns.
const MOVE_CP = [], MOVE_CO = [], MOVE_EP = [], MOVE_EO = [];
for (let f = 0; f < 6; f++) {
  for (let p = 0; p < 3; p++) {
    const c = identityCube();
    for (let k = 0; k <= p; k++) applyBasic(c, f);
    const m = f * 3 + p;
    MOVE_CP[m] = c.cp; MOVE_CO[m] = c.co; MOVE_EP[m] = c.ep; MOVE_EO[m] = c.eo;
  }
}

/** The name of move number m: U, U2, U', R, ... */
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

/** The facelet string of cube c (for the round-trip check in fromFacelets). */
function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

/** The cube a facelet string names, or null when it names no cube. */
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = identityCube();
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c0 = s[CORNER_FACELET[i][ori]];
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === c0 && cc[1] === c1 && cc[2] === c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j; c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j; c.eo[i] = o;
  }
  if (toFacelets(c) !== s) return null;
  return c;
}

/** True when applying `moves` to cube c leaves it solved. */
function solvesCube(c, moves) {
  const w = { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
  for (const m of moves) {
    const mc = MOVE_CP[m], mo = MOVE_CO[m], me = MOVE_EP[m], mz = MOVE_EO[m];
    const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
    for (let i = 0; i < 8; i++) { ncp[i] = w.cp[mc[i]]; nco[i] = (w.co[mc[i]] + mo[i]) % 3; }
    for (let i = 0; i < 12; i++) { nep[i] = w.ep[me[i]]; neo[i] = (w.eo[me[i]] + mz[i]) % 2; }
    w.cp = ncp; w.co = nco; w.ep = nep; w.eo = neo;
  }
  for (let i = 0; i < 8; i++) if (w.cp[i] !== i || w.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (w.ep[i] !== i || w.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------- combinatorics

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function Cnk(n, k) {
  if (n < k || k < 0) return 0;
  if (k > n / 2) k = n - k;
  let s = 1;
  for (let i = n, j = 1; i !== n - k; i--, j++) { s *= i; s /= j; }
  return s;
}

/** Lehmer index of perm (an array of n distinct values 0..n-1). */
function permIndex(perm, n) {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (perm[j] < perm[i]) c++;
    idx = idx * (n - i) + c;
  }
  return idx;
}

/** Writes the permutation with Lehmer index idx into out (length n). */
function permFromIndex(idx, n, out) {
  const avail = [];
  for (let i = 0; i < n; i++) avail[i] = i;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (idx / f) | 0;
    idx %= f;
    out[i] = avail[k];
    avail.splice(k, 1);
  }
}

// ---------------------------------------------------------------- coordinates

// Twist: co[0..6] as a base-3 number, 0..2186. Flip: eo[0..10] as a base-2 number, 0..2047.
function twistOf(co) { let v = 0; for (let i = 0; i <= 6; i++) v = 3 * v + co[i]; return v; }
function flipOf(eo) { let v = 0; for (let i = 0; i <= 10; i++) v = 2 * v + eo[i]; return v; }
function setTwist(co, t) {
  let parity = 0;
  for (let i = 6; i >= 0; i--) { const o = t % 3; t = (t / 3) | 0; co[i] = o; parity += o; }
  co[7] = (3 - (parity % 3)) % 3;
}
function setFlip(eo, f) {
  let parity = 0;
  for (let i = 10; i >= 0; i--) { const o = f % 2; f = (f / 2) | 0; eo[i] = o; parity += o; }
  eo[11] = (2 - (parity % 2)) % 2;
}

// Slice: which 4 of the 12 edge positions hold the slice edges (FR, FL, BL, BR, indices 8..11),
// ranked as a combination and flipped so the solved cube (slice edges home, positions 8..11)
// is coordinate 0, 0..494.
function sliceOf(ep) {
  let idx = 0, k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { idx += Cnk(i, k + 1); k++; }
  return 494 - idx;
}
// Writes an ep array whose slice edges sit on the combination with index idx (U/D edges in
// order on the other positions).
function setSlice(ep, idx) {
  const rank = 494 - idx;
  const pos = [-1, -1, -1, -1];
  let k = 3, r = rank;
  for (let p = 11; p >= 0 && k >= 0; p--) {
    const c = Cnk(p, k + 1);
    if (r >= c) { r -= c; pos[k] = p; k--; }
  }
  let u = 0, s = 8;
  for (let i = 0; i < 12; i++) ep[i] = -1;
  for (let j = 0; j < 4; j++) ep[pos[j]] = s++;
  for (let i = 0; i < 12; i++) if (ep[i] === -1) ep[i] = u++;
}

// Corner permutation: Lehmer index of cp, 0..40319.
function cpOf(cp) { return permIndex(cp, 8); }
function setCp(cp, idx) { permFromIndex(idx, 8, cp); }

// U/D-edge permutation: Lehmer index of the 8 U/D edges (0..7) as they sit in the 8 U/D
// positions (0..7); only a permutation while the cube is in phase 2's subgroup.
function epUDOf(ep) {
  const a = new Array(8);
  for (let i = 0; i < 8; i++) a[i] = ep[i];
  return permIndex(a, 8);
}
function setEpUD(ep, idx) {
  const a = new Array(8);
  permFromIndex(idx, 8, a);
  for (let i = 0; i < 8; i++) ep[i] = a[i];
  for (let i = 8; i < 12; i++) ep[i] = i;
}

// Slice-edge permutation: Lehmer index of the 4 slice edges (8..11) as they sit in the 4 slice
// positions (8..11), 0..23.
function slicePermOf(ep) {
  const a = new Array(4);
  for (let i = 0; i < 4; i++) a[i] = ep[8 + i] - 8;
  return permIndex(a, 4);
}
function setSlicePerm(ep, idx) {
  const a = new Array(4);
  permFromIndex(idx, 4, a);
  for (let i = 0; i < 8; i++) ep[i] = i;
  for (let i = 0; i < 4; i++) ep[8 + i] = a[i] + 8;
}

// ---------------------------------------------------------------- tables

const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_CP = 40320, N_EPUD = 40320, N_SP = 24;

// Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2 (move numbers).
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

// The moves allowed after a move of face f (no face twice running, opposite faces only in the
// order U D, R L, F B); index 6 means "no previous move". NEXT1 holds move numbers, NEXT2
// holds positions into MOVES2.
const NEXT1 = [], NEXT2 = [];
for (let last = 0; last <= 6; last++) {
  const a1 = [];
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (last !== 6 && (f === last || f === last - 3)) continue;
    a1.push(m);
  }
  NEXT1.push(a1);
  NEXT2.push(MOVES2.map((m, mi) => mi).filter((mi) => {
    const f = (MOVES2[mi] / 3) | 0;
    return last === 6 || (f !== last && f !== last - 3);
  }));
}

let TWISTM, FLIPM, SLICEM, CPM, EPM, SPM;
let CPSLICED, EPSLICED, SLICETWISTD, SLICEFLIPD;
let TABLES_READY = false;

/** BFS distances from state 0 over `nMoves` moves, where a state is a pair (a, b) packed as
 * a * sizeB + b and move m sends it to (moveA[a * nMoves + m], moveB[b * nMoves + m]). */
function bfsCombined(sizeA, sizeB, moveA, moveB, nMoves) {
  const size = sizeA * sizeB;
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const q = new Int32Array(size);
  let head = 0, tail = 0;
  q[tail++] = 0;
  while (head < tail) {
    const s = q[head++];
    const d = dist[s] + 1;
    const a = (s / sizeB) | 0, b = s % sizeB;
    const aBase = a * nMoves, bBase = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const t = moveA[aBase + m] * sizeB + moveB[bBase + m];
      if (dist[t] === 255) { dist[t] = d; q[tail++] = t; }
    }
  }
  return dist;
}

/** Builds every move table and pruning table once. */
function initTables() {
  if (TABLES_READY) return;
  // Phase-1 move tables: twist, flip and slice under all 18 moves.
  TWISTM = new Int32Array(N_TWIST * 18);
  {
    const co = new Array(8).fill(0);
    for (let t = 0; t < N_TWIST; t++) {
      setTwist(co, t);
      for (let m = 0; m < 18; m++) {
        const mc = MOVE_CP[m], mo = MOVE_CO[m];
        let v = 0;
        for (let i = 0; i <= 6; i++) v = 3 * v + ((co[mc[i]] + mo[i]) % 3);
        TWISTM[t * 18 + m] = v;
      }
    }
  }
  FLIPM = new Int32Array(N_FLIP * 18);
  {
    const eo = new Array(12).fill(0);
    for (let f = 0; f < N_FLIP; f++) {
      setFlip(eo, f);
      for (let m = 0; m < 18; m++) {
        const me = MOVE_EP[m], mz = MOVE_EO[m];
        let v = 0;
        for (let i = 0; i <= 10; i++) v = 2 * v + ((eo[me[i]] + mz[i]) % 2);
        FLIPM[f * 18 + m] = v;
      }
    }
  }
  SLICEM = new Int32Array(N_SLICE * 18);
  {
    const ep = new Array(12), nep = new Array(12);
    for (let s = 0; s < N_SLICE; s++) {
      setSlice(ep, s);
      for (let m = 0; m < 18; m++) {
        const me = MOVE_EP[m];
        for (let i = 0; i < 12; i++) nep[i] = ep[me[i]];
        SLICEM[s * 18 + m] = sliceOf(nep);
      }
    }
  }
  // Phase-2 move tables: corner permutation, U/D-edge permutation and slice-edge permutation
  // under the 10 phase-2 moves.
  CPM = new Int32Array(N_CP * 10);
  {
    const cp = new Array(8), ncp = new Array(8);
    for (let c = 0; c < N_CP; c++) {
      setCp(cp, c);
      for (let mi = 0; mi < 10; mi++) {
        const mc = MOVE_CP[MOVES2[mi]];
        for (let i = 0; i < 8; i++) ncp[i] = cp[mc[i]];
        CPM[c * 10 + mi] = cpOf(ncp);
      }
    }
  }
  EPM = new Int32Array(N_EPUD * 10);
  {
    const ep = new Array(12), nep = new Array(12);
    for (let e = 0; e < N_EPUD; e++) {
      setEpUD(ep, e);
      for (let mi = 0; mi < 10; mi++) {
        const me = MOVE_EP[MOVES2[mi]];
        for (let i = 0; i < 12; i++) nep[i] = ep[me[i]];
        EPM[e * 10 + mi] = epUDOf(nep);
      }
    }
  }
  SPM = new Int32Array(N_SP * 10);
  {
    const ep = new Array(12), nep = new Array(12);
    for (let s = 0; s < N_SP; s++) {
      setSlicePerm(ep, s);
      for (let mi = 0; mi < 10; mi++) {
        const me = MOVE_EP[MOVES2[mi]];
        for (let i = 0; i < 12; i++) nep[i] = ep[me[i]];
        SPM[s * 10 + mi] = slicePermOf(nep);
      }
    }
  }
  // Phase-2 pruning tables: exact distances of (corner perm, slice perm) and of (U/D-edge
  // perm, slice perm); each is exact in its own subspace, so their max is a strong bound.
  CPSLICED = bfsCombined(N_CP, N_SP, CPM, SPM, 10);
  EPSLICED = bfsCombined(N_EPUD, N_SP, EPM, SPM, 10);
  // Phase-1 pruning tables, combined: exact distances of (twist, slice) and (flip, slice).
  // The separate coordinates alone prune far too weakly (phase 1 then eats the whole node
  // budget before ever reaching the subgroup); the combined tables are what make the search
  // spend its nodes in phase 2 instead.
  SLICETWISTD = bfsCombined(N_TWIST, N_SLICE, TWISTM, SLICEM, 18);
  SLICEFLIPD = bfsCombined(N_FLIP, N_SLICE, FLIPM, SLICEM, 18);
  TABLES_READY = true;
}

// ---------------------------------------------------------------- the search

/** Phase 1 needs at most 12 moves to reach the subgroup (the three coordinates' diameter). */
const MAX_PHASE1 = 12;
/** Search budget per cube, in nodes. Tunes the score/time trade-off; see the header. */
const NODES_PER_CUBE = 20000000;

/**
 * The shortest solution of `cube` the search finds within maxLength moves and nodeBudget nodes.
 * Phase 1 by iterative deepening to the subgroup, then for each phase-1 solution phase 2 inside
 * the moves left; with `first` it stops at its first solution. {moves, nodes}; moves null when
 * none fits maxLength within the budget.
 */
function solveCube(cube, maxLength, nodeBudget, firstOnly) {
  initTables();
  const twist0 = twistOf(cube.co), flip0 = flipOf(cube.eo), slice0 = sliceOf(cube.ep);
  // Phase 1 tracks only the twist/flip/slice coordinates (cheap table lookups); the corner and
  // edge permutations are recovered at a phase-1 solution by replaying its moves on the start
  // cube (a dozen moves), which is far cheaper than maintaining cubie arrays at every node.
  const cp0 = cube.cp, ep0 = cube.ep;
  const cpW = new Array(8), epW = new Array(12);
  const tmp8 = new Array(8), tmp12 = new Array(12);
  const path = new Int8Array(32);
  let best = null, bestLen = maxLength + 1, spent = 0, stop = false;

  const dist1 = (tw, fl, sl) => {
    const a = SLICETWISTD[tw * N_SLICE + sl], b = SLICEFLIPD[fl * N_SLICE + sl];
    return a > b ? a : b;
  };
  const dist2 = (c, e, s) => {
    const a = CPSLICED[c * 24 + s], b = EPSLICED[e * 24 + s];
    return a > b ? a : b;
  };

  function replayPath(d1) {
    for (let i = 0; i < 8; i++) cpW[i] = cp0[i];
    for (let i = 0; i < 12; i++) epW[i] = ep0[i];
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      const mc = MOVE_CP[m], me = MOVE_EP[m];
      for (let j = 0; j < 8; j++) tmp8[j] = cpW[mc[j]];
      for (let j = 0; j < 8; j++) cpW[j] = tmp8[j];
      for (let j = 0; j < 12; j++) tmp12[j] = epW[me[j]];
      for (let j = 0; j < 12; j++) epW[j] = tmp12[j];
    }
  }

  function phase2(depth, togo, c, e, s, lastFace) {
    if (++spent > nodeBudget) { stop = true; return false; }
    if (togo === 0) return c === 0 && e === 0 && s === 0;
    if (dist2(c, e, s) > togo) return false;
    const next = NEXT2[lastFace];
    for (let k = 0; k < next.length; k++) {
      const mi = next[k];
      path[depth] = MOVES2[mi];
      if (phase2(depth + 1, togo - 1, CPM[c * 10 + mi], EPM[e * 10 + mi], SPM[s * 10 + mi], (MOVES2[mi] / 3) | 0)) return true;
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1) {
    replayPath(d1);
    const c = cpOf(cpW), e = epUDOf(epW), s = slicePermOf(epW);
    const lastFace = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = dist2(c, e, s);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, c, e, s, lastFace)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        if (firstOnly) stop = true;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth, togo, tw, fl, sl, lastFace) {
    if (++spent > nodeBudget) { stop = true; return; }
    if (togo === 0) {
      // In the subgroup only when all three coordinates are 0; skip the split when the last
      // phase-1 move is itself a phase-2 move (that solution is found with a shorter phase 1).
      if (dist1(tw, fl, sl) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (dist1(tw, fl, sl) > togo) return;
    const next = NEXT1[lastFace];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1, TWISTM[tw * 18 + m], FLIPM[fl * 18 + m], SLICEM[sl * 18 + m], (m / 3) | 0);
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 <= MAX_PHASE1 && d1 < bestLen && !stop; d1++) {
    phase1(0, d1, twist0, flip0, slice0, 6);
  }
  return { moves: best, nodes: spent };
}

// ---------------------------------------------------------------- driver

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

initTables();
for (const id of readdirSync(I).sort()) {
  let moves = [];
  try {
    const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    if (cube !== null) {
      let r = solveCube(cube, 21, NODES_PER_CUBE, false);
      if (r.moves === null) r = solveCube(cube, 22, 20000000, true);
      if (r.moves !== null && solvesCube(cube, r.moves)) moves = r.moves;
    }
  } catch {
    moves = [];
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
