// Blind multi-buhin assembly: recover block component names from geometry,
// then solve placement and verify the whole glyph.
const fs = require("fs");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const SAMPLE_PATH = process.argv[2] || "kageinv/buhin_sample.json";
const ROOTS_PATH = process.argv[3] || "";
const LIMIT = +(process.argv[4] || 0);
const sample = JSON.parse(fs.readFileSync(SAMPLE_PATH, "utf8"));
const baseName = (n) => n.replace(/@\d+$/, "");
const getData = (n) => sample[n] || sample[baseName(n)] || "";
for (const [name, data] of Object.entries(sample)) kage.kBuhin.push(name, data);
// Versioned refs fall back to the newest-only base entry.
kage.kBuhin.search = (name) => getData(name);

function bbox(polys) {
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  for (const p of polys.array) for (const q of p.array) {
    minX = Math.min(minX, q.x); maxX = Math.max(maxX, q.x);
    minY = Math.min(minY, q.y); maxY = Math.max(maxY, q.y);
  }
  return { minX, minY, maxX, maxY };
}
function render(data) {
  const p = new Polygons();
  kage.makeGlyph2(p, data);
  return p;
}
function sig(p) {
  return JSON.stringify(p.array.map((poly) => poly.array.map((q) => [q.x, q.y]).sort((a, b) => a[0] - b[0] || a[1] - b[1])).sort());
}
function sliceBlock(groups, blocks, bi) {
  const p = new Polygons();
  let c = 0;
  for (let i = 0; i < blocks.length; i++) {
    if (i === bi) {
      for (let k = c; k < c + blocks[i].strokes; k++) p.array.push(...groups[k].array);
      return p;
    }
    c += blocks[i].strokes;
  }
  return p;
}
function normPts(polys) {
  const b = bbox(polys), w = b.maxX - b.minX || 1, h = b.maxY - b.minY || 1;
  return polys.array.flatMap((p) => p.array.map((q) => [(q.x - b.minX) / w, (q.y - b.minY) / h]));
}
function rawPts(polys) {
  return polys.array.flatMap((p) => p.array.map((q) => [q.x, q.y]));
}
function chamfer(a, b) {
  let sum = 0;
  for (const p of a) {
    let best = 1e9;
    for (const q of b) best = Math.min(best, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2);
    sum += Math.sqrt(best);
  }
  return sum / a.length;
}

// component library
const lib = [];
for (const [name, data] of Object.entries(sample)) {
  let p;
  try { p = render(data); } catch { continue; }
  if (!p.array.length) continue;
  lib.push({ name, strokes: kage.getEachStrokes(data).length, pts: normPts(p) });
}

const roots = ROOTS_PATH
  ? fs.readFileSync(ROOTS_PATH, "utf8").split(/\s+/).filter(Boolean).slice(0, LIMIT || undefined)
  : [
      "u6f22-j", "u660e-j", "u8a9e-j", "u8ab2-j", "u5b57-j", "u5b66-j", "u6821-j",
      "u5b89-j", "u5bb6-j", "u8ab0-j", "u8a71-j", "u8a18-j", "u8a2d-j",
    ];

// ICP-style box estimate: align component points to the target block points.
// Robust to the bbox distortion caused by global `adjust*`.
function icpBox(compData, targetBlock, init) {
  const P = rawPts(render(compData));
  const Q = rawPts(targetBlock);
  if (!P.length || !Q.length) return null;
  const pb = bbox(render(compData)), tb = bbox(targetBlock);
  let sx, sy, tx, ty;
  if (init) {
    sx = (init[2] - init[0]) / 200;
    sy = (init[3] - init[1]) / 200;
    tx = init[0]; ty = init[1];
  } else {
    sx = (tb.maxX - tb.minX) / (pb.maxX - pb.minX);
    sy = (tb.maxY - tb.minY) / (pb.maxY - pb.minY);
    tx = tb.minX - pb.minX * sx;
    ty = tb.minY - pb.minY * sy;
  }
  for (let iter = 0; iter < 12; iter++) {
    const pairs = [];
    for (const p of P) {
      const px = tx + sx * p[0], py = ty + sy * p[1];
      let best = 1e9, bq = null;
      for (const q of Q) {
        const d = (q[0] - px) ** 2 + (q[1] - py) ** 2;
        if (d < best) { best = d; bq = q; }
      }
      if (bq && best <= 400) pairs.push([p, bq]);
    }
    if (pairs.length < 3) break;
    const N = pairs.length;
    let Sx = 0, Sy = 0, Sxx = 0, Syy = 0, Sxq = 0, Syq = 0, Sq = 0, Sqy = 0;
    for (const [p, q] of pairs) {
      Sx += p[0]; Sy += p[1]; Sxx += p[0] * p[0]; Syy += p[1] * p[1];
      Sxq += p[0] * q[0]; Syq += p[1] * q[1]; Sq += q[0]; Sqy += q[1];
    }
    const denx = N * Sxx - Sx * Sx;
    const deny = N * Syy - Sy * Sy;
    if (Math.abs(denx) < 1e-6 || Math.abs(deny) < 1e-6) break;
    const nsx = (N * Sxq - Sx * Sq) / denx;
    const nsy = (N * Syq - Sy * Sqy) / deny;
    const ntx = (Sq - nsx * Sx) / N;
    const nty = (Sqy - nsy * Sy) / N;
    if (!isFinite(nsx) || !isFinite(nsy) || nsx <= 0 || nsy <= 0) break;
    sx = nsx; sy = nsy; tx = ntx; ty = nty;
  }
  return [Math.round(tx), Math.round(ty), Math.round(tx + 200 * sx), Math.round(ty + 200 * sy)];
}

function icpBoxMulti(compData, targetBlock) {
  const base = icpBox(compData, targetBlock);
  if (!base) return null;
  const P = rawPts(render(compData));
  const Q = rawPts(targetBlock);
  const score = (box) => {
    const sx = (box[2] - box[0]) / 200, sy = (box[3] - box[1]) / 200;
    const pts = P.map((p) => [box[0] + sx * p[0], box[1] + sy * p[1]]);
    return chamfer(pts, Q);
  };
  let best = base, bestD = score(base);
  const offs = [[8, 0], [-8, 0], [0, 8], [0, -8], [12, 12], [-12, 12], [12, -12], [-12, -12], [0, 0]];
  for (const [dx, dy] of offs) {
    const cand = icpBox(compData, targetBlock, [base[0] + dx, base[1] + dy, base[2] + dx, base[3] + dy]);
    if (!cand) continue;
    const d = score(cand);
    if (d < bestD) { bestD = d; best = cand; }
  }
  return best;
}

// Cheap first pass: ICP/moment-style init + a short coordinate descent.
// Most roots are solved here; the expensive joint/exact searches only run on
// the few combos that survive.
function solveFast(names, targetSig, targetBlocks) {
  const blocks = names.map((name) => ({ name, strokes: kage.getEachStrokes(getData(name)).length }));
  const boxes0 = blocks.map((b, i) => {
    const tb = bbox(targetBlocks[i]), cb = bbox(render(getData(b.name)));
    const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
    const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
    const x1 = Math.round(tb.minX - cb.minX * sx), y1 = Math.round(tb.minY - cb.minY * sy);
    return [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
  });
  const boxesICP = blocks.map((b, i) => icpBoxMulti(getData(b.name), targetBlocks[i]) || boxes0[i]);
  const expr = (boxes) => blocks.map((b, i) => `99:0:0:${boxes[i].join(":")}:${b.name}:0:0:0`).join("$");
  const exact = (boxes) => sig(render(expr(boxes))) === targetSig;
  if (exact(boxesICP)) return boxesICP;
  if (exact(boxes0)) return boxes0;
  const score = (boxes) => {
    const g = kage.makeGlyph3(expr(boxes));
    let s = 0, c = 0;
    for (let i = 0; i < blocks.length; i++) {
      const p = new Polygons();
      for (let k = c; k < c + blocks[i].strokes; k++) p.array.push(...g[k].array);
      c += blocks[i].strokes;
      s += chamfer(rawPts(p), rawPts(targetBlocks[i]));
    }
    return s;
  };
  for (const seed of [boxesICP, boxes0]) {
    let boxes = seed.map((x) => x.slice());
    let s = score(boxes);
    for (let iter = 0; iter < 2; iter++) {
      for (let bi = 0; bi < blocks.length; bi++) {
        for (let pi = 0; pi < 4; pi++) {
          const base = boxes[bi][pi];
          let bestVal = base, bestS = s;
          for (let d = -15; d <= 15; d++) {
            boxes[bi][pi] = base + d;
            const v = score(boxes);
            if (v < bestS) { bestS = v; bestVal = base + d; }
          }
          boxes[bi][pi] = bestVal;
          s = bestS;
        }
      }
    }
    if (exact(boxes)) return boxes;
  }
  return null;
}

function solve(names, targetSig, targetBlocks) {
  const blocks = names.map((name) => ({ name, strokes: kage.getEachStrokes(getData(name)).length }));
  const boxes0 = blocks.map((b, i) => {
    const tb = bbox(targetBlocks[i]), cb = bbox(render(getData(b.name)));
    const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
    const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
    const x1 = Math.round(tb.minX - cb.minX * sx), y1 = Math.round(tb.minY - cb.minY * sy);
    return [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
  });
  const boxesICP = blocks.map((b, i) => icpBoxMulti(getData(b.name), targetBlocks[i]) || boxes0[i]);
  const expr = (boxes) => blocks.map((b, i) => `99:0:0:${boxes[i].join(":")}:${b.name}:0:0:0`).join("$");
  const exact = (boxes) => sig(render(expr(boxes))) === targetSig;
  if (exact(boxesICP)) return boxesICP;
  const score = (boxes) => {
    const g = kage.makeGlyph3(expr(boxes));
    let s = 0, c = 0;
    for (let i = 0; i < blocks.length; i++) {
      const p = new Polygons();
      for (let k = c; k < c + blocks[i].strokes; k++) p.array.push(...g[k].array);
      c += blocks[i].strokes;
      s += chamfer(rawPts(p), rawPts(targetBlocks[i]));
    }
    return s;
  };
  // For 4+ blocks the joint search is too large; solve placement greedily,
  // one block at a time, matching that block's own outline.
  let seqBoxes = (blocks.length > 3 ? boxesICP : boxes0).map((b) => b.slice());
  if (blocks.length > 3) {
    const blockScore = (boxes, bi) => {
      const g = kage.makeGlyph3(expr(boxes));
      return chamfer(rawPts(sliceBlock(g, blocks, bi)), rawPts(targetBlocks[bi]));
    };
    for (let bi = 0; bi < blocks.length; bi++) {
      for (let iter = 0; iter < 3; iter++) {
        for (let pi = 0; pi < 4; pi++) {
          const base = seqBoxes[bi][pi];
          let bestVal = base, bestS = blockScore(seqBoxes, bi);
          for (let d = -15; d <= 15; d++) {
            seqBoxes[bi][pi] = base + d;
            const v = blockScore(seqBoxes, bi);
            if (v < bestS) { bestS = v; bestVal = base + d; }
          }
          seqBoxes[bi][pi] = bestVal;
        }
      }
    }
    if (exact(seqBoxes)) return seqBoxes;
  }

  let best = seqBoxes.map((b) => b.slice()), bestScore = score(best);
  const restarts = blocks.length > 4 ? 1 : blocks.length > 3 ? 2 : 3;
  for (let restart = 0; restart < restarts; restart++) {
    let boxes = (blocks.length > 3 ? best : boxes0).map((b) => b.slice());
    if (restart > 0) {
      let seed = 7 + restart * 13;
      const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
      boxes = boxes.map((b) => b.map((v) => v + Math.round((rnd() - 0.5) * 16)));
    }
    let s = score(boxes);
    for (let iter = 0; iter < 3; iter++) {
      for (let bi = 0; bi < blocks.length; bi++) {
        for (let pi = 0; pi < 4; pi++) {
          const base = boxes[bi][pi];
          let bestVal = base, bestS = s;
          for (let d = -20; d <= 20; d++) {
            boxes[bi][pi] = base + d;
            const v = score(boxes);
            if (v < bestS) { bestS = v; bestVal = base + d; }
          }
          boxes[bi][pi] = bestVal;
          s = bestS;
        }
      }
    }
    if (s < bestScore) { bestScore = s; best = boxes.map((b) => b.slice()); }
    if (exact(boxes)) return boxes;
  }
  // Decouple blocks: match each block's own outline while holding the others
  // fixed.  This fixes coupled ±1 errors (e.g. both x2 off by one) that a
  // whole-glyph-only search cannot escape.
  const targetSigs = targetBlocks.map(sig);
  for (let pass = 0; pass < 3 && !exact(best); pass++) {
    for (let bi = 0; bi < blocks.length; bi++) {
      const blockExact = () => {
        const g = kage.makeGlyph3(expr(best));
        return sig(sliceBlock(g, blocks, bi)) === targetSigs[bi];
      };
      if (blockExact()) continue;
      for (let iter = 0; iter < 2 && !blockExact(); iter++) {
        for (let pi = 0; pi < 4; pi++) {
          const base = best[bi][pi];
          let bestVal = base, bestD = Infinity;
          for (let d = -12; d <= 12; d++) {
            const trial = best.map((x) => x.slice());
            trial[bi][pi] = base + d;
            const g = kage.makeGlyph3(expr(trial));
            const v = chamfer(rawPts(sliceBlock(g, blocks, bi)), rawPts(targetBlocks[bi]));
            if (v < bestD) { bestD = v; bestVal = base + d; }
          }
          best[bi][pi] = bestVal;
        }
      }
    }
  }
  if (exact(best)) return best;
  // Coupled residual fix: pick each block's worst bbox parameter and search
  // their offsets jointly.  This handles "both x2 are off by one" cases that a
  // one-block-at-a-time polish cannot reach.
  const worstParam = (bi) => {
    const g = kage.makeGlyph3(expr(best));
    const cb = bbox(sliceBlock(g, blocks, bi)), tb = bbox(targetBlocks[bi]);
    const diffs = [tb.minX - cb.minX, tb.minY - cb.minY, tb.maxX - cb.maxX, tb.maxY - cb.maxY];
    let k = 0;
    for (let i = 1; i < 4; i++) if (Math.abs(diffs[i]) > Math.abs(diffs[k])) k = i;
    return k;
  };
  const params = blocks.map((_, bi) => worstParam(bi));
  const joint = (bi) => {
    if (bi === blocks.length) return exact(best) ? best.map((x) => x.slice()) : null;
    const pi = params[bi], base = best[bi][pi];
    for (let d = -5; d <= 5; d++) {
      best[bi][pi] = base + d;
      const r = joint(bi + 1);
      if (r) { best[bi][pi] = base; return r; }
    }
    best[bi][pi] = base;
    return null;
  };
  const jointHit = joint(0);
  if (jointHit) return jointHit;

  // Stronger joint search over the two scale/position-sensitive parameters
  // (x2,y2) of every block.  Handles coupled ±1 errors that no single-block
  // move can fix.  Try both the Chamfer optimum and the bbox initialisation.
  const joint2 = (seed, range) => {
    const trial = seed.map((b) => b.slice());
    const slots = [];
    for (let bi = 0; bi < blocks.length; bi++) slots.push([bi, 2], [bi, 3]);
    const rec = (k) => {
      if (k === slots.length) return exact(trial) ? trial.map((b) => b.slice()) : null;
      const [bi, pi] = slots[k], base = trial[bi][pi];
      for (let d = -range; d <= range; d++) {
        trial[bi][pi] = base + d;
        const r = rec(k + 1);
        if (r) { trial[bi][pi] = base; return r; }
      }
      trial[bi][pi] = base;
      return null;
    };
    return rec(0);
  };
  for (const seed of [best, boxes0]) {
    const hit = joint2(seed, blocks.length <= 2 ? 5 : blocks.length === 3 ? 2 : 1);
    if (hit) return hit;
  }

  // Per-block exact-signature search: decouples a block whose own outline is
  // already right even when the whole glyph is not.  ±3 is enough once ICP has
  // placed the block close.
  const blockSig = (boxes, bi) => sig(sliceBlock(kage.makeGlyph3(expr(boxes)), blocks, bi));
  const blockRange = blocks.length >= 5 ? 2 : 3;
  for (let pass = 0; pass < 2; pass++) {
    for (let bi = 0; bi < blocks.length; bi++) {
      if (blockSig(best, bi) === targetSigs[bi]) continue;
      const est = best[bi].slice();
      outer: for (let a = -blockRange; a <= blockRange; a++)
        for (let b = -blockRange; b <= blockRange; b++)
          for (let c = -blockRange; c <= blockRange; c++)
            for (let e = -blockRange; e <= blockRange; e++) {
              const trial = best.map((x) => x.slice());
              trial[bi] = [est[0] + a, est[1] + b, est[2] + c, est[3] + e];
              if (blockSig(trial, bi) === targetSigs[bi]) { best = trial; break outer; }
            }
    }
    if (exact(best)) return best;
  }

  // One-parameter-at-a-time block exact search with a wide range.  Handles a
  // single parameter being off by ~20 (common when blocks overlap heavily).
  for (let pass = 0; pass < 3; pass++) {
    let changed = false;
    for (let bi = 0; bi < blocks.length; bi++) {
      if (blockSig(best, bi) === targetSigs[bi]) continue;
      for (let pi = 0; pi < 4; pi++) {
        const base = best[bi][pi];
        for (let d = -20; d <= 20; d++) {
          const trial = best.map((x) => x.slice());
          trial[bi][pi] = base + d;
          if (blockSig(trial, bi) === targetSigs[bi]) { best = trial; changed = true; break; }
        }
        if (blockSig(best, bi) === targetSigs[bi]) break;
      }
    }
    if (exact(best)) return best;
    if (!changed) break;
  }

  // exact polish ±3 per block
  for (let pass = 0; pass < 3; pass++) {
    let improved = false;
    for (let bi = 0; bi < blocks.length; bi++) {
      const est = best[bi].slice();
      outer: for (let a = -3; a <= 3; a++)
        for (let b = -3; b <= 3; b++)
          for (let c = -3; c <= 3; c++)
            for (let e = -3; e <= 3; e++) {
              const trial = best.map((x) => x.slice());
              trial[bi] = [est[0] + a, est[1] + b, est[2] + c, est[3] + e];
              if (exact(trial)) { best = trial; improved = true; break outer; }
            }
    }
    if (improved) break;
  }
  // Extra random-restart polish for the hard 4-block case.
  if (blocks.length === 4 && !exact(best)) {
    let seed4 = 991;
    const rnd4 = () => ((seed4 = (seed4 * 1103515245 + 12345) >>> 0) / 2 ** 32);
    for (let r = 0; r < 16; r++) {
      let boxes = boxes0.map((b) => b.map((v) => v + Math.round((rnd4() - 0.5) * 50)));
      let s = score(boxes);
      for (let iter = 0; iter < 2; iter++) {
        for (let bi = 0; bi < blocks.length; bi++) {
          for (let pi = 0; pi < 4; pi++) {
            const base = boxes[bi][pi];
            let bestVal = base, bestS = s;
            for (let d = -12; d <= 12; d++) {
              boxes[bi][pi] = base + d;
              const v = score(boxes);
              if (v < bestS) { bestS = v; bestVal = base + d; }
            }
            boxes[bi][pi] = bestVal;
            s = bestS;
          }
        }
      }
      if (s < bestScore) { bestScore = s; best = boxes.map((b) => b.slice()); }
      if (exact(boxes)) return boxes;
    }
  }
  return exact(best) ? best : null;
}

let ok = 0, nameTop1 = 0, total = 0;
const failures = [];
for (const root of roots) {
  const data = getData(root);
  if (!data) continue;
  const segs = data.split("$").filter(Boolean);
  if (!segs.every((s) => s.startsWith("99:"))) continue;
  const trueNames = segs.map((s) => s.split(":")[7]);
  const blocks = trueNames.map((name) => ({ name, strokes: kage.getEachStrokes(getData(name)).length }));
  const target = render(data);
  const targetSig = sig(target);
  const groups = kage.makeGlyph3(data);
  const totalStrokes = blocks.reduce((s, b) => s + b.strokes, 0);
  if (totalStrokes !== groups.length) {
    console.log(root, "SKIP stroke-count mismatch", totalStrokes, groups.length);
    continue;
  }
  let cursor = 0;
  const targetBlocks = blocks.map((b) => {
    const p = new Polygons();
    for (let i = cursor; i < cursor + b.strokes; i++) p.array.push(...groups[i].array);
    cursor += b.strokes;
    return p;
  });

  const lists = blocks.map((b, i) => {
    const pts = normPts(targetBlocks[i]);
    const pool = lib.filter((x) => x.strokes === b.strokes);
    return pool
      .map((x) => ({ name: x.name, d: chamfer(pts, x.pts) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 2)
      .map((x) => x.name);
  });
  if (lists.every((l, i) => l[0] === trueNames[i])) nameTop1++;

  let solved = null, solvedNames = null;
  let combos;
  if (blocks.length <= 3) {
    combos = lists.reduce((acc, l) => acc.flatMap((a) => l.map((n) => a.concat(n))), [[]]);
  } else {
    const base = lists.map((l) => l[0]);
    const singles = lists.map((l, i) => lists.map((x, j) => (i === j ? x[1] || x[0] : x[0])));
    const pairs = [];
    for (let i = 0; i < blocks.length; i++)
      for (let j = i + 1; j < blocks.length; j++)
        pairs.push(lists.map((x, k) => (k === i || k === j ? x[1] || x[0] : x[0])));
    combos = blocks.length >= 5 ? [base, ...singles] : [base, ...singles, ...pairs];
  }
  // Phase 1: cheap solve for every combo.
  for (const names of combos) {
    const boxes = solveFast(names, targetSig, targetBlocks);
    if (boxes) { solved = boxes; solvedNames = names; break; }
  }
  // Phase 2: expensive joint search only if the cheap pass failed.
  if (!solved) {
    for (const names of combos) {
      const boxes = solve(names, targetSig, targetBlocks);
      if (boxes) { solved = boxes; solvedNames = names; break; }
    }
  }
  total++;
  if (solved) ok++;
  else failures.push({ root, trueNames, lists });
  console.log(root, solved ? "OK" : "FAIL", "true=", trueNames.join(","), "ret=", (solvedNames || lists.map((l) => l[0])).join(","));
}
console.log(JSON.stringify({ total, perfect: ok, rate: ok / total, nameTop1, failures }, null, 1));
