// Single-buhin blind recovery with a tolerant 16x16 occupancy-grid index.
//
// Exact normalized-outline hashes fail under 0.1px flooring when a component is
// scaled into a non-identity box.  A 16x16 occupancy grid is stable under those
// perturbations; candidates are ranked by Hamming distance, then placement is
// inverted from bboxes and refined by a small integer search.
const fs = require("fs");
const readline = require("readline");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const DUMP = "temp/dump/dump_newest_only.txt";
const N = 32;
const INDEX_N = +(process.argv[2] || 20000);
const TESTS = +(process.argv[3] || 200);

const kage = makeKage();
const dump = new Map();
const freq = new Map();

function refsOf(data) {
  const out = [];
  for (const seg of data.split("$")) if (seg.startsWith("99:")) {
    const c = seg.split(":");
    if (c[7]) out.push(c[7]);
  }
  return out;
}
async function load() {
  const rl = readline.createInterface({ input: fs.createReadStream(DUMP), crlfDelay: Infinity });
  let header = 0;
  for await (const line of rl) {
    if (header < 1) { header++; continue; }
    const i = line.indexOf("|"); if (i < 0) continue;
    const j = line.indexOf("|", i + 1); if (j < 0) continue;
    const name = line.slice(0, i).trim(), data = line.slice(j + 1).trim();
    dump.set(name, data);
    for (const r of refsOf(data)) freq.set(r, (freq.get(r) || 0) + 1);
  }
  kage.kBuhin.search = (name) => dump.get(name) || "";
}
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
function sig(polys) {
  const b = bbox(polys), w = b.maxX - b.minX || 1, h = b.maxY - b.minY || 1;
  return JSON.stringify(polys.array.map((poly) => {
    let pts = poly.array.map((q) => [((q.x - b.minX) / w).toFixed(4), ((q.y - b.minY) / h).toFixed(4)]);
    if (!pts.length) return "";
    let k = 0;
    for (let i = 1; i < pts.length; i++) if (pts[i][0] < pts[k][0] || (pts[i][0] === pts[k][0] && pts[i][1] < pts[k][1])) k = i;
    pts = pts.slice(k).concat(pts.slice(0, k));
    return pts.map((x) => x.join(",")).join(";");
  }).sort());
}
function inside(x, y, poly) {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}
// 8 x 32-bit words (256 bits)
function gridOf(polys) {
  const b = bbox(polys), w = b.maxX - b.minX || 1, h = b.maxY - b.minY || 1;
  const norm = polys.array.map((p) => p.array.map((q) => [(q.x - b.minX) / w, (q.y - b.minY) / h]));
  const words = new Uint32Array(32);
  for (let gy = 0; gy < N; gy++) for (let gx = 0; gx < N; gx++) {
    const x = (gx + 0.5) / N, y = (gy + 0.5) / N;
    let on = false;
    for (const poly of norm) if (inside(x, y, poly)) { on = !on; }
    if (on) {
      const bit = gy * N + gx;
      words[bit >> 5] |= 1 << (bit & 31);
    }
  }
  return words;
}
const POP = new Uint8Array(256);
for (let i = 1; i < 256; i++) POP[i] = POP[i >> 1] + (i & 1);
function hamming(a, b) {
  let d = 0;
  for (let i = 0; i < 32; i++) {
    let v = (a[i] ^ b[i]) >>> 0;
    while (v) { d += POP[v & 255]; v >>>= 8; }
  }
  return d;
}
function normPts(polys) {
  const b = bbox(polys), w = b.maxX - b.minX || 1, h = b.maxY - b.minY || 1;
  return polys.array.flatMap((p) => p.array.map((q) => [(q.x - b.minX) / w, (q.y - b.minY) / h]));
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

async function main() {
  const t0 = Date.now();
  await load();
  const names = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, INDEX_N).map((x) => x[0]);
  const meta = new Map();
  const byStrokes = new Map();
  for (const name of names) {
    const data = dump.get(name);
    if (!data) continue;
    let p;
    try { p = render(data); } catch { continue; }
    if (!p.array.length) continue;
    const b = bbox(p);
    if (!(b.maxX > b.minX && b.maxY > b.minY)) continue;
    const strokes = kage.getEachStrokes(data).length;
    const m = { name, b, strokes, polys: p.array.length, pts: normPts(p) };
    meta.set(name, m);
    if (!byStrokes.has(strokes)) byStrokes.set(strokes, []);
    byStrokes.get(strokes).push(name);
  }
  console.log(`indexed ${meta.size} components (${N}x${N} grid) in ${Date.now() - t0}ms`);

  let seed = 123456789;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
  let ok = 0, total = 0, direct = 0;
  const failures = [];
  for (let t = 0; t < TESTS; t++) {
    const name = names[Math.floor(rnd() * names.length)];
    if (!meta.has(name)) continue;
    let box;
    if (rnd() < 0.2) box = [0, 0, 200, 200];
    else {
      const x = Math.round(-50 + rnd() * 150), y = Math.round(-50 + rnd() * 150);
      box = [x, y, x + Math.round(80 + rnd() * 220), y + Math.round(80 + rnd() * 220)];
    }
    const targetData = `99:0:0:${box.join(":")}:${name}:0:0:0`;
    const target = render(targetData);
    if (!target.array.length) continue;
    const targetSig = sig(target);
    const tPts = normPts(target);
    const tStrokes = kage.getEachStrokes(targetData).length;
    const pool = byStrokes.get(tStrokes) || [];
    const ranked = pool
      .map((n) => ({ n, d: chamfer(tPts, meta.get(n).pts) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 50);
    let found = null;
    const tb = bbox(target);
    for (let ci = 0; ci < ranked.length; ci++) {
      const n = ranked[ci].n;
      const cm = meta.get(n), cb = cm.b;
      const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
      const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
      const x1 = Math.round(tb.minX - cb.minX * sx), y1 = Math.round(tb.minY - cb.minY * sy);
      let est = [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
      const tryBox = (b) => sig(render(`99:0:0:${b.join(":")}:${n}:0:0:0`)) === targetSig;
      if (tryBox(est)) { found = { n, direct: true }; break; }

      // Pass 1: bbox-error coordinate descent.  Nested stretch/transform makes
      // the bbox mapping non-linear, so this can land on a plateau.
      for (let iter = 0; iter < 2 && !found; iter++) {
        for (let pi = 0; pi < 4 && !found; pi++) {
          const base = est[pi];
          let bestVal = base, bestErr = Infinity;
          for (let d = -15; d <= 15; d++) {
            const b2 = est.slice();
            b2[pi] = base + d;
            const eb = bbox(render(`99:0:0:${b2.join(":")}:${n}:0:0:0`));
            const err = Math.abs(eb.minX - tb.minX) + Math.abs(eb.minY - tb.minY) + Math.abs(eb.maxX - tb.maxX) + Math.abs(eb.maxY - tb.maxY);
            if (err < bestErr - 0.01) { bestErr = err; bestVal = base + d; }
          }
          est[pi] = bestVal;
        }
      }
      if (tryBox(est)) { found = { n, direct: false }; break; }

      // Pass 2: when bbox is flat, use shape Chamfer to break the plateau.
      if (ci < 10) {
        for (let iter = 0; iter < 2 && !found; iter++) {
          for (let pi = 0; pi < 4 && !found; pi++) {
            const base = est[pi];
            let bestVal = base;
            let bestScore = chamfer(normPts(render(`99:0:0:${est.join(":")}:${n}:0:0:0`)), tPts);
            for (let d = -30; d <= 30; d++) {
              const b2 = est.slice();
              b2[pi] = base + d;
              const score = chamfer(normPts(render(`99:0:0:${b2.join(":")}:${n}:0:0:0`)), tPts);
              if (score < bestScore) { bestScore = score; bestVal = base + d; }
            }
            est[pi] = bestVal;
          }
        }
        if (tryBox(est)) { found = { n, direct: false }; break; }
      }
      // Last resort for the top few candidates: bounded exhaustive search.  The
      // bbox estimate is already within a few units; y2 is the usual outlier.
      if (ci < 3 && !found) {
        outer: for (let a = -4; a <= 4; a++)
          for (let b = -4; b <= 4; b++)
            for (let c = -4; c <= 4; c++)
              for (let e = -12; e <= 12; e++) {
                if (tryBox([est[0] + a, est[1] + b, est[2] + c, est[3] + e])) {
                  found = { n, direct: false };
                  break outer;
                }
              }
        if (found) break;
      }
      for (let r = 1; r <= 2 && !found; r++)
        for (let a = -r; a <= r && !found; a++)
          for (let b = -r; b <= r && !found; b++)
            for (let c = -r; c <= r && !found; c++)
              for (let e = -r; e <= r && !found; e++)
                if (tryBox([est[0] + a, est[1] + b, est[2] + c, est[3] + e])) found = { n, direct: false };
      if (found) break;
    }
    total++;
    if (found) { ok++; if (found.direct) direct++; }
    else if (failures.length < 5) failures.push({ name, box, rank: ranked.findIndex((x) => x.n === name) + 1, top: ranked.slice(0, 3).map((x) => x.n) });
  }
  console.log(JSON.stringify({
    index: meta.size, tests: total, perfect: ok, rate: ok / total,
    direct: direct / total, seconds: (Date.now() - t0) / 1000, failures,
  }, null, 1));
}
main().catch((e) => { console.error(e); process.exit(1); });
