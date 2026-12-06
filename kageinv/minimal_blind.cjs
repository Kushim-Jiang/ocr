// Blind single-buhin recovery: no target name, only the rendered outline.
//
// Candidate filter: expanded stroke count + polygon count, then Chamfer on
// bbox-normalized points.  Placement is inverted from bboxes and refined by a
// small integer search; every accepted answer is verified by re-rendering.
const fs = require("fs");
const readline = require("readline");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const DUMP = "temp/dump/dump_newest_only.txt";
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
  console.log(`indexed ${meta.size} components in ${Date.now() - t0}ms`);

  let seed = 123456789;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
  let ok = 0, total = 0, direct = 0, candSum = 0;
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
    const pool = (byStrokes.get(tStrokes) || []).filter((n) => meta.get(n).polys === target.array.length);
    candSum += pool.length;
    const ranked = pool
      .map((n) => ({ n, d: chamfer(tPts, meta.get(n).pts) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 20);
    let found = null;
    for (const { n } of ranked) {
      const cm = meta.get(n), tb = bbox(target), cb = cm.b;
      const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
      const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
      const x1 = Math.round(tb.minX - cb.minX * sx), y1 = Math.round(tb.minY - cb.minY * sy);
      const est = [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
      const tryBox = (b) => {
        const d = `99:0:0:${b.join(":")}:${n}:0:0:0`;
        return sig(render(d)) === targetSig ? d : null;
      };
      let hit = tryBox(est);
      if (hit) { found = { n, box: est, direct: true }; break; }
      for (let r = 1; r <= 6 && !hit; r++)
        for (let a = -r; a <= r && !hit; a++)
          for (let b = -r; b <= r && !hit; b++)
            for (let c = -r; c <= r && !hit; c++)
              for (let e = -r; e <= r && !hit; e++)
                hit = tryBox([est[0] + a, est[1] + b, est[2] + c, est[3] + e]);
      if (hit) { found = { n, direct: false }; break; }
    }
    total++;
    if (found) { ok++; if (found.direct) direct++; }
    else if (failures.length < 5) failures.push({ name, box });
  }
  console.log(JSON.stringify({
    index: meta.size, tests: total, perfect: ok, rate: ok / total,
    direct: direct / total, avgCandidates: candSum / total,
    seconds: (Date.now() - t0) / 1000, failures,
  }, null, 1));
}
main().catch((e) => { console.error(e); process.exit(1); });
