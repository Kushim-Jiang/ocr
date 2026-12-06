// Can a multi-line glyph be collapsed to a single buhin line?
//
// This is the largest possible minimality gain: cost N -> cost 1.  For each
// sampled multi-block glyph we search the component index for a single buhin
// whose render (identity box) equals the whole glyph.  The target's own name is
// excluded; every hit is verified.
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
  const names = [];
  for await (const line of rl) {
    if (header < 1) { header++; continue; }
    const i = line.indexOf("|"); if (i < 0) continue;
    const j = line.indexOf("|", i + 1); if (j < 0) continue;
    const name = line.slice(0, i).trim(), data = line.slice(j + 1).trim();
    dump.set(name, data);
    for (const r of refsOf(data)) freq.set(r, (freq.get(r) || 0) + 1);
    const nseg = data.split("$").filter(Boolean).length;
    if (nseg >= 2 && nseg <= 8) names.push(name);
  }
  kage.kBuhin.search = (name) => dump.get(name) || "";
  return names;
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
function gridOf(polys) {
  const b = bbox(polys), w = b.maxX - b.minX || 1, h = b.maxY - b.minY || 1;
  const norm = polys.array.map((p) => p.array.map((q) => [(q.x - b.minX) / w, (q.y - b.minY) / h]));
  const words = new Uint32Array(32);
  for (let gy = 0; gy < N; gy++) for (let gx = 0; gx < N; gx++) {
    const x = (gx + 0.5) / N, y = (gy + 0.5) / N;
    let on = false;
    for (const poly of norm) if (inside(x, y, poly)) on = !on;
    if (on) { const bit = gy * N + gx; words[bit >> 5] |= 1 << (bit & 31); }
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

async function main() {
  const t0 = Date.now();
  const targets = await load();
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
    meta.set(name, { b, strokes, grid: gridOf(p) });
    if (!byStrokes.has(strokes)) byStrokes.set(strokes, []);
    byStrokes.get(strokes).push(name);
  }
  console.log(`indexed ${meta.size} components in ${Date.now() - t0}ms`);

  let seed = 987654321;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
  let sampled = 0, collapsed = 0, multi = 0;
  const examples = [];
  for (let t = 0; t < TESTS; t++) {
    const name = targets[Math.floor(rnd() * targets.length)];
    if (!name || !dump.has(name)) continue;
    const data = dump.get(name);
    const target = render(data);
    if (!target.array.length) continue;
    const targetSig = sig(target);
    const tGrid = gridOf(target);
    const tStrokes = kage.getEachStrokes(data).length;
    const pool = (byStrokes.get(tStrokes) || []).filter((n) => n !== name);
    const ranked = pool
      .map((n) => ({ n, d: hamming(tGrid, meta.get(n).grid) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 50);
    const origLines = data.split("$").filter(Boolean).length;
    sampled++;
    if (origLines >= 2) multi++;
    let hit = null;
    for (const { n } of ranked) {
      const d = `99:0:0:0:0:200:200:${n}:0:0:0`;
      if (sig(render(d)) === targetSig) { hit = n; break; }
    }
    if (hit) {
      collapsed++;
      if (examples.length < 8) examples.push({ name, hit, origLines });
    }
  }
  console.log(JSON.stringify({
    index: meta.size, sampled, multi, collapsed, rate: collapsed / sampled,
    seconds: (Date.now() - t0) / 1000, examples,
  }, null, 1));
}
main().catch((e) => { console.error(e); process.exit(1); });
