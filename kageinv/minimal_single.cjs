// Minimal single-buhin recovery: image = one component with an arbitrary box.
//
// Builds a normalized-outline index of the most frequent buhin names, then for
// each synthetic target recovers
//     99:0:0:x1:y1:x2:y2:name:0:0:0
// (one top-level line = minimal cost) and verifies it by re-rendering.
const fs = require("fs");
const readline = require("readline");
const crypto = require("crypto");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const DUMP = "temp/dump/dump_newest_only.txt";
const INDEX_N = +(process.argv[2] || 20000);
const TESTS = +(process.argv[3] || 500);

const kage = makeKage();
const dump = new Map();
const freq = new Map();

function refsOf(data) {
  const out = [];
  for (const seg of data.split("$")) {
    if (seg.startsWith("99:")) {
      const c = seg.split(":");
      if (c[7]) out.push(c[7]);
    }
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
    const name = line.slice(0, i).trim();
    const data = line.slice(j + 1).trim();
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
  const b = bbox(polys);
  const w = b.maxX - b.minX || 1, h = b.maxY - b.minY || 1;
  const parts = polys.array.map((poly) => {
    let pts = poly.array.map((q) => [((q.x - b.minX) / w).toFixed(2), ((q.y - b.minY) / h).toFixed(2)]);
    if (!pts.length) return "";
    let best = 0;
    for (let i = 1; i < pts.length; i++) {
      if (pts[i][0] < pts[best][0] || (pts[i][0] === pts[best][0] && pts[i][1] < pts[best][1])) best = i;
    }
    pts = pts.slice(best).concat(pts.slice(0, best));
    return pts.map((p) => p.join(",")).join(";");
  }).sort();
  return parts.join("|");
}
const hash = (s) => crypto.createHash("sha1").update(s).digest("hex");

async function main() {
  const t0 = Date.now();
  await load();
  console.log(`loaded ${dump.size} glyphs, ${freq.size} refs in ${Date.now() - t0}ms`);

  const names = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, INDEX_N).map(([n]) => n);
  const index = new Map();
  const meta = new Map();
  let built = 0;
  for (const name of names) {
    const data = dump.get(name);
    if (!data) continue;
    let p;
    try { p = render(data); } catch { continue; }
    if (!p.array.length) continue;
    const s = sig(p);
    const b = bbox(p);
    if (!(b.maxX > b.minX && b.maxY > b.minY)) continue;
    const h = hash(s);
    if (!index.has(h)) index.set(h, []);
    index.get(h).push(name);
    meta.set(name, { b, strokes: kage.getEachStrokes(data).length });
    built++;
  }
  console.log(`indexed ${built} components, ${index.size} distinct outlines in ${Date.now() - t0}ms`);

  // Deterministic LCG for reproducible sampling.
  let seed = 123456789;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
  let ok = 0, total = 0, nameTop1 = 0, boxDirect = 0;
  const failures = [];
  for (let t = 0; t < TESTS; t++) {
    const name = names[Math.floor(rnd() * names.length)];
    const m = meta.get(name);
    if (!m) continue;
    const box = Math.random() < 0.2 ? [0, 0, 200, 200] : [
      Math.round(-50 + rnd() * 150),
      Math.round(-50 + rnd() * 150),
      0, 0,
    ];
    if (box[2] === 0) {
      box[2] = box[0] + Math.round(80 + rnd() * 220);
      box[3] = box[1] + Math.round(80 + rnd() * 220);
    }
    const targetData = `99:0:0:${box.join(":")}:${name}:0:0:0`;
    const target = render(targetData);
    if (!target.array.length) continue;
    const targetSig = sig(target);
    const cands = [name]; // oracle name: isolate placement recovery
    if (cands.includes(name)) nameTop1++; 

    let found = null;
    for (const cand of cands.slice(0, 8)) {
      const cm = meta.get(cand); 
      if (!cm) continue;
      const tb = bbox(target), cb = cm.b;
      const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
      const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
      const x1 = Math.round(tb.minX - cb.minX * sx);
      const y1 = Math.round(tb.minY - cb.minY * sy);
      const est = [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
      // direct estimate
      let data = `99:0:0:${est.join(":")}:${cand}:0:0:0`; 
      if (sig(render(data)) === targetSig) { found = { cand, est, direct: true }; break; }
      // small integer search
      for (let d = 1; d <= 5 && !found; d++) {
        for (let a = -d; a <= d && !found; a++)
          for (let b = -d; b <= d && !found; b++)
            for (let c = -d; c <= d && !found; c++)
              for (let e = -d; e <= d && !found; e++) {
                const box2 = [est[0] + a, est[1] + b, est[2] + c, est[3] + e];
                const d2 = `99:0:0:${box2.join(":")}:${cand}:0:0:0`;
                if (sig(render(d2)) === targetSig) found = { cand, est: box2, direct: false };
              }
      }
      if (found) break;
    }
    total++;
    if (found) {
      ok++;
      if (found.direct) boxDirect++;
    } else if (failures.length < 5) failures.push({ name, box });
  }
  console.log(JSON.stringify({
    index: built, tests: total, perfect: ok, rate: ok / total,
    nameInCandidates: nameTop1 / total, boxDirect: boxDirect / total,
    seconds: (Date.now() - t0) / 1000, failures,
  }, null, 1));
}

main().catch((e) => { console.error(e); process.exit(1); });
