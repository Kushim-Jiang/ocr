// Inverse of `0` transform lines: undo the symmetry, retrieve the component,
// then emit `99:...:name$0:...` and verify.
const fs = require("fs");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const sample = JSON.parse(fs.readFileSync("kageinv/transform_sample.json", "utf8"));
for (const [name, data] of Object.entries(sample)) kage.kBuhin.push(name, data);

function bbox(polys) {
  let a = { minX: 1e9, minY: 1e9, maxX: -1e9, maxY: -1e9 };
  for (const p of polys.array) for (const q of p.array) {
    a.minX = Math.min(a.minX, q.x); a.maxX = Math.max(a.maxX, q.x);
    a.minY = Math.min(a.minY, q.y); a.maxY = Math.max(a.maxY, q.y);
  }
  return a;
}
function render(data) { const p = new Polygons(); kage.makeGlyph2(p, data); return p; }
function rawPts(p) { return p.array.flatMap((poly) => poly.array.map((q) => [q.x, q.y])); }
function normPts(p) {
  const b = bbox(p), w = b.maxX - b.minX || 1, h = b.maxY - b.minY || 1;
  return rawPts(p).map(([x, y]) => [(x - b.minX) / w, (y - b.minY) / h]);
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

// 8 symmetries around (100,100)
const T = {
  id: (x, y) => [x, y],
  r90: (x, y) => [y, 200 - x],
  r180: (x, y) => [200 - x, 200 - y],
  r270: (x, y) => [200 - y, x],
  fx: (x, y) => [200 - x, y],
  fy: (x, y) => [x, 200 - y],
  tr: (x, y) => [y, x],
  anti: (x, y) => [200 - y, 200 - x],
};
function normFromPts(pts) {
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  for (const [x, y] of pts) { minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
  const w = maxX - minX || 1, h = maxY - minY || 1;
  return pts.map(([x, y]) => [(x - minX) / w, (y - minY) / h]);
}

const lib = [];
for (const [name, data] of Object.entries(sample)) {
  const p = render(data);
  if (!p.array.length) continue;
  lib.push({ name, pts: normPts(p), strokes: kage.getEachStrokes(data).length });
}

const roots = fs.readFileSync("kageinv/transform_roots.txt", "utf8").split(/\s+/).filter(Boolean);
let ok = 0, top1 = 0, total = 0;
const failures = [];
for (const root of roots) {
  const data = sample[root];
  if (!data) continue;
  const segs = data.split("$").filter(Boolean);
  if (segs.length !== 2) continue;
  const bseg = segs.find((s) => s.startsWith("99:"));
  const zseg = segs.find((s) => s.startsWith("0:"));
  if (!bseg || !zseg) continue;
  const bc = bseg.split(":");
  const trueName = bc[7];
  const box = bc.slice(3, 7).join(":");
  const target = render(data);
  if (!target.array.length) continue;
  const tp = rawPts(target);
  const tStrokes = kage.getEachStrokes(data).length - 1; // minus the `0` line
  let best = null;
  for (const [tname, f] of Object.entries(T)) {
    const pts = normFromPts(tp.map(([x, y]) => f(x, y)));
    for (const item of lib) {
      if (item.strokes !== tStrokes) continue;
      const d = chamfer(pts, item.pts);
      if (!best || d < best.d) best = { d, name: item.name, tname };
    }
  }
  total++;
  if (!best) { failures.push({ root, trueName, got: null }); continue; }
  if (best.name === trueName) top1++;
  const expr = `99:0:0:${box}:${best.name}:0:0:0$${zseg}`;
  if (best && JSON.stringify(render(expr).array.map((p) => p.array.map((q) => [q.x, q.y]).sort())) === JSON.stringify(target.array.map((p) => p.array.map((q) => [q.x, q.y]).sort()))) ok++;
  else failures.push({ root, trueName, got: best && best.name, transform: best && best.tname });
}
console.log(JSON.stringify({ total, perfect: ok, top1, failures }, null, 1));
