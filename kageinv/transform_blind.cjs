// Blind inverse of a single `0` transform: recover component name, box, and the
// transform line from geometry alone.
const fs = require("fs");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const sample = JSON.parse(fs.readFileSync(process.argv[2] || "kageinv/transform_sample.json", "utf8"));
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
function normPtsFrom(pts) {
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  for (const [x, y] of pts) { minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
  const w = maxX - minX || 1, h = maxY - minY || 1;
  return pts.map(([x, y]) => [(x - minX) / w, (y - minY) / h]);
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
const T = {
  id: [(x, y) => [x, y], null],
  r90: [(x, y) => [y, 200 - x], "0:99:1:0:0:200:200"],
  r180: [(x, y) => [200 - x, 200 - y], "0:99:2:0:0:200:200"],
  r270: [(x, y) => [200 - y, x], "0:99:3:0:0:200:200"],
  fx: [(x, y) => [200 - x, y], "0:98:0:0:0:200:200"],
  fy: [(x, y) => [x, 200 - y], "0:97:0:0:0:200:200"],
};
const rects = ["0:0:200:200", "0:0:100:200", "0:0:200:100", "0:0:100:100"];

const lib = [];
for (const [name, data] of Object.entries(sample)) {
  const p = render(data);
  if (!p.array.length) continue;
  lib.push({ name, pts: normPts(p), strokes: kage.getEachStrokes(data).length });
}

const roots = fs.readFileSync(process.argv[3] || "kageinv/transform_roots.txt", "utf8").split(/\s+/).filter(Boolean);
let ok = 0, total = 0;
const failures = [];
for (const root of roots) {
  const data = sample[root];
  if (!data) continue;
  const segs = data.split("$").filter(Boolean);
  if (segs.length !== 2) continue;
  const bseg = segs.find((s) => s.startsWith("99:"));
  const zseg = segs.find((s) => s.startsWith("0:"));
  if (!bseg || !zseg) continue;
  const trueName = bseg.split(":")[7];
  const target = render(data);
  if (!target.array.length) continue;
  const tStrokes = kage.getEachStrokes(data).length - 1;
  const tp = rawPts(target);

  // candidate components from inverse symmetries
  const cand = [];
  for (const [tname, [f]] of Object.entries(T)) {
    const pts = normPtsFrom(tp.map(([x, y]) => f(x, y)));
    for (const item of lib) {
      if (item.strokes !== tStrokes) continue;
      cand.push({ name: item.name, d: chamfer(pts, item.pts), tname });
    }
  }
  cand.sort((a, b) => a.d - b.d);
  const seen = new Set();
  let found = null;
  for (const c of cand.slice(0, 60)) {
    if (seen.has(c.name)) continue;
    seen.add(c.name);
    const comp = render(sample[c.name]);
    const cb = bbox(comp);
    for (const zline of Object.values(T).map((x) => x[1]).filter(Boolean).concat(
      rects.flatMap((r) => ["0:99:1", "0:99:2", "0:99:3", "0:97", "0:98"].map((p) => `${p}:${r}`))
    )) {
      // inverse-transform target points, estimate box against component bbox
      const f = T[c.tname][0];
      const pts = tp.map(([x, y]) => f(x, y));
      const tb = bbox({ array: [{ array: pts.map(([x, y]) => ({ x, y })) }] });
      const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
      const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
      const x1 = Math.round(tb.minX - cb.minX * sx), y1 = Math.round(tb.minY - cb.minY * sy);
      const est = [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
      const tryExpr = (bb) => JSON.stringify(render(`99:0:0:${bb.join(":")}:${c.name}:0:0:0$${zline}`).array.map((p) => p.array.map((q) => [q.x, q.y]).sort())) === JSON.stringify(target.array.map((p) => p.array.map((q) => [q.x, q.y]).sort()));
      const variants = [
        est,
        [est[2], est[1], est[0], est[3]],
        [est[0], est[3], est[2], est[1]],
        [est[2], est[3], est[0], est[1]],
      ];
      for (const base of variants) {
        if (tryExpr(base)) { found = { name: c.name, zline, box: base }; break; }
        for (let d = 1; d <= 2 && !found; d++)
          for (let a = -d; a <= d && !found; a++)
            for (let b = -d; b <= d && !found; b++)
              for (let cc = -d; cc <= d && !found; cc++)
                for (let e = -d; e <= d && !found; e++)
                  if (tryExpr([base[0] + a, base[1] + b, base[2] + cc, base[3] + e])) {
                    found = { name: c.name, zline, box: [base[0] + a, base[1] + b, base[2] + cc, base[3] + e] };
                    break;
                  }
        if (found) break;
      }
      if (found) break;
    }
    if (found) break;
  }
  total++;
  if (found) ok++;
  else failures.push({ root, trueName });
}
console.log(JSON.stringify({ total, perfect: ok, rate: ok / total, failures }, null, 1));
