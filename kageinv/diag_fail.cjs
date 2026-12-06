const fs = require("fs");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");
const k = makeKage();
const s = JSON.parse(fs.readFileSync("kageinv/multi_sample.json", "utf8"));
for (const [n, d] of Object.entries(s)) k.kBuhin.push(n, d);
const base = (n) => n.replace(/@\d+$/, "");
k.kBuhin.search = (n) => s[n] || s[base(n)] || "";
function bbox(p) {
  let a = { minX: 1e9, minY: 1e9, maxX: -1e9, maxY: -1e9 };
  for (const q of p.array) for (const r of q.array) {
    a.minX = Math.min(a.minX, r.x); a.maxX = Math.max(a.maxX, r.x);
    a.minY = Math.min(a.minY, r.y); a.maxY = Math.max(a.maxY, r.y);
  }
  return a;
}
function render(d) { const p = new Polygons(); k.makeGlyph2(p, d); return p; }
for (const root of ["u17fa1", "u2ff1-u5c71-u8edf-var-001"]) {
  const d = s[root];
  console.log("ROOT", root, d);
  const segs = d.split("$").filter(Boolean);
  const groups = k.makeGlyph3(d);
  let cur = 0;
  segs.forEach((seg) => {
    const c = seg.split(":");
    const n = c[7];
    const cd = s[base(n)];
    const comp = render(cd);
    const cb = bbox(comp);
    const st = k.makeGlyph3(cd).length;
    const p = new Polygons();
    for (let j = cur; j < cur + st; j++) p.array.push(...groups[j].array);
    cur += st;
    const tb = bbox(p);
    const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
    const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
    const x1 = Math.round(tb.minX - cb.minX * sx), y1 = Math.round(tb.minY - cb.minY * sy);
    const est = [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
    console.log(" block", n, "true", c.slice(3, 7).join(","), "est", est.join(","), "targetBBox", [tb.minX, tb.minY, tb.maxX, tb.maxY].map((v) => +v.toFixed(1)).join(","), "compBBox", [cb.minX, cb.minY, cb.maxX, cb.maxY].map((v) => +v.toFixed(1)).join(","), "strokes", st);
  });
}
