// Recover buhin placement from a target block's bounding box.
//
// The engine maps a component's own 200x200 space into (x1,y1)-(x2,y2) with a
// uniform per-axis scale.  Given the target block bbox and the component's
// natural bbox we can invert that mapping directly.  This script checks the
// inversion with the *known* component names first; retrieval is measured by
// buhin_probe.cjs.
const fs = require("fs");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const sample = JSON.parse(fs.readFileSync("kageinv/buhin_sample.json", "utf8"));
for (const [name, data] of Object.entries(sample)) kage.kBuhin.push(name, data);
const roots = fs.readFileSync("kageinv/roots.txt", "utf8").split(/\s+/).filter(Boolean);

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
  // quantized point-set signature
  return JSON.stringify(
    p.array
      .map((poly) => poly.array.map((q) => [q.x, q.y]).sort((a, b) => a[0] - b[0] || a[1] - b[1]))
      .sort()
  );
}

function parseBlocks(data) {
  const segs = data.split("$").filter(Boolean);
  const out = [];
  let strokeCursor = 0;
  for (const seg of segs) {
    if (!seg.startsWith("99:")) {
      out.push({ seg, strokes: 1, start: strokeCursor });
      strokeCursor += 1;
      continue;
    }
    const c = seg.split(":");
    const name = c[7];
    const n = kage.getEachStrokes(sample[name] || "").length;
    out.push({ seg, name, strokes: n, start: strokeCursor });
    strokeCursor += n;
  }
  return out;
}

function estimateBox(blockBox, compBox) {
  const sx = (blockBox.maxX - blockBox.minX) / (compBox.maxX - compBox.minX);
  const sy = (blockBox.maxY - blockBox.minY) / (compBox.maxY - compBox.minY);
  const x1 = blockBox.minX - compBox.minX * sx;
  const y1 = blockBox.minY - compBox.minY * sy;
  const x2 = x1 + 200 * sx;
  const y2 = y1 + 200 * sy;
  return [x1, y1, x2, y2].map((v) => Math.round(v));
}

let exact = 0;
let total = 0;
for (const root of roots) {
  const data = sample[root];
  if (!data) continue;
  const groups = kage.makeGlyph3(data);
  const blocks = parseBlocks(data).filter((b) => b.name);
  if (blocks.length === 0) continue;
  const targetSig = sig(render(data));
  const lines = [];
  const report = [];
  for (const b of blocks) {
    const slice = new Polygons();
    for (let i = b.start; i < b.start + b.strokes; i++) slice.array.push(...groups[i].array);
    const bb = bbox(slice);
    const cb = bbox(render(sample[b.name]));
    const box = estimateBox(bb, cb);
    lines.push(`99:0:0:${box[0]}:${box[1]}:${box[2]}:${box[3]}:${b.name}:0:0:0`);
    report.push({ name: b.name, box, block: [bb.minX, bb.minY, bb.maxX, bb.maxY].map((v) => Math.round(v)) });
  }
  const candidate = lines.join("$");
  const ok = sig(render(candidate)) === targetSig;
  total++;
  if (ok) exact++;
  console.log(root, ok ? "OK" : "FAIL");
  for (const r of report) console.log("  ", r.name, "box", r.box.join(","), "block", r.block.join(","));
}
console.log(`TOTAL exact=${exact}/${total}`);
