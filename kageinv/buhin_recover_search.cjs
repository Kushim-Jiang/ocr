// Recover buhin placement by local integer search around the bbox estimate.
//
// The direct bbox inversion is off by a few units because global `adjust*`
// changes the target block's bbox.  Coordinate descent over the four box
// parameters (plus optional component variant) recovers the exact box when the
// component name is known.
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
function exactSig(p) {
  return JSON.stringify(
    p.array
      .map((poly) => poly.array.map((q) => [q.x, q.y]).sort((a, b) => a[0] - b[0] || a[1] - b[1]))
      .sort()
  );
}
function normPts(polys, b) {
  const w = b.maxX - b.minX || 1, h = b.maxY - b.minY || 1;
  return polys.array.flatMap((p) => p.array.map((q) => [(q.x - b.minX) / w, (q.y - b.minY) / h]));
}
function chamfer(a, b) {
  let max = 0;
  for (const src of [a, b]) {
    const dst = src === a ? b : a;
    for (const p of src) {
      let best = 1e9;
      for (const q of dst) best = Math.min(best, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2);
      max = Math.max(max, Math.sqrt(best));
    }
  }
  return max;
}
function blocksOf(data) {
  const segs = data.split("$").filter(Boolean);
  const out = [];
  let cursor = 0;
  for (const seg of segs) {
    if (seg.startsWith("99:")) {
      const c = seg.split(":");
      const name = c[7];
      const n = kage.getEachStrokes(sample[name] || "").length;
      out.push({ name, strokes: n, start: cursor });
      cursor += n;
    } else {
      cursor += 1;
    }
  }
  return out;
}
function estimateBox(bb, cb) {
  const sx = (bb.maxX - bb.minX) / (cb.maxX - cb.minX);
  const sy = (bb.maxY - bb.minY) / (cb.maxY - cb.minY);
  const x1 = bb.minX - cb.minX * sx;
  const y1 = bb.minY - cb.minY * sy;
  return [x1, y1, x1 + 200 * sx, y1 + 200 * sy].map((v) => Math.round(v));
}

let solved = 0, total = 0;
for (const root of roots) {
  const data = sample[root];
  if (!data) continue;
  const blocks = blocksOf(data);
  if (blocks.length === 0 || blocks.length !== data.split("$").filter(Boolean).length) continue; // skip mixed
  const target = render(data);
  const targetSig = exactSig(target);
  const targetGroups = kage.makeGlyph3(data);
  const targetBlocks = blocks.map((b) => {
    const p = new Polygons();
    for (let i = b.start; i < b.start + b.strokes; i++) p.array.push(...targetGroups[i].array);
    return { pts: normPts(p, bbox(p)), bbox: bbox(p) };
  });
  const boxes = blocks.map((b, i) => {
    const p = new Polygons();
    for (let j = b.start; j < b.start + b.strokes; j++) p.array.push(...targetGroups[j].array);
    return estimateBox(bbox(p), bbox(render(sample[b.name])));
  });
  const makeData = () => blocks.map((b, i) => `99:0:0:${boxes[i].join(":")}:${b.name}:0:0:0`).join("$");
  const score = () => {
    const cand = makeData();
    if (exactSig(render(cand)) === targetSig) return 0;
    let sum = 0;
    const g = kage.makeGlyph3(cand);
    blocks.forEach((b, i) => {
      const p = new Polygons();
      for (let j = b.start; j < b.start + b.strokes; j++) p.array.push(...g[j].array);
      sum += chamfer(normPts(p, bbox(p)), targetBlocks[i].pts);
    });
    return sum;
  };
  // coordinate descent on the 4 box params of each block
  for (let iter = 0; iter < 3; iter++) {
    for (let bi = 0; bi < boxes.length; bi++) {
      for (let pi = 0; pi < 4; pi++) {
        let best = score(), bestVal = boxes[bi][pi];
        for (let d = -8; d <= 8; d++) {
          if (d === 0) continue;
          const old = boxes[bi][pi];
          boxes[bi][pi] = old + d;
          const s = score();
          if (s < best) { best = s; bestVal = boxes[bi][pi]; }
          boxes[bi][pi] = old;
        }
        boxes[bi][pi] = bestVal;
      }
    }
  }
  const ok = exactSig(render(makeData())) === targetSig;
  total++;
  if (ok) solved++;
  console.log(root, ok ? "OK" : "FAIL", JSON.stringify(boxes));
}
console.log(`TOTAL exact=${solved}/${total}`);
