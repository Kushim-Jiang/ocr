// Multi-buhin assembly with known component names.
//
// The missing piece for multi-component glyphs is placement: each block's
// (x1,y1,x2,y2) is only approximately recoverable from its bbox because global
// `adjust*` perturbs the block.  This script alternates exact box search per
// block while holding the others fixed, then verifies the whole glyph.
const fs = require("fs");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const sample = JSON.parse(fs.readFileSync("kageinv/buhin_sample.json", "utf8"));
for (const [name, data] of Object.entries(sample)) kage.kBuhin.push(name, data);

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

// roots that are pure 2-4 buhin compositions
const roots = [
  "u6f22-j", "u660e-j", "u8a9e-j", "u8ab2-j", "u5b57-j", "u5b66-j", "u6821-j",
  "u68ee-j", "u5b89-j", "u5bb6-j", "u8ab0-j", "u8a71-j", "u8a18-j", "u8a2d-j",
  "u8a69-j", "u8aac-j", "u8aad-j", "u8abf-j", "u8acb-j", "u8ac7-j",
];

let ok = 0, total = 0;
const failures = [];
for (const root of roots) {
  const data = sample[root];
  if (!data) continue;
  const segs = data.split("$").filter(Boolean);
  if (!segs.every((s) => s.startsWith("99:"))) continue;
  const blocks = segs.map((seg) => {
    const c = seg.split(":");
    const name = c[7];
    return { name, strokes: kage.getEachStrokes(sample[name] || "").length, box: [+c[3], +c[4], +c[5], +c[6]] };
  });
  const target = render(data);
  const targetSig = sig(target);
  const groups = kage.makeGlyph3(data);
  let cursor = 0;
  const targetBlocks = blocks.map((b) => {
    const p = new Polygons();
    for (let i = cursor; i < cursor + b.strokes; i++) p.array.push(...groups[i].array);
    cursor += b.strokes;
    return p;
  });

  // bbox-based initialisation
  const boxes = blocks.map((b, i) => {
    const tb = bbox(targetBlocks[i]), cb = bbox(render(sample[b.name]));
    const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
    const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
    const x1 = Math.round(tb.minX - cb.minX * sx), y1 = Math.round(tb.minY - cb.minY * sy);
    return [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
  });

  const expr = () => blocks.map((b, i) => `99:0:0:${boxes[i].join(":")}:${b.name}:0:0:0`).join("$");
  let found = sig(render(expr())) === targetSig;

  // Alternate: exhaustively search one block's box (±5), others fixed.
  for (let pass = 0; pass < 3 && !found; pass++) {
    for (let bi = 0; bi < blocks.length && !found; bi++) {
      const est = boxes[bi].slice();
      outer: for (let a = -8; a <= 8; a++)
        for (let b = -8; b <= 8; b++)
          for (let c = -8; c <= 8; c++)
            for (let e = -8; e <= 8; e++) {
              boxes[bi] = [est[0] + a, est[1] + b, est[2] + c, est[3] + e];
              if (sig(render(expr())) === targetSig) { found = true; break outer; }
            }
      if (!found) boxes[bi] = est;
    }
  }
  total++;
  if (found) ok++;
  else failures.push({ root, boxes, trueBoxes: blocks.map((b) => b.box) });
}

console.log(JSON.stringify({ total, perfect: ok, rate: ok / total, failures }, null, 1));
