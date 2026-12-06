// Multi-buhin placement by Chamfer coordinate descent with restarts.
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
function rawPts(polys) {
  return polys.array.flatMap((p) => p.array.map((q) => [q.x, q.y]));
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
    return { name, strokes: kage.getEachStrokes(sample[name] || "").length };
  });
  const target = render(data);
  const targetSig = sig(target);
  const groups = kage.makeGlyph3(data);
  let cursor = 0;
  const targetBlocks = blocks.map((b) => {
    const p = new Polygons();
    for (let i = cursor; i < cursor + b.strokes; i++) p.array.push(...groups[i].array);
    cursor += b.strokes;
    return rawPts(p);
  });
  const boxes0 = blocks.map((b, i) => {
    const p = new Polygons();
    let c0 = 0;
    for (let k = 0; k < i; k++) c0 += blocks[k].strokes;
    for (let k = c0; k < c0 + b.strokes; k++) p.array.push(...groups[k].array);
    const tb = bbox(p), cb = bbox(render(sample[b.name]));
    const sx = (tb.maxX - tb.minX) / (cb.maxX - cb.minX);
    const sy = (tb.maxY - tb.minY) / (cb.maxY - cb.minY);
    const x1 = Math.round(tb.minX - cb.minX * sx), y1 = Math.round(tb.minY - cb.minY * sy);
    return [x1, y1, Math.round(x1 + 200 * sx), Math.round(y1 + 200 * sy)];
  });

  const expr = (boxes) => blocks.map((b, i) => `99:0:0:${boxes[i].join(":")}:${b.name}:0:0:0`).join("$");
  const exact = (boxes) => sig(render(expr(boxes))) === targetSig;
  const score = (boxes) => {
    const g = kage.makeGlyph3(expr(boxes));
    let s = 0, c = 0;
    for (let i = 0; i < blocks.length; i++) {
      const p = new Polygons();
      for (let k = c; k < c + blocks[i].strokes; k++) p.array.push(...g[k].array);
      c += blocks[i].strokes;
      s += chamfer(rawPts(p), targetBlocks[i]);
    }
    return s;
  };

  let bestBoxes = null, bestScore = Infinity;
  let seed = 42 + root.length;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
  for (let restart = 0; restart < 6; restart++) {
    let boxes = boxes0.map((b) => b.slice());
    if (restart > 0) boxes = boxes.map((b) => b.map((v) => v + Math.round((rnd() - 0.5) * 20)));
    let s = score(boxes);
    for (let iter = 0; iter < 3; iter++) {
      for (let bi = 0; bi < blocks.length; bi++) {
        for (let pi = 0; pi < 4; pi++) {
          const base = boxes[bi][pi];
          let bestVal = base, best = s;
          for (let d = -20; d <= 20; d++) {
            boxes[bi][pi] = base + d;
            const v = score(boxes);
            if (v < best) { best = v; bestVal = base + d; }
          }
          boxes[bi][pi] = bestVal;
          s = best;
        }
      }
    }
    if (s < bestScore) { bestScore = s; bestBoxes = boxes.map((b) => b.slice()); }
    if (exact(boxes)) { bestBoxes = boxes; break; }
  }
  // Final exact polish: bounded exhaustive search around the Chamfer optimum.
  if (!exact(bestBoxes)) {
    for (let pass = 0; pass < 3 && !exact(bestBoxes); pass++) {
      for (let bi = 0; bi < blocks.length && !exact(bestBoxes); bi++) {
        const est = bestBoxes[bi].slice();
        outer: for (let a = -3; a <= 3; a++)
          for (let b = -3; b <= 3; b++)
            for (let c = -3; c <= 3; c++)
              for (let e = -3; e <= 3; e++) {
                const trial = bestBoxes.map((x) => x.slice());
                trial[bi] = [est[0] + a, est[1] + b, est[2] + c, est[3] + e];
                if (exact(trial)) { bestBoxes = trial; break outer; }
              }
      }
    }
  }
  total++;
  if (exact(bestBoxes)) ok++;
  else failures.push({ root, bestBoxes, bestScore });
}
console.log(JSON.stringify({ total, perfect: ok, rate: ok / total, failures }, null, 1));
