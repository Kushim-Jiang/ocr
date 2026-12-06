// Probe: are buhin blocks recognizable from the rendered outline?
//
// For each root glyph, split its expanded strokes by the top-level `99` lines,
// render each component standalone, normalize both by their bounding boxes, and
// compare.  If the block matches, a component index can recover the name and
// placement from geometry alone.
const fs = require("fs");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const sample = JSON.parse(fs.readFileSync("kageinv/buhin_sample.json", "utf8"));
for (const [name, data] of Object.entries(sample)) kage.kBuhin.push(name, data);
const roots = fs
  .readFileSync("kageinv/roots.txt", "utf8")
  .split(/\s+/)
  .filter(Boolean);

function bbox(polys) {
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  for (const p of polys.array) for (const q of p.array) {
    minX = Math.min(minX, q.x); maxX = Math.max(maxX, q.x);
    minY = Math.min(minY, q.y); maxY = Math.max(maxY, q.y);
  }
  return { minX, minY, maxX, maxY };
}

function normPoints(polys, b) {
  const w = b.maxX - b.minX || 1;
  const h = b.maxY - b.minY || 1;
  return polys.array.map((p) =>
    p.array.map((q) => [Number(((q.x - b.minX) / w).toFixed(4)), Number(((q.y - b.minY) / h).toFixed(4))])
  );
}

function chamfer(a, b) {
  // symmetric nearest-point distance between two point sets
  const pa = a.flat();
  const pb = b.flat();
  let max = 0;
  for (const src of [pa, pb]) {
    const dst = src === pa ? pb : pa;
    for (const p of src) {
      let best = 1e9;
      for (const q of dst) best = Math.min(best, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2);
      max = Math.max(max, Math.sqrt(best));
    }
  }
  return max;
}

function renderComponent(data) {
  const p = new Polygons();
  kage.makeGlyph2(p, data);
  return p;
}

// A tiny retrieval library: every extracted glyph is a candidate component.
const library = Object.entries(sample).map(([name, data]) => {
  const p = renderComponent(data);
  return { name, pts: normPoints(p, bbox(p)) };
});

function probe(root) {
  const data = sample[root];
  if (!data) return null;
  const groups = kage.makeGlyph3(data);
  const segs = data.split("$").filter(Boolean);
  let cursor = 0;
  const blocks = [];
  for (const seg of segs) {
    if (seg.startsWith("99:")) {
      const name = seg.split(":")[7];
      const n = kage.getEachStrokes(sample[name] || "").length;
      blocks.push({ name, n, start: cursor });
      cursor += n;
    } else {
      blocks.push({ name: null, n: 1, start: cursor });
      cursor += 1;
    }
  }
  const results = [];
  for (const b of blocks) {
    if (!b.name || !sample[b.name] || b.n === 0) continue;
    const slice = new Polygons();
    for (let i = b.start; i < b.start + b.n; i++) slice.array.push(...groups[i].array);
    const comp = renderComponent(sample[b.name]);
    const sb = bbox(slice), cb = bbox(comp);
    const pts = normPoints(slice, sb);
    const d = chamfer(pts, normPoints(comp, cb));
    const ranked = library
      .map((x) => ({ name: x.name, d: chamfer(pts, x.pts) }))
      .sort((x, y) => x.d - y.d);
    const rank = ranked.findIndex((x) => x.name === b.name) + 1;
    results.push({ name: b.name, strokes: b.n, chamfer: d, rank, top: ranked[0].name, exact: d < 1e-4 });
  }
  return { root, blocks: results };
}

const out = [];
for (const r of roots) {
  const res = probe(r);
  if (res) out.push(res);
}
for (const res of out) {
  const ok = res.blocks.filter((b) => b.exact).length;
  console.log(res.root, `${ok}/${res.blocks.length}`);
  for (const b of res.blocks) console.log("  ", b.exact ? "OK " : "FAIL", b.name, b.strokes, b.chamfer.toFixed(4), `rank=${b.rank}`, `top=${b.top}`);
}
const total = out.reduce((s, r) => s + r.blocks.length, 0);
const exact = out.reduce((s, r) => s + r.blocks.filter((b) => b.exact).length, 0);
const top1 = out.reduce((s, r) => s + r.blocks.filter((b) => b.rank === 1).length, 0);
const top5 = out.reduce((s, r) => s + r.blocks.filter((b) => b.rank <= 5).length, 0);
console.log(`TOTAL exact=${exact}/${total} top1=${top1}/${total} top5=${top5}/${total}`);
