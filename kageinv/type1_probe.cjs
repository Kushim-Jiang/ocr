// Type-1 (straight) stroke inversion, any angle.
//
// Body polygon point order is [start-left, end-left, end-right, start-right],
// so the spine is midpoint(p0,p3) -> midpoint(p1,p2).  Head/tail codes are then
// enumerated and verified by re-rendering.
const fs = require("fs");
const readline = require("readline");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const H = [0, 2, 12, 22, 32, 7, 27];
const T = [0, 2, 4, 5, 7, 8, 13, 23, 24, 32, 313, 413];

function bbox(polys) {
  let a = { minX: 1e9, minY: 1e9, maxX: -1e9, maxY: -1e9 };
  for (const p of polys.array) for (const q of p.array) {
    a.minX = Math.min(a.minX, q.x); a.maxX = Math.max(a.maxX, q.x);
    a.minY = Math.min(a.minY, q.y); a.maxY = Math.max(a.maxY, q.y);
  }
  return a;
}
function area(poly) {
  let s = 0;
  for (let i = 0; i < poly.array.length; i++) {
    const p = poly.array[i], q = poly.array[(i + 1) % poly.array.length];
    s += p.x * q.y - q.x * p.y;
  }
  return Math.abs(s) / 2;
}
function bodyOf(polys) {
  let best = polys.array[0];
  for (const p of polys.array) if (area(p) > area(best)) best = p;
  return best;
}
function sig(p) {
  return JSON.stringify(p.array.map((poly) => poly.array.map((q) => [q.x, q.y]).sort((a, b) => a[0] - b[0] || a[1] - b[1])).sort());
}
function render(d) { const p = new Polygons(); kage.makeGlyph2(p, d); return p; }

function recover(polys) {
  if (!polys.array.length) return null;
  const body = bodyOf(polys);
  const a = body.array;
  if (a.length !== 4) return null;
  // The two shortest edges are the caps; their midpoints are the spine ends.
  const edges = [[0, 1], [1, 2], [2, 3], [3, 0]].map(([i, j]) => ({
    i, j, len: Math.hypot(a[i].x - a[j].x, a[i].y - a[j].y),
  })).sort((p, q) => p.len - q.len);
  const mid = (e) => [Math.round((a[e.i].x + a[e.j].x) / 2), Math.round((a[e.i].y + a[e.j].y) / 2)];
  const m1 = mid(edges[0]), m2 = mid(edges[1]);
  const target = sig(polys);
  for (const [p, q] of [[m1, m2], [m2, m1]]) {
    for (const h of H) for (const t of T) {
      const d = `1:${h}:${t}:${p[0]}:${p[1]}:${q[0]}:${q[1]}`;
      if (sig(render(d)) === target) return d;
    }
  }
  return null;
}

async function main() {
  const rl = readline.createInterface({ input: fs.createReadStream("temp/dump/dump_newest_only.txt"), crlfDelay: Infinity });
  let header = 0, n = 0, ok = 0, strokeOk = 0, strokeTotal = 0;
  const failures = [];
  for await (const line of rl) {
    if (header < 1) { header++; continue; }
    const i = line.indexOf("|"); if (i < 0) continue;
    const j = line.indexOf("|", i + 1); if (j < 0) continue;
    const name = line.slice(0, i).trim(), data = line.slice(j + 1).trim();
    const segs = data.split("$").filter(Boolean);
    if (!segs.length || segs.some((s) => !s.startsWith("1:"))) continue;
    if (segs.length > 6) continue;
    const groups = kage.makeGlyph3(data);
    if (groups.length !== segs.length) continue;
    const rec = [];
    let all = true;
    for (let k = 0; k < groups.length; k++) {
      const st = recover(groups[k]);
      strokeTotal++;
      if (st) { strokeOk++; rec.push(st); } else { all = false; rec.push(null); }
    }
    if (all && sig(render(rec.join("$"))) === sig(render(data))) ok++;
    else if (failures.length < 5) failures.push({ name, data, rec });
    n++;
    if (n >= 300) break;
  }
  console.log(JSON.stringify({ glyphs: n, perfect: ok, strokeOk, strokeTotal, failures }, null, 1));
}
main().catch((e) => { console.error(e); process.exit(1); });
