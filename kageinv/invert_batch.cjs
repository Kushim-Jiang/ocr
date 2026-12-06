// Batch exact inversion for axis-aligned type-1 glyphs.
//
// Candidate generation is calibration-based: for every (head, tail) code pair
// we render a probe stroke and record how far its outline extends beyond the
// spine endpoints.  Given a target stroke group we then invert those offsets.
// A candidate is kept only if its outline equals the target group's outline;
// combinations are accepted only if the whole glyph re-renders exactly.
//
// Usage: node invert_batch.cjs [axis1.jsonl] [limit]
const fs = require("fs");
const readline = require("readline");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const H = [0, 2, 12, 22, 32, 7, 27];
const T = [0, 2, 4, 5, 7, 8, 13, 23, 24, 32, 313, 413];
const MAX_ALIASES = 8;
const MAX_TRIES = 30000;

function canonPoly(poly) {
  const pts = poly.array.map((p) => [p.x, p.y]);
  if (!pts.length) return "";
  let best = 0;
  for (let i = 1; i < pts.length; i++) {
    if (pts[i][0] < pts[best][0] || (pts[i][0] === pts[best][0] && pts[i][1] < pts[best][1])) best = i;
  }
  const rot = pts.slice(best).concat(pts.slice(0, best));
  return rot.map((p) => p[0] + "," + p[1]).join(";");
}
const sigOf = (polys) => polys.array.map(canonPoly).sort().join("|");

function bboxOf(polys) {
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
const line = (h, t, x1, y1, x2, y2) => `1:${h}:${t}:${x1}:${y1}:${x2}:${y2}`;

const calib = {};
for (const h of H) for (const t of T) {
  const vb = bboxOf(render(line(h, t, 100, 50, 100, 150)));
  const hb = bboxOf(render(line(h, t, 20, 100, 180, 100)));
  calib[`v${h},${t}`] = { top: 50 - vb.minY, bottom: vb.maxY - 150, cx: (vb.minX + vb.maxX) / 2 - 100 };
  calib[`h${h},${t}`] = { left: 20 - hb.minX, right: hb.maxX - 180, cy: (hb.minY + hb.maxY) / 2 - 100 };
}

function candidatesFor(group) {
  const b = bboxOf(group);
  const target = sigOf(group);
  const targetCount = group.array.length;
  const w = b.maxX - b.minX, h = b.maxY - b.minY;
  const vertical = h > w;
  const scored = [];
  for (const head of H) for (const tail of T) {
    const c = calib[`${vertical ? "v" : "h"}${head},${tail}`];
    let x1, y1, x2, y2;
    if (vertical) {
      x1 = x2 = Math.round((b.minX + b.maxX) / 2 - c.cx);
      y1 = Math.round(b.minY + c.top);
      y2 = Math.round(b.maxY - c.bottom);
    } else {
      y1 = y2 = Math.round((b.minY + b.maxY) / 2 - c.cy);
      x1 = Math.round(b.minX + c.left);
      x2 = Math.round(b.maxX - c.right);
    }
    // Small search around the calibrated proposal absorbs cross-stroke
    // adjustment offsets and 0.1px rounding.
    for (const dx of [0, -1, 1]) for (const dy1 of [0, -1, 1]) for (const dy2 of [0, -1, 1]) {
      if (!vertical && (dy1 !== 0 || dy2 !== 0)) continue;
      if (vertical && dx !== 0) continue;
      const s = vertical
        ? line(head, tail, x1, y1 + dy1, x1, y2 + dy2)
        : line(head, tail, x1 + dx, y1, x2 + dx, y1);
      const p = render(s);
      if (sigOf(p) === target) {
        // Exact aliases first; they are strongly preferred.
        scored.push({ s, err: -1 });
        break;
      }
      if (p.array.length !== targetCount) continue;
      const pb = bboxOf(p);
      const err = Math.abs(pb.minX - b.minX) + Math.abs(pb.maxX - b.maxX) + Math.abs(pb.minY - b.minY) + Math.abs(pb.maxY - b.maxY);
      if (err <= 5) scored.push({ s, err });
    }
  }
  scored.sort((a, b) => a.err - b.err);
  return [...new Set(scored.slice(0, MAX_ALIASES).map((x) => x.s))];
}

function invert(data) {
  const groups = kage.makeGlyph3(data);
  const options = groups.map(candidatesFor);
  if (options.some((o) => o.length === 0)) return { ok: false, why: "no candidates" };
  const target = sigOf(render(data));
  const current = [];
  let tried = 0;
  let answer = null;
  function dfs(i) {
    if (answer) return;
    if (tried > MAX_TRIES) return;
    if (i === options.length) {
      tried++;
      const candidate = current.join("$");
      if (sigOf(render(candidate)) === target) answer = candidate;
      return;
    }
    for (const s of options[i]) {
      current.push(s);
      dfs(i + 1);
      current.pop();
      if (answer) return;
    }
  }
  dfs(0);
  return { ok: !!answer, recovered: answer, tried, options: options.map((o) => o.length) };
}

async function main() {
  const path = process.argv[2] || "kageinv/axis1.jsonl";
  const limit = +(process.argv[3] || 0);
  const rl = readline.createInterface({ input: fs.createReadStream(path), crlfDelay: Infinity });
  let n = 0, ok = 0, fail = 0;
  const failures = [];
  const t0 = Date.now();
  for await (const row of rl) {
    if (!row.trim()) continue;
    const { name, data } = JSON.parse(row);
    const r = invert(data);
    n++;
    if (r.ok) ok++;
    else {
      fail++;
      if (failures.length < 20) failures.push({ name, data, ...r });
    }
    if (limit && n >= limit) break;
    if (n % 100 === 0) console.error(`${n} ok=${ok} fail=${fail} ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  }
  console.log(JSON.stringify({ n, ok, fail, rate: ok / n, seconds: (Date.now() - t0) / 1000, failures }, null, 1));
}

main().catch((e) => { console.error(e); process.exit(1); });
