// Exact inverse for glyphs made only of axis-aligned straight KAGE strokes
// (type 1).  Input: KAGE data.  Output: a recovered KAGE string that renders
// polygon-for-polygon identically, found by geometry initialisation + discrete
// enumeration + forward verification.
//
// This is a proof of concept for the "propose -> verify -> refine" loop; it
// deliberately handles only the easy, information-complete vector case.
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();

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

function groupSig(polys) {
  return polys.array.map(canonPoly).sort().join("|");
}

function bboxOfPoly(poly) {
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  for (const q of poly.array) {
    minX = Math.min(minX, q.x); maxX = Math.max(maxX, q.x);
    minY = Math.min(minY, q.y); maxY = Math.max(maxY, q.y);
  }
  return { minX, minY, maxX, maxY };
}

function area(poly) {
  const a = poly.array;
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const p = a[i], q = a[(i + 1) % a.length];
    s += p.x * q.y - q.x * p.y;
  }
  return Math.abs(s) / 2;
}

// The body polygon is the largest one; heads/tails are small decorations.
function bodyOf(polys) {
  let best = polys.array[0];
  for (const p of polys.array) if (area(p) > area(best)) best = p;
  return best;
}

function strokeLine(s) {
  return `1:${s[0]}:${s[1]}:${s[2]}:${s[3]}:${s[4]}:${s[5]}`;
}

const HEADS = [0, 2, 12, 22, 32, 7, 27];
const TAILS = [0, 2, 4, 5, 7, 8, 13, 23, 24, 32, 313, 413];

function renderOne(stroke) {
  const polys = new Polygons();
  kage.makeGlyph2(polys, strokeLine(stroke));
  return groupSig(polys);
}

function renderData(data) {
  const polys = new Polygons();
  kage.makeGlyph2(polys, data);
  return groupSig(polys);
}

// Recover one stroke group.  Coordinates are proposed from the body polygon;
// the discrete head/tail codes are then enumerated.  Everything is verified by
// re-rendering, so a returned stroke is exact by construction.
function recoverStroke(targetSig, polys) {
  const body = bodyOf(polys);
  const b = bboxOfPoly(body);
  const w = b.maxX - b.minX;
  const h = b.maxY - b.minY;
  const horizontal = w >= h;
  let candidates = [];
  if (horizontal) {
    const y0 = Math.round((b.minY + b.maxY) / 2);
    for (let x1 = Math.floor(b.minX); x1 <= Math.ceil(b.minX) + 1; x1++) {
      for (let x2 = Math.ceil(b.maxX) - 1; x2 <= Math.ceil(b.maxX); x2++) {
        if (x2 <= x1) continue;
        for (let y1 = y0 - 2; y1 <= y0 + 2; y1++) {
          for (const head of HEADS) for (const tail of TAILS) candidates.push([head, tail, x1, y1, x2, y1]);
        }
      }
    }
  } else {
    const x0 = Math.round((b.minX + b.maxX) / 2);
    for (let x1 = x0 - 1; x1 <= x0 + 1; x1++) {
      for (let y1 = Math.floor(b.minY); y1 <= Math.floor(b.minY) + 20; y1++) {
        for (let y2 = Math.ceil(b.maxY) - 20; y2 <= Math.ceil(b.maxY); y2++) {
          if (y2 <= y1) continue;
          for (const head of HEADS) for (const tail of TAILS) candidates.push([head, tail, x1, y1, x1, y2]);
        }
      }
    }
  }
  const found = [];
  for (const c of candidates) {
    if (renderOne(c) === targetSig) {
      found.push(c);
      if (found.length >= 24) break;
    }
  }
  return found;
}

// Joint search: each stroke contributes all aliases that reproduce its own
// outline; a combination is accepted only if the whole glyph re-renders exactly.
function invert(data) {
  const groups = kage.makeGlyph3(data);
  const options = groups.map((g) => recoverStroke(groupSig(g), g));
  if (options.some((o) => o.length === 0)) return { ok: false, groups: 0, total: groups.length };
  const target = renderData(data);
  const current = [];
  let tried = 0;
  function dfs(i) {
    if (i === options.length) {
      tried++;
      const candidate = current.map(strokeLine).join("$");
      if (renderData(candidate) === target) return candidate;
      return null;
    }
    for (const c of options[i]) {
      current.push(c);
      const r = dfs(i + 1);
      current.pop();
      if (r) return r;
    }
    return null;
  }
  const recovered = dfs(0);
  return { ok: !!recovered, recovered, groups: groups.length, total: groups.length, tried };
}

const samples = {
  "u4e00-j": "1:0:0:14:101:186:101",
  "u5341-j": "1:0:0:14:92:186:92$1:0:0:100:17:100:185",
  "u53e3-j": "1:12:13:42:46:42:154$1:2:2:42:46:158:46$1:22:23:158:46:158:154$1:2:2:42:154:158:154",
  "u65e5-j": "1:12:13:46:32:46:168$1:2:2:46:32:154:32$1:22:23:154:32:154:168$1:2:2:46:98:154:98$1:2:2:46:168:154:168",
  "u76ee-j": "1:12:13:46:30:46:168$1:2:2:46:30:154:30$1:22:23:154:30:154:168$1:2:2:46:75:154:75$1:2:2:46:120:154:120$1:2:2:46:168:154:168",
  "u7530-j": "1:12:13:33:37:33:167$1:2:2:33:37:167:37$1:22:23:167:37:167:167$1:32:32:100:37:100:167$1:2:2:33:101:167:101$1:2:2:33:167:167:167",
  "u738b-j": "1:0:0:24:32:176:32$1:0:0:33:101:167:101$1:32:32:100:32:100:171$1:0:0:14:171:186:171",
  "u571f-j": "1:0:0:27:81:173:81$1:0:32:100:17:100:169$1:0:0:14:169:186:169",
  "u5c71-j": "1:0:32:100:18:100:165$1:0:13:34:58:34:165$1:2:2:34:165:166:165$1:0:23:166:58:166:165",
};

for (const [name, data] of Object.entries(samples)) {
  const r = invert(data);
  console.log(name, r.ok ? "OK" : "FAIL", r.groups + "/" + r.total, r.recovered || "");
}
