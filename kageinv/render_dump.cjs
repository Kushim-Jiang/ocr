// Render every component-free glyph in a GlyphWiki dump and hash its outline.
// Used to measure how many *distinct* KAGE strings collapse to the same drawing.
//
// Usage: node render_dump.cjs [dump] [limit] [out.json]
const fs = require("fs");
const readline = require("readline");
const crypto = require("crypto");
const { makeKage } = require("./engine.cjs");

const dump = process.argv[2] || "D:/Github/ocr/temp/dump/dump_newest_only.txt";
const limit = +(process.argv[3] || 0);
const outPath = process.argv[4] || "";

const kage = makeKage();

// Rotate a closed polygon to a canonical starting vertex, keep winding.
function canonPoly(poly) {
  const pts = poly.array.map((p) => [p.x, p.y]);
  if (pts.length === 0) return "";
  let best = 0;
  for (let i = 1; i < pts.length; i++) {
    if (pts[i][0] < pts[best][0] || (pts[i][0] === pts[best][0] && pts[i][1] < pts[best][1])) best = i;
  }
  const rot = pts.slice(best).concat(pts.slice(0, best));
  return rot.map((p) => p[0] + "," + p[1]).join(";");
}

function strokeSig(polygons) {
  return polygons.array.map(canonPoly).sort().join("|");
}

function hash(s) {
  return crypto.createHash("sha1").update(s).digest("hex");
}

async function main() {
  const rl = readline.createInterface({ input: fs.createReadStream(dump), crlfDelay: Infinity });
  let header = 0;
  let seen = 0;
  let kept = 0;
  let rendered = 0;
  let errors = 0;
  const byOrdered = new Map();
  const byUnordered = new Map();
  const distinctByUnordered = new Map();
  const collisions = [];
  const t0 = Date.now();

  for await (const line of rl) {
    if (header < 1) { header++; continue; } // CSV header line
    seen++;
    const cols = line.split("|");
    if (cols.length < 3) continue;
    const name = cols[0].trim();
    const data = cols[2].trim();
    if (!data || data.split("$").some((s) => s.startsWith("99")) || /(^|\$)0:/.test(data)) continue;
    kept++;
    let polys;
    try {
      polys = kage.makeGlyph3(data);
    } catch (e) {
      errors++;
      continue;
    }
    if (polys.length === 0) continue;
    const ordered = hash(polys.map(strokeSig).join("$"));
    const unordered = hash(polys.map(strokeSig).sort().join("$"));
    rendered++;

    if (!byOrdered.has(ordered)) byOrdered.set(ordered, { name, data });
    if (!byUnordered.has(unordered)) byUnordered.set(unordered, { name, data });
    if (!distinctByUnordered.has(unordered)) distinctByUnordered.set(unordered, new Set());
    distinctByUnordered.get(unordered).add(data);
    if (distinctByUnordered.get(unordered).size > 1 && collisions.length < 20 && distinctByUnordered.get(unordered).size === 2) {
      collisions.push({ a: byUnordered.get(unordered), b: { name, data } });
    }
    if (limit && rendered >= limit) break;
    if (rendered % 20000 === 0) {
      console.error(`rendered=${rendered} kept=${kept} ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    }
  }

  let aliasGroups = 0;
  let aliasExtraStrings = 0;
  for (const set of distinctByUnordered.values()) {
    if (set.size > 1) {
      aliasGroups++;
      aliasExtraStrings += set.size - 1;
    }
  }
  const summary = {
    dump,
    scanned: seen,
    componentFree: kept,
    rendered,
    errors,
    uniqueOrdered: byOrdered.size,
    uniqueUnordered: byUnordered.size,
    distinctStringCollisionGroups: aliasGroups,
    distinctStringCollisionExtras: aliasExtraStrings,
    collisionExamples: collisions.slice(0, 10),
    seconds: (Date.now() - t0) / 1000,
  };
  console.log(JSON.stringify(summary, null, 2));
  if (outPath) fs.writeFileSync(outPath, JSON.stringify(summary, null, 2));
}

main().catch((e) => { console.error(e); process.exit(1); });
