// No-op `0:0:0:0` lines: verify that stripping them is render-preserving.
const fs = require("fs");
const { Polygons } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");
const { makeKage } = require("./engine.cjs");

const kage = makeKage();
const sample = JSON.parse(fs.readFileSync("kageinv/noop_sample100.json", "utf8"));
for (const [name, data] of Object.entries(sample)) kage.kBuhin.push(name, data);
function render(d) { const p = new Polygons(); kage.makeGlyph2(p, d); return p; }
function sig(p) { return JSON.stringify(p.array.map((poly) => poly.array.map((q) => [q.x, q.y]).sort()).sort()); }

let ok = 0;
const failures = [];
for (const [name, data] of Object.entries(sample)) {
  const stripped = data.split("$").filter((s) => s && s !== "0:0:0:0").join("$");
  if (sig(render(data)) === sig(render(stripped))) ok++;
  else failures.push(name);
}
console.log(JSON.stringify({ total: Object.keys(sample).length, equivalent: ok, failures }, null, 1));
