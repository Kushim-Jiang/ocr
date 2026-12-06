// Process-level parallel runner with per-root timeout.
//
// Each root gets its own Node process (own component closure), so hard roots
// cannot block the rest of the batch.  Wall-clock time is bounded by
// ceil(roots/workers) * timeout.
const fs = require("fs");
const path = require("path");
const os = require("os");
const { spawn } = require("child_process");

const SAMPLE = process.argv[2] || "kageinv/multi_sample13.json";
const ROOTS_PATH = process.argv[3] || "kageinv/multi_roots13.txt";
const WORKERS = +(process.argv[4] || Math.min(10, os.cpus().length));
const SCRIPT = process.argv[5] || "kageinv/multi_blind.cjs";
const TIMEOUT_MS = +(process.argv[6] || 120000);

const roots = fs.readFileSync(ROOTS_PATH, "utf8").split(/\s+/).filter(Boolean);
const dir = "temp/parallel";
fs.mkdirSync(dir, { recursive: true });

function runRoot(root, i) {
  return new Promise((resolve) => {
    const file = path.join(dir, `root_${process.pid}_${i}.txt`);
    fs.writeFileSync(file, root);
    const t0 = Date.now();
    const child = spawn(process.execPath, ["--max-old-space-size=3072", SCRIPT, SAMPLE, file], {
      cwd: process.cwd(), stdio: ["ignore", "pipe", "pipe"],
    });
    let out = "", err = "", killed = false;
    const timer = setTimeout(() => { killed = true; child.kill("SIGKILL"); }, TIMEOUT_MS);
    child.stdout.on("data", (d) => (out += d));
    child.stderr.on("data", (d) => (err += d));
    child.on("close", (code) => {
      clearTimeout(timer);
      const mTotal = out.match(/"total"\s*:\s*(\d+)/);
      const mPerfect = out.match(/"perfect"\s*:\s*(\d+)/);
      const total = killed ? 1 : (mTotal ? +mTotal[1] : 0);
      const perfect = killed ? 0 : (mPerfect ? +mPerfect[1] : 0);
      resolve({ root, total, perfect, timeout: killed, seconds: (Date.now() - t0) / 1000, code });
    });
  });
}

async function main() {
  const t0 = Date.now();
  const results = [];
  let cursor = 0;
  async function worker() {
    while (cursor < roots.length) {
      const i = cursor++;
      results.push(await runRoot(roots[i], i));
    }
  }
  await Promise.all(Array.from({ length: Math.min(WORKERS, roots.length) }, worker));
  results.sort((a, b) => a.root.localeCompare(b.root));
  const total = results.reduce((s, r) => s + r.total, 0);
  const perfect = results.reduce((s, r) => s + r.perfect, 0);
  console.log(JSON.stringify({
    workers: WORKERS,
    roots: roots.length,
    timeoutMs: TIMEOUT_MS,
    total,
    perfect,
    rate: total ? perfect / total : 0,
    timeouts: results.filter((r) => r.timeout).length,
    wallSeconds: (Date.now() - t0) / 1000,
    perRoot: results.map((r) => ({ root: r.root, ok: r.perfect, timeout: r.timeout, seconds: r.seconds })),
  }, null, 1));
}
main();
