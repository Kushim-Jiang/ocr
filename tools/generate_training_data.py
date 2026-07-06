"""Fast synthetic IDS generation — position-frequency weighted, 10k+/s."""

from __future__ import annotations
import json, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_kage = str(Path(__file__).resolve().parent.parent / "temp" / "kage-engine-dev")
if _kage not in sys.path:
    sys.path.insert(0, _kage)

from tqdm import tqdm
from idsparser import load_ids
from idsparser.normalize_lv1 import _STROKES
from idsparser.parser import _node_to_tree_str

# ── IDC weights (from real lv0 analysis) ──────────────────────────────
_IDC_OPS = [
    "\u2ff0",
    "\u2ff1",
    "\u2ff8",
    "\u2ff3",
    "\u2ffa",
    "\u2ff4",
    "\u2ff5",
    "\u2ff9",
    "\u2ff2",
    "\u2ff7",
    "\u2ff6",
    "\u2ffd",
    "\u2ffc",
]
_IDC_WGHTS = [55.1, 25.2, 6.4, 3.1, 3.0, 1.3, 1.2, 0.9, 0.9, 0.5, 0.1, 0.1, 0.1]


# ── Build pool ────────────────────────────────────────────────────────
def build_pool(db_path="ids/ids_lv0.txt", min_sc=3, max_sc=10):
    def _count(s):
        t = 0
        i = 0
        n = len(s)
        while i < n:
            if s[i] == "#":
                j = s.index(")", i) + 1
                p = s[i + 2 : j - 1]
                if all(ord(c) < 128 for c in p):
                    t += 1
                else:
                    for seg in p.split("-"):
                        if seg:
                            t += sum(1 for c in seg if c in _STROKES)
                i = j
            else:
                i += 1
        return t

    db = load_ids(db_path)
    pool = []
    seen = set()
    for key in tqdm(db._data, desc="Building pool"):
        c = key
        while len(c) > 1 and c[-1].isascii():
            c = c[:-1]
        if c in seen:
            continue
        if not (0x4E00 <= ord(c) <= 0x9FFF):
            continue
        r = db.resolve(key)
        if not r:
            continue
        b = min(r, key=lambda t: len(_node_to_tree_str(t)))
        s = _node_to_tree_str(b)
        sc = _count(s)
        if min_sc <= sc <= max_sc:
            pool.append((c, s, sc))
            seen.add(c)
    return pool


# ── Fast composer ─────────────────────────────────────────────────────
class FastComposer:
    """Pre-builds lookup tables for 10k+ compositions/second."""

    def __init__(self, pool):
        self.pool = {c: (c, ids, sc) for c, ids, sc in pool}
        pk = list(self.pool.keys())
        random.shuffle(pk)
        self._pk = pk
        self._pi = 0
        self._ternary = {0x2FF2, 0x2FF3}

        freq = json.loads(
            Path(Path(__file__).resolve().parent.parent / "temp/pos_freq.json").read_text(encoding="utf-8")
        )
        self._pt = {}
        for ok, pos in freq.items():
            self._pt[ok] = {}
            for pk2, data in pos.items():
                cl, wl = [], []
                for ch, cnt in data["items"]:
                    if ch in self.pool:
                        cl.append(ch)
                        wl.append(float(cnt))
                if cl:
                    self._pt[ok][pk2] = (cl, wl)

    def _next(self, used):
        pk = self._pk
        while True:
            ch = pk[self._pi]
            self._pi = (self._pi + 1) % len(pk)
            if ch not in used:
                return ch

    def generate(self, count, seen=None):
        from tqdm import tqdm

        if seen is None:
            seen = set()
        res = []
        used = set()
        with tqdm(total=count, desc="Composing") as pbar:
            while len(res) < count:
                op = random.choices(_IDC_OPS, weights=_IDC_WGHTS, k=1)[0]
                n = 3 if ord(op) in self._ternary else 2
                ok = "U+%04X" % ord(op)

                chars, ids_list = [], []
                used.clear()

                for pos in range(n):
                    p = None
                    tbl = self._pt.get(ok, {}).get(str(pos))
                    if tbl:
                        cl, wl = tbl
                        for _ in range(10):
                            p = random.choices(cl, weights=wl, k=1)[0]
                            if p not in used:
                                break
                            p = None
                    if p is None or p in used:
                        p = self._next(used)
                    chars.append(p)
                    ids_list.append(self.pool[p][1])
                    used.add(p)

                comp = op + "".join(chars)
                if comp in seen:
                    continue
                seen.add(comp)
                res.append((comp, op + "".join(ids_list)))
                pbar.update(1)
        return res


# ── Save ──────────────────────────────────────────────────────────────
def save_labels(samples, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / "labels.jsonl"
    with open(fp, "w", encoding="utf-8") as f:
        for idx, (comp, label) in enumerate(samples):
            f.write(
                json.dumps({"file": f"syn_{idx:06d}.png", "ids": label, "composed": comp}, ensure_ascii=False) + "\n"
            )
    print(f"Saved {len(samples)} -> {fp}")


# ── Main ──────────────────────────────────────────────────────────────
def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=100000)
    p.add_argument("--min-sc", type=int, default=3)
    p.add_argument("--max-sc", type=int, default=10)
    p.add_argument("--out-dir", default="data/train")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ids-path", default="ids/ids_lv0.txt")
    args = p.parse_args()

    random.seed(args.seed)
    pool = build_pool(args.ids_path, args.min_sc, args.max_sc)
    print(f"Pool: {len(pool)} chars")

    print("Building composer...")
    t0 = time.time()
    comp = FastComposer(pool)
    print(f"Ready in {time.time()-t0:.2f}s")

    print(f"Generating {args.count}...")
    t0 = time.time()
    samples = comp.generate(args.count)
    dt = time.time() - t0
    print(f"Rate: {len(samples)/dt:.0f} compositions/s")

    for c, l in samples[:5]:
        print(f"  {c}")

    save_labels(samples, args.out_dir)


if __name__ == "__main__":
    main()
