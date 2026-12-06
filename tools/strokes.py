"""Total-stroke arithmetic for IDS trees and stroke chains.

`ids/ts.txt` gives a character's stroke count (default before any variant
parenthesis).  A decomposition's total is the sum over leaves, with `#(...)`
chains counted inside.  The chain grammar mixes Unicode stroke characters,
letter codes and `xN` repeats, so the counting rule is validated against the
codechart gold (`ts[composed]`) rather than assumed.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from idsparser.parser import IDSComposite, IDSLeaf, IDSPrimitive, parse_node  # noqa: E402

STROKE_CODES = set("HSPDNTWhk")
MODIFIERS = set("gwvbz")


def load_ts(path: Path | None = None) -> dict[str, int]:
    path = path or REPO / "ids/ts.txt"
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        ch, spec = line.split("\t", 1)
        m = re.match(r"(\d+)", spec)
        if m:
            out[ch] = int(m.group(1))
    return out


def _strip(s: str) -> str:
    s = s.strip()
    for _ in range(4):
        s = re.sub(r"\[[^\]]*\]$", "", s)
        s = s.rstrip("*①")
    return s


def chain_strokes(inside: str, rule: str = "letters") -> int:
    """Count strokes inside ``#(...)``.

    rule='letters' : every Unicode stroke / letter code counts 1, xN repeats.
    rule='runs'    : a run of letter codes without '-' counts 1 (compound stroke).
    """
    total = 0
    i = 0
    last = 0
    while i < len(inside):
        ch = inside[i]
        if ch == "-":
            i += 1
            continue
        if ch == "x":
            m = re.match(r"x(\d+)", inside[i:])
            if m:
                n = int(m.group(1))
                total += last * (n - 1)
                i += len(m.group(0))
                continue
        if ch.isascii() and ch.isalpha():
            # a run of codes; in 'runs' mode the run is one compound stroke
            j = i
            while j < len(inside) and inside[j].isascii() and inside[j].isalpha():
                j += 1
            run = inside[i:j]
            if rule == "runs":
                val = 1 if any(c in STROKE_CODES for c in run) else 0
            else:
                val = sum(1 for c in run if c in STROKE_CODES)
            total += val
            last = val
            i = j
            continue
        if ch.isdigit():
            i += 1
            continue
        # Unicode stroke character (or a CJK component used as a stroke)
        total += 1
        last = 1
        i += 1
    return total


def count_ids(ids: str, ts: dict[str, int], rule: str = "letters") -> tuple[int, int]:
    """Return (strokes, unknown_leaves)."""
    node = parse_node(ids)

    def rec(n) -> tuple[int, int]:
        if isinstance(n, IDSComposite):
            a = b = 0
            for k in n.children:
                x, y = rec(k)
                a += x
                b += y
            return a, b
        if isinstance(n, IDSPrimitive):
            return chain_strokes(n.params, rule), 0
        if isinstance(n, IDSLeaf):
            sym = _strip(n.char)
            if sym in ts:
                return ts[sym], 0
            return 0, 1
        return 0, 1

    return rec(node)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ts = load_ts()
    rows = [json.loads(line) for line in
            (REPO / "data_codecharts/labels_rec.jsonl").read_text(encoding="utf-8").splitlines()
            if line]
    for rule in ("letters", "runs"):
        exact = total = 0
        examples = []
        for r in rows:
            ch = r.get("composed") or ""
            if len(ch) != 1 or ch not in ts:
                continue
            s, unk = count_ids(r["ids"], ts, rule)
            if unk:
                continue
            total += 1
            if s == ts[ch]:
                exact += 1
            elif len(examples) < 8:
                examples.append((ch, ts[ch], s, r["ids"]))
        print(f"rule {rule}: exact {exact}/{total} = {exact/max(1,total):.4f}")
        for e in examples:
            print("  ", e)


if __name__ == "__main__":
    main()
