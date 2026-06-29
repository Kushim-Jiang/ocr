"""Analyze how each IWDS UCV group affects lv1 accuracy."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.normalize_lv1 import normalise_text
from idsparser.ucv import UCVRules

ROOT = Path(__file__).resolve().parent.parent / "ids"


def _parse(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        out[parts[0]] = "\t".join(parts[1:]) if len(parts) > 1 else ""
    return out


def _text_to_bitset(text: str, ref: dict[str, str], char_to_idx: dict[str, int]) -> list[int]:
    n = len(char_to_idx)
    bits = [0] * ((n + 63) // 64)
    comp = _parse(text)
    for c, idx in char_to_idx.items():
        if ref.get(c) == comp.get(c):
            bits[idx // 64] |= 1 << (idx % 64)
    return bits


def _popcount(bits: list[int]) -> int:
    return sum(b.bit_count() for b in bits)


def main() -> None:
    ucv = UCVRules()
    mapping = ucv.substitution_map(1)

    rev: dict[str, str] = {}
    for g in ucv.groups:
        if g.level == 1:
            for c in g.components:
                rev[c] = g.entry_id

    lv0 = (ROOT / "ids_lv0.txt").read_text("utf-8")
    ref = _parse((ROOT / "ids_lv1.txt").read_text("utf-8"))
    chars = sorted(ref)
    char_to_idx = {c: i for i, c in enumerate(chars)}

    import idsparser.normalize_lv1 as norm

    empty = UCVRules()
    empty._maps = {1: {}, 2: {}}
    norm._ucv_rules = empty
    base_bits = _text_to_bitset(norm.normalise_text(lv0), ref, char_to_idx)
    base_ok = _popcount(base_bits)
    print(f"baseline (no UCV): {base_ok}")

    deltas: dict[str, int] = {}
    gids = sorted(set(rev.get(v, "?") for v in mapping))
    for i, gid in enumerate(gids, 1):
        group_map = {v: mapping[v] for v in mapping if rev.get(v, "?") == gid}
        test = UCVRules()
        test._maps = {1: group_map, 2: {}}
        norm._ucv_rules = test
        bits = _text_to_bitset(norm.normalise_text(lv0), ref, char_to_idx)
        deltas[gid] = _popcount(bits) - base_ok
        if i % 10 == 0:
            print(f"  progress: {i}/{len(gids)}", flush=True)

    norm._ucv_rules = None

    print("\nmost harmful groups:")
    for gid, d in sorted(deltas.items(), key=lambda x: x[1])[:30]:
        print(f"  {gid}: {d}")

    print("\nmost helpful groups:")
    for gid, d in sorted(deltas.items(), key=lambda x: -x[1])[:30]:
        print(f"  {gid}: {d}")


if __name__ == "__main__":
    main()
