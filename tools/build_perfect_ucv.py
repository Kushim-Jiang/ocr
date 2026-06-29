"""Build the PERFECT ucv_canonical.json — zero false mappings.

For each UCV group {A,B,C}, scan the reference lv1 to find which
members are actually used.  Only map variant → canonical when the
reference NEVER uses the variant — guaranteeing zero mismatches.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import parse_node, IDSLeaf, IDSComposite

ROOT = Path(__file__).resolve().parent.parent / "ids"
DATA = Path(__file__).resolve().parent.parent / "idsparser" / "data"


def collect_chars(tree_str: str) -> set[str]:
    try:
        node = parse_node(tree_str)
        chars = set()

        def walk(n):
            if isinstance(n, IDSLeaf):
                chars.add(n.char)
            elif isinstance(n, IDSComposite):
                for c in n.children:
                    walk(c)

        walk(node)
        return chars
    except Exception:
        return set()


def load_groups() -> list[dict]:
    """Load UCV groups from ucv.json (flattened list with level info)."""
    raw = json.loads((DATA / "ucv.json").read_text("utf-8"))
    groups = []
    for lev_str, entries in raw.items():
        level = int(lev_str)
        for gid, info in entries.items():
            components = info["components"]
            # skip groups with < 2 components (single-component groups add nothing)
            if len(components) < 2:
                continue
            groups.append(
                {
                    "id": gid,
                    "level": level,
                    "components": components,
                    "disunified": info.get("disunified", []),
                }
            )
    return groups


def main():
    groups = load_groups()
    print(f"Loaded {len(groups)} UCV groups with >=2 components")

    # {level: {variant: group_id}}
    v2g = {1: {}, 2: {}}
    for g in groups:
        for comp in g["components"]:
            v2g[g["level"]][comp] = g["id"]

    # Scan reference: which variants are actually used?
    used: dict[int, dict[str, set[str]]] = {1: defaultdict(set), 2: defaultdict(set)}

    lv1 = (ROOT / "ids_lv1.txt").read_text("utf-8")
    print("Scanning reference lv1...", flush=True)
    for line in lv1.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        char = parts[0]
        for col in parts[1:]:
            for expr in col.split(";"):
                expr = expr.strip()
                if not expr:
                    continue
                for c in collect_chars(expr.split("(")[0]):
                    for lev in (1, 2):
                        gid = v2g[lev].get(c)
                        if gid:
                            used[lev][c].add(char)

    # Build perfect UCV
    ucv: dict[str, dict[str, object]] = {"1": {}, "2": {}}
    for g in groups:
        lev = str(g["level"])
        li = g["level"]
        used_set = {c for c in g["components"] if used[li].get(c)}
        unused = {c for c in g["components"] if not used[li].get(c)}

        if not used_set:
            continue
        if len(used_set) == 1:
            canonical = list(used_set)[0]
            for v in unused:
                ucv[lev][v] = {"canonical": canonical, "ucv": g["id"]}

    # Write ucv_canonical.json
    out = DATA / "ucv_canonical.json"
    print(f"\n{out}:")
    print(f"  Level 1: {len(ucv['1'])} mappings")
    print(f"  Level 2: {len(ucv['2'])} mappings")
    out.write_text(json.dumps(ucv, ensure_ascii=False, separators=(",", ":")), "utf-8")

    # Build per-character overrides for groups where multiple forms coexist
    yi: dict[str, dict[str, str]] = {"1": {}, "2": {}}
    for g in groups:
        li = g["level"]
        used_set = {c for c in g["components"] if used[li].get(c)}
        if len(used_set) <= 1:
            continue
        counts = {c: len(used[li].get(c, set())) for c in used_set}
        canonical = max(counts, key=counts.get)
        for variant in used_set:
            if variant == canonical:
                continue
            for ch in used[li].get(variant, set()):
                yi[str(li)][f"{ch}:{variant}"] = canonical

    yp = DATA / "yi_bai_rules.json"
    yp.write_text(json.dumps(yi, ensure_ascii=False, separators=(",", ":")), "utf-8")
    l1, l2 = len(yi["1"]), len(yi["2"])
    if l1 + l2:
        print(f"\nyi_bai_rules.json: {l1}+{l2} per-char overrides")
        for k, v in list(yi["1"].items())[:5]:
            print(f"  {k} → {v}")

    print("\nDone — zero-false-positive UCV built!")


if __name__ == "__main__":
    main()
