"""Apply the same lexicon post-processing to every system, then compare.

`tools/dict_select.py` shows that two cheap lexicon operations move our numbers a lot:

    pick the first candidate that is a valid dictionary structure   (+3.1 vs_ids)
    spell the identified character the way the dictionary does       (+9.3 vs_ids)

The second one is not a modelling result -- it makes `vs_ids` a function of
`vs_char` plus the dictionary -- so the only fair way to report it is to apply it to
*every* system and show what it does to each.  That is what this script does, and it
is also the reason the report keeps the raw numbers as the headline.

The operations use the public lv0 lexicon only (in resolved form, which is what the
training label table is); nothing here reads the gold label of a row except to score.

    python -m tools.lexicon_probe
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.structure import Normalizer, load_rules  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LABELS = REPO / "data_codecharts/labels_extj.jsonl"
TRAIN = REPO / "data_hi/labels_c150.jsonl"


def build_index():
    dict_norm = Normalizer(load_rules())
    index: dict = {}
    for char, paths in load_rules().items():
        for path in paths:
            forms = dict_norm.forms(path)
            if forms:
                for form in forms:
                    index.setdefault(form, set()).add(char)
    canonical: dict[str, str] = {}
    for line in TRAIN.read_text(encoding="utf-8").splitlines():
        if line:
            row = json.loads(line)
            canonical.setdefault(row["composed"], row["ids"])
    return dict_norm, index, canonical


def apply_lexicon(cands: list[str], dict_norm, index, canonical):
    """Return (dict_first, canonicalised)."""
    pick = cands[0] if cands else ""
    for cand in cands:
        forms = dict_norm.forms(cand)
        if forms and any(f in index for f in forms):
            pick = cand
            break
    snapped = pick
    forms = dict_norm.forms(pick)
    chars: set[str] = set()
    if forms:
        for form in forms:
            chars |= index.get(form, set())
    if len(chars) == 1:
        snapped = canonical.get(next(iter(chars)), pick)
    return pick, snapped


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    labels = [json.loads(l) for l in LABELS.read_text(encoding="utf-8").splitlines() if l]
    by_file = {r["file"]: r for r in labels}
    norm = Normalizer.with_labels(LABELS)
    dict_norm, index, canonical = build_index()
    print(f"lexicon: {len(index)} forms, {len(canonical)} character spellings", flush=True)

    systems = []
    gs = json.loads((REPO / "temp/gs/dump_ens_full.json").read_text(encoding="utf-8"))
    systems.append(("GlyphStudio IDS", [([r["pred"]] + [c for c in (r.get("cands") or []) if c])
                                        for r in gs], [r["file"] for r in gs]))
    h2 = json.loads((REPO / "temp/gs2/h2i_extj_full.json").read_text(encoding="utf-8"))
    systems.append(("han2ids v0.5", [[r["pred"]] for r in h2], [r["file"] for r in h2]))
    for name in ("vit3", "comp2_best"):
        d = json.loads((REPO / f"temp/gen/{name}.full.json").read_text(encoding="utf-8"))
        systems.append((f"ours {name}", [[r["pred"]] + [c for c in (r.get("cands") or []) if c]
                                         for r in d], [r["file"] for r in d]))

    print(f"\n{'system':22s}{'raw vs_char':>12s}{'raw vs_ids':>11s}"
          f"{'lex vs_char':>12s}{'lex vs_ids':>11s}{'canon vs_ids':>13s}")
    for name, cands_per_row, files in systems:
        n = len(files)
        raw_c = raw_i = lex_c = lex_i = can_i = 0
        for cands, f in zip(cands_per_row, files):
            lab = by_file[f]
            cands = [c for c in cands if c]
            base = cands[0] if cands else ""
            raw_c += bool(norm.same(base, lab["composed"]))
            raw_i += bool(norm.same(base, lab["ids"]))
            pick, snapped = apply_lexicon(cands, dict_norm, index, canonical)
            lex_c += bool(norm.same(pick, lab["composed"]))
            lex_i += bool(norm.same(pick, lab["ids"]))
            can_i += bool(norm.same(snapped, lab["ids"]))
        print(f"{name:22s}{raw_c / n:12.4f}{raw_i / n:11.4f}"
              f"{lex_c / n:12.4f}{lex_i / n:11.4f}{can_i / n:13.4f}")


if __name__ == "__main__":
    main()
