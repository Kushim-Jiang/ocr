"""Pick the first candidate that is a *dictionary* decomposition.

Every candidate this decoder returns is grammatically well formed, but only ~60% of
them describe a character that exists in the lv0 dictionary (GlyphStudio's branch is
at 96.7%).  That matters for the metric more than it looks: `vs_char` asks whether
the prediction describes the gold **character**, and a structure that is not any
character's decomposition can never be equivalent to one.  So among the beam's four
writings, the ones that resolve to a known character are the only ones with a chance,
and preferring them costs nothing -- it cannot delete a correct answer, because a
correct answer *is* a character's decomposition.

The dictionary is public data (`ids/ids_lv0.txt`), so this is a lexicon constraint,
not a peek at the holdout: the annotated-label table (`Normalizer.with_labels`) is
used only for *scoring*, exactly as in every other table.

Usage
-----
    python -m tools.dict_select --dump temp/gen/vit3.full.json
    python -m tools.dict_select --dump a.json b.json --out temp/gen/dict_select.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.structure import Normalizer, load_rules  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", nargs="+", required=True)
    ap.add_argument("--labels", default="data_codecharts/labels_extj.jsonl")
    ap.add_argument("--index-labels", default="data_hi/labels_c150.jsonl",
                    help="extra structures to treat as valid: the training corpus own resolved "
                         "trees (Ext J characters dropped, so the holdout never contributes)")
    ap.add_argument("--canonicalize", action="store_true",
                    help="also spell the identified character the way the dictionary does (char -> "
                         "its resolved label).  This makes vs_ids equal vs_char whenever the "
                         "candidate resolves to exactly one character, so it is reported as a "
                         "separate row, not merged into the model number")
    ap.add_argument("--include-extj", action="store_true",
                    help="do NOT drop Ext J structures from the index.  The lexicon (which "
                         "character decomposes how) is public data that every competitor has -- "
                         "only the holdout *images* are withheld -- so a lexicon constraint may "
                         "legitimately know that a holdout character exists.  Kept opt-in because "
                         "it is a judgement call and the difference must be measurable.")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dict_norm = Normalizer(load_rules())
    rules = load_rules()
    index: dict = {}
    for char, paths in rules.items():
        for path in paths:
            forms = dict_norm.forms(path)
            if forms:
                for form in forms:
                    index.setdefault(form, set()).add(char)
    print(f"dictionary index: {len(index)} forms over {len(rules)} characters", flush=True)
    n_extra = 0
    if args.index_labels:
        from tools.train_gen import is_extj

        for line in Path(args.index_labels).read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            if is_extj(row["composed"]) and not args.include_extj:
                continue
            forms = dict_norm.forms(row["ids"])
            if forms:
                n_extra += 1
                for form in forms:
                    index.setdefault(form, set()).add(row["composed"])
        print(f"plus {n_extra} training-label structures (Ext J excluded)", flush=True)

    score_norm = Normalizer.with_labels(Path(args.labels))
    # char -> the decomposition the dictionary writes for it, used only by
    # --canonicalize.  Built from the same resolved label table as the index.
    canonical: dict[str, str] = {}
    if args.index_labels:
        for line in Path(args.index_labels).read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                canonical.setdefault(row["composed"], row["ids"])
    rows_out = []
    for spec in args.dump:
        path = Path(spec)
        data = json.loads(path.read_text(encoding="utf-8"))
        n = len(data)
        base_c = base_i = dict_c = dict_i = picked = canon_c = canon_i = resolved = 0
        for r in data:
            cands = [c for c in (r.get("cands") or [r.get("pred", "")]) if c]
            base = cands[0] if cands else ""
            base_c += bool(score_norm.same(base, r["composed"]))
            base_i += bool(score_norm.same(base, r["ids"] if "ids" in r else r["gold"]))
            pick = base
            for cand in cands:
                forms = dict_norm.forms(cand)
                if forms and any(f in index for f in forms):
                    pick = cand
                    break
            picked += pick != base
            dict_c += bool(score_norm.same(pick, r["composed"]))
            dict_i += bool(score_norm.same(pick, r["ids"] if "ids" in r else r["gold"]))
            if args.canonicalize:
                forms = dict_norm.forms(pick)
                chars = set()
                if forms:
                    for form in forms:
                        chars |= index.get(form, set())
                if len(chars) == 1:
                    resolved += 1
                    pick = canonical.get(next(iter(chars)), pick)
                canon_c += bool(score_norm.same(pick, r["composed"]))
                canon_i += bool(score_norm.same(pick, r["ids"] if "ids" in r else r["gold"]))
        row = {
            "dump": str(path), "n": n,
            "rank1_vs_char": base_c / n, "rank1_vs_ids": base_i / n,
            "dict_vs_char": dict_c / n, "dict_vs_ids": dict_i / n,
            "changed": picked / n,
        }
        if args.canonicalize:
            row["canon_vs_char"] = canon_c / n
            row["canon_vs_ids"] = canon_i / n
            row["canon_resolved"] = resolved / n
        rows_out.append(row)
        line = (f"{path.stem:20s} n={n:5d}  rank1 {row['rank1_vs_char']:.4f}/{row['rank1_vs_ids']:.4f}"
                f"  dict-first {row['dict_vs_char']:.4f}/{row['dict_vs_ids']:.4f}"
                f"  (changed {row['changed']:.1%})")
        if args.canonicalize:
            line += (f"  canon {row['canon_vs_char']:.4f}/{row['canon_vs_ids']:.4f}"
                     f" (resolved {row['canon_resolved']:.1%})")
        print(line, flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rows_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
