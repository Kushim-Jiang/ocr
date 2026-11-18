"""Convert yi-bai/ids entries between lv0, lv1 and lv2 — in either direction.

Examples
--------
Convert a whole file (byte-exact, no heuristics)::

    python -m tools.ids_levels --from 0 --to 1 -o temp/lv1_from_lv0.txt
    python -m tools.ids_levels --from 2 --to 0 -o temp/lv0_from_lv2.txt

Convert one expression (open vocabulary; see ``idsparser.levels``)::

    python -m tools.ids_levels --expr "⿰木d对" --from 0 --to 2

Audit the shipped tables and the converter's guarantees::

    python -m tools.ids_levels --audit
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from idsparser.levels import IDSLevels  # noqa: E402


def _print_audit(levels: IDSLevels) -> None:
    print(f"characters: {len(levels.characters)}")
    for level in (0, 1, 2):
        chars = levels._columns[level]
        n_expr = sum(len(c) for ch in chars for c in levels.entry(ch, level))
        print(f"  lv{level}: {len(chars)} chars, {n_expr} expressions, "
              f"{len(levels._tree_chars[level])} distinct trees")
        multi = sum(1 for v in levels._tree_chars[level].values() if len(v) > 1)
        print(f"        {multi} trees resolve to >1 character")

    print("\nfile conversion (must be exact):")
    for source, target in ((0, 1), (1, 0), (1, 2), (2, 1)):
        src = (ROOT / "ids" / f"ids_lv{source}.txt").read_text("utf-8")
        ref = (ROOT / "ids" / f"ids_lv{target}.txt").read_text("utf-8")
        t0 = time.perf_counter()
        got = levels.convert_text(src, source, target)
        print(
            f"  lv{source} -> lv{target}: {'PASS' if got == ref else 'FAIL'} "
            f"({(time.perf_counter()-t0)*1000:.0f} ms)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="source", type=int, choices=(0, 1, 2), help="source level")
    ap.add_argument("--to", dest="target", type=int, choices=(0, 1, 2), help="target level")
    ap.add_argument("--input", help="input file (default: ids/ids_lv<source>.txt)")
    ap.add_argument("-o", "--output", help="output file (default: stdout)")
    ap.add_argument("--expr", action="append", default=[], help="convert one expression (repeatable)")
    ap.add_argument("--strict", action="store_true", help="fail on a non-exact (structural) result")
    ap.add_argument("--audit", action="store_true", help="check the shipped tables and exit")
    ap.add_argument("--ids-dir", default=str(ROOT / "ids"), help="directory with ids_lv*.txt")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    levels = IDSLevels(args.ids_dir)
    if args.audit:
        _print_audit(levels)
        return

    if args.source is None or args.target is None:
        ap.error("--from and --to are required unless --audit is given")

    if args.expr:
        failed = False
        for text in args.expr:
            result = levels.convert_expression(text, args.source, args.target)
            print(f"{text}\t{result.text}\t{result.provenance}"
                  f"{' ambiguous' if result.ambiguous else ''}")
            if args.strict and result.provenance != "expression":
                failed = True
        if failed:
            raise SystemExit(1)
        return

    source = Path(args.input) if args.input else ROOT / "ids" / f"ids_lv{args.source}.txt"
    text = source.read_text("utf-8")
    converted = levels.convert_text(text, args.source, args.target)
    if args.output:
        Path(args.output).write_text(converted, "utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(converted)


if __name__ == "__main__":
    main()
