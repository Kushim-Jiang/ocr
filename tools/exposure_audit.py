"""Is a holdout score a zero-shot number? Say so before quoting it.

`docs/2026-10-26-status-report.md` §1.3 set the rule: any evaluation that has a
holdout must print ``train ∩ holdout = 0`` before its number is quoted. This
tool prints that line for every character inventory on hand -- training labels,
external label sets, and each model's output vocabulary -- so an inflated number
is visible as an inventory overlap instead of being argued about later.

Two different questions, deliberately kept apart:

``exposure``   the characters occur in a training population. A correct answer
               may then be recall.
``writability`` the characters occur in the model's output vocabulary. If they
               do not, every correct answer was necessarily *composed* from other
               symbols, which is a stronger result and cannot be recall.

Neither settles the other: a 100% vocabulary overlap says nothing about training,
and a 0% vocabulary overlap still allows training on the glyph images.

Usage::

    python -m tools.exposure_audit
    python -m tools.exposure_audit --holdout-labels data_codecharts/labels_extj.jsonl \
        --train-labels data_codecharts/labels.jsonl \
        --inventory temp/h2i_raw/IDS.TXT:U+tab \
        --vocab-json temp/gs/models/unicode/metadata.json:vocab \
        --vocab-text temp/gen/s1_vocab.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl_chars(path: Path) -> set[str]:
    """Every ``composed`` character in a ``{"composed", "ids"}`` jsonl."""
    out: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            char = json.loads(line).get("composed")
            if char:
                out.add(char)
    return out


def read_unicode_tab(path: Path) -> set[str]:
    """Characters from a ``U+XXXX<TAB><char><TAB>...`` inventory such as BabelStone IDS."""
    line = re.compile(r"^U\+([0-9A-Fa-f]+)\t(.)\t")
    out: set[str] = set()
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for row in handle:
            match = line.match(row)
            if match:
                out.add(match.group(2))
    return out


INVENTORY_FORMATS = ("jsonl", "unicode-tab", "chars")


def _split_spec(spec: str) -> tuple[Path, str, str]:
    """``(path, format, tail)`` from ``path``, ``path:format`` or ``path:key``.

    Splits on the **last** colon so a Windows drive letter survives, and only
    treats the tail as a format or key when it is one of the known formats.
    """
    head, _, tail = spec.rpartition(":")
    if head and tail in INVENTORY_FORMATS:
        return Path(head), tail, ""
    if head and not Path(spec).exists() and Path(head).suffix in (".json", ".txt"):
        return Path(head), "", tail
    return Path(spec), "", ""


def read_inventory(spec: str) -> tuple[str, set[str]]:
    """``path``, ``path:jsonl``, ``path:unicode-tab`` or ``path:chars``."""
    path, kind, _ = _split_spec(spec)
    if not path.is_absolute():
        path = ROOT / path
    kind = kind or "jsonl"
    if kind == "jsonl":
        return spec, read_jsonl_chars(path)
    if kind == "unicode-tab":
        return spec, read_unicode_tab(path)
    if kind == "chars":
        text = path.read_text(encoding="utf-8")
        return spec, {char for char in text.split() if char}
    raise SystemExit(f"unknown inventory format {kind!r} in {spec!r}")


def read_vocab(spec: str) -> tuple[str, set[str]]:
    """``path`` or ``path:key``; a ``.json`` file is indexed by *key*, else one token per item."""
    path, _, key = _split_spec(spec)
    if not path.is_absolute():
        path = ROOT / path
    if path.suffix == ".json" and key:
        return spec, set(json.loads(path.read_text(encoding="utf-8"))[key])
    return spec, {token for token in path.read_text(encoding="utf-8").split() if token}


def report(name: str, holdout: set[str], other: set[str], kind: str) -> None:
    shared = holdout & other
    label = "exposure" if kind == "inventory" else "writability"
    print(f"  {name:<52s} {len(shared):>6d}/{len(holdout):<6d} "
          f"{len(shared) / max(1, len(holdout)):6.2%}  {label}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--holdout-labels", default="data_codecharts/labels_extj.jsonl",
                    help="jsonl whose `composed` characters are the holdout")
    ap.add_argument("--train-labels", action="append", default=None,
                    help="jsonl of training labels, repeatable (exposure)")
    ap.add_argument("--inventory", action="append", default=None,
                    help="external character inventory: path[:jsonl|:unicode-tab|:chars] (exposure)")
    ap.add_argument("--vocab-json", action="append", default=None,
                    help="JSON vocabulary: path[:key] (writability)")
    ap.add_argument("--vocab-text", action="append", default=None,
                    help="whitespace-separated vocabulary file (writability)")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    holdout = read_jsonl_chars(ROOT / args.holdout_labels)
    print(f"holdout {args.holdout_labels}: {len(holdout)} distinct characters\n")

    exposures = args.train_labels or ["data_codecharts/labels.jsonl"]
    for spec in exposures:
        name, chars = read_inventory(spec)
        report(name, holdout, chars, "inventory")
    for spec in args.inventory or []:
        name, chars = read_inventory(spec)
        report(name, holdout, chars, "inventory")
    for spec in args.vocab_json or []:
        name, chars = read_vocab(spec)
        report(name, holdout, chars, "vocab")
    for spec in args.vocab_text or []:
        name, chars = read_vocab(spec)
        report(name, holdout, chars, "vocab")


if __name__ == "__main__":
    main()
