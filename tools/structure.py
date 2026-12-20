"""Deterministic structural normal form for IDS strings.

``tools.target_set`` decides glyph equivalence by enumerating a bounded BFS
neighbourhood of both strings.  That enumeration is a *search*: when two
descriptions need more intermediate steps than the radius allows, a correct
spelling is silently rejected, and the reported accuracy becomes a floor whose
ceiling is set by the radius rather than by the model.  Measured on Ext J the
same predictions score 0.2942 at ``cap=1024`` and 0.3505 at ``cap=4096`` -- the
difference is truncation, not recognition.

This module replaces the search with a total function:

* every character is expanded through **all** paths the rule table lists for it
  (by default the lv1 multi-path dictionary), recursively, with cycles frozen;
* siblings under one axis operator are re-associated into a single run, so
  ``⿰木⿰日月``, ``⿰⿰木日月`` and ``⿲木日月`` share one form (``⿰``/``⿲`` are the
  horizontal axis, ``⿱``/``⿳`` the vertical one);
* order is never permuted and the axes are never mixed, so a wrong arrangement
  cannot collapse onto a right one.

Expansion is multiplicative, so each node keeps at most ``LIMIT`` forms.  If a
label would exceed that, ``same()`` returns ``None`` ("undetermined") instead of
``False`` -- the caller must be able to tell a real mismatch from a budget that
was too small.

Two dialects exist in this project and they cannot meet without help:

* the lv1 dictionary speaks *character decomposition* (``𲎰`` -> ``⿻丅𠃍``);
* training labels speak *enhanced IDS*
  (``𲰴`` -> ``⿱⿰⿱丶#(T)⿱口儿⿱一⿰#(S)丶``), where leaves may be stroke
  programs the dictionary never writes.

``Normalizer.with_labels`` adds each character's annotated decomposition to the
rule table so the dialects meet.  Without it a perfect enhanced-IDS answer tops
out at 0.757 on Ext J -- a property of the metric, not of any model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import (  # noqa: E402
    IDSBracket,
    IDSComposite,
    IDSLeaf,
    IDSPrimitive,
    IDSRef,
    parse_expr,
    parse_node,
)


def strip_context(ids: str) -> str:
    """Remove ``{...}`` context/reference metadata from an IDS expression.

    ``{...}`` is the optional expression-level context field of the IDS
    grammar (``{一}#(T)``, ``{?0丗}⿻...``); it is database metadata about which
    variant path an entry belongs to, not a node of the decomposition tree.
    ``parse_node`` rejects it and the old normalizer therefore could not judge
    a context-bearing gold string at all.  Removing the balanced spans makes
    the tree comparable while keeping the metadata where it belongs -- outside
    the model's target.
    """
    if not ids or "{" not in ids:
        return ids
    out: list[str] = []
    depth = 0
    for ch in ids:
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _parse_loose(ids: str):
    """Parse a tree while ignoring ``{...}`` context and any head suffix."""
    text = strip_context(ids)
    try:
        return parse_expr(text).node
    except Exception:  # noqa: BLE001
        return parse_node(text)

H_OPS = frozenset({"⿰", "⿲"})
V_OPS = frozenset({"⿱", "⿳"})
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DICT = ROOT / "ids" / "ids_lv1.txt"

# A real label has ~7 leaves and <= 3 dictionary paths each, so the cap is only
# ever hit by pathological cases; it exists to keep an interaction bounded.
LIMIT = 4096


class StructureLimit(RuntimeError):
    """Expansion of a node exceeded ``LIMIT`` distinct forms."""


def _accepted(ids: str) -> bool:
    """A rule cell is usable if it is a decomposition or a bare primitive.

    Compound stroke programs (``#(-丨𠃍-一z)``) are excluded here: they are an
    opaque drawing of a shape, not a level of description, so linking a character
    to one would let unrelated characters collapse onto the same program.
    """
    try:
        return isinstance(parse_node(ids), (IDSComposite, IDSPrimitive))
    except Exception:  # noqa: BLE001 - unparseable path is not evidence
        return False


def load_rules(path: str | Path = DEFAULT_DICT) -> dict[str, tuple[str, ...]]:
    """``char -> every decomposition the dictionary lists for it``.

    A cell may hold several paths separated by ``;`` (the dictionary does this
    for base and variant forms); each is a separate decomposition.
    """
    rules: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        char, cells = parts[0], parts[1:]
        keep = [ids for cell in cells for ids in cell.split(";") if ids and _accepted(ids)]
        if keep:
            rules[char] = keep
    return {c: tuple(v) for c, v in rules.items()}


def load_label_rules(path: str | Path) -> dict[str, tuple[str, ...]]:
    """``char -> annotated enhanced IDS`` from a ``{"ids", "composed"}`` jsonl."""
    rules: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        char, ids = row.get("composed"), row.get("ids")
        if not char or not ids or len(char) != 1 or not _accepted(ids):
            continue
        rules.setdefault(char, []).append(ids)
    return {c: tuple(v) for c, v in rules.items()}


def merge_rules(*tables: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for table in tables:
        for char, paths in table.items():
            merged.setdefault(char, []).extend(paths)
    return {c: tuple(dict.fromkeys(v)) for c, v in merged.items()}


class Normalizer:
    """Canonical forms of IDS strings under one rule table.

    ``ignore_suffix`` relaxes the dictionary's variant marking: a suffixed leaf
    (``木d``) is expanded through its base character exactly like ``木``.  Use it
    when the gold label does not state variants -- the WS2024 projection writes
    plain characters while a model trained on enhanced IDS emits ``木d``, and the
    suffix is then the metric's noise, not the reader's error.
    """

    def __init__(self, rules: dict[str, tuple[str, ...]], ignore_suffix: bool = False):
        self.rules = rules
        self.ignore_suffix = ignore_suffix
        # Memoised per instance: a label set repeats the same characters and the
        # same predictions many times.  Only expansions are cached, never the
        # equality answer, so a shared cache cannot change a result.
        self._forms: dict[str, frozenset | None] = {}
        self._parsed: dict[str, object | None] = {}

    @classmethod
    def default(cls) -> "Normalizer":
        return _default()

    @classmethod
    def with_labels(cls, labels: str | Path) -> "Normalizer":
        return cls(merge_rules(load_rules(), load_label_rules(labels)))

    def parse(self, ids: str):
        if ids not in self._parsed:
            try:
                self._parsed[ids] = _parse_loose(ids)
            except Exception:  # noqa: BLE001
                self._parsed[ids] = None
        return self._parsed[ids]

    def forms(self, ids: str) -> frozenset | None:
        """All canonical forms of *ids*; ``None`` if unparseable or over budget."""
        if ids in self._forms:
            return self._forms[ids]
        node = self.parse(ids)
        result = None
        if node is not None:
            try:
                result = self._walk(node, frozenset())
            except StructureLimit:
                result = None
            except Exception:  # noqa: BLE001
                result = None
        self._forms[ids] = result
        return result

    def same(self, a: str, b: str) -> bool | None:
        """``True``/``False`` if decidable, ``None`` when the expansion budget ran out.

        An unparseable string is ``False``: it is not a description of anything.
        """
        if not a or not b:
            return False
        if a == b:
            return True
        if self.parse(a) is None or self.parse(b) is None:
            return False
        fa, fb = self.forms(a), self.forms(b)
        if fa is None or fb is None:
            return None
        return bool(fa & fb)

    def _walk(self, node, stack: frozenset) -> frozenset:
        if isinstance(node, IDSLeaf):
            char = node.char
            paths = self.rules.get(char)
            # A suffix (``木d``) names a variant, not the base glyph, so it is
            # never expanded through the base character's paths -- unless the
            # caller asked for a variant-free comparison.
            if not paths or char in stack or (node.suffix and not self.ignore_suffix):
                return frozenset({("C", char)})
            inner = stack | {char}
            out: set[tuple] = set()
            for ids in paths:
                out |= self._walk(parse_node(ids), inner)
                if len(out) > LIMIT:
                    raise StructureLimit(char)
            return frozenset(out) if out else frozenset({("C", char)})
        if isinstance(node, IDSComposite):
            if node.operator not in H_OPS and node.operator not in V_OPS and node.bracket_param:
                # A parameterised operator (``⿰[1:]``) is not re-associated: the
                # parameter is part of the description.
                label = node.operator + node.bracket_param
                return frozenset({(label, tuple(self._single(c, stack) for c in node.children))})
            label = "H" if node.operator in H_OPS else "V" if node.operator in V_OPS else node.operator
            child_forms = [self._walk(child, stack) for child in node.children]
            size = 1
            for forms in child_forms:
                size *= len(forms)
                if size > LIMIT:
                    raise StructureLimit(node.operator)
            return frozenset(_flatten(label, combo) for combo in _product(child_forms))
        if isinstance(node, IDSPrimitive):
            return frozenset({("P", node.params)})
        if isinstance(node, IDSRef):
            return frozenset({("R", node.char)})
        if isinstance(node, IDSBracket):
            return frozenset({("B", node.content)})
        return frozenset({("U", repr(node))})

    def _single(self, node, stack: frozenset) -> tuple:
        """One canonical form, for positions where a run must stay one node."""
        return sorted(self._walk(node, stack), key=repr)[0]


def _flatten(label: str, children: tuple[tuple, ...]) -> tuple:
    """Merge same-axis children into one run: ``H(a, H(b, c)) = H(a, b, c)``."""
    if label not in ("H", "V"):
        return (label, children)
    run: list[tuple] = []
    for child in children:
        if child and child[0] == label:
            run.extend(child[1])
        else:
            run.append(child)
    return (label, tuple(run))


def _product(sets: list[frozenset]):
    combos: list[tuple] = [()]
    for forms in sets:
        combos = [combo + (item,) for combo in combos for item in forms]
        if len(combos) > LIMIT:
            raise StructureLimit("product")
    return combos


_default_normalizer: Normalizer | None = None


def _default() -> Normalizer:
    global _default_normalizer
    if _default_normalizer is None:
        _default_normalizer = Normalizer(load_rules())
    return _default_normalizer


def same_structure(a: str, b: str) -> bool | None:
    """Equivalence under the default (lv1 dictionary) rules."""
    return _default().same(a, b)


def forms(ids: str) -> frozenset | None:
    """Canonical forms under the default rules."""
    return _default().forms(ids)


def render(form: tuple) -> str:
    """Readable spelling of a canonical form, for error reports.

    A run longer than three is written ``⿰<n>...`` so the grouping an equality
    test ignores is visible instead of silently dropped.
    """
    tag = form[0]
    if tag in ("C", "P"):
        return form[1] if tag == "C" else f"#({form[1]})"
    if tag in ("R", "B"):
        return f"{tag}({form[1]})"
    label = "⿰" if tag == "H" else "⿱" if tag == "V" else tag
    head = label if len(form[1]) <= 3 else f"{label}<{len(form[1])}>"
    return head + "".join(render(child) for child in form[1])


if __name__ == "__main__":
    for s in ["⿰在乎", "⿰⿸⿻#(P)一⿰#(S)土⿱#(P)⿻#(Sg)䒑", "⿱三⿰三三", "⿰右百"]:
        f = forms(s)
        print(f"{s}  ->  {len(f) if f else f} forms")
        if f:
            print("   ", render(sorted(f, key=repr)[0]))
