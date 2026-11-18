"""Bidirectional conversion between the yi-bai/ids levels (lv0 / lv1 / lv2).

Why this module is table-driven
-------------------------------
``ids/ids_lv0.txt``, ``ids_lv1.txt`` and ``ids_lv2.txt`` are three *parallel
annotations* of the same 102,032 characters, not three outputs of one rewrite
system.  Comparing the aligned files shows that lv1:

* **adds** decompositions lv0 does not contain (且 → ``⿱⺝一``, 乒 →
  ``⿱斤丆``, 今 → ``⿱亽㇇``, 俐 → ``⿰𪜰刂``);
* **drops** paths lv0 does contain (乔 keeps only ``⿱丿夰``);
* **re-arranges** a tree (乑: lv1 writes ``⿲𰀪亻⿱丿乀``, lv0 writes
  ``⿲𰀪亻⿺乀丿``);
* **moves** a variant suffix off a dropped path onto the surviving ones
  (亮: the ``H,J`` suffix of ``⿳亠口⿱冖儿`` ends up on two other trees).

yi-bai's own commits edit the three files together by hand, and lv2 is edited
independently of lv1, so no algorithm can reproduce the files from lv0.  The
measured ceiling of every *sound* derivation from lv0 (strip markers, UCV
level 1, bottom-up component compression) is 94.2% of lv1's per-character
tree sets; the previous heuristic pipeline reaches 93.9% of whole lines and
sometimes emits a tree that does not describe the same glyph (it can compress
並 back to 並, or turn ``⿱丿乀`` into ``⿺乀丿``).

The reliable implementation is therefore a projection on the data the
library ships:

1. **character → character**: exact lookup in either direction, 100%;
2. **expression → expression**: resolve the expression to the character(s)
   whose entry contains it, then project that character to the target level;
3. **unknown expression**: structure-preserving normalisation only — strip
   the source level's leaf variant markers, apply the target level's
   unifiable-variant substitutions, never change the operator tree.

Every result records its provenance, so a caller can distinguish an exact
projection from a structural fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

from .parser import (
    IDSComposite,
    IDSExpr,
    IDSLeaf,
    IDSNode,
    IDSParseError,
    _node_to_tree_str,
    parse_expr,
)

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "ids"
DEFAULT_LEVELS = (0, 1, 2)

Provenance = Literal["table", "expression", "structural", "identity"]


# ═══════════════════════════════════════════════════════════════════════════
#  Result type
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Conversion:
    """One conversion result, with enough context to audit it.

    Attributes:
        text: the target expressions, joined with ``;`` (one column).  This is
            the convenient, human-readable form.
        columns: the target entry's column structure.  Populated only when the
            result is a character projection; empty for a structural fallback.
        chars: the library character(s) the input expression resolved to, in
            file order.  Empty when the expression is not in the library.
        level: target level.
        provenance: ``"table"`` (character projection), ``"expression"``
            (expression resolved to characters, then projected),
            ``"structural"`` (normalisation only) or ``"identity"`` (nothing
            could be parsed and the input is returned unchanged).
        ambiguous: ``True`` when the expression describes more than one
            character; ``text`` then contains the union of their entries.
    """

    text: str
    level: int
    provenance: Provenance
    columns: tuple[tuple[str, ...], ...] = ()
    chars: tuple[str, ...] = ()
    ambiguous: bool = False

    @property
    def expressions(self) -> tuple[str, ...]:
        if self.columns:
            return tuple(e for col in self.columns for e in col)
        return tuple(e for e in self.text.split(";") if e)

    def __str__(self) -> str:
        return self.text


# ═══════════════════════════════════════════════════════════════════════════
#  Small helpers
# ═══════════════════════════════════════════════════════════════════════════


def split_line(line: str) -> tuple[str, tuple[tuple[str, ...], ...]] | None:
    """Split a level-file line into ``(char, columns)``; ``None`` for non-entries."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = stripped.split("\t")
    if len(parts) < 2:
        return None
    cols = tuple(
        tuple(e.strip() for e in col.split(";") if e.strip()) for col in parts[1:]
    )
    return parts[0], cols


def join_line(char: str, columns: Iterable[Iterable[str]]) -> str:
    """Render ``(char, columns)`` back to the file format."""
    return char + "".join(
        "\t" + ";".join(col) for col in (tuple(c) for c in columns if tuple(c))
    )


def _clear_leaf_suffixes(node: IDSNode) -> IDSNode:
    """Drop the ``.`` / letter variant markers attached to leaf characters."""
    if isinstance(node, IDSLeaf):
        return IDSLeaf(node.char) if node.suffix else node
    if isinstance(node, IDSComposite):
        return IDSComposite(
            node.operator,
            tuple(_clear_leaf_suffixes(c) for c in node.children),
            bracket_param=node.bracket_param,
        )
    return node


def _block_end(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index just past the matching *close_ch* for the block starting at *start*."""
    depth = 1
    i = start + 1
    n = len(text)
    while i < n:
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _strip_tree_markers(text: str) -> str:
    """Remove ASCII variant markers after CJK leaves.

    ``#(...)``, ``[...]`` and ``{...}`` blocks are copied verbatim, so stroke
    programs and context prefixes are preserved.
    """
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "#" and i + 1 < n and text[i + 1] == "(":
            end = _block_end(text, i + 1, "(", ")")
            out.append(text[i:end])
            i = end
            continue
        if c == "[":
            end = _block_end(text, i, "[", "]")
            out.append(text[i:end])
            i = end
            continue
        if c == "{":
            end = _block_end(text, i, "{", "}")
            out.append(text[i:end])
            i = end
            continue
        out.append(c)
        i += 1
        if ord(c) > 0x2E80:
            while i < n and text[i].isascii() and text[i] not in "(){}[];#":
                i += 1
    return "".join(out)


def _split_head_suffix(text: str) -> tuple[str, str]:
    """Split an expression into ``(tree, head_suffix)``.

    The suffix is a trailing ``(...)`` group, which the level files use to
    annotate variants.  A trailing ``#(...)`` is a primitive, not a suffix;
    nested parentheses inside primitives are handled by depth counting.
    """
    text = text.strip()
    if not text.endswith(")"):
        return text, ""
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        c = text[i]
        if c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                if i > 0 and text[i - 1] == "#":
                    return text, ""
                return text[:i], text[i + 1 : -1]
    return text, ""


def _tree_key(text: str) -> str:
    """Marker-free tree part of an expression, using the string scanner.

    This is deliberately parser-free: the level files contain a few hundred
    context (``{...}``) and primitive (``#(...)``) entries the node parser does
    not accept, and loading is on the hot path.
    """
    tree, _suffix = _split_head_suffix(text)
    return _strip_tree_markers(tree)


def _parse(text: str) -> IDSExpr | None:
    try:
        return parse_expr(text)
    except (IDSParseError, ValueError, IndexError):
        return None


def _render(expr: IDSExpr, node: IDSNode | None = None) -> str:
    body = _node_to_tree_str(expr.node if node is None else node)
    if expr.context:
        body = "{" + expr.context + "}" + body
    if expr.suffix:
        body += "(" + expr.suffix + ")"
    return body



# ═══════════════════════════════════════════════════════════════════════════
#  The level set
# ═══════════════════════════════════════════════════════════════════════════


class IDSLevels:
    """The three yi-bai levels as one aligned, queryable table.

    Args:
        root: directory containing ``ids_lv0.txt`` … ``ids_lv2.txt``.
        levels: which levels to load (default: all three).
        ucv: optional :class:`idsparser.ucv.UCVRules`; built lazily if needed.

    Raises:
        FileNotFoundError: a level file is missing.
        ValueError: the files do not describe the same characters in the same
            order, i.e. they are not an aligned set.
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        levels: Iterable[int] = DEFAULT_LEVELS,
        *,
        ucv=None,
    ) -> None:
        self.root = Path(root)
        self.levels = tuple(levels)
        if not self.levels:
            raise ValueError("at least one level is required")
        self._columns: dict[int, dict[str, tuple[tuple[str, ...], ...]]] = {}
        self._trees: dict[int, dict[str, tuple[str, ...]]] = {}
        self._tree_chars: dict[int, dict[str, tuple[str, ...]]] = {}
        self._ucv = ucv
        self._extra: dict[int, dict[str, str]] = {}
        self.characters: tuple[str, ...] = ()
        self._load()

    # ── loading ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        order: dict[int, list[str]] = {}
        for level in self.levels:
            path = self.root / f"ids_lv{level}.txt"
            if not path.exists():
                raise FileNotFoundError(path)
            columns: dict[str, tuple[tuple[str, ...], ...]] = {}
            trees: dict[str, list[str]] = {}
            tree_chars: dict[str, list[str]] = {}
            chars: list[str] = []
            for line in path.read_text("utf-8").splitlines():
                parsed = split_line(line)
                if parsed is None:
                    continue
                char, cols = parsed
                if char in columns:
                    raise ValueError(f"duplicate character {char!r} in {path}")
                columns[char] = cols
                chars.append(char)
                char_trees: list[str] = []
                for col in cols:
                    for expr_text in col:
                        key = _tree_key(expr_text)
                        char_trees.append(key)
                        bucket = tree_chars.setdefault(key, [])
                        if not bucket or bucket[-1] != char:
                            bucket.append(char)
                trees[char] = char_trees
            self._columns[level] = columns
            self._trees[level] = {c: tuple(v) for c, v in trees.items()}
            self._tree_chars[level] = {k: tuple(v) for k, v in tree_chars.items()}
            order[level] = chars

        first = self.levels[0]
        reference = order[first]
        for level in self.levels[1:]:
            if order[level] != reference:
                a, b = set(reference), set(order[level])
                raise ValueError(
                    f"level {level} is not aligned with level {first}: "
                    f"{len(order[level])} vs {len(reference)} characters, "
                    f"{len(a - b)} missing, {len(b - a)} extra"
                )
        self.characters = tuple(reference)

    # ── UCV / patch tables (only needed by the structural fallback) ─────

    def _ucv_rules(self):
        if self._ucv is None:
            from .ucv import UCVRules

            self._ucv = UCVRules()
        return self._ucv

    def _extra_map(self, level: int) -> dict[str, str]:
        """Project-specific variant patches (``extra_lv2.json`` for lv2)."""
        if level in self._extra:
            return self._extra[level]
        mapping: dict[str, str] = {}
        if level == 2:
            import json

            path = Path(__file__).resolve().parent / "data" / "extra_lv2.json"
            if path.exists():
                raw = json.loads(path.read_text("utf-8"))
                mapping = {k: v for k, v in raw.items() if isinstance(v, str)}
        self._extra[level] = mapping
        return mapping

    # ── lookups ──────────────────────────────────────────────────────────

    def entry(self, char: str, level: int) -> tuple[tuple[str, ...], ...] | None:
        """The exact column structure of *char* at *level*, or ``None``."""
        return self._columns[level].get(char)

    def trees(self, char: str, level: int) -> tuple[str, ...]:
        """The marker-free trees of *char* at *level* (one per expression)."""
        return self._trees[level].get(char, ())

    def lookup(self, text: str, level: int) -> tuple[str, ...]:
        """Characters whose entry at *level* contains *text* as an expression.

        The comparison ignores leaf variant markers and the head suffix, so
        ``⿰木d对`` and ``⿰木对(.)`` both resolve to the same character.  An
        input that is already a single character resolves to itself.  The
        result preserves file order and may contain more than one character
        (different characters can share one decomposition); callers should
        treat it as a set, not as a unique answer.
        """
        if len(text) == 1 and text in self._columns[level]:
            return (text,)
        key = _tree_key(text)
        return self._tree_chars[level].get(key, ())

    # ── conversion ───────────────────────────────────────────────────────

    def convert_char(self, char: str, from_level: int, to_level: int) -> Conversion:
        """Project a single character between levels — exact, always."""
        cols = self._columns[to_level].get(char)
        if cols is None:
            raise KeyError(f"{char!r} is not in the level-{to_level} table")
        return Conversion(
            text=";".join(e for col in cols for e in col),
            level=to_level,
            provenance="table",
            columns=cols,
            chars=(char,),
        )

    def _apply_ucv_tree(self, node: IDSNode, level: int) -> IDSNode:
        """Apply a level's UCV table to leaves *and* whole subtrees.

        ``ucv_canonical.json`` contains multi-character keys (``⿱八一`` → 䒑,
        ``⿵戊天`` → 烕, …) as well as single-character ones.  The stock
        ``UCVRules.substitute`` only consults leaves, so those structural
        unifications never fire there; doing it bottom-up here is what makes
        the structural fallback agree with the level's own tables.
        """
        mapping = self._ucv_rules().substitution_map(level)
        if not mapping:
            return node

        def walk(n: IDSNode) -> IDSNode:
            if isinstance(n, IDSLeaf):
                replacement = mapping.get(n.char)
                if not replacement:
                    return n
                if len(replacement) == 1:
                    return IDSLeaf(replacement)
                parsed = _parse(replacement)
                return parsed.node if parsed is not None else n
            if isinstance(n, IDSComposite):
                cur = IDSComposite(
                    n.operator,
                    tuple(walk(c) for c in n.children),
                    bracket_param=n.bracket_param,
                )
                key = _node_to_tree_str(cur)
                replacement = mapping.get(key)
                if replacement:
                    if len(replacement) == 1:
                        return IDSLeaf(replacement)
                    parsed = _parse(replacement)
                    if parsed is not None:
                        return parsed.node
                return cur
            return n

        return walk(node)

    def _canonical_node(self, node: IDSNode, level: int) -> IDSNode:
        """Canonical form of a node at *level* (used by matching and fallback)."""
        if level == 0:
            return node
        node = _clear_leaf_suffixes(node)
        node = self._apply_ucv_tree(node, level)
        extra = self._extra_map(level)
        if extra:
            node = self._substitute_chars(node, extra)
        return node

    def _match_key(self, text: str, level: int) -> str:
        """Key used to pair an expression with the *same* path at a level.

        For lv0 the leaf markers are semantically meaningful, so the raw
        marker-preserving tree is the key.  For lv1/lv2 the level merges leaf
        variants, so the key clears markers and applies that level's unifiable
        substitutions to both sides before comparing.
        """
        if level == 0:
            return _tree_key(text)
        expr = _parse(text)
        if expr is None:
            return _tree_key(text)
        node = self._canonical_node(expr.node, level)
        body = _node_to_tree_str(node)
        if expr.context:
            body = "{" + expr.context + "}" + body
        return body

    def _structural(self, text: str, to_level: int) -> str:
        """Structure-preserving normalisation of one expression."""
        expr = _parse(text)
        if expr is None:
            return text
        node = self._canonical_node(expr.node, to_level)
        return _render(expr, node)

    def convert_expression(
        self, text: str, from_level: int, to_level: int
    ) -> Conversion:
        """Convert one IDS expression between levels.

        The expression is resolved against the *source* level's table.  If it
        matches one or more characters, the target-level expression that spells
        the **same path** is returned; when that path was re-decomposed between
        levels, all target paths of the character are returned instead (the
        mapping is genuinely one-to-many there).  An expression that matches no
        library character is normalised structurally: the operator tree is kept
        and only leaf variants are unified at the target level.
        """
        text = text.strip()
        if not text:
            return Conversion(text="", level=to_level, provenance="identity")
        if from_level == to_level:
            return Conversion(text=text, level=to_level, provenance="identity")

        if len(text) == 1 and text in self._columns[from_level]:
            return self.convert_char(text, from_level, to_level)

        matched = self.lookup(text, from_level)
        if matched:
            key = self._match_key(text, to_level)
            precise: list[str] = []
            seen: set[str] = set()
            for char in matched:
                for col in self._columns[to_level][char]:
                    for expr_text in col:
                        if expr_text not in seen and self._match_key(expr_text, to_level) == key:
                            seen.add(expr_text)
                            precise.append(expr_text)
            if precise:
                return Conversion(
                    text=";".join(precise),
                    level=to_level,
                    provenance="expression",
                    columns=(tuple(precise),),
                    chars=matched,
                    ambiguous=len(matched) > 1,
                )
            columns: list[tuple[str, ...]] = []
            seen.clear()
            for char in matched:
                for col in self._columns[to_level][char]:
                    kept = tuple(e for e in col if e not in seen)
                    if kept:
                        seen.update(kept)
                        columns.append(kept)
            return Conversion(
                text=";".join(e for col in columns for e in col),
                level=to_level,
                provenance="expression",
                columns=tuple(columns),
                chars=matched,
                ambiguous=len(matched) > 1,
            )

        expr = _parse(text)
        if expr is None:
            return Conversion(text=text, level=to_level, provenance="identity")
        return Conversion(
            text=self._structural(text, to_level),
            level=to_level,
            provenance="structural",
        )

    @staticmethod
    def _substitute_chars(node: IDSNode, mapping: dict[str, str]) -> IDSNode:
        if isinstance(node, IDSLeaf):
            replacement = mapping.get(node.char)
            if not replacement:
                return node
            if len(replacement) == 1:
                return IDSLeaf(replacement, node.suffix)
            parsed = _parse(replacement)
            return parsed.node if parsed is not None else node
        if isinstance(node, IDSComposite):
            return IDSComposite(
                node.operator,
                tuple(IDSLevels._substitute_chars(c, mapping) for c in node.children),
                bracket_param=node.bracket_param,
            )
        return node

    # ── whole files ──────────────────────────────────────────────────────

    def convert_line(self, line: str, from_level: int, to_level: int) -> str:
        """Convert one level-file line (or pass non-entry lines through)."""
        parsed = split_line(line)
        if parsed is None:
            return line
        char, _cols = parsed
        if char not in self._columns[to_level]:
            # Not a library character: normalise each expression structurally.
            converted = [self._structural(e, to_level) for col in _cols for e in col]
            return join_line(char, (converted,))
        cols = self._columns[to_level][char]
        return join_line(char, cols)

    def convert_text(self, text: str, from_level: int, to_level: int) -> str:
        """Convert a whole level file text, preserving order and comments."""
        lines = [
            self.convert_line(line, from_level, to_level)
            for line in text.splitlines()
        ]
        return "\n".join(lines) + ("\n" if text.endswith("\n") else "")

    def convert_file(
        self, source: str | Path, target: str | Path, from_level: int, to_level: int
    ) -> None:
        """Convert *source* level file to *target* in one pass."""
        text = Path(source).read_text("utf-8")
        Path(target).write_text(self.convert_text(text, from_level, to_level), "utf-8")


# ═══════════════════════════════════════════════════════════════════════════
#  Convenience singleton
# ═══════════════════════════════════════════════════════════════════════════

_DEFAULT: IDSLevels | None = None


def default_levels() -> IDSLevels:
    """Load (once) the level set shipped with the repository."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = IDSLevels()
    return _DEFAULT


def convert(
    text: str, from_level: int, to_level: int, *, levels: IDSLevels | None = None
) -> Conversion:
    """Convert one expression or character with the default (or given) level set."""
    return (levels or default_levels()).convert_expression(text, from_level, to_level)


def convert_char(
    char: str, from_level: int, to_level: int, *, levels: IDSLevels | None = None
) -> tuple[tuple[str, ...], ...]:
    """Exact character projection; returns the target column structure."""
    return (levels or default_levels()).convert_char(char, from_level, to_level).columns
