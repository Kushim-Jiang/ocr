"""
Core parser for yi-bai/ids IDS format.

Grammar (simplified):
    line        → CHAR '\t' expression_list ('\t' expression_list)?
    expression_list  → expression (';' expression)*
    expression  → '{' context '}'? tree '(' suffix ')'  |  '{' context '}'? tree

    tree        → IDC_OP tree tree          # binary operator
                → IDC_OP tree tree tree     # ternary operator
                → '#' '(' params ')'        # primitive
                → '[' content ']'           # bracket param
                → CJK_CHAR suffix?          # leaf

    suffix      → one or more ASCII chars (except structural chars)
    context     → characters inside {...}
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

# ── IDC Operators ──────────────────────────────────────────────────────────

UNARY_IDCS = frozenset("⿾⿿")  # mirror / transform (1 operand)
BINARY_IDCS = frozenset("⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽")  # 2 operands
TERNARY_IDCS = frozenset("⿲⿳")  # 3 operands
ALL_IDCS = UNARY_IDCS | BINARY_IDCS | TERNARY_IDCS

IDC_ARITY: dict[str, int] = {c: 1 for c in UNARY_IDCS}
IDC_ARITY.update({c: 2 for c in BINARY_IDCS})
IDC_ARITY.update({c: 3 for c in TERNARY_IDCS})


def _is_bracket_param(content: str) -> bool:
    """True if ``[...]`` content is an operator parameter, not a stroke chain.

    Parameters look like ``1:``, ``:-1``, ``b``, ``,,r``, ``x_``; stroke
    chains produced by ``tools.decompose_strokes`` always contain at least
    one ``#(…)`` primitive and never contain whitespace.
    """
    return "#" not in content and not any(c.isspace() for c in content)


# Structural characters that terminate a leaf suffix
STRUCTURAL = frozenset("(){}[];#")


# Range: these are ASCII chars valid as suffixes
def is_suffix_char(c: str) -> bool:
    """True if c is an ASCII character that can be a suffix modifier."""
    return c.isascii() and c not in STRUCTURAL


def is_cjk(c: str) -> bool:
    """Check if a character is a CJK character, radical, stroke, kana, or CJK symbol."""
    cp = ord(c)
    # CJK Symbols and Punctuation (includes 〢 etc.)
    if 0x3000 <= cp <= 0x303F:
        return True
    # Hiragana
    if 0x3040 <= cp <= 0x309F:
        return True
    # Katakana (includes ユ, コ etc.)
    if 0x30A0 <= cp <= 0x30FF:
        return True
    # CJK Radicals Supplement
    if 0x2E80 <= cp <= 0x2EFF:
        return True
    # Kangxi Radicals
    if 0x2F00 <= cp <= 0x2FDF:
        return True
    # CJK Unified Ideographs Extension A
    if 0x3400 <= cp <= 0x4DBF:
        return True
    # CJK Unified Ideographs
    if 0x4E00 <= cp <= 0x9FFF:
        return True
    # CJK Strokes
    if 0x31C0 <= cp <= 0x31EF:
        return True
    # CJK Compatibility Ideographs
    if 0xF900 <= cp <= 0xFAFF:
        return True
    # CJK Compatibility Forms
    if 0xFE30 <= cp <= 0xFE4F:
        return True
    # CJK Compatibility Ideographs Supplement
    if 0x2F800 <= cp <= 0x2FA1F:
        return True
    # Any CJK character in plane 2 (SIP) — Extensions B~F
    if 0x20000 <= cp <= 0x2FFFF:
        return True
    # Any CJK character in plane 3 (TIP) — Extensions G~H
    if 0x30000 <= cp <= 0x3FFFF:
        return True
    # IDS placeholder for an omitted component
    if cp == 0x2B1A:
        return True
    return False


# ── AST Node Types ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class IDSLeaf:
    """A leaf character node with optional suffix modifier.

    If suffix is empty, the node represents the base form of the character.
    In string representation, empty suffix is shown as '*' (e.g. 丌*).
    """

    char: str
    suffix: str = ""

    def __str__(self) -> str:
        if not self.suffix:
            return f"{self.char}*"
        return f"{self.char}{self.suffix}"

    def to_pretty(self) -> str:
        return str(self)


@dataclass(frozen=True)
class IDSPrimitive:
    """A #(...) primitive/identity node.

    Used when a character is defined as a primitive shape with parameters,
    e.g. #(H), #(-丿乀), #(HPHwg).
    """

    params: str

    def __str__(self) -> str:
        return f"#({self.params})"

    def to_pretty(self) -> str:
        return str(self)


@dataclass(frozen=True)
class IDSRef:
    """A {char} self-reference or variant reference.

    Used to reference another character variant within an expression,
    e.g. {一}, {?0丗}.
    """

    ref: str

    def __str__(self) -> str:
        return f"{{{self.ref}}}"

    def to_pretty(self) -> str:
        return str(self)


@dataclass(frozen=True)
class IDSBracket:
    """A [...] bracket parameter, e.g. [1:], [x_], [b]."""

    content: str

    def __str__(self) -> str:
        return f"[{self.content}]"

    def to_pretty(self) -> str:
        return str(self)


@dataclass(frozen=True)
class IDSComposite:
    """An IDC operator with its children (binary or ternary).

    Args:
        operator: The IDC operator character (⿰, ⿱, etc.)
        children: The child nodes.
        bracket_param: Optional bracket parameter like ``[1:]``, ``[b]``, ``[,,r]``.
            In CHISE/IDS notation, bracket parameters modify the operator behaviour
            and are NOT structural children of the operator.
    """

    operator: str
    children: tuple["IDSNode", ...]
    bracket_param: str = ""

    def __str__(self) -> str:
        result = self.operator
        if self.bracket_param:
            result += f"[{self.bracket_param}]"
        return result + "".join(str(c) for c in self.children)

    def to_pretty(self) -> str:
        result = self.operator
        if self.bracket_param:
            result += f" [{self.bracket_param}]"
        return result + " " + " ".join(c.to_pretty() for c in self.children)


IDSNode = IDSLeaf | IDSPrimitive | IDSRef | IDSBracket | IDSComposite


def _node_to_tree_str(node: IDSNode) -> str:
    """Render an IDS node to its tree string (no suffix, no context)."""
    if isinstance(node, IDSLeaf):
        return node.char
    if isinstance(node, IDSComposite):
        r = node.operator
        if node.bracket_param:
            r += f"[{node.bracket_param}]"
        return r + "".join(_node_to_tree_str(c) for c in node.children)
    if isinstance(node, IDSPrimitive):
        return f"#({node.params})"
    if isinstance(node, IDSRef):
        return f"{{{node.ref}}}"
    if isinstance(node, IDSBracket):
        return f"[{node.content}]"
    return str(node)


@dataclass(frozen=True)
class IDSExpr:
    """A single parsed IDS expression with its context and variant suffix.

    Attributes:
        node: The root of the IDS tree.
        suffix: The variant suffix of the defining character.
            Empty string means base form (shown as *).
        context: Optional {context} prefix metadata.
    """

    node: IDSNode
    suffix: str = ""
    context: str = ""

    def __str__(self) -> str:
        """String representation — the IDS tree, without head suffix.

        The head suffix is encoded in the DB key, so we omit it here
        to keep the decomposition string clean.
        """
        return str(self.node)

    def to_full(self) -> str:
        """Full string including context and head suffix."""
        result = ""
        if self.context:
            result += f"{{{self.context}}}"
        result += str(self.node)
        if self.suffix:
            result += f"({self.suffix})"
        return result


# ── Parser ─────────────────────────────────────────────────────────────────


class IDSParseError(Exception):
    """Raised when an IDS expression cannot be parsed."""


class _Parser:
    """Recursive descent parser for IDS expressions."""

    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def peek(self) -> str | None:
        return self.text[self.pos] if self.pos < len(self.text) else None

    def consume(self) -> str:
        if self.pos >= len(self.text):
            raise IDSParseError(f"Unexpected end of input at position {self.pos}")
        c = self.text[self.pos]
        self.pos += 1
        return c

    def done(self) -> bool:
        return self.pos >= len(self.text)

    def parse_expression(self) -> IDSExpr:
        """Parse a complete IDS expression: [{context}]? tree (suffix)?"""
        # Optional {context} prefix
        context = ""
        if self.peek() == "{":
            context = self._parse_curly()

        node = self.parse()

        # Optional head suffix: (suffix_text)
        suffix = ""
        if self.peek() == "(":
            self.consume()  # (
            start = self.pos
            while self.peek() is not None and self.peek() != ")":
                self.consume()
            suffix = self.text[start : self.pos]
            if self.peek() == ")":
                self.consume()

        return IDSExpr(node=node, suffix=suffix, context=context)

    def _parse_curly(self) -> str:
        """Parse {content} and return the content string."""
        self.consume()  # {
        start = self.pos
        depth = 1
        while self.peek() is not None and depth > 0:
            c = self.consume()
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
        return self.text[start : self.pos - 1]  # exclude closing }

    def parse(self) -> IDSNode:
        """Parse a single node at the current position."""
        c = self.peek()
        if c is None:
            raise IDSParseError("Unexpected end of input")

        if c in ALL_IDCS:
            return self._parse_composite()
        elif c == "#":
            return self._parse_primitive()
        elif c == "[":
            return self._parse_bracket()
        elif is_cjk(c):
            return self._parse_leaf()
        else:
            raise IDSParseError(f"Unexpected character {c!r} (U+{ord(c):04X}) at position {self.pos}")

    def _parse_composite(self) -> IDSComposite:
        """Parse an IDC operator followed by its children.

        Bracket parameters (``[...]``) right after the operator are
        consumed as operator metadata and do NOT count as children.

        Stroke-chain groups produced by ``decompose_ids_strokes`` also use
        ``[...]`` (e.g. ``⿸[#(P)#(S)]…``).  A bracket directly after an
        operator is therefore only treated as a parameter when its content
        looks like one (no ``#`` primitive and no whitespace); otherwise it
        is parsed as a structural child.
        """
        op = self.consume()
        arity = IDC_ARITY[op]
        bracket_param = ""
        if self.peek() == "[":
            content = self._peek_bracket_content()
            if content is not None and _is_bracket_param(content):
                bracket_param = self._parse_bracket().content
        children: list[IDSNode] = []
        for _ in range(arity):
            child = self.parse()
            children.append(child)
        return IDSComposite(op, tuple(children), bracket_param=bracket_param)

    def _peek_bracket_content(self) -> str | None:
        """Return the content of the bracket starting at ``pos`` without consuming."""
        if self.peek() != "[":
            return None
        depth = 0
        for k in range(self.pos, len(self.text)):
            c = self.text[k]
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    return self.text[self.pos + 1 : k]
        return None


    def _parse_primitive(self) -> IDSPrimitive:
        """Parse #(params)."""
        self.consume()  # #
        if self.peek() != "(":
            raise IDSParseError(f"Expected '(' after '#' at position {self.pos}, got {self.peek()!r}")
        self.consume()  # (
        start = self.pos
        depth = 1
        while self.peek() is not None and depth > 0:
            c = self.consume()
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
        params = self.text[start : self.pos - 1]
        return IDSPrimitive(params)

    def _parse_bracket(self) -> IDSBracket:
        """Parse [content]."""
        self.consume()  # [
        start = self.pos
        depth = 1
        while self.peek() is not None and depth > 0:
            c = self.consume()
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
        content = self.text[start : self.pos - 1]
        return IDSBracket(content)

    def _parse_leaf(self) -> IDSLeaf:
        """Parse a CJK character optionally followed by suffix char(s)."""
        char = self.consume()
        suffix = ""
        # Accumulate suffix characters (ASCII non-structural chars)
        while True:
            p = self.peek()
            if p is None or not is_suffix_char(p) or p in ALL_IDCS or is_cjk(p):
                break
            suffix += self.consume()
        return IDSLeaf(char, suffix)


# ── IDS Database ───────────────────────────────────────────────────────────


class IDSDB:
    """In-memory database of parsed IDS entries.

    Maps character keys (char + suffix) to lists of IDSExpr.
    """

    def __init__(self):
        # { "亣.": [IDSExpr(...)], "亣J": [IDSExpr(...)] }
        self._data: dict[str, list[IDSExpr]] = {}
        self._cache_token: int = -1
        # Guard against the combinatorial explosion of resolve() on deeply
        # nested characters (each ambiguous leaf multiplies the result set).
        self._max_variants: int = 4096

    def add(self, char: str, expr: IDSExpr):
        """Add an expression for a character variant."""
        key = char + (expr.suffix if expr.suffix else "*")
        if key not in self._data:
            self._data[key] = []
        self._data[key].append(expr)

    def get(self, key: str) -> list[IDSExpr] | None:
        """Get all expressions for a key (e.g. '亣.', '亣J', '亣*')."""
        return self._data.get(key)

    def get_all(self, char: str) -> dict[str, list[IDSExpr]]:
        """Get all variant expressions for a character.

        Returns a dict mapping each variant key (e.g. '亣.', '亣J', '亣*')
        to its list of IDSExpr.
        """
        result: dict[str, list[IDSExpr]] = {}
        for key in self._data:
            if key == char:
                result[key] = self._data[key]
            elif key.startswith(char):
                suffix_part = key[len(char) :]
                # The suffix must be ASCII (non-CJK) to not accidentally match
                # a different CJK character
                if suffix_part and all(c.isascii() for c in suffix_part):
                    result[key] = self._data[key]
        return result

    def keys(self):
        return self._data.keys()

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"IDSDB({len(self)} entries)"

    # ── Reverse Lookup ────────────────────────────────────────────────

    def _build_reverse_index(self) -> None:
        """Build a cache mapping tree strings to their characters."""
        base_chars: dict[str, list[str]] = {}
        var_chars: dict[str, list[str]] = {}
        for key, exprs in self._data.items():
            is_base = key.endswith("*") or key.endswith(".")
            for expr in exprs:
                char = key[: -len(expr.suffix)] if expr.suffix else key[:-1]
                ts = _node_to_tree_str(expr.node)
                target = base_chars if is_base else var_chars
                if char not in target.get(ts, []):
                    target.setdefault(ts, []).append(char)

        idx: dict[str, list[str]] = {}
        for ts in base_chars.keys() | var_chars.keys():
            seen: set[str] = set()
            ordered: list[str] = []
            for c in base_chars.get(ts, []) + var_chars.get(ts, []):
                if c not in seen:
                    seen.add(c)
                    ordered.append(c)
            idx[ts] = ordered
        self._reverse_index = idx

    def reverse_lookup(self, tree: str | IDSNode) -> str | None:
        """Return the character whose lv0 decomposition equals *tree*.

        If multiple characters share the same decomposition, the first
        base-form character is returned.  Use ``reverse_lookup_all`` to
        retrieve every match.

        Parameters
        ----------
        tree : str | IDSNode
            An IDS tree such as ``"⿰禾口"`` or an already parsed ``IDSNode``.

        Returns
        -------
        str | None
            The character represented by *tree* (e.g. ``"和"``), or ``None``.
        """
        chars = self.reverse_lookup_all(tree)
        return chars[0] if chars else None

    def reverse_lookup_all(self, tree: str | IDSNode) -> list[str]:
        """Return all characters whose lv0 decomposition equals *tree*.

        Parameters
        ----------
        tree : str | IDSNode
            An IDS tree such as ``"⿱老口"`` or an already parsed ``IDSNode``.

        Returns
        -------
        list[str]
            All characters matching *tree* (e.g. ``["㖈", "䎛"]``).
        """
        if isinstance(tree, str):
            node = parse_node(tree)
        else:
            node = tree
        tree_str = _node_to_tree_str(node)
        if not hasattr(self, "_reverse_index") or self._reverse_index is None:
            self._build_reverse_index()
        return list(self._reverse_index.get(tree_str, []))

    # ── Recursive Resolution ───────────────────────────────────────────

    def resolve(self, key: str, max_depth: int = 200) -> list[IDSNode]:
        """Recursively resolve a character variant key down to primitive forms.

        For each IDSLeaf in the decomposition, looks up the character in the
        database and substitutes its own decomposition.  Continues until every
        branch hits a terminal node (IDSPrimitive, IDSRef, IDSBracket) or a
        character that has no entry in the database.

        When a character has multiple possible decompositions, *all*
        combinations are returned (Cartesian product).

        Parameters
        ----------
        key : str
            A database key such as ``"亣."``, ``"亣J"``, ``"井*"``.
        max_depth : int
            Safety limit on recursion depth (default 200).

        Returns
        -------
        list[IDSNode]
            All fully-resolved IDS trees for this key.
        """
        exprs = self._data.get(key)
        if not exprs:
            return []

        results: list[IDSNode] = []
        for expr in exprs:
            results.extend(self._resolve_node(expr.node, max_depth, {key}))
        return results

    def resolve_all(self, char: str, max_depth: int = 200) -> dict[str, list[IDSNode]]:
        """Resolve every variant of *char* down to primitive forms.

        Returns a dict mapping each variant key to its resolved trees.
        """
        result: dict[str, list[IDSNode]] = {}
        for key in self._data:
            if key == char:
                result[key] = self.resolve(key, max_depth)
            elif key.startswith(char):
                suffix_part = key[len(char) :]
                if suffix_part and all(c.isascii() for c in suffix_part):
                    result[key] = self.resolve(key, max_depth)
        return result

    # ── internal helpers ───────────────────────────────────────────────

    def _resolve_node(self, node: IDSNode, depth: int, visiting: set[str]) -> list[IDSNode]:
        """Recursively resolve *node*, returning all possible results."""
        if depth <= 0:
            return [node]

        # ── Leaf: look up in DB ────────────────────────────────────
        if isinstance(node, IDSLeaf):
            leaf_key = node.char + (node.suffix if node.suffix else "*")
            if leaf_key in self._data and leaf_key not in visiting:
                new_visiting = visiting | {leaf_key}
                results: list[IDSNode] = []
                for expr in self._data[leaf_key]:
                    results.extend(self._resolve_node(expr.node, depth - 1, new_visiting))
                return results if results else [node]
            return [node]

        # ── Composite: resolve children, combine via product ────────
        if isinstance(node, IDSComposite):
            resolved_children: list[list[IDSNode]] = []
            for child in node.children:
                resolved = self._resolve_node(child, depth - 1, visiting)
                resolved_children.append(resolved)
            combined: list[IDSNode] = []
            for combo in product(*resolved_children):
                # Preserve the operator's bracket parameter ([1:], [b] …); it
                # describes how the operator combines its children.
                combined.append(IDSComposite(node.operator, combo, node.bracket_param))
                if len(combined) >= self._max_variants:
                    break
            return combined

        # ── Terminal nodes: IDSPrimitive, IDSRef, IDSBracket ────────
        return [node]


# ── Loading Functions ──────────────────────────────────────────────────────


def parse_ids_text(text: str) -> list[tuple[str, list[IDSExpr]]]:
    """Parse raw IDS file text.

    Returns a list of (character, [IDSExpr]) pairs.
    """
    entries: list[tuple[str, list[IDSExpr]]] = []

    for line_num, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        parts = stripped.split("\t")
        if len(parts) < 2:
            continue

        char = parts[0]
        # Collect all expression text from columns 1, 2, ...
        all_expr_texts: list[str] = []
        for col in parts[1:]:
            # Split by semicolon for individual expressions
            all_expr_texts.extend(col.split(";"))

        exprs: list[IDSExpr] = []
        for expr_text in all_expr_texts:
            expr_text = expr_text.strip()
            if not expr_text:
                continue
            try:
                parser = _Parser(expr_text)
                expr = parser.parse_expression()
                if not parser.done():
                    # Try to recover — might be concatenated oddly
                    pass
                exprs.append(expr)
            except IDSParseError as e:
                raise IDSParseError(f"Line {line_num}: {e}") from e

        if exprs:
            entries.append((char, exprs))

    return entries


def load_ids(path: str | Path) -> IDSDB:
    """Load an IDS file and return an IDSDB."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    return load_ids_str(text)


def parse_node(text: str) -> IDSNode:
    """Parse a single IDS tree string into an ``IDSNode``."""
    parser = _Parser(text)
    return parser.parse()


def parse_node_with_pos(text: str) -> tuple[IDSNode, int]:
    """Parse a single IDS tree string and return ``(node, consumed_chars)``."""
    parser = _Parser(text)
    node = parser.parse()
    return node, parser.pos


def parse_expr(text: str) -> IDSExpr:
    """Parse one complete expression (``[{context}] tree [(suffix)]``).

    Unlike :func:`parse_node`, this accepts the ``{context}`` prefix that the
    level files use for variant-referencing entries, and it keeps the head
    suffix (``(...)``) separate from the tree.
    """
    parser = _Parser(text.strip())
    expr = parser.parse_expression()
    if not parser.done():
        raise IDSParseError(
            f"Trailing text after expression at position {parser.pos}: {parser.text!r}"
        )
    return expr


def load_ids_str(text: str) -> IDSDB:
    """Parse IDS text content and return an IDSDB."""
    db = IDSDB()
    for char, exprs in parse_ids_text(text):
        for expr in exprs:
            db.add(char, expr)
    return db


def get_ids(db: IDSDB, key: str) -> dict[str, list[IDSExpr]]:
    """Convenience function: get all variants for a character or a specific key.

    Args:
        db: The IDS database.
        key: Either a bare character like '亣' (returns all variants),
             or a specific key like '亣.' or '亣J' or '亣*'.

    Returns:
        A dict mapping variant key to expression list.
    """
    # First, try as a specific key
    result = db.get(key)
    if result is not None:
        return {key: result}
    # If not found, try getting all variants for the character
    return db.get_all(key)


# ── Similarity (lv0-level) ────────────────────────────────────────────
#
# Two characters are visually similar if their lv0 decompositions share
# many of the same components.  The "lv0 signature" of a character is
# the set of everything its lv0 decomposition tree refers to:
#
#   • leaf CJK characters — the building-block characters
#   • IDC operators (⿰, ⿱, …) — the structural arrangement
#   • #(...) primitives — atomic strokes / shapes
#   • {...} references — variant references
#   • [...] bracket params — operator modifiers
#
# Similarity = Jaccard index of two signatures:
#
#     similarity = |Sₐ ∩ Sᵦ| / |Sₐ ∪ Sᵦ|
#
# A character shares 100 % of components with itself → 1.0.
# Two characters with identical decompositions → 1.0.
# Characters with no lv0 decomposition → 0.0 with anything.


def _lv0_signature(node: IDSNode) -> set[str]:
    """Extract all lv0 atoms from an IDS tree node.

    Returns the set of everything the node refers to at lv0 level:
    component characters, operators, primitives, references, brackets.
    """
    sig: set[str] = set()
    if isinstance(node, IDSLeaf):
        sig.add(node.char)
    elif isinstance(node, IDSComposite):
        sig.add(node.operator)
        for c in node.children:
            sig.update(_lv0_signature(c))
    elif isinstance(node, IDSPrimitive):
        sig.add(f"#{node.params}")
    elif isinstance(node, IDSRef):
        sig.add(f"{{{node.ref}}}")
    elif isinstance(node, IDSBracket):
        sig.add(f"[{node.content}]")
    return sig


# Module-level caches keyed by (id(db), token).
# _charsig:   (id, token) → {char → frozenset of lv0 atoms}
# _sigchars:  (id, token) → {atom → frozenset of chars}
_charsig: dict[tuple[int, int], dict[str, frozenset[str]]] = {}
_sigchars: dict[tuple[int, int], dict[str, frozenset[str]]] = {}
_next_sig_token: int = 0


def _sig_db_key(db: IDSDB) -> tuple[int, int]:
    """Cache key for *db* that survives id reuse after GC."""
    global _next_sig_token
    if db._cache_token == -1:
        token = _next_sig_token
        _next_sig_token += 1
        db._cache_token = token
    return (id(db), db._cache_token)


def _ensure_sig_index(db: IDSDB) -> None:
    """Build forward + reverse lv0 signature indexes."""
    key = _sig_db_key(db)
    if key in _charsig:
        return
    forward: dict[str, set[str]] = {}
    reverse: dict[str, set[str]] = {}
    for db_key, exprs in db._data.items():
        # Strip ASCII suffix to recover the character
        char = db_key
        while len(char) > 1 and char[-1].isascii():
            char = char[:-1]
        for expr in exprs:
            for atom in _lv0_signature(expr.node):
                forward.setdefault(char, set()).add(atom)
                reverse.setdefault(atom, set()).add(char)
    _charsig[key] = {c: frozenset(s) for c, s in forward.items()}
    _sigchars[key] = {a: frozenset(cs) for a, cs in reverse.items()}


def _cs(db: IDSDB) -> dict[str, frozenset[str]]:
    _ensure_sig_index(db)
    return _charsig.get(_sig_db_key(db), {})


def _sc(db: IDSDB) -> dict[str, frozenset[str]]:
    _ensure_sig_index(db)
    return _sigchars.get(_sig_db_key(db), {})


def lv0_signature(db: IDSDB, char: str) -> frozenset[str]:
    """Return the lv0 signature of *char* — the set of all lv0 atoms
    (components, operators, primitives) in its decompositions.

    Parameters
    ----------
    db : IDSDB
    char : str
        A single CJK character.

    Returns
    -------
    frozenset[str]
        The lv0 atoms for *char* (empty if no decomposition exists).
    """
    return _cs(db).get(char, frozenset())


def ids_similarity(db: IDSDB, char_a: str, char_b: str) -> float:
    """Compute lv0-level visual similarity between two characters.

    Jaccard index of their lv0 signatures:

    .. math::

        sim(a, b) = \\frac{|S_a \\cap S_b|}{|S_a \\cup S_b|}

    Parameters
    ----------
    db : IDSDB
    char_a, char_b : str
        Two CJK characters.

    Returns
    -------
    float
        Value in ``[0.0, 1.0]``.  ``1.0`` when identical or same lv0
        decomposition.
    """
    if char_a == char_b:
        return 1.0
    sa = _cs(db).get(char_a, frozenset())
    sb = _cs(db).get(char_b, frozenset())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def most_similar(db: IDSDB, char: str, top_n: int = 10, min_score: float = 0.0) -> list[tuple[str, float]]:
    """Return the *top_n* characters most similar to *char*.

    Results are sorted by similarity descending, excluding *char* itself.

    Parameters
    ----------
    db : IDSDB
    char : str
        The query character.
    top_n : int
        Maximum results (default 10).
    min_score : float
        Minimum similarity threshold.

    Returns
    -------
    list[tuple[str, float]]
        Pairs ``(character, similarity)``, highest first.
    """
    cs = _cs(db)
    sig = cs.get(char, frozenset())
    if not sig:
        return []

    sc = _sc(db)
    candidates: set[str] = set()
    for atom in sig:
        candidates.update(sc.get(atom, set()))
    candidates.discard(char)

    scored: list[tuple[str, float]] = []
    sb_cache: dict[str, frozenset[str]] = {}
    for c in candidates:
        sb = cs.get(c, frozenset())
        sb_cache[c] = sb
        if not sig or not sb:
            continue
        sim = len(sig & sb) / len(sig | sb)
        if sim >= min_score:
            scored.append((c, sim))

    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:top_n]


# ── Resolve-based tree similarity (stroke level) ──────────────────────
#
# Characters are resolved down to primitive strokes via resolve(), then
# their resulting IDS trees are compared recursively.
#
# Stroke similarity groups:
#   H ⟷ T    (horizontal 横 / rising 提)
#   D ⟷ N    (dot 点 / slanted 捺)
#   S ⟷ Sg   (vertical 竖 / vertical-with-hook 竖钩)
#   All other primitives are only similar to themselves.
#
# Operator equivalence groups — different IDC operators can produce
# visually similar arrangements:
#
#   ⿰AB  ≃  ⿷AB  ⿸AB  ⿺AB  ⿼BA  ⿽BA
#   ⿱AB  ≃  ⿵AB  ⿶AB  ⿸AB  ⿹AB  ⿽BA
#   ⿴AB  ≃  ⿵AB  ⿶AB  ⿷AB  ⿼AB
#
# ``reverse=True`` means the second operator's children are ordered
# opposite to the first operator's (e.g. ⿰AB ≡ ⿼BA).

# (op_a, op_b) → reverse_children_of_b
_OP_SIMILAR: dict[tuple[str, str], bool] = {
    # ⿰ left-right group
    ("⿰", "⿷"): False,
    ("⿰", "⿸"): False,
    ("⿰", "⿺"): False,
    ("⿰", "⿼"): True,
    ("⿰", "⿽"): True,
    # ⿱ top-bottom group
    ("⿱", "⿵"): False,
    ("⿱", "⿶"): False,
    ("⿱", "⿸"): False,
    ("⿱", "⿹"): False,
    ("⿱", "⿽"): True,
    # ⿴ full surround group
    ("⿴", "⿵"): False,
    ("⿴", "⿶"): False,
    ("⿴", "⿷"): False,
    ("⿴", "⿼"): False,
}


def _op_equivalent(op_a: str, op_b: str) -> tuple[bool, bool]:
    """Check whether two operators are structurally equivalent.

    Returns ``(True, reverse)`` if equivalent, where *reverse* means
    *op_b*'s children should be reversed when comparing to *op_a*'s.
    """
    if op_a == op_b:
        return True, False
    # Check both directions
    rev = _OP_SIMILAR.get((op_a, op_b))
    if rev is not None:
        return True, rev
    rev = _OP_SIMILAR.get((op_b, op_a))
    if rev is not None:
        return True, rev
    return False, False


def _normalise_bracket_content(content: str) -> str:
    """Whitespace-insensitive form of a ``[...]`` content string."""
    return "".join(content.split())


def _primitive_similarity(p1: str, p2: str) -> float:
    """Similarity between two primitive stroke parameters."""
    if p1 == p2:
        return 1.0
    key = frozenset({p1, p2})
    if key == frozenset({"H", "T"}):
        return 1.0
    if key == frozenset({"D", "N"}):
        return 1.0
    if key == frozenset({"S", "Sg"}):
        return 1.0
    return 0.0


def _tree_similarity(na: IDSNode, nb: IDSNode) -> float:
    """Recursive tree similarity between two resolved IDS nodes.

    * Primitive nodes → ``_primitive_similarity``
    * Leaf nodes → identical char or not
    * Composite nodes → same/equivalent operator, avg child similarities
    * When the two operators are in the same user-specified equivalence
      group but are different characters (e.g. ⿰ vs ⿷), a factor 0.95
      is applied at that level.
    * Different types → 0
    """
    if isinstance(na, IDSPrimitive) and isinstance(nb, IDSPrimitive):
        return _primitive_similarity(na.params, nb.params)

    if isinstance(na, IDSLeaf) and isinstance(nb, IDSLeaf):
        if na.char != nb.char:
            return 0.0
        # Variant suffixes (口. vs 口T) describe different glyph forms of the
        # same component, so a mismatch is a partial match rather than a hit.
        sa = "" if na.suffix in ("", "*") else na.suffix
        sb = "" if nb.suffix in ("", "*") else nb.suffix
        return 1.0 if sa == sb else 0.5

    if isinstance(na, IDSBracket) and isinstance(nb, IDSBracket):
        # [..] is both an operator parameter and a stroke-chain group; compare
        # the normalised contents so identical chains score 1.0.
        ca = _normalise_bracket_content(na.content)
        cb = _normalise_bracket_content(nb.content)
        return 1.0 if ca == cb else 0.0

    if isinstance(na, IDSRef) and isinstance(nb, IDSRef):
        return 1.0 if na.ref == nb.ref else 0.0

    if isinstance(na, IDSComposite) and isinstance(nb, IDSComposite):
        if len(na.children) != len(nb.children):
            return 0.0
        if not na.children:
            return 1.0

        # Check operator relationship
        if na.operator == nb.operator:
            eq, rev = True, False
        else:
            eq, rev = _op_equivalent(na.operator, nb.operator)

        if not eq:
            return 0.0

        if rev:
            children_b = tuple(reversed(nb.children))
        else:
            children_b = nb.children

        total = sum(_tree_similarity(ca, cb) for ca, cb in zip(na.children, children_b))
        child_avg = total / len(na.children)

        # Apply penalty when operators are in the same group but different
        if na.operator != nb.operator:
            return 0.95 * child_avg
        return child_avg

    return 0.0


# ── Equivalence theorems for tree similarity ─────────────────────────
#
# The codebase has several families of equivalence theorems that let
# differently-grouped IDS trees represent the same visual arrangement.
#
# 1.  Same-operator rebracketing  (any binary op):
#       op(op(A,B), C)  ≡  op(A, op(B,C))
#
# 2.  Cross-operator rebracketing  (LINEAR × ENCLOSURE):
#       linear(A, enclosure(B,C))  ≡  enclosure(linear(A,B), C)
#     LINEAR = {⿰, ⿱}    ENCLOSURE = {⿸, ⿹, ⿺, ⿷, ⿵, ⿻}
#
# 3.  Ternary → binary expansion:
#       ⿲A B C  ≡  ⿰A ⿰B C        (left-middle-right → left-right)
#       ⿳A B C  ≡  ⿱A ⿱B C        (top-middle-bottom → top-bottom)
#
# 4.  Operator equivalence groups (user-specified):
#       ⿰AB  ≃  ⿷AB  ⿸AB  ⿺AB  ⿼BA  ⿽BA
#       ⿱AB  ≃  ⿵AB  ⿶AB  ⿸AB  ⿹AB  ⿽BA
#       ⿴AB  ≃  ⿵AB  ⿶AB  ⿷AB  ⿼AB
#
# `_expand_equivalents` applies all these to an IDS node and returns
# every structurally equivalent form.

LINEAR_OPS = frozenset("⿰⿱")
ENCLOSURE_OPS = frozenset("⿸⿹⿺⿷⿵⿻")
TERNARY_TO_BINARY = {"⿲": "⿰", "⿳": "⿱"}


def _expand_equivalents(node: IDSNode) -> list[IDSNode]:
    """Generate all structurally equivalent forms of *node*.

    Applies every equivalence theorem from the codebase (see module
    docstring).  Returns a list of distinct alternative trees.
    """
    if not isinstance(node, IDSComposite):
        return []
    # Unary operators (⿾ ⿿) have one child; every rebracketing theorem below
    # assumes at least two.
    if len(node.children) < 2:
        return []

    results: list[IDSNode] = []
    seen: set[str] = set()
    orig = _node_to_tree_str(node)

    def _add(n: IDSNode) -> None:
        s = _node_to_tree_str(n)
        if s != orig and s not in seen:
            seen.add(s)
            results.append(n)

    op1 = node.operator
    bp = node.bracket_param

    # ── 1. Same-operator rebracketing ──────────────────────────────
    # op(op(A,B), C)  →  op(A, op(B,C))  and reverse
    for ci in (0, 1):
        child = node.children[ci]
        other = node.children[1 - ci]

        if not isinstance(child, IDSComposite) or len(child.children) != 2:
            continue
        if isinstance(other, IDSComposite):
            continue

        op2 = child.operator

        # Same operator or equivalent operator group
        same = op1 == op2
        eq, rev = _op_equivalent(op1, op2) if not same else (False, False)
        if not same and not eq:
            continue

        a, b = child.children
        c_node = other

        if ci == 0:
            # op1(op2(A,B), C)  →  op2(A, op1(B,C))
            inner = IDSComposite(op1, (b, c_node), bracket_param=bp)
            _add(IDSComposite(op2, (a, inner)))
            if not same and rev:
                inner = IDSComposite(op1, (c_node, b), bracket_param=bp)
                _add(IDSComposite(op2, (a, inner)))
        else:
            # op1(C, op2(A,B))  →  op2(op1(C,A), B)
            inner = IDSComposite(op1, (c_node, a), bracket_param=bp)
            _add(IDSComposite(op2, (inner, b)))
            if not same and rev:
                inner = IDSComposite(op1, (b, c_node), bracket_param=bp)
                _add(IDSComposite(op2, (inner, a)))

    # ── 2. Cross-operator rebracketing (LINEAR × ENCLOSURE) ────────
    # linear(A, enclosure(B,C))  ≡  enclosure(linear(A,B), C)
    for ci in (0, 1):
        child = node.children[ci]
        other = node.children[1 - ci]

        if not isinstance(child, IDSComposite) or len(child.children) != 2:
            continue
        if isinstance(other, IDSComposite):
            continue

        op2 = child.operator

        # Pattern: linear(*, enclosure(*,*))
        if op1 in LINEAR_OPS and op2 in ENCLOSURE_OPS:
            a, b = child.children
            c_node = other
            if ci != 0:
                # linear(C, enclosure(A,B))  →  enclosure(linear(C,A), B)
                inner = IDSComposite(op1, (c_node, a))
                _add(IDSComposite(op2, (inner, b)))

        # Pattern: enclosure(linear(*,*), *)
        if op1 in ENCLOSURE_OPS and op2 in LINEAR_OPS:
            a, b = child.children
            c_node = other
            if ci == 0:
                # enclosure(linear(A,B), C)  →  linear(A, enclosure(B,C))
                inner = IDSComposite(op1, (b, c_node), bracket_param=bp)
                _add(IDSComposite(op2, (a, inner)))
            else:
                # enclosure(C, linear(A,B))  →  linear(enclosure(C,A), B)
                inner = IDSComposite(op1, (c_node, a), bracket_param=bp)
                _add(IDSComposite(op2, (inner, b)))

    # ── 3. Ternary → binary expansion ──────────────────────────────
    # ⿲A B C  →  ⿰A ⿰B C    ⿳A B C  →  ⿱A ⿱B C
    if node.operator in TERNARY_TO_BINARY and len(node.children) == 3:
        bin_op = TERNARY_TO_BINARY[node.operator]
        inner = IDSComposite(bin_op, node.children[1:])
        outer = IDSComposite(bin_op, (node.children[0], inner))
        _add(outer)

    return results


# Cache: (id(db), token) → {char → list[IDSNode]}
_resolved_cache: dict[tuple[int, int], dict[str, list[IDSNode]]] = {}


def _cached_resolved(db: IDSDB, char: str) -> list[IDSNode]:
    """Get all resolved trees for *char* with caching.

    For each lv0 expression, structurally equivalent forms are also
    generated (via ``_expand_equivalents``) and resolved, so characters
    with the same visual arrangement but different operator grouping
    still match.
    """
    key = _sig_db_key(db)
    if key not in _resolved_cache:
        _resolved_cache[key] = {}
    cache = _resolved_cache[key]
    if char not in cache:
        trees: list[IDSNode] = []
        result = db.get_all(char)
        for k in result:
            exprs = db.get(k)
            if not exprs:
                continue
            for expr in exprs:
                try:
                    # Resolve the original lv0 expression
                    nodes = db._resolve_node(expr.node, 200, {k})
                    trees.extend(nodes)
                    # Generate equivalent forms and resolve those too
                    for eq_node in _expand_equivalents(expr.node):
                        eq_nodes = db._resolve_node(eq_node, 200, {k})
                        trees.extend(eq_nodes)
                except Exception:
                    pass
        cache[char] = trees
    return cache[char]


def resolve_similarity(db: IDSDB, char_a: str, char_b: str) -> float:
    """Compute stroke-level tree similarity between two characters.

    Both characters are fully resolved to primitive strokes.  The resolved
    IDS trees are then compared recursively — the result is the best match
    across all variant trees for each character.

    Self-similarity (identical arguments) always returns ``1.0``.

    Parameters
    ----------
    db : IDSDB
    char_a, char_b : str
        Two CJK characters.

    Returns
    -------
    float
        Value in ``[0.0, 1.0]``.
    """
    if char_a == char_b:
        return 1.0
    trees_a = _cached_resolved(db, char_a)
    trees_b = _cached_resolved(db, char_b)
    if not trees_a or not trees_b:
        return 0.0

    best = 0.0
    for ta in trees_a:
        for tb in trees_b:
            s = _tree_similarity(ta, tb)
            if s > best:
                best = s
                if best >= 1.0:
                    return best
    return best
