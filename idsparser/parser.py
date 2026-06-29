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
        """
        op = self.consume()
        arity = IDC_ARITY[op]
        bracket_param = ""
        if self.peek() == "[":
            bracket_param = self._parse_bracket().content
        children: list[IDSNode] = []
        for _ in range(arity):
            child = self.parse()
            children.append(child)
        return IDSComposite(op, tuple(children), bracket_param=bracket_param)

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
                combined.append(IDSComposite(node.operator, combo))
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
