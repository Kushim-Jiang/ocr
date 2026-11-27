"""
IDS (Ideographic Description Sequences) Parser

Parses yi-bai/ids format where each line is:
    CHAR<TAB>PRIMARY_IDS<TAB>ALT_IDS

Each IDS column contains semicolon-separated expressions of form:
    <tree>(<suffix>)

Examples:
    ⿰幺.乚.(.)  →  expression for character variant with suffix "."
    ⿰幺J乚.(J)  →  expression for character variant with suffix "J"
    ⿻廾.一.      →  expression for base variant (no suffix → represented as *)
"""

from .levels import Conversion, IDSLevels, convert, convert_char, default_levels
from .normalize_expression import normalise_expression
from .normalize_lv1 import normalise_text
from .parser import (
    IDSLeaf,
    IDSPrimitive,
    IDSRef,
    IDSBracket,
    IDSComposite,
    IDSNode,
    IDSExpr,
    IDSDB,
    IDSParseError,
    load_ids,
    load_ids_str,
    get_ids,
    lv0_signature,
    ids_similarity,
    most_similar,
    parse_expr,
    resolve_similarity,
)

__all__ = [
    "IDSLeaf",
    "IDSPrimitive",
    "IDSRef",
    "IDSBracket",
    "IDSComposite",
    "IDSNode",
    "IDSExpr",
    "IDSDB",
    "IDSLevels",
    "Conversion",
    "IDSParseError",
    "load_ids",
    "load_ids_str",
    "get_ids",
    "normalise_text",
    "normalise_expression",
    "convert",
    "convert_char",
    "default_levels",
    "lv0_signature",
    "ids_similarity",
    "most_similar",
    "parse_expr",
    "resolve_similarity",
]
