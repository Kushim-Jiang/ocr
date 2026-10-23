"""
Stroke chain decomposition — breaks complex #(…) primitives into
tokens wrapped in ``[ … ]`` brackets.

E.g.  #(-一𠃊)       →  [ - #(H) #(SH) ]
      #(-丨𠃍-一z)    →  [ - #(S) #(HS) - #(H) z ]

``[`` / ``]`` act as an N‑ary tree node that groups a variable-length
sequence of stroke tokens.  Inside, ``-`` is a prefix modifier on the
stroke that follows it, and ``z`` marks a closed chain.
All codes come from ids_lv0.txt definitions.
"""

from __future__ import annotations

# ── Map CJK stroke characters → codes per ids_lv0.txt ──────────────
# Values are the DEFAULT #(code) from the lv0 entry for each char.
# Chars whose lv0 primitive is a stroke-chain (contains "-") keep a
# synthetic single-code name since they act as one unit.
_STROKE_TO_CODE = {
    # Basic CJK strokes
    "一": "H",  # 一 → #(H)
    "丨": "S",  # 丨 → #(S)
    "丿": "P",  # 丿 → #(P)   (NOT T!)
    "丶": "D",  # 丶 → #(D)
    "乀": "N",  # 乀 → #(N)
    "乁": "HN",  # 乁 → #(HN)
    "乛": "Hg",  # 乛 → #(Hg)
    "乙": "HPHwg",  # 乙 → #(HPHwg)
    # ── CJK Strokes block (U+31C0+) with lv0 entries ──
    "㇀": "T",  # ㇀ → #(T)
    "㇁": "Wg",  # ㇁ → #(Wg)
    "㇂": "Ng",  # ㇂ → #(Ng)
    "㇃": "X",  # (not in lv0, keep synthetic)
    "㇄": "SHw",  # ㇄ → #(SHw)
    "㇅": "HSH",  # ㇅ → #(HSH)
    "㇆": "HG",  # (not in lv0, keep synthetic)
    "㇇": "HP",  # ㇇ → #(HP)
    "㇈": "HSHwg",  # ㇈ → #(HSHwg)
    "㇉": "SHSg",  # ㇉ → #(SHSg)
    "㇊": "HST",  # ㇊ → #(HST)
    "㇋": "HSHP",  # ㇋ → #(HSHP)
    "㇌": "HPWg",  # ㇌ → #(HPWg)
    "㇍": "HSHw",  # ㇍ → #(HSHw)
    "㇎": "HSHS",  # ㇎ → #(HSHS)
    "㇏": "N",  # (not in lv0, keep synthetic)
    # CJK Strokes complement block (U+31D0+)
    "㇐": "H",
    "㇑": "S",
    "㇒": "T",
    "㇓": "T",
    "㇔": "D",
    "㇕": "G",
    "㇖": "HZ",
    "㇗": "SZ",
    "㇘": "SZ",  # ㇘ → #(SZ) (lv0: SZ, was SZG)
    "㇙": "HT",
    "㇚": "HG",
    "㇛": "TZ",
    "㇜": "TWG",
    "㇝": "J",  # ㇝ → #(J) (lv0: J, was NZ)
    "㇞": "HTH",
    "㇟": "HZ",
    "㇠": "HZG",
    "㇡": "HSZG",
    "㇢": "Pg",  # ㇢ → #(Pg) (lv0: Pg, was TZ)
    "㇣": "D",
    # CJK compatibility / extension stroke chars
    "𠃋": "PH",  # 𠃋 → #(PH) (was Z)
    "𠃊": "SH",  # 𠃊 → #(SH) (was Z)
    "𠃍": "HS",  # 𠃍 → #(HS) (was G)
    "𠃌": "HSg",  # 𠃌 → #(HSg) (was G)
    "𠃑": "SHS",  # 𠃑 → #(SHS) (was ZG)
    "𠃉": "HZ",  # lv0 has chain 丨乙, keep synthetic HZ
    # Missing stroke chars found in stroke-chain primitives
    "⺄": "HNg",  # ⺄ → #(HNg)
    "乚": "SHwg",  # 乚 → #(SHwg)
    "𠄌": "ST",  # 𠄌 → #(ST)
    "𠄎": "HSHSg",  # 𠄎 → #(HSHSg)
    # Quarter-circle glyph descriptors
    "◜": "Qd",
    "◝": "Qa",
    "◞": "Qb",
    "◟": "Qc",
}

# ── Reverse: code → canonical CJK glyph ────────────────────────────
_CODE_TO_STROKE: dict[str, str] = {
    "H": "一",
    "S": "丨",
    "P": "丿",
    "T": "㇀",
    "D": "丶",
    "N": "乀",
    "J": "㇝",
    "HN": "乁",
    "Hg": "乛",
    "HPHwg": "乙",
    "Wg": "㇁",
    "Ng": "㇂",
    "X": "㇃",
    "SHw": "㇄",
    "HSH": "㇅",
    "HG": "㇆",
    "HP": "㇇",
    "HSHwg": "㇈",
    "SHSg": "㇉",
    "HST": "㇊",
    "HSHP": "㇋",
    "HPWg": "㇌",
    "HSHw": "㇍",
    "HSHS": "㇎",
    "G": "㇕",
    "HZ": "㇖",
    "SZ": "㇘",
    "HT": "㇙",
    "TZ": "㇛",
    "TWG": "㇜",
    "HTH": "㇞",
    "HZG": "㇠",
    "HSZG": "㇡",
    "Pg": "㇢",
    "PH": "𠃋",
    "SH": "𠃊",
    "HS": "𠃍",
    "HSg": "𠃌",
    "SHS": "𠃑",
    "SG": "𠃏",
    "ZG": "𠃑",
    "Z": "乛",
    "W": "㇂",
    "HNg": "⺄",
    "SHwg": "乚",
    "ST": "𠄌",
    "HSHSg": "𠄎",
    "Qa": "◝",
    "Qb": "◞",
    "Qc": "◟",
    "Qd": "◜",
}

# One-letter stroke codes regarded as atomic basic strokes.
_BASIC_CODES: set[str] = set("HSTDPNGWXZJ")


def _is_stroke_char(ch: str) -> bool:
    """Check if *ch* is a CJK stroke character (not a one-letter code)."""
    return ch in _STROKE_TO_CODE


def _stroke_to_code(ch: str) -> str:
    """Convert a stroke character to its one-letter code."""
    if ch in _BASIC_CODES:
        return ch
    return _STROKE_TO_CODE.get(ch, "?")


def decompose_primitive(prim: str) -> str | None:
    """Decompose a ``#(…)`` primitive into ``[ … ]`` tokens.

    Any content that contains CJK stroke characters (even without ``-``)
    is decomposed: each CJK char is replaced by ``#(code)``, all other
    characters preserved.  Pure alphanumeric codes stay atomic.

    Examples::

      #(-一𠃊)     →  [-#(H)#(SH)]
      #(-丨𠃍-一z)  →  [-#(S)#(HS)-#(H)z]
      #(乀丨)       →  [#(N)#(S)]
      #(㇇乀)       →  [#(HP)#(N)]
      #(丨乙)       →  [#(S)#(HPHwg)]
      #(H)          →  None  (atomic)
      #(SH)         →  None  (atomic)

    No whitespace is inserted: the surrounding parser treats whitespace as
    an unknown character, and the tokenizer must produce a whitespace-free
    IDS string so that ``decode`` output stays parseable.
    """
    if not (prim.startswith("#(") and prim.endswith(")")):
        return None
    content = prim[2:-1]

    # Check if content has any CJK stroke character (decomposable)
    has_cjk = any(ch in _STROKE_TO_CODE for ch in content)
    if not has_cjk:
        return None  # pure alphanumeric — atomic

    # Walk character-by-character, preserving everything.
    parts: list[str] = []
    for ch in content:
        if ch in _STROKE_TO_CODE:
            parts.append(f"#({_STROKE_TO_CODE[ch]})")
        else:
            parts.append(ch)  # preserve -, z, b, w, d, x0, numbers …

    result = "[" + "".join(parts) + "]"
    return result if result != prim else None


def is_basic_primitive(prim: str) -> bool:
    """A primitive is atomic iff its content is pure ASCII alphanumeric."""
    if not (prim.startswith("#(") and prim.endswith(")")):
        return False
    return all(c.isascii() and c.isalnum() for c in prim[2:-1])


def decompose_ids_strokes(ids_str: str) -> str:
    """Replace all complex ``#(…)`` in an IDS string with decomposed form."""
    result: list[str] = []
    i = 0
    n = len(ids_str)
    while i < n:
        if ids_str[i] == "#":
            j = ids_str.find(")", i)
            if j == -1:
                # Unbalanced primitive: leave the remainder untouched instead
                # of raising on a malformed model output.
                result.append(ids_str[i:])
                break
            prim = ids_str[i : j + 1]
            result.append(decompose_primitive(prim) or prim)
            i = j + 1
        else:
            result.append(ids_str[i])
            i += 1
    return "".join(result)