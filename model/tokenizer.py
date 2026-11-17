"""
IDS Tokenizer — tokenizes resolved IDS tree strings into model tokens.

Tokens are:
  • 14 IDC operators  (⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽)
  • Basic stroke primitives  (#(H), #(S), #(T), #(D), …)
  • Stroke chain connector  ⿻ (overlay for connected strokes)

Complex primitives like #(-一𠃊) are decomposed into ⿻#(H)#(Z) etc.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

# ── Special tokens ─────────────────────────────────────────────────────
BOS = "<BOS>"
EOS = "<EOS>"
PAD = "<PAD>"
UNK = "<UNK>"
SPECIAL = (BOS, EOS, PAD, UNK)


# Standard IDC operators: U+2FF0 … U+2FFF
_STANDARD_OPS = [chr(cp) for cp in range(0x2FF0, 0x3000)]

# Custom operators — stroke chain brackets, prefix modifier
_CUSTOM_OPS = ["[", "]", "-"]

# Characters that terminate the ASCII suffix of a component unit.
# ``z`` is a stroke-chain closure marker but is also a legal suffix character
# (e.g. ``冂z``), so it is *not* a terminator.
_SUFFIX_STOP = set(" \t\r\n(){}[];#-")

# A component unit is a CJK (non-ASCII) char followed by an ASCII suffix,
# e.g. ``口.`` ``木d`` ``金dt`` ``雨jgh``.  Base forms are rendered ``X*``.
_COMPONENT_RE = re.compile(r"^[^\x00-\x7f][A-Za-z0-9.*_:,]*$")

# An operator bracket parameter kept as a single token, e.g. ``[1:]`` ``[,,-1]``.
_BRACKET_RE = re.compile(r"^\[[^\[\]]*\]$")


def _is_operator(ch: str) -> bool:
    return len(ch) == 1 and (0x2FF0 <= ord(ch) <= 0x2FFF or ch in _CUSTOM_OPS)


def is_component_unit(token: str) -> bool:
    """True if *token* is a valid ``CJK char + suffix`` component unit."""
    return bool(_COMPONENT_RE.match(token))


def is_bracket_param_token(token: str) -> bool:
    """True if *token* is a whole operator bracket parameter (``[1:]``)."""
    return bool(_BRACKET_RE.match(token))


def is_bracket_param_content(content: str) -> bool:
    """True if ``[...]`` content is an operator parameter, not a stroke chain.

    Stroke-chain groups produced by ``tools.decompose_strokes`` always contain
    at least one ``#(…)`` primitive; parameters never do.
    """
    return "#" not in content


class IDSTokenizer:
    """Tokenise / detokenise resolved IDS strings.

    Parameters
    ----------
    primitives : set[str]
        All possible ``#(...)`` primitive tokens that can appear.
    components : set[str], optional
        lv0 component units (char + suffix, e.g. ``口.`` ``木d``) that
        should be treated as single tokens instead of being resolved
        to strokes.
    """

    def __init__(
        self,
        primitives: set[str],
        components: set[str] | None = None,
        bracket_params: set[str] | None = None,
    ):
        # Build vocabulary
        self._operators: list[str] = []
        self._primitives: list[str] = sorted(primitives)
        self._components: list[str] = sorted(c for c in (components or ()) if is_component_unit(c))
        self._component_set: set[str] = set(self._components)
        self._bracket_params: list[str] = sorted(
            p for p in (bracket_params or ()) if is_bracket_param_token(p)
        )
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}

        idx = 0
        for s in SPECIAL:
            self._token_to_id[s] = idx
            self._id_to_token[idx] = s
            idx += 1

        # Add operators: standard IDS + custom
        self._operators = list(_STANDARD_OPS) + list(_CUSTOM_OPS)
        for op in self._operators:
            self._assert_new(op)
            self._token_to_id[op] = idx
            self._id_to_token[idx] = op
            idx += 1

        for prim in self._primitives:
            self._assert_new(prim)
            self._token_to_id[prim] = idx
            self._id_to_token[idx] = prim
            idx += 1

        # Add lv0 component units (char + suffix)
        for comp in self._components:
            self._assert_new(comp)
            self._token_to_id[comp] = idx
            self._id_to_token[idx] = comp
            idx += 1

        # Add operator bracket parameters ([1:], [b], [,,-1] …)
        for param in self._bracket_params:
            self._assert_new(param)
            self._token_to_id[param] = idx
            self._id_to_token[idx] = param
            idx += 1

        # Closure marker for stroke chains
        self._assert_new("z")
        self._z_id = idx
        self._token_to_id["z"] = idx
        self._id_to_token[idx] = "z"
        idx += 1

        self._vocab_size = idx

    @classmethod
    def _from_ordered_tokens(cls, tokens: list[str], invalid: list[str] | None = None) -> "IDSTokenizer":
        """Build a tokenizer whose ids follow *tokens* exactly.

        Used by :meth:`load_vocab`: the file's line order **is** the id order,
        so any other construction would silently renumber every token of a
        vocabulary that was not produced by :meth:`save_vocab` (for example a
        checkpoint from before the current builder).
        """
        self = cls.__new__(cls)
        self._token_to_id = {}
        self._id_to_token = {}
        for idx, tok in enumerate(tokens):
            if tok in self._token_to_id:
                raise ValueError(f"duplicate vocabulary token {tok!r} at id {idx}")
            self._token_to_id[tok] = idx
            self._id_to_token[idx] = tok
        self._vocab_size = len(tokens)

        missing = [s for s in SPECIAL if s not in self._token_to_id]
        if missing:
            raise ValueError(f"vocabulary is missing special tokens: {missing}")

        self._operators = [t for t in tokens if len(t) == 1 and _is_operator(t)]
        self._primitives = [t for t in tokens if t.startswith("#(")]
        self._components = [t for t in tokens if is_component_unit(t)]
        self._component_set = set(self._components)
        self._bracket_params = [t for t in tokens if is_bracket_param_token(t)]
        self._z_id = self._token_to_id.get("z", -1)
        self.invalid_tokens = list(invalid or [])
        return self

    def _assert_new(self, token: str) -> None:
        if token in self._token_to_id:
            raise ValueError(f"duplicate vocabulary token: {token!r}")

    @property
    def z_id(self) -> int:
        return self._z_id

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def bos_id(self) -> int:
        return self._token_to_id[BOS]

    @property
    def eos_id(self) -> int:
        return self._token_to_id[EOS]

    @property
    def pad_id(self) -> int:
        return self._token_to_id[PAD]

    # ── Tokenization ─────────────────────────────────────────────────

    def _decompose_unknown_primitives(self, s: str) -> str:
        """Decompose only the ``#(…)`` primitives the vocabulary cannot write.

        ``tools.decompose_strokes.decompose_ids_strokes`` rewrites every complex
        primitive into bracket tokens, and :meth:`decode` never rebuilds it -- so a
        label holding such a primitive is unreachable and no decoding can win that
        row.  Measured on the training labels: 23.1% of rows (145 distinct
        primitives); on the Ext J holdout 23.7%.  Keeping a primitive whole when it
        is a token in the vocabulary makes those rows reachable, and a vocabulary
        built from the training labels covers every primitive the holdout uses.
        """
        from tools.decompose_strokes import decompose_ids_strokes

        out: list[str] = []
        i, n = 0, len(s)
        while i < n:
            j = s.find("#(", i)
            if j < 0:
                out.append(s[i:])
                break
            k = s.find(")", j)
            if k < 0:
                out.append(s[i:])
                break
            prim = s[j : k + 1]
            out.append(s[i:j])
            out.append(prim if prim in self._token_to_id else decompose_ids_strokes(prim))
            i = k + 1
        return "".join(out)

    def tokenize(self, ids_str: str) -> list[str]:
        """Split a resolved IDS tree string into a list of tokens.

        Complex ``#(…)`` primitives are decomposed into basic strokes
        connected by ``[ … ]`` -- *unless the vocabulary already knows that
        primitive as one token*, in which case it is kept.  lv0 component units
        (CJK char + suffix, e.g. ``口.``) and operator bracket parameters
        (``[1:]``) are each emitted as a single token.

        Whitespace is cosmetic and ignored.  Unknown leaf characters are
        emitted as ``<UNK>`` (never silently dropped) so that a vocabulary
        mismatch shows up as a visible token instead of a corrupted label.
        """
        ids_str = self._decompose_unknown_primitives(ids_str)

        tokens: list[str] = []
        i = 0
        n = len(ids_str)
        while i < n:
            ch = ids_str[i]
            if ch.isspace():
                i += 1
            elif ch == "#":
                j = ids_str.index(")", i) + 1
                tokens.append(ids_str[i:j])
                i = j
            elif ch == "[":
                end = ids_str.find("]", i)
                content = ids_str[i + 1 : end] if end != -1 else None
                if content is not None and is_bracket_param_content(content):
                    # Operator parameter: keep the whole [..] as one token so
                    # the decoded string round-trips exactly.
                    tokens.append(ids_str[i : end + 1])
                    i = end + 1
                else:
                    tokens.append(ch)
                    i += 1
            elif _is_operator(ch):
                tokens.append(ch)
                i += 1
            elif ch == "z":
                # Closure marker (attached to stroke chain)
                tokens.append(ch)
                i += 1
            elif ch.isascii():
                # Stray ASCII fragment (should not appear in valid labels)
                i += 1
            else:
                # CJK leaf — try to match a component unit (char + suffix)
                unit = self._match_component(ids_str, i)
                if unit is not None:
                    tokens.append(unit)
                    i += len(unit)
                else:
                    tokens.append(ch if ch in self._token_to_id else UNK)
                    i += 1
        return tokens

    def _match_component(self, s: str, i: int) -> str | None:
        """Greedily match the longest component unit starting at *i*.

        A component unit is ``CJK char + ASCII suffix`` (e.g. ``口.``, ``木d``,
        ``金dt``, ``雨jgh``).  Returns the matched unit or None.
        """
        ch = s[i]
        if ch.isascii() or ch.isspace():
            return None
        n = len(s)
        j = i + 1
        while j < n and s[j].isascii() and s[j] not in _SUFFIX_STOP:
            j += 1
        suffix = s[i + 1 : j]
        # try longest first: char + full suffix, then trim
        for k in range(len(suffix), -1, -1):
            unit = ch + suffix[:k]
            if unit in self._component_set:
                return unit
        return None

    def encode(self, ids_str: str, max_len: int = 128) -> list[int]:
        """Convert an IDS string to a padded list of token ids (with BOS/EOS)."""
        tokens = self.tokenize(ids_str)
        ids = [self.bos_id]
        for tok in tokens:
            ids.append(self._token_to_id.get(tok, self._token_to_id[UNK]))
        ids.append(self.eos_id)
        # Pad or truncate
        if len(ids) < max_len:
            ids += [self.pad_id] * (max_len - len(ids))
        else:
            ids = ids[: max_len - 1] + [self.eos_id]
        return ids

    def decode(self, ids: list[int], strip_special: bool = True) -> str:
        """Convert token ids back to an IDS string."""
        tokens: list[str] = []
        for tid in ids:
            tok = self._id_to_token.get(tid, UNK)
            if strip_special and tok in SPECIAL:
                if tok == EOS:
                    break
                continue
            tokens.append(tok)
        return "".join(tokens)

    def save_vocab(self, path: str | Path) -> None:
        """Save the vocabulary to a text file (one token per line)."""
        lines: list[str] = []
        for idx in range(self._vocab_size):
            lines.append(self._id_to_token[idx])
        Path(path).write_text("\n".join(lines), encoding="utf-8")

    @classmethod
    def load_vocab(cls, path: str | Path) -> IDSTokenizer:
        """Load a vocabulary file, preserving its token order as the ids."""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        # Only truly empty lines are separators — a token may itself be a
        # whitespace string (the legacy builder emitted ' ' as a component).
        tokens = [ln for ln in lines if ln != ""]
        invalid: list[str] = []
        for tok in tokens:
            if tok in SPECIAL or tok == "z" or _is_operator(tok):
                continue
            if tok.startswith("#(") or is_component_unit(tok) or is_bracket_param_token(tok):
                continue
            invalid.append(tok)
        if invalid:
            warnings.warn(
                f"vocab {path}: {len(invalid)} entries are not valid tokens "
                f"(e.g. {invalid[:5]!r}). They are kept so that ids stay aligned "
                "with the checkpoint; regenerate the file with "
                "python -m tools.build_vocab.",
                stacklevel=2,
            )
        return cls._from_ordered_tokens(tokens, invalid)

    @classmethod
    def from_labels(cls, ids_strings) -> IDSTokenizer:
        """Build a tokenizer vocabulary from resolved IDS label strings.

        Only leaf units (``CJK char + suffix``) outside stroke chains, atomic
        ``#(…)`` primitives and operator bracket parameters are collected —
        structural tokens are fixed by :meth:`__init__`.
        """
        from tools.decompose_strokes import decompose_ids_strokes

        primitives: set[str] = set()
        components: set[str] = set()
        params: set[str] = set()
        for raw in ids_strings:
            if not raw:
                continue
            s = decompose_ids_strokes(raw)
            i = 0
            n = len(s)
            while i < n:
                ch = s[i]
                if ch.isspace():
                    i += 1
                elif ch == "#":
                    j = s.index(")", i) + 1
                    primitives.add(s[i:j])
                    i = j
                elif ch == "[":
                    end = s.find("]", i)
                    content = s[i + 1 : end] if end != -1 else None
                    if content is not None and is_bracket_param_content(content):
                        params.add(s[i : end + 1])
                        i = end + 1
                    else:
                        i += 1
                elif _is_operator(ch) or ch == "z" or ch.isascii():
                    i += 1
                else:
                    j = i + 1
                    while j < n and s[j].isascii() and s[j] not in _SUFFIX_STOP:
                        j += 1
                    components.add(s[i:j])
                    i = j
        return cls(primitives, components, params)


    @classmethod
    def from_db(cls, db, max_samples: int = 0, components: set[str] | None = None) -> IDSTokenizer:
        """Build a tokenizer by scanning the IDS database."""
        from idsparser.parser import _node_to_tree_str

        strings: list[str] = []
        count = 0
        for key in db._data:
            resolved = db.resolve(key)
            if not resolved:
                continue
            strings.extend(_node_to_tree_str(t) for t in resolved)
            count += 1
            if max_samples and count >= max_samples:
                break
        tok = cls.from_labels(strings)
        if components:
            tok = cls(set(tok._primitives), set(tok._components) | set(components), set(tok._bracket_params))
        return tok

