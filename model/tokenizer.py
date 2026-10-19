"""
IDS Tokenizer — tokenizes resolved IDS tree strings into model tokens.

Tokens are:
  • 14 IDC operators  (⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽)
  • Basic stroke primitives  (#(H), #(S), #(T), #(D), …)
  • Stroke chain connector  ⿻ (overlay for connected strokes)

Complex primitives like #(-一𠃊) are decomposed into ⿻#(H)#(Z) etc.
"""

from __future__ import annotations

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


def _is_operator(ch: str) -> bool:
    return len(ch) == 1 and (0x2FF0 <= ord(ch) <= 0x2FFF or ch in _CUSTOM_OPS)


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

    def __init__(self, primitives: set[str], components: set[str] | None = None):
        # Build vocabulary
        self._operators: list[str] = []
        self._primitives: list[str] = sorted(primitives)
        self._components: list[str] = sorted(components or ())
        self._component_set: set[str] = set(self._components)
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
            self._token_to_id[op] = idx
            self._id_to_token[idx] = op
            idx += 1

        for prim in self._primitives:
            self._token_to_id[prim] = idx
            self._id_to_token[idx] = prim
            idx += 1

        # Add lv0 component units (char + suffix)
        for comp in self._components:
            self._token_to_id[comp] = idx
            self._id_to_token[idx] = comp
            idx += 1

        # Closure marker for stroke chains
        self._z_id = idx
        self._token_to_id["z"] = idx
        self._id_to_token[idx] = "z"
        idx += 1

        self._vocab_size = idx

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

    def tokenize(self, ids_str: str) -> list[str]:
        """Split a resolved IDS tree string into a list of tokens.

        Complex #(…) primitives (multiple strokes) are decomposed into
        basic strokes connected by ⿻.  lv0 component units (CJK char +
        suffix, e.g. ``口.``) are emitted as single tokens.
        """
        from tools.decompose_strokes import decompose_ids_strokes

        # First decompose any complex stroke chains
        ids_str = decompose_ids_strokes(ids_str)

        tokens: list[str] = []
        i = 0
        n = len(ids_str)
        while i < n:
            ch = ids_str[i]
            if ch == "#":
                j = ids_str.index(")", i) + 1
                tokens.append(ids_str[i:j])
                i = j
            elif _is_operator(ch):
                tokens.append(ch)
                i += 1
            elif ch == "z":
                # Closure marker (attached to stroke chain)
                tokens.append(ch)
                i += 1
            elif ch not in _CUSTOM_OPS:
                # CJK leaf — try to match a component unit (char + suffix)
                unit = self._match_component(ids_str, i)
                if unit is not None:
                    tokens.append(unit)
                    i += len(unit)
                else:
                    i += 1  # unknown char, skip
            else:
                i += 1
        return tokens

    def _match_component(self, s: str, i: int) -> str | None:
        """Greedily match the longest component unit starting at *i*.

        A component unit is ``CJK char + ASCII suffix`` (e.g. ``口.``, ``木d``,
        ``金dt``, ``雨jgh``).  Returns the matched unit or None.
        """
        n = len(s)
        ch = s[i]
        # read the ASCII suffix following the char
        j = i + 1
        while j < n and s[j].isascii() and s[j] not in "(){}[];#":
            j += 1
        # try longest first: char + full suffix, then trim
        suffix = s[i + 1 : j]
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
        """Load a previously saved vocabulary file."""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        primitives: set[str] = set()
        components: set[str] = set()
        for line in lines:
            if line in SPECIAL or line == "z":
                continue
            if _is_operator(line):
                continue
            if line.startswith("#"):
                primitives.add(line)
            else:
                components.add(line)
        return cls(primitives, components)

    @classmethod
    def from_db(cls, db, max_samples: int = 0, components: set[str] | None = None) -> IDSTokenizer:
        """Build a tokenizer by scanning the IDS database."""
        from idsparser.parser import _node_to_tree_str

        components = components or set()
        primitives: set[str] = set()
        count = 0
        for key in db._data:
            char = key
            while len(char) > 1 and char[-1].isascii():
                char = char[:-1]
            resolved = db.resolve(key)
            if not resolved:
                continue
            for t in resolved:
                s = _node_to_tree_str(t)
                i = 0
                while i < len(s):
                    if s[i] == "#":
                        j = s.index(")", i) + 1
                        primitives.add(s[i:j])
                        i = j
                    elif _is_operator(s[i]):
                        i += 1
                    else:
                        i += 1
            count += 1
            if max_samples and count >= max_samples:
                break
        return cls(primitives, components)
