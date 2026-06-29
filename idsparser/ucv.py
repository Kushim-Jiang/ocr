"""UCV (Unifiable Component Variants) rule loader.

Parses the IWDS XML file (idsparser/data/iwds.xml) and exposes compact
substitution tables that drive lv1/lv2 normalization.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .parser import IDSNode, parse_node, parse_node_with_pos


@dataclass(frozen=True)
class UCVGroup:
    """A single UCV unification group."""

    entry_id: str
    kind: str  # "unifiable" or "not-unifiable"
    level: int | None  # 1 or 2 for unifiable; None for not-unifiable
    components: tuple[str, ...]  # string forms, e.g. ("壬", "王", "𡈼")
    disunified: tuple[tuple[str, ...], ...]  # exception groups


def _node_to_str(node: IDSNode) -> str:
    """Render an IDS node to its tree string (no suffix, no context)."""
    from .parser import IDSComposite, IDSLeaf

    if isinstance(node, IDSLeaf):
        return node.char
    if isinstance(node, IDSComposite):
        result = node.operator
        if node.bracket_param:
            result += f"[{node.bracket_param}]"
        return result + "".join(_node_to_str(c) for c in node.children)
    return str(node)


def _split_components(text: str) -> list[str]:
    """Split a UCV ``components`` string into individual forms.

    The field concatenates characters and IDS expressions without a
    separator, so we consume valid IDS nodes one at a time.
    """
    text = text.strip()
    forms: list[str] = []
    i = 0
    while i < len(text):
        # Skip whitespace between forms.
        if text[i].isspace():
            i += 1
            continue
        # ⬚ is the IDS placeholder for an omitted component; treat it as a
        # standalone leaf when the parser cannot otherwise handle it.
        if text[i] == "⬚":
            forms.append("⬚")
            i += 1
            continue
        try:
            _, consumed = parse_node_with_pos(text[i:])
            if consumed <= 0:
                # Safety: if nothing was consumed, advance one char
                forms.append(text[i])
                i += 1
            else:
                forms.append(text[i : i + consumed])
                i += consumed
        except Exception:
            # Fallback: consume one character
            forms.append(text[i])
            i += 1
    return forms


def parse_ucv(xml_path: str | Path | None = None) -> list[UCVGroup]:
    """Parse iwds.xml and return all UCV groups."""
    if xml_path is None:
        xml_path = Path(__file__).resolve().parent / "data" / "iwds.xml"
    xml_path = Path(xml_path)

    if not xml_path.exists():
        return []

    root = ET.fromstring(xml_path.read_bytes())
    groups: list[UCVGroup] = []

    def _is_valid_component(s: str) -> bool:
        # Single CJK character (or IDS placeholder) is always valid.
        if len(s) == 1:
            cp = ord(s)
            return (
                s == "⬚"
                or 0x2E80 <= cp <= 0x9FFF
                or 0xF900 <= cp <= 0xFAFF
                or 0x2F800 <= cp <= 0x2FA1F
                or 0x20000 <= cp <= 0x3FFFF
            )
        # Multi-character components must be complete, parseable IDS trees.
        try:
            _, consumed = parse_node_with_pos(s)
            return consumed == len(s)
        except Exception:
            return False

    def _has_invalid_char(s: str) -> bool:
        for c in s:
            cp = ord(c)
            # Skip private-use characters and the UCV pattern variables Ｘ/Ｙ.
            if c in "ＸＹ" or 0xE000 <= cp <= 0xF8FF or 0xF0000 <= cp <= 0xFFFFD or 0x100000 <= cp <= 0x10FFFD:
                return True
        return False

    for entry in root.findall(".//entry"):
        kind = entry.get("kind", "")
        level_str = entry.get("level")
        level = int(level_str) if level_str and level_str.isdigit() else None

        components_text = entry.findtext("components") or ""
        raw_components = _split_components(components_text)
        # Skip groups where any component could not be cleanly parsed — these
        # usually contain incomplete IDS patterns (e.g. "⿱丿") that cannot be
        # used as concrete substitution keys.
        if any(not c or _has_invalid_char(c) or not _is_valid_component(c) for c in raw_components):
            continue
        components = tuple(raw_components)
        if len(components) < 2:
            continue

        disunified_text = entry.findtext("disunified") or ""
        disunified: list[tuple[str, ...]] = []
        for part in disunified_text.split(","):
            part = part.strip()
            if part and "*" not in part:
                disunified.append(tuple(_split_components(part)))

        groups.append(
            UCVGroup(
                entry_id=entry.get("id", ""),
                kind=kind,
                level=level,
                components=components,
                disunified=tuple(disunified),
            )
        )

    return groups


class UCVRules:
    """Compiled UCV substitution rules for lv1 and lv2.

    The rules combine:

    * ``ucv_canonical.json`` — canonical forms chosen for each IWDS UCV
      group, annotated with the UCV entry id.
    * ``yi_bai_rules.json`` — project-specific variant preferences that are
      not covered by the IWDS UCV table.
    """

    def __init__(
        self,
        groups: list[UCVGroup] | None = None,
        canonical_path: str | Path | None = None,
        yibai_path: str | Path | None = None,
    ):
        if groups is None:
            groups = parse_ucv()
        self.groups = groups
        # {level: {variant_form: canonical_form}}
        self._maps: dict[int, dict[str, str]] = {1: {}, 2: {}}
        # {level: {variant_form: ucv_entry_id}}
        self._ucv_ids: dict[int, dict[str, str]] = {1: {}, 2: {}}

        if canonical_path is None:
            canonical_path = Path(__file__).resolve().parent / "data" / "ucv_canonical.json"
        self._load_canonical(Path(canonical_path))

        if yibai_path is None:
            yibai_path = Path(__file__).resolve().parent / "data" / "yi_bai_rules.json"
        self._load_yibai(Path(yibai_path))

    def _load_canonical(self, path: Path) -> None:
        if not path.exists():
            self._build_fallback_maps()
            return

        data = json.loads(path.read_text("utf-8"))
        for level in (1, 2):
            for variant, value in data.get(str(level), {}).items():
                if isinstance(value, str):
                    # Legacy flat format: variant → canonical
                    self._maps[level][variant] = value
                elif isinstance(value, dict):
                    info = cast(dict[str, object], value)
                    canonical = info.get("canonical", "")
                    if not isinstance(canonical, str) or not canonical:
                        continue
                    self._maps[level][variant] = canonical
                    ucv_id = info.get("ucv")
                    if isinstance(ucv_id, str):
                        self._ucv_ids[level][variant] = ucv_id

    def _load_yibai(self, path: Path) -> None:
        if not path.exists():
            return

        data = json.loads(path.read_text("utf-8"))
        for level in (1, 2):
            for key, val in data.get(str(level), {}).items():
                if not isinstance(val, str) or not val:
                    continue
                if ":" in key:
                    # New compact format: "canonical:target": "variant_characters"
                    canonical_part, target = key.split(":", 1)
                    for variant_char in val:
                        if variant_char not in self._maps[level]:
                            self._maps[level][variant_char] = canonical_part
                else:
                    # Legacy simple format: "variant": "canonical"
                    self._maps[level][key] = val

    def _build_fallback_maps(self) -> None:
        """Build simple substitution maps directly from the UCV XML groups.

        For each unifiable group, the first component is taken as the
        canonical form and all other components map to it.  The UCV entry
        id is recorded so that every substitution is traceable.
        """
        for level in (1, 2):
            self._maps[level] = {}
            self._ucv_ids[level] = {}
            for group in self.groups:
                if group.kind != "unifiable" or group.level != level:
                    continue
                if len(group.components) < 2:
                    continue
                canonical = group.components[0]
                for variant in group.components[1:]:
                    self._maps[level][variant] = canonical
                    self._ucv_ids[level][variant] = group.entry_id

    def substitution_map(self, level: int) -> dict[str, str]:
        """Return the variant → canonical map for the given level."""
        return self._maps.get(level, {})

    def ucv_id(self, level: int, variant: str) -> str | None:
        """Return the UCV entry id for a variant, or ``None``."""
        return self._ucv_ids.get(level, {}).get(variant)

    def substitute(self, node: IDSNode, level: int) -> IDSNode:
        """Recursively substitute UCV variants in an IDS tree."""
        from .parser import IDSComposite, IDSLeaf

        mapping = self._maps.get(level, {})

        if isinstance(node, IDSLeaf):
            replacement = mapping.get(node.char)
            if replacement is not None:
                # The replacement may itself be an IDS expression
                if len(replacement) == 1:
                    return IDSLeaf(replacement, node.suffix)
                try:
                    return parse_node(replacement)
                except Exception:
                    return IDSLeaf(replacement, node.suffix)
            return node

        if isinstance(node, IDSComposite):
            new_children = tuple(self.substitute(c, level) for c in node.children)
            return IDSComposite(node.operator, new_children, bracket_param=node.bracket_param)

        return node

    def substitute_tree_str(self, tree_str: str, level: int) -> str:
        """Apply UCV substitutions to a tree string and return the result."""
        try:
            node = parse_node(tree_str)
            return _node_to_str(self.substitute(node, level))
        except Exception:
            return tree_str
