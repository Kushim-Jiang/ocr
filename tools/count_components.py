"""统计最常用的 lv0 部件。

部件 = 在某个字符的 lv0 分解中作为叶子出现的 CJK 字符。
例如 丁 → ⿱一亅，则 一、亅 各 +1。
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idsparser.parser import IDSLeaf, IDSComposite, IDSPrimitive, load_ids


def leaf_unit(node: IDSLeaf) -> str:
    """部件单位 = 字符 + 后缀 (如 𠃊.、产s)。无后缀为 base '*'."""
    return node.char + (node.suffix if node.suffix else "*")


def collect_leaves(node, counter: Counter):
    """递归收集 IDS 树中的所有叶子部件（含后缀身份）.

    排除 base 形式 `char*` — 它在 lv0 里往往是多值的（多条分解），
    作为部件会歧义。只统计带明确后缀的变体部件。
    """
    if isinstance(node, IDSLeaf):
        unit = leaf_unit(node)
        if unit.endswith("*"):
            return  # 排除多值的 base 形式
        counter[unit] += 1
    elif isinstance(node, IDSComposite):
        for c in node.children:
            collect_leaves(c, counter)
    # IDSPrimitive (#(...)) 不算部件
    # IDSRef ({...}) 忽略


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="ids/ids_lv0.txt")
    ap.add_argument("--top", type=int, default=1000, help="How many component units to keep")
    ap.add_argument("--out", default=None, help="Output file (default data/top<N>_components.txt)")
    args = ap.parse_args()

    db = load_ids(args.ids)
    print(f"IDS DB: {len(db)} entries")

    counter: Counter = Counter()
    for key, exprs in db._data.items():
        char = key
        while len(char) > 1 and char[-1].isascii():
            char = char[:-1]
        for expr in exprs:
            collect_leaves(expr.node, counter)

    print(f"不同部件数: {len(counter)}")
    print(f"部件总出现次数: {sum(counter.values())}")

    # 排除本身就是极简笔画的字符（它们会被当作笔画处理）
    # 但保留它们作为部件（一、丨 等也常作部件）

    top = counter.most_common(args.top)
    out = Path(args.out) if args.out else Path(f"data/top{args.top}_components.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for unit, cnt in top:
            f.write(f"{unit}\t{cnt}\n")

    print(f"\nTop {args.top} 已保存到 {out}")
    print("\n前 50 个最常用部件:")
    for unit, cnt in top[:50]:
        print(f"  {unit}  {cnt}")


if __name__ == "__main__":
    main()
