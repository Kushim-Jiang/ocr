"""把 hanzihai/data/goto/ 的预览合并进 yedict-data/redirect/。

默认只预览；显式 `--write` 才写。只追加 `{s,d}`，不改 char 记录。

    python hanzihai/apply_goto.py             # 看会新增多少、有没有冲突
    python hanzihai/apply_goto.py --write     # 合并到 redirect/ZI.ndjson、ZJ.ndjson、Z0..ZH
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from linker import GOTO


def read_ndjson(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("YEDICT_DATA_DIR") or r"D:\AtomGit\yedict-data")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--only", choices=("all", "extra"), default="all",
                    help="extra = 只写 link_overrides.json 里人工指定的行")
    args = ap.parse_args()
    repo = Path(args.data)
    red = repo / "redirect"
    if not red.exists():
        raise SystemExit(f"找不到 {red}")

    hz = read_ndjson(GOTO / "goto_hz.ndjson")
    z = read_ndjson(GOTO / "goto_z.ndjson")
    extra = read_ndjson(GOTO / "goto_extra.ndjson")
    if args.only == "extra":
        hz, z = [], []
    plan: dict[str, dict[str, str]] = defaultdict(dict)
    conflicts: list[str] = []
    for row in hz + z + extra:
        s, d = (row.get("s") or "").upper(), (row.get("d") or "").upper()
        if len(s) != 6 or not d:
            continue
        prefix = s[:2]
        plan[prefix][s] = d

    print(f"预览：{len(hz)} 条 Hanzihai→U/W，{len(z)} 条 Z→Hanzihai，"
          f"{len(extra)} 条人工指定，合并后 {sum(len(v) for v in plan.values())} 个源号")
    total_new = 0
    for prefix in sorted(plan):
        path = red / f"{prefix}.ndjson"
        old = read_ndjson(path)
        existing = {str(r.get("s")).upper(): str(r.get("d")).upper() for r in old if r.get("s")}
        added = 0
        clash = 0
        for s, d in plan[prefix].items():
            cur = existing.get(s)
            if cur is None:
                existing[s] = d
                added += 1
            elif cur != d:
                clash += 1
        conflicts.extend(
            f"{s}: 已有 {existing[s]}，预览 {d}"
            for s, d in plan[prefix].items()
            if s in existing and existing[s] != d
        )
        total_new += added
        print(f"  {prefix}: +{added}，冲突 {clash}")
        if args.write and added:
            # 读全量、合并、按 s 升序写回：直接往末尾追加会让新行落在最后，
            # 文件就不是升序了（数据仓库约定「文件内按主键升序」）。
            body = "".join(
                json.dumps({"s": s, "d": existing[s]}, ensure_ascii=False, separators=(",", ":")) + "\n"
                for s in sorted(existing)
            )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(body, encoding="utf-8", newline="\n")
            tmp.replace(path)

    if conflicts:
        print("冲突（不覆盖已有）：")
        for c in conflicts[:20]:
            print("  " + c)
        if len(conflicts) > 20:
            print(f"  … 共 {len(conflicts)} 条")
    if not args.write:
        print(f"预览：将新增 {total_new} 条；加 --write 才写入 {red}")
    else:
        print(f"写入完成：新增 {total_new} 条 -> {red}")


if __name__ == "__main__":
    main()
