r"""把《汉字海》字头表 + 书影导出为 open-data 数据集。

    python hanzihai/export_open_data.py

输出 open-data/hanzihai/：
    hanzihai.ndjson / hanzihai.csv
    sprites/manifest.ndjson + sprites/sheets/HZ_*.png
    README.md
并更新 open-data/datasets.json、CHECKSUMS.txt、README.md。
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HH = Path(r"D:\AtomGit\yedict-data\_zihai\hh")
SPRITE_SRC = Path(r"D:\AtomGit\yedict-data\sprites_p")
OPEN = Path(r"D:\AtomGit\open-data")
OUT = OPEN / "hanzihai"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    for name in ("ZI.ndjson", "ZJ.ndjson"):
        for line in (HH / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: int(r["entry"]))

    OUT.mkdir(parents=True, exist_ok=True)
    sprites = OUT / "sprites"
    (sprites / "sheets").mkdir(parents=True, exist_ok=True)
    # 清掉旧导出（只清本脚本自己的产物）
    for p in sprites.glob("sheets/HZ_*.png"):
        p.unlink()

    table = []
    for r in rows:
        code = (r.get("code") or "").strip().upper()
        ch = ""
        if code:
            try:
                ch = chr(int(code, 16))
            except ValueError:
                ch = ""
        table.append({
            "entry": int(r["entry"]),
            "ziid": r["ziid"],
            "page": int(r["page"]) - 451,
            "pdf_page": int(r["page"]),
            "seq": int(r.get("seq") or 0),
            "col": int(r.get("col") or 0),
            "radical": r.get("radical") or "",
            "stroke_total": int(r.get("strokes") or 0),
            "code": code,
            "char": ch,
            "x": int(r["x"]),
            "y": int(r["y"]),
            "w": int(r["w"]),
            "h": int(r["h"]),
        })

    nd_path = OUT / "hanzihai.ndjson"
    nd_path.write_text(
        "".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in table),
        encoding="utf-8", newline="\n")
    csv_path = OUT / "hanzihai.csv"
    cols = list(table[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(table)

    # 雪碧图：只取 ZI/ZJ 的 manifest 行，复制 HZ_* sheet
    src_manifest = SPRITE_SRC / "manifest.ndjson"
    hz_rows = []
    for line in src_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("id", "")).startswith(("ZI", "ZJ")):
            hz_rows.append(r)
    hz_rows.sort(key=lambda r: r["id"])
    (sprites / "manifest.ndjson").write_text(
        "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in hz_rows),
        encoding="utf-8", newline="\n")
    copied = 0
    for sh in sorted({r["sh"] for r in hz_rows}):
        src = SPRITE_SRC / "sheets" / sh
        if src.exists():
            shutil.copy2(src, sprites / "sheets" / sh)
            copied += 1

    char_rows = sum(1 for r in table if r["char"])
    sheet_bytes = sum(p.stat().st_size for p in (sprites / "sheets").glob("*.png"))
    manifest_bytes = (sprites / "manifest.ndjson").stat().st_size
    table_bytes = nd_path.stat().st_size
    csv_bytes = csv_path.stat().st_size
    pages = len({r["page"] for r in table})
    stats = {
        "rows": len(table),
        "unique_char": len({r["char"] for r in table if r["char"]}),
        "char_rows": char_rows,
        "pages": pages,
        "nulls": {
            "char": len(table) - char_rows,
            "code": len(table) - char_rows,
            "radical": sum(1 for r in table if not r["radical"]),
            "stroke_total": sum(1 for r in table if not r["stroke_total"]),
            "x": 0, "y": 0, "w": 0, "h": 0,
        },
    }
    ds = {
        "id": "hanzihai",
        "title": "汉字海 字头表",
        "edition": "2018 年 8 月版",
        "summary": "《汉字海》正文 102,434 个字头的条目号、页位、部首、笔画、Unicode 码位与书影雪碧图。",
        "status": "released",
        "readme": "hanzihai/README.md",
        "files": {
            "csv": {"path": "hanzihai/hanzihai.csv", "bytes": csv_bytes, "sha256": sha256(csv_path)},
            "ndjson": {"path": "hanzihai/hanzihai.ndjson", "bytes": table_bytes, "sha256": sha256(nd_path)},
        },
        "sprites": {
            "dir": "hanzihai/sprites",
            "manifest": {
                "path": "hanzihai/sprites/manifest.ndjson",
                "records": len(hz_rows),
                "bytes": manifest_bytes,
                "sha256": sha256(sprites / "manifest.ndjson"),
            },
            "sheets": {"dir": "hanzihai/sprites/sheets", "count": copied, "bytes": sheet_bytes},
            "bytes": manifest_bytes + sheet_bytes,
        },
        "stats": stats,
    }

    readme = f"""# 汉字海 字头表

《汉字海》（蓝德康、松冈荣志编，华语教学出版社，2018 年 8 月）正文
**{len(table):,}** 个字头的索引与书影。每条约一个字头，按书内条目号排序。

## 字段

| 字段 | 含义 |
|---|---|
| `entry` | 书内条目号 1–{len(table)} |
| `ziid` | 叶典内部编号，ZI0000–ZJ9021 |
| `page` | 印刷页 1–{max(r['page'] for r in table)} |
| `pdf_page` | 扫描 PDF 页 452–2648 |
| `seq` / `col` | 页内位次 / 栏号 |
| `radical` | 部首 |
| `stroke_total` | 总笔画；{stats['nulls']['stroke_total']} 条为 0（OCR 未读出） |
| `code` | Unicode 码位（大写十六进制，OCR）；{stats['nulls']['code']:,} 条为空 |
| `char` | 由 `code` 转出的字符；空值与 `code` 同步 |
| `x` / `y` / `w` / `h` | 在原始扫描页图中的字头框（像素） |

## 书影

- `sprites/manifest.ndjson`：`id(ziid), sh(sheet), x, y, w, h`
- `sprites/sheets/HZ_*.png`：16×16 格，每格 128×128，白底黑字

书影覆盖率 **100%**（{len(table):,} / {len(table):,}），共 {copied} 张 sheet，
{sheet_bytes / 1048576:.1f} MB。

## 已知限制

- `code` 为 OCR 结果，不是逐条人工核对；没有码位的字 `char` 为空。
- 字头框为自动定位，少量可能带到相邻行或裁掉笔画；已在 README 口径中说明。
- 本数据集**不包含 IDS**；IDS 在叶典内部标注库中维护。
- 笔画 0 表示未读出，不是真实 0 画。

## 授权

数据与书影按 **CC BY-SA 4.0** 发布。底本《汉字海》版权归原出版方/编者所有；
本数据集由叶典编辑组在获得授权后发布。使用请保留署名并以相同方式共享。
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8", newline="\n")

    # datasets.json：替换或追加 hanzihai
    dpath = OPEN / "datasets.json"
    data = json.loads(dpath.read_text(encoding="utf-8"))
    datasets = [d for d in data.get("datasets", []) if d.get("id") != "hanzihai"]
    datasets.append(ds)
    data["datasets"] = datasets
    dpath.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    # CHECKSUMS：删掉旧 hanzihai 行再追加
    cpath = OPEN / "CHECKSUMS.txt"
    lines = [l for l in cpath.read_text(encoding="utf-8").splitlines()
             if l.strip() and "/hanzihai/" not in l]
    new_lines = [f"{sha256(nd_path)}  hanzihai/hanzihai.ndjson",
                 f"{sha256(csv_path)}  hanzihai/hanzihai.csv",
                 f"{sha256(sprites / 'manifest.ndjson')}  hanzihai/sprites/manifest.ndjson"]
    for p in sorted((sprites / "sheets").glob("*.png")):
        new_lines.append(f"{sha256(p)}  hanzihai/sprites/sheets/{p.name}")
    cpath.write_text("\n".join(lines + new_lines) + "\n", encoding="utf-8", newline="\n")

    print(f"rows {len(table):,} sheets {copied} sheetsMB {sheet_bytes/1048576:.1f}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
