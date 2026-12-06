"""Build a Novel-IDS benchmark: unseen compositions rendered in three styles."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from PIL import Image  # noqa: E402

from gen_compose import COVERAGE, SEAM, SIZE, _paste  # noqa: E402
from gen_compose_nested import render, sample_tree  # noqa: E402
from tools.train_gen import BookAug  # noqa: E402

FONTS = ["fonts_HYShuSongYi-Regular", "fonts_Fzxbsk", "fonts_Deng"]
OUT = Path(__file__).resolve().parent


def leaf_label(node) -> str | None:
    if node[0] == "leaf":
        return node[1]
    _, op, _, kids = node
    parts = [leaf_label(k) for k in kids]
    if any(p is None for p in parts):
        return None
    return op + "".join(parts)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parts = {f: {} for f in FONTS}
    for line in (REPO / "data_fonts384/labels.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        r = json.loads(line)
        if r["font"] in parts and len(r["composed"]) == 1:
            parts[r["font"]].setdefault(r["composed"], r["file"])
    vocab = set()
    from model.tokenizer import IDSTokenizer
    tok = IDSTokenizer.load_vocab(REPO / "temp/gen/compact_vocab.txt")
    ops = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽")
    for i in range(tok.vocab_size):
        c = tok._id_to_token[i]
        if len(c) == 1 and c not in ops and not c.startswith("<") and not c.startswith("#"):
            vocab.add(c)
    known = set()
    for line in (REPO / "ids/ids_lv0.txt").read_text(encoding="utf-8").splitlines():
        if line:
            known.add(line.split("\t", 1)[1])
    for fn in ("data_codecharts/labels_rec.jsonl", "data_compose_struct/labels_mix.jsonl"):
        for line in (REPO / fn).read_text(encoding="utf-8").splitlines():
            if line:
                known.add(json.loads(line)["ids"])

    rng = random.Random(0)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    tries = 0
    while len(seen) < 5000 and tries < 500000:
        tries += 1
        font = FONTS[0]
        pool = sorted(set(parts[font]) & vocab)
        if len(pool) < 20:
            break
        tree = sample_tree(rng, pool, 0, 3)
        label = leaf_label(tree)
        if not label or label in known or label in seen or len(label) > 40:
            continue
        idx = len(rows)
        canvas = Image.new("L", (SIZE, SIZE), 255)
        span = int(COVERAGE * SIZE)
        box = ((SIZE - span) // 2, (SIZE - span) // 2, span, span)
        if not render(tree, canvas, box, parts[FONTS[0]], REPO / "data_fonts384", rng):
            continue
        seen.add(label)
        rows.append({"idx": idx, "ids": label, "style": "song"})
        canvas.save(OUT / "images" / f"{idx:05d}_song.png")
        # second font
        c2 = Image.new("L", (SIZE, SIZE), 255)
        if render(tree, c2, box, parts[FONTS[1]], REPO / "data_fonts384", random.Random(idx)):
            c2.save(OUT / "images" / f"{idx:05d}_kai.png")
            rows.append({"idx": idx, "ids": label, "style": "kai"})
        # book-degraded
        c3 = BookAug(1.0)(canvas)
        c3.save(OUT / "images" / f"{idx:05d}_book.png")
        rows.append({"idx": idx, "ids": label, "style": "book"})
    with (OUT / "labels.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"file": f"images/{r['idx']:05d}_{r['style']}.png",
                                "sn": f"{r['idx']:05d}_{r['style']}",
                                "ids": r["ids"], "style": r["style"],
                                "ref": str(r["idx"]), "set": "novel"}, ensure_ascii=False) + "\n")
    print("labels", len({r["ids"] for r in rows}), "images", len(rows), "tries", tries)


if __name__ == "__main__":
    main()
