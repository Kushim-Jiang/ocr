#!/usr/bin/env python3
"""Build the full image -> IDS corpus from the yedict data under D:\\AtomGit.

Every manifest row that can be paired with an IDS string becomes one training
row.  The sources are the sprite books under ``yedict-data/sprites_*`` and the
published book scans under ``open-data``:

    u      sprites_u       Unihan glyphs, label from labels_rec / char.i0
    kx     sprites_kx      Kangxi glyphs, joined to U codes
    tg     sprites_tg      Tongyong glyphs, joined to U codes
    bf     sprites_bf      Bafu glyphs, joined to U codes
    t      sprites_t       CNS/Taiwan glyphs, char.i
    w      sprites_w       private/variant glyphs, char.i
    p      sprites_p       P glyphs, char.i
    n      sprites_n       N glyphs, char.i
    hz     open-data/hanzihai  汉字海 book scans, char.i or Unicode label
    zh10   open-data/zh1.0 字海 1.0 scans, slot char.i or Unicode label
    zh11   open-data/zh1.1 字海 1.1 scans

Labels are written in the same dialect the compact model already trains on:
``data_codecharts/labels_rec.jsonl`` for any character it contains, otherwise
the yedict ``i``/``ids_lv1`` string.  Images are cropped out of the sprite
sheets (128x128 cells) into per-group sharded directories.

Output (default ``D:\\ocr_full\\yedict_all``)::

    images/<group>/<bucket>/<file>.png
    labels.jsonl              every valid row
    labels_no_hz16k.jsonl     minus the historical 16k Hanzihai test rows
    full_vocab.txt            old compact vocab + all new leaf characters
    report.json               counts and coverage
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageStat

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

HERE = REPO
ATOM = Path(r"D:\AtomGit")
YEDICT = ATOM / "yedict-data"
OPENDATA = ATOM / "open-data"


def iter_ndjson(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def load_recs():
    recs = {}
    for fp in glob.glob(str(YEDICT / "char" / "*.ndjson")):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                recs[r["id"]] = r
    return recs


def load_labels_rec():
    out = {}
    fp = REPO / "data_codecharts" / "labels_rec.jsonl"
    for r in iter_ndjson(fp):
        if r.get("composed") and r.get("ids"):
            out.setdefault(r["composed"], r["ids"])
    return out


def load_ids_lv1():
    out = {}
    for line in (REPO / "ids" / "ids_lv1.txt").read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 2 and p[1].strip():
            out[p[0]] = p[1].strip()
    return out


class Resolver:
    def __init__(self, recs, rec_labels, ids_lv1):
        self.recs = recs
        self.rec_labels = rec_labels
        self.ids_lv1 = ids_lv1
        self.by_z = collections.defaultdict(list)
        for rid, r in recs.items():
            if r.get("z"):
                self.by_z[r["z"]].append(rid)

    def label_for_rec(self, r):
        if not r:
            return None, None
        z = r.get("z")
        if z and z in self.rec_labels:
            return self.rec_labels[z], "labels_rec"
        if r.get("i1"):
            return r["i1"], "i1"
        if r.get("i0"):
            return r["i0"], "i0"
        if r.get("i"):
            return r["i"], "i"
        if z and z in self.ids_lv1:
            return self.ids_lv1[z], "ids_lv1"
        return None, None

    def label_for_char(self, ch):
        if not ch or len(ch) != 1:
            return None, None
        if ch in self.rec_labels:
            return self.rec_labels[ch], "labels_rec"
        if ch in self.ids_lv1:
            return self.ids_lv1[ch], "ids_lv1"
        for rid in self.by_z.get(ch, []):
            lab, src = self.label_for_rec(self.recs[rid])
            if lab:
                return lab, src
        return None, None


def build_rows(res, args):
    """Return (rows, stats).  Each row is a dict with crop coordinates."""
    sources = [
        # name, manifest, sheets, id_key, sheet_key, kind
        ("u", YEDICT / "sprites_u/manifest.ndjson", YEDICT / "sprites_u/sheets", "id", "sh", "unihan"),
        ("kx", YEDICT / "sprites_kx/manifest.ndjson", YEDICT / "sprites_kx/sheets", "id", "sh", "unihan"),
        ("tg", YEDICT / "sprites_tg/manifest.ndjson", YEDICT / "sprites_tg/sheets", "id", "sheet", "unihan"),
        ("bf", YEDICT / "sprites_bf/manifest.ndjson", YEDICT / "sprites_bf/sheets", "id", "sh", "unihan"),
        ("t", YEDICT / "sprites_t/manifest.ndjson", YEDICT / "sprites_t/sheets", "id", "sh", "charrec"),
        ("w", YEDICT / "sprites_w/manifest.ndjson", YEDICT / "sprites_w/sheets", "id", "sh", "charrec"),
        ("p", YEDICT / "sprites_p/manifest.ndjson", YEDICT / "sprites_p/sheets", "id", "sh", "charrec"),
        ("n", YEDICT / "sprites_n/manifest.ndjson", YEDICT / "sprites_n/sheets", "id", "sh", "charrec"),
    ]
    hz_meta = {r["ziid"]: r for r in iter_ndjson(OPENDATA / "hanzihai/hanzihai.ndjson")}
    zh_metas = {
        ed: {r["slot"]: r for r in iter_ndjson(OPENDATA / ed / (ed + ".ndjson"))}
        for ed in ("zh1.0", "zh1.1")
    }

    rows = []
    stats = collections.defaultdict(collections.Counter)
    for name, manifest, sheets, id_key, sheet_key, kind in sources:
        if not Path(manifest).exists():
            print(f"missing manifest {manifest}; skipped", flush=True)
            continue
        n = 0
        for r in iter_ndjson(manifest):
            n += 1
            rid = r.get(id_key) or r.get("k")
            if not rid:
                stats[name]["missing_id"] += 1
                continue
            sh = r.get(sheet_key) or r.get("sh") or r.get("sheet")
            if not sh or "x" not in r or "y" not in r:
                stats[name]["missing_crop"] += 1
                continue
            rec = res.recs.get(rid)
            if kind == "unihan":
                lab, src = res.label_for_rec(rec)
                composed = (rec or {}).get("z") or ""
                if not lab and rid.startswith("U") and len(rid) == 6:
                    try:
                        ch = chr(int(rid[1:], 16))
                        lab, src = res.label_for_char(ch)
                        composed = composed or ch
                    except Exception:
                        pass
            else:
                lab, src = res.label_for_rec(rec)
                composed = (rec or {}).get("z") or ""
            if not lab:
                stats[name]["no_label"] += 1
                continue
            rows.append({"group": name, "key": rid, "ids": lab, "composed": composed,
                         "label_src": src, "sheet": sh, "x": int(r["x"]), "y": int(r["y"]),
                         "w": int(r.get("w", 128)), "h": int(r.get("h", 128))})
            stats[name][f"src_{src}"] += 1
            stats[name]["labeled"] += 1
        stats[name]["total"] = n
        print(f"{name}: {n} manifest rows -> {stats[name]['labeled']} labeled", flush=True)

    # open-data Hanzihai
    name = "hz"
    man = OPENDATA / "hanzihai/sprites/manifest.ndjson"
    n = 0
    for r in iter_ndjson(man):
        n += 1
        rid = r.get("id") or r.get("k")
        sh = r.get("sh")
        if not sh or "x" not in r:
            stats[name]["missing_crop"] += 1
            continue
        rec = res.recs.get(rid)
        lab, src = res.label_for_rec(rec)
        composed = (rec or {}).get("z") or ""
        if not lab:
            m = hz_meta.get(rid, {})
            ch = m.get("char")
            if not ch and m.get("code"):
                try:
                    ch = chr(int(m["code"], 16))
                except Exception:
                    ch = None
            lab, src = res.label_for_char(ch)
            composed = composed or (ch or "")
        if not lab:
            stats[name]["no_label"] += 1
            continue
        rows.append({"group": name, "key": rid, "ids": lab, "composed": composed,
                     "label_src": src, "sheet": sh, "x": int(r["x"]), "y": int(r["y"]),
                     "w": int(r.get("w", 128)), "h": int(r.get("h", 128))})
        stats[name][f"src_{src}"] += 1
        stats[name]["labeled"] += 1
    stats[name]["total"] = n
    print(f"{name}: {n} manifest rows -> {stats[name]['labeled']} labeled", flush=True)

    # open-data zh1.0 / zh1.1
    for ed, name in (("zh1.0", "zh10"), ("zh1.1", "zh11")):
        man = OPENDATA / ed / "sprites/manifest.ndjson"
        meta = zh_metas[ed]
        n = 0
        for r in iter_ndjson(man):
            n += 1
            rid = r.get("k") or r.get("id")
            sh = r.get("sh")
            if not sh or "x" not in r:
                stats[name]["missing_crop"] += 1
                continue
            rec = res.recs.get(rid)
            lab, src = res.label_for_rec(rec)
            composed = (rec or {}).get("z") or ""
            if not lab:
                m = meta.get(rid, {})
                ch = m.get("char")
                lab, src = res.label_for_char(ch)
                composed = composed or (ch or "")
            if not lab:
                stats[name]["no_label"] += 1
                continue
            rows.append({"group": name, "key": rid, "ids": lab, "composed": composed,
                         "label_src": src, "sheet": sh, "x": int(r["x"]), "y": int(r["y"]),
                         "w": int(r.get("w", 128)), "h": int(r.get("h", 128))})
            stats[name][f"src_{src}"] += 1
            stats[name]["labeled"] += 1
        stats[name]["total"] = n
        print(f"{name}: {n} manifest rows -> {stats[name]['labeled']} labeled", flush=True)
    return rows, stats, sources


def build_extended_vocab(rows, old_vocab_path):
    old_lines = [ln for ln in Path(old_vocab_path).read_text(encoding="utf-8").splitlines() if ln != ""]
    old_set = set(old_lines)
    new_chars = set()
    new_prims = set()
    new_params = set()
    suffix_stop = set(" \t\r\n(){}[];#-")
    for r in rows:
        s = r["ids"]
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if ch.isspace():
                i += 1
            elif ch == "#":
                j = s.find(")", i)
                if j < 0:
                    break
                new_prims.add(s[i:j + 1])
                i = j + 1
            elif ch == "[":
                end = s.find("]", i)
                if end != -1 and "#" not in s[i + 1:end]:
                    new_params.add(s[i:end + 1])
                    i = end + 1
                else:
                    i += 1
            elif (0x2FF0 <= ord(ch) <= 0x2FFF) or ch in "[]-" or ch == "z" or ch.isascii():
                i += 1
            else:
                # A leaf's bare character is the token.  The ASCII variant suffix
                # is skipped exactly as the tokenizer does when it is not itself
                # a vocabulary entry.
                new_chars.add(ch)
                j = i + 1
                while j < n and s[j].isascii() and s[j] not in suffix_stop:
                    j += 1
                i = j
    extras = []
    for bucket in (sorted(new_chars), sorted(new_prims), sorted(new_params)):
        for tok in bucket:
            if tok not in old_set:
                extras.append(tok)
    vocab = old_lines + extras
    return vocab, {
        "old_vocab": len(old_lines),
        "new_vocab": len(vocab),
        "added_components": len([t for t in extras if not t.startswith("#(") and not (t.startswith("[") and t.endswith("]"))]),
        "added_primitives": len([t for t in extras if t.startswith("#(")]),
        "added_params": len([t for t in extras if t.startswith("[") and t.endswith("]")]),
    }


def filter_rows_by_tokenizer(rows, vocab, max_seq_len):
    from model.tokenizer import IDSTokenizer, UNK

    tok = IDSTokenizer.load_vocab_from_tokens(vocab) if hasattr(IDSTokenizer, "load_vocab_from_tokens") else None
    if tok is None:
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("\n".join(vocab))
            tmp = f.name
        try:
            tok = IDSTokenizer.load_vocab(tmp)
        finally:
            os.unlink(tmp)
    lens = []
    kept = []
    dropped = collections.Counter()
    for r in rows:
        try:
            tokens = tok.tokenize(r["ids"])
        except Exception:
            dropped["parse_error"] += 1
            continue
        if UNK in tokens:
            dropped["unk"] += 1
            continue
        if not tokens:
            dropped["empty"] += 1
            continue
        if len(tokens) + 2 > max_seq_len:
            dropped["too_long"] += 1
            continue
        # count only real tokens (operators/leaves), as the decoder does
        lens.append(len(tokens))
        kept.append(r)
    lens.sort()
    stats = {
        "kept": len(kept),
        "dropped": dict(dropped),
        "token_len_p50": lens[len(lens) // 2] if lens else 0,
        "token_len_p95": lens[int(len(lens) * 0.95)] if lens else 0,
        "token_len_p99": lens[int(len(lens) * 0.99)] if lens else 0,
        "token_len_max": lens[-1] if lens else 0,
    }
    return kept, stats, tok


def _crop_task(task):
    sheet_path, out_root, items, blank_std = task
    written = blank = failed = 0
    try:
        im = Image.open(sheet_path).convert("L")
    except Exception:
        return 0, 0, len(items)
    for rel, x, y, w, h in items:
        try:
            crop = im.crop((x, y, x + w, y + h))
            if blank_std > 0:
                if ImageStat.Stat(crop).stddev[0] < blank_std:
                    blank += 1
                    continue
            p = Path(out_root) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            crop.save(p, format="PNG", compress_level=1)
            written += 1
        except Exception:
            failed += 1
    return written, blank, failed


def extract_images(rows, out_root, sources, workers, blank_std):
    from multiprocessing import Pool

    sheet_dirs = {name: Path(sheets) for name, _, sheets, _, _, _ in sources}
    # sprites_tg keeps its sheets at the top level, unlike every other source.
    sheet_dirs["tg"] = YEDICT / "sprites_tg"
    sheet_dirs.update({
        "hz": OPENDATA / "hanzihai/sprites/sheets",
        "zh10": OPENDATA / "zh1.0/sprites/sheets",
        "zh11": OPENDATA / "zh1.1/sprites/sheets",
    })
    # group by (group, sheet)
    by_sheet = collections.defaultdict(list)
    for r in rows:
        by_sheet[(r["group"], r["sheet"])].append((r["file"], r["x"], r["y"], r["w"], r["h"]))
    tasks = []
    for (group, sheet), items in by_sheet.items():
        sheet_path = sheet_dirs[group] / sheet
        if not sheet_path.exists():
            print(f"missing sheet {sheet_path}", flush=True)
            continue
        tasks.append((str(sheet_path), str(out_root), items, blank_std))
    print(f"extracting {len(rows)} crops from {len(tasks)} sheets with {workers} workers ...", flush=True)
    t0 = time.time()
    written = blank = failed = 0
    done = 0
    with Pool(processes=workers) as pool:
        for w, b, f in pool.imap_unordered(_crop_task, tasks, chunksize=1):
            written += w
            blank += b
            failed += f
            done += 1
            if done % 100 == 0:
                print(f"  sheets {done}/{len(tasks)}  written {written} blank {blank} failed {failed}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    print(f"extracted: written {written}, blank {blank}, failed {failed}, "
          f"{time.time() - t0:.0f}s", flush=True)
    return {"written": written, "blank": blank, "failed": failed}


def resize_init_checkpoint(src_ckpt, old_vocab_path, new_vocab, out_ckpt):
    import torch

    old_lines = [ln for ln in Path(old_vocab_path).read_text(encoding="utf-8").splitlines() if ln != ""]
    assert new_vocab[: len(old_lines)] == old_lines, "new vocab must extend the old one in order"
    ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    n_old, dim = sd["decoder.token_embed.weight"].shape
    n_new = len(new_vocab)
    if n_old != len(old_lines):
        print(f"warning: checkpoint rows {n_old} != old vocab {len(old_lines)}", flush=True)
    for key, shape in (("decoder.token_embed.weight", (n_new, dim)),
                       ("decoder.lm_head.weight", (n_new, dim))):
        w = torch.empty(shape)
        torch.nn.init.normal_(w, std=0.02)
        w[:n_old] = sd[key]
        sd[key] = w
    b = torch.zeros(n_new)
    b[:n_old] = sd["decoder.lm_head.bias"]
    sd["decoder.lm_head.bias"] = b
    ck["vocab_size"] = n_new
    if isinstance(ck.get("args"), dict):
        ck["args"]["vocab"] = str(out_ckpt)
    torch.save(ck, out_ckpt)
    print(f"resized checkpoint {src_ckpt} -> {out_ckpt}: {n_old} -> {n_new} rows", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=r"D:\ocr_full\yedict_all")
    ap.add_argument("--vocab", default=str(REPO / "temp/gen/compact_vocab.txt"))
    ap.add_argument("--init-ckpt", default=str(REPO / "temp/gen/compactPseudoFilt_best.pt"))
    ap.add_argument("--max-seq-len", type=int, default=96)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--blank-std", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true", help="build labels and vocab only")
    ap.add_argument("--groups", default="", help="comma-separated groups to extract (default: all)")
    ap.add_argument("--test-rows", default=str(ATOM / ".scratch/_data/hanzihai_pairs_1_16000.ndjson"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs = load_recs()
    rec_labels = load_labels_rec()
    ids_lv1 = load_ids_lv1()
    res = Resolver(recs, rec_labels, ids_lv1)
    print(f"loaded {len(recs)} char records, {len(rec_labels)} labels_rec chars, "
          f"{len(ids_lv1)} lv1 entries", flush=True)
    rows, stats, sources = build_rows(res, args)
    print(f"raw labeled rows: {len(rows)}", flush=True)

    vocab, vocab_stats = build_extended_vocab(rows, args.vocab)
    print("vocab:", vocab_stats, flush=True)
    rows, filt_stats, tok = filter_rows_by_tokenizer(rows, vocab, args.max_seq_len)
    print("filter:", filt_stats, flush=True)

    # Output names are assigned before labels are written so a dry run produces
    # the same file->image mapping as a full run.
    for idx, r in enumerate(rows):
        bucket = idx // 1000
        r["file"] = f"{r['group']}/{bucket:03d}/{r['group']}_{idx:07d}.png"

    # label files
    all_labels = []
    for r in rows:
        all_labels.append({"file": r["file"], "ids": r["ids"], "composed": r["composed"],
                           "source": r["group"], "key": r["key"], "label_src": r["label_src"]})
    hz_test = set()
    if Path(args.test_rows).exists():
        for r in iter_ndjson(args.test_rows):
            if r.get("ziid"):
                hz_test.add(r["ziid"])
    no_test = [r for r in all_labels if not (r["source"] == "hz" and r["key"] in hz_test)]

    def write_labels(path, data):
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(data)} rows -> {path}", flush=True)

    if not args.dry_run:
        write_labels(out / "labels.jsonl", all_labels)
        write_labels(out / "labels_no_hz16k.jsonl", no_test)
    else:
        print(f"dry-run: would write {len(all_labels)} / {len(no_test)} rows", flush=True)
    (out / "full_vocab.txt").write_text("\n".join(vocab), encoding="utf-8")

    # write vocab also under temp/gen for convenience
    shutil_vocab = REPO / "temp/gen/full_vocab.txt"
    shutil_vocab.parent.mkdir(parents=True, exist_ok=True)
    shutil_vocab.write_text("\n".join(vocab), encoding="utf-8")

    report = {
        "sources": {k: dict(v) for k, v in stats.items()},
        "raw_rows": sum(v["labeled"] for v in stats.values()),
        "kept_rows": len(all_labels),
        "kept_rows_no_hz16k": len(no_test),
        "vocab": vocab_stats,
        "filter": filt_stats,
        "hanzihai_test_ids": len(hz_test),
        "groups": dict(collections.Counter(r["source"] for r in all_labels)),
        "group_unique_chars": {g: len({r["key"] for r in all_labels if r["source"] == g})
                               for g in sorted({r["source"] for r in all_labels})},
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    if not args.dry_run:
        selected = {g.strip() for g in args.groups.split(",") if g.strip()}
        extract_rows = [r for r in rows if not selected or r["group"] in selected]
        ext = extract_images(extract_rows, out, sources, args.workers, args.blank_std)
        report["extraction"] = ext
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        if Path(args.init_ckpt).exists():
            resize_init_checkpoint(args.init_ckpt, args.vocab, vocab, str(REPO / "temp/gen/full_init.pt"))
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({k: report[k] for k in ("raw_rows", "kept_rows", "kept_rows_no_hz16k",
                                             "groups", "vocab", "filter")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
