#!/usr/bin/env python3
"""V2 of the all-image IDS corpus: context-free labels, gold-aligned Hanzihai.

Changes from ``labels.jsonl``:
  * every ``{...}`` context span is stripped (it is database metadata);
  * Hanzihai rows use their yedict ``char.i`` gold label (the evaluation dialect)
    when available, instead of the ``labels_rec`` decomposition;
  * labels that still fail tokenisation / grammar / length are dropped;
  * a new vocabulary extends the compact vocab with every character the kept
    labels (and the 20k Hanzihai gold) need.

The images are not copied: the output rows keep the original ``file`` paths, so
training uses ``--extra-images D:\\ocr_full\\yedict_all``.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.build_yedict_full import build_extended_vocab, resize_init_checkpoint  # noqa: E402

ATOM = Path(r"D:\AtomGit")
YEDICT = ATOM / "yedict-data"


def strip_context(ids: str) -> str:
    if "{" not in ids:
        return ids
    out = []
    depth = 0
    for ch in ids:
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def iter_ndjson(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def load_zi_records():
    recs = {}
    for fp in sorted(glob.glob(str(YEDICT / "char" / "ZI*.ndjson"))):
        for r in iter_ndjson(fp):
            recs[r["id"]] = r
    return recs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\ocr_full\yedict_all")
    ap.add_argument("--vocab-in", default=str(REPO / "temp/gen/full_vocab.txt"))
    ap.add_argument("--vocab-out", default=str(REPO / "temp/gen/full2_vocab.txt"))
    ap.add_argument("--init-ckpt", default=str(REPO / "temp/gen/compactStruct_best.pt"))
    ap.add_argument("--init-out", default=str(REPO / "temp/gen/full2_init.pt"))
    ap.add_argument("--old-vocab", default=str(REPO / "temp/gen/compact_vocab.txt"))
    ap.add_argument("--eval-labels", default=str(REPO / "temp/hanzihai_20k/labels.jsonl"))
    ap.add_argument("--max-seq-len", type=int, default=96)
    args = ap.parse_args()

    root = Path(args.root)
    rows = [json.loads(l) for l in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l]
    zi = load_zi_records()
    print(f"input rows {len(rows)}, ZI records {len(zi)}", flush=True)

    transformed = []
    for r in rows:
        ids = strip_context(r["ids"])
        label_src = r.get("label_src")
        if r.get("source") == "hz":
            rec = zi.get(r.get("key"))
            if rec and rec.get("i"):
                ids = strip_context(rec["i"])
                label_src = "i"
        r = dict(r)
        r["ids"] = ids
        r["label_src"] = label_src
        transformed.append(r)
    print("contexts stripped", flush=True)

    # Tokens needed by the evaluation gold too, so the 20k test set never
    # dies on a leaf character the training split happened not to use.
    eval_rows = []
    if Path(args.eval_labels).exists():
        eval_rows = [json.loads(l) for l in Path(args.eval_labels).read_text(encoding="utf-8").splitlines() if l]
        eval_rows = [{"ids": strip_context(r["ids"])} for r in eval_rows]
    scan_rows = transformed + eval_rows
    vocab, vstats = build_extended_vocab(scan_rows, args.vocab_in)
    print("vocab", vstats, flush=True)
    vocab_path = Path(args.vocab_out)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text("\n".join(vocab), encoding="utf-8")

    from model.tokenizer import IDSTokenizer, UNK
    from tools.grammar_decode import IdsGrammar

    tok = IDSTokenizer.load_vocab(vocab_path)
    gram = IdsGrammar(tok._id_to_token, tok.eos_id)

    dropped = []
    kept = []
    for r in transformed:
        ids = r["ids"]
        reason = None
        if not ids:
            reason = "empty"
        elif "〾" in ids or "<" in ids or ">" in ids:
            reason = "abnormal_marker"
        else:
            try:
                toks = tok.tokenize(ids)
            except Exception:
                reason = "tokenize_error"
                toks = []
            if reason is None:
                if UNK in toks:
                    reason = "unk"
                elif not toks:
                    reason = "no_tokens"
                elif len(toks) + 2 > args.max_seq_len:
                    reason = "too_long"
                else:
                    state = gram.start()
                    depth = 0
                    for t in toks:
                        tid = tok._token_to_id.get(t)
                        if tid is None:
                            reason = "missing_token"
                            break
                        res = gram.advance(state, depth, tid)
                        if res is None:
                            reason = "grammar"
                            break
                        state, depth = res
                    if reason is None and not gram.complete(state, depth):
                        reason = "incomplete"
        if reason:
            dropped.append({"reason": reason, "ids": ids, "source": r.get("source"), "key": r.get("key")})
        else:
            kept.append(r)

    from collections import Counter
    print("kept", len(kept), "dropped", len(dropped), "reasons", dict(Counter(d["reason"] for d in dropped)), flush=True)

    # Hanzihai first 20k test ids
    hz20 = set()
    if Path(args.eval_labels).exists():
        hz20 = {json.loads(l)["ziid"] for l in Path(args.eval_labels).read_text(encoding="utf-8").splitlines() if l}

    def write(path, data):
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(data)} -> {path}", flush=True)

    write(root / "labels_v2.jsonl", kept)
    write(root / "labels_v2_no_hz20k.jsonl", [r for r in kept if not (r.get("source") == "hz" and r.get("key") in hz20)])
    write(root / "labels_v2_dropped.jsonl", dropped)
    (root / "full2_vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    (root / "report_v2.json").write_text(json.dumps({
        "input_rows": len(rows), "kept": len(kept), "dropped": len(dropped),
        "drop_reasons": dict(Counter(d["reason"] for d in dropped)),
        "vocab": vstats,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    if Path(args.init_ckpt).exists():
        resize_init_checkpoint(args.init_ckpt, args.old_vocab, vocab, args.init_out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
