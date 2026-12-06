# -*- coding: utf-8 -*-
"""把预测结果里的 top-N 批量丢给 ids.zi.tools，预热 lv_cache.json。

工作台每次保存要点一次 lv1；预热后绝大多数直接命中缓存，不用等网络。

    python prewarm_lv.py                # 跑完当前 predictions.ndjson 里缺的
    python prewarm_lv.py --top 1        # 只预热两模型 top-1（默认 1）
    python prewarm_lv.py --batch 40 --limit 5000
可反复跑：已经在 lv_cache 里的跳过。
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PRED = DATA / "predictions.ndjson"
CACHE = DATA / "lv_cache.json"
SERVICE = "http://ids.zi.tools/json"


def load_cache():
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache):
    tmp = CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CACHE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=1)
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if not PRED.exists():
        print("没有 predictions.ndjson")
        return

    preds = {}
    for line in PRED.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        z = str(r.get("ziid") or "").upper()
        if z:
            preds[z] = r

    cache = load_cache()
    want = []
    seen = set()
    for z, r in preds.items():
        for key in ("ours", "gs"):
            for s in (r.get(key) or [])[: args.top]:
                s = (s or "").strip()
                if s and s not in cache and s not in seen:
                    seen.add(s)
                    want.append(s)
    if args.limit:
        want = want[: args.limit]
    print(f"预测 {len(preds):,} 条 · 缓存已有 {len(cache):,} · 待查 {len(want):,}", flush=True)

    ok = err = 0
    t0 = time.time()
    for i in range(0, len(want), args.batch):
        chunk = want[i : i + args.batch]
        body = json.dumps({"ids": chunk}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(SERVICE, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            err += len(chunk)
            print("  失败，10 秒后重试:", e, flush=True)
            time.sleep(10)
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.loads(r.read().decode("utf-8"))
            except Exception as e2:
                print("  再失败，跳过这批:", e2, flush=True)
                continue
        seq_all = data.get("ids012") or {}
        fold_all = data.get("ids") or {}
        for s in chunk:
            seq = seq_all.get(s) or []
            cache[s] = {
                "lv1": seq[1] if len(seq) > 1 else None,
                "lv2": seq[2] if len(seq) > 2 else None,
                "folded": fold_all.get(s),
                "error": False,
                "local": False,
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
            }
            ok += 1
        if (i // args.batch) % 10 == 0:
            rate = ok / max(1e-6, time.time() - t0)
            left = (len(want) - ok) / max(1e-6, rate)
            print(f"  {ok}/{len(want)}  {rate:.1f} 条/s  剩 {left/60:.1f} 分", flush=True)
            save_cache(cache)
    save_cache(cache)
    print(f"完成：成功 {ok} / 失败 {err} · 缓存共 {len(cache):,}", flush=True)


if __name__ == "__main__":
    main()
