"""《汉字海》字头 → IDS：接本项目的 compactStruct 模型与 GlyphStudio。

两个模型都只加载一次，之后按批推理；结果追加到 data/predictions.ndjson。
服务端首次访问时在后台预热，前端逐页请求，不要求先跑全量。
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = ROOT / "data"
PRED = DATA / "predictions.ndjson"
GS_DIR = REPO / "temp" / "gs" / "models" / "ids"
OURS_CKPT = REPO / "temp" / "gen" / "compactStruct_best.pt"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "temp" / "gs" / "glyphstudio" / "vendor"))

IDCS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿㇯"


def dedupe(cands: list[str], n: int = 5) -> list[str]:
    out: list[str] = []
    for c in cands:
        c = (c or "").strip()
        if c and c not in out:
            out.append(c)
        if len(out) >= n:
            break
    return out


class Predictor:
    def __init__(self):
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._loaded = False
        self._load_errors: dict[str, str] = {}
        self._ours = None
        self._gs = None
        self._device = None
        self._cache: dict[str, dict] = {}
        self._pred_size = 0
        self._pred_check = 0.0
        self._load_cache()

    # ---------------------------------------------------------------- state
    def _load_cache(self) -> None:
        if not PRED.exists():
            return
        for line in PRED.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            z = str(row.get("ziid") or "").upper()
            if z:
                self._cache[z] = row
        try:
            self._pred_size = PRED.stat().st_size
        except OSError:
            self._pred_size = 0

    def _refresh_cache(self, every: float = 30.0) -> None:
        """prefetch 在另一个进程里往 predictions.ndjson 追加时，这里增量跟进。"""
        now = time.time()
        if now - self._pred_check < every:
            return
        self._pred_check = now
        try:
            size = PRED.stat().st_size
        except OSError:
            return
        if size <= self._pred_size:
            self._pred_size = size
            return
        try:
            with PRED.open("r", encoding="utf-8") as fh:
                fh.seek(self._pred_size)
                tail = fh.read()
        except OSError:
            return
        self._pred_size = size
        for line in tail.splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            z = str(row.get("ziid") or "").upper()
            if z:
                self._cache[z] = row

    @property
    def cached(self) -> int:
        self._refresh_cache()
        return len(self._cache)

    def get(self, ziid: str) -> dict | None:
        self._refresh_cache()
        return self._cache.get(ziid)

    def info(self) -> dict:
        return {
            "ready": self._loaded,
            "cached": len(self._cache),
            "device": str(self._device) if self._device else "",
            "errors": dict(self._load_errors),
            "ours": {"checkpoint": str(OURS_CKPT), "name": "咱的模型 · compactStruct"},
            "gs": {"ids_dir": str(GS_DIR), "name": "GlyphStudio · IDS"},
        }

    # ---------------------------------------------------------------- load
    def load(self, gs: bool = True) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            import torch
            from PIL import Image  # noqa: F401

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if not OURS_CKPT.exists():
                self._load_errors["ours"] = f"找不到权重 {OURS_CKPT}"
            else:
                try:
                    self._load_ours(torch)
                except Exception as e:  # pragma: no cover - depends on local weights
                    self._load_errors["ours"] = f"{type(e).__name__}: {e}"
            if gs:
                try:
                    self._load_gs(torch)
                except Exception as e:  # pragma: no cover
                    self._load_errors["gs"] = f"{type(e).__name__}: {e}"
            self._loaded = True

    def _load_ours(self, torch) -> None:
        from model.model import IDSOCRModel, model_kwargs_from_checkpoint, load_generator_state
        from model.tokenizer import IDSTokenizer
        from tools.eval_vs import vocab_for
        from tools.grammar_decode import IdsGrammar

        ck = torch.load(OURS_CKPT, map_location=self._device, weights_only=False)
        a = ck.get("args") or {}
        tok = IDSTokenizer.load_vocab(vocab_for(OURS_CKPT))
        model = IDSOCRModel(
            vocab_size=tok.vocab_size,
            bos_id=tok.bos_id,
            eos_id=tok.eos_id,
            pad_id=tok.pad_id,
            **model_kwargs_from_checkpoint(ck),
        ).to(self._device).eval()
        load_generator_state(model, ck["model_state_dict"])
        model.uses_bbox = bool(a.get("bbox", False))
        model.decoder.bbox_mode = a.get("bbox_mode", "embed")
        gram = IdsGrammar(tok._id_to_token, tok.eos_id)
        self._ours = {
            "model": model,
            "tok": tok,
            "gram": gram,
            "size": int(a.get("image_size", 128)),
            "max_seq_len": int(a.get("max_seq_len", 96)),
            "mem_pool": int(a.get("mem_pool", 1) or 1),
            "bbox": bool(a.get("bbox", False)),
        }

    def _load_gs(self, torch) -> None:
        from ids_model import IDSModel
        from canonical_output import CanonicalOutput

        names = ["model.pt", "ensemble_1.pt"]
        models = []
        for fn in names:
            p = GS_DIR / fn
            if not p.exists():
                raise FileNotFoundError(p)
            ck = torch.load(p, map_location="cpu", weights_only=True)
            m = IDSModel(ck["vocab"], ck["args"]["dim"], ck["args"]["layers"],
                         tree_position=ck["args"].get("tree_position", False))
            m.load_state_dict(ck["model"])
            models.append(m.eval().to(self._device))
        policy = CanonicalOutput(json.loads((GS_DIR / "component_output_policy.json").read_text(encoding="utf-8")))
        self._gs = {"models": models, "policy": policy}

    def warmup(self) -> None:
        t0 = time.time()
        try:
            self.load()
            print(f"[models] ready on {self._device} in {time.time() - t0:.1f}s "
                  f"(cached {len(self._cache)})", flush=True)
            if self._load_errors:
                print(f"[models] errors: {self._load_errors}", flush=True)
        except Exception as e:  # pragma: no cover
            print(f"[models] warmup failed: {e}", flush=True)

    # ---------------------------------------------------------------- inference
    def predict(self, rows: list[dict], glyph_store, limit: int = 120) -> dict:
        rows = [r for r in rows if r.get("ziid")][:limit]
        if not rows:
            return {"ok": True, "predictions": {}, "errors": {}}
        self.load()
        out: dict[str, dict] = {}
        for r in rows:
            hit = self._cache.get(r["ziid"])
            if hit:
                out[r["ziid"]] = {"ours": hit.get("ours") or [], "gs": hit.get("gs") or []}
        todo = [r for r in rows if r["ziid"] not in out]
        if not todo:
            return {"ok": True, "predictions": out, "errors": {}, "cached": True}

        images = []
        kept = []
        for r in todo:
            im = glyph_store.model_image(r)
            if im is None:
                continue
            images.append(im)
            kept.append(r)
        if not images:
            return {"ok": True, "predictions": out, "errors": {"glyph": "没有切到字形"}}

        errors: dict[str, str] = {}
        ours: dict[str, list[str]] = {}
        gs: dict[str, list[str]] = {}
        with self._run_lock:
            if self._ours is not None:
                try:
                    ours = self._run_ours(images, kept)
                except Exception as e:  # pragma: no cover
                    errors["ours"] = f"{type(e).__name__}: {e}"
            if self._gs is not None:
                try:
                    gs = self._run_gs(images, kept)
                except Exception as e:  # pragma: no cover
                    errors["gs"] = f"{type(e).__name__}: {e}"

        for r in kept:
            z = r["ziid"]
            row = {"ziid": z, "ours": ours.get(z, []), "gs": gs.get(z, [])}
            out[z] = {"ours": row["ours"], "gs": row["gs"]}
            self._put_cache(row)
        return {"ok": True, "predictions": out, "errors": errors}

    def _run_ours(self, images: list, rows: list[dict]) -> dict[str, list[str]]:
        import torch
        from tools.eval_vs import predict

        m = self._ours
        # model_image() already returns an ink-on-white glyph at the crop's
        # native scale.  Do NOT crop/centre it again: the double tight crop
        # zoomed ZI0C2C enough to make the model emit ⿺⿷匚虒虒.
        imgs = images
        with torch.inference_mode():
            preds = predict(
                m["model"], m["tok"], m["gram"], imgs, m["size"],
                m["max_seq_len"], beam=6, batch=8, device=self._device,
                mem_pool=m["mem_pool"], use_bbox=m["bbox"],
            )
        return {r["ziid"]: dedupe(p) for r, p in zip(rows, preds)}

    def _run_gs(self, images: list, rows: list[dict]) -> dict[str, list[str]]:
        import numpy as np
        import torch
        from beam_batch import beam_batch
        from render_utils import normalize_image, BadGlyph

        gs = self._gs
        tensors = []
        for im in images:
            try:
                x = np.asarray(normalize_image(im.convert("L")), dtype=np.float32) / 127.5 - 1.0
            except BadGlyph:
                x = np.full((128, 128), -1.0, dtype=np.float32)
            tensors.append(torch.from_numpy(np.repeat(x[None], 3, axis=0)))
        result: dict[str, list[str]] = {}
        batch = 8
        with torch.inference_mode():
            for s in range(0, len(images), batch):
                chunk = torch.stack(tensors[s:s + batch]).to(self._device)
                beams = beam_batch(gs["models"], chunk, 6)
                for r, raw in zip(rows[s:s + batch], beams):
                    cands = gs["policy"].apply(raw, merge=True)
                    result[r["ziid"]] = dedupe([c["ids"] for c in cands])
        return result

    # ---------------------------------------------------------------- cache
    def _put_cache(self, row: dict) -> None:
        z = row["ziid"]
        with self._cache_lock:
            self._cache[z] = row
            DATA.mkdir(parents=True, exist_ok=True)
            with PRED.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
