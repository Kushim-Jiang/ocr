"""Local browser demo for handwriting -> IDS.

Run:
    .venv\\Scripts\\python.exe tools\\handwrite_demo.py

Then open http://127.0.0.1:8899
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
import traceback
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HOST = "127.0.0.1"
PORT = 8899
VOCAB = ROOT / "temp" / "gen" / "full2_vocab.txt"
YEDICT_LABELS = ROOT.parent / "ocr_full" / "yedict_all" / "labels_v2.jsonl"
# The workspace in this repo is D:\Github\ocr, while the dataset lives at
# D:\ocr_full\yedict_all; support both layouts.
if not YEDICT_LABELS.exists():
    YEDICT_LABELS = Path(r"D:\ocr_full\yedict_all\labels_v2.jsonl")

MODELS = {
    "mixed": {
        "label": "v1.1-1223 · 综合",
        "path": ROOT / "checkpoints" / "soup_e2_v6_10_last.pt",
        "note": "90% hand-joint + 10% clean v6（推荐）",
    },
    "hand": {
        "label": "v1.1-1223-hand · 手写专家",
        "path": ROOT / "checkpoints" / "joint_all3_e2_last.pt",
        "note": "纯手写联合模型，手写更激进",
    },
    "v6": {
        "label": "v1.1-1222 · clean v6",
        "path": ROOT / "checkpoints" / "full2_hz_bal50_pseudoA16_B32_v6_last.pt",
        "note": "印刷/书影通用，手写不是强项",
    },
}


class Runtime:
    def __init__(self) -> None:
        self.model_cache: dict[str, tuple] = {}
        self.raw_to_chars: dict[str, list[str]] = defaultdict(list)
        self.struct_to_chars: dict = defaultdict(list)
        self.reverse_ready = False

    def build_reverse(self) -> None:
        if self.reverse_ready:
            return
        from tools.structure import Normalizer, strip_context

        norm = Normalizer({}, ignore_suffix=True)
        seen = set()
        if YEDICT_LABELS.exists():
            with YEDICT_LABELS.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    ch = r.get("composed")
                    ids = r.get("ids")
                    if not ch or len(ch) != 1 or not ids:
                        continue
                    if ch in seen:
                        continue
                    seen.add(ch)
                    ids = strip_context(ids)
                    self.raw_to_chars[ids].append(ch)
                    forms = norm.forms(ids)
                    if forms:
                        for form in forms:
                            self.struct_to_chars[form].append(ch)
        self.reverse_ready = True
        print(f"reverse dictionary: {len(seen)} characters, {len(self.raw_to_chars)} raw IDS", flush=True)

    def get_model(self, key: str):
        if key in self.model_cache:
            return self.model_cache[key]
        import torch
        from model.model import IDSOCRModel, load_generator_state, model_kwargs_from_checkpoint
        from model.tokenizer import IDSTokenizer
        from tools.grammar_decode import IdsGrammar

        meta = MODELS[key]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = IDSTokenizer.load_vocab(VOCAB)
        ck = torch.load(meta["path"], map_location=device, weights_only=False)
        a = ck.get("args") or {}
        model = IDSOCRModel(
            vocab_size=tok.vocab_size,
            bos_id=tok.bos_id,
            eos_id=tok.eos_id,
            pad_id=tok.pad_id,
            **model_kwargs_from_checkpoint(ck),
        ).to(device).eval()
        load_generator_state(model, ck["model_state_dict"])
        model.uses_bbox = bool(a.get("bbox", False))
        model.decoder.bbox_mode = a.get("bbox_mode", "embed")
        gram = IdsGrammar(tok._id_to_token, tok.eos_id)
        self.model_cache[key] = (model, tok, gram, a, device)
        print(f"loaded {key}: {meta['label']} on {device}", flush=True)
        return self.model_cache[key]

    def predict(self, image: Image.Image, keys: list[str]) -> list[dict]:
        from tools.eval_vs import predict

        self.build_reverse()
        out = []
        for key in keys:
            model, tok, gram, a, device = self.get_model(key)
            size = int(a.get("image_size", 224) or 224)
            preds = predict(
                model,
                tok,
                gram,
                [image],
                size,
                int(a.get("max_seq_len", 96) or 96),
                5,
                1,
                device,
                int(a.get("mem_pool", 1) or 1),
                use_bbox=bool(a.get("bbox", False)),
            )
            candidates = list(preds[0]) if preds else []
            rendered = []
            for ids in candidates[:5]:
                matches = self.lookup(ids)
                rendered.append({"ids": ids, "chars": matches[:12]})
            out.append(
                {
                    "key": key,
                    "label": MODELS[key]["label"],
                    "note": MODELS[key]["note"],
                    "top": rendered[0]["ids"] if rendered else "",
                    "top_chars": rendered[0]["chars"] if rendered else [],
                    "candidates": rendered,
                }
            )
        return out

    def lookup(self, ids: str) -> list[str]:
        from tools.structure import Normalizer, strip_context

        if not ids:
            return []
        ids = strip_context(ids)
        found: list[str] = []
        for ch in self.raw_to_chars.get(ids, []):
            if ch not in found:
                found.append(ch)
        norm = Normalizer({}, ignore_suffix=True)
        forms = norm.forms(ids)
        if forms:
            for form in forms:
                for ch in self.struct_to_chars.get(form, []):
                    if ch not in found:
                        found.append(ch)
        return found


RUNTIME = Runtime()


def preprocess(data_url: str) -> Image.Image:
    """Turn a white-background canvas into a centered 224x224 glyph image.

    The drawing is expected as black ink on white. We crop the ink, add a small
    margin, then square-pad and resize. This matches the CASIA preprocessing
    used in training (after their white-on-black images were inverted).
    """
    if "," in data_url and data_url.startswith("data:"):
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    im = Image.open(io.BytesIO(raw)).convert("L")
    arr = np.asarray(im)
    mask = arr < 200
    if int(mask.sum()) < 8:
        raise ValueError("画布是空的，请先写一个字")
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop = im.crop((x0, y0, x1 + 1, y1 + 1))
    w, h = crop.size
    side = max(w, h)
    margin = max(8, int(round(side * 0.12)))
    canvas = Image.new("L", (side + 2 * margin, side + 2 * margin), 255)
    canvas.paste(crop, ((canvas.width - w) // 2, (canvas.height - h) // 2))
    return canvas.resize((224, 224), Image.LANCZOS)


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>IDS-OCR · 生僻字手写试写</title>
<style>
  :root { --bg:#0b0f14; --panel:#121821; --edge:#243140; --text:#dbe4ee; --muted:#8fa0b3; --accent:#58a6ff; --green:#54d38a; }
  * { box-sizing:border-box; }
  body { margin:0; background:linear-gradient(160deg,#071018,#0e1620 55%,#0a1118); color:var(--text);
         font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif; min-height:100vh; }
  .wrap { max-width:1120px; margin:0 auto; padding:28px 20px 44px; }
  h1 { font-size:25px; margin:0 0 6px; letter-spacing:.2px; }
  .sub { color:var(--muted); font-size:13px; line-height:1.6; }
  .grid { display:grid; grid-template-columns:minmax(320px,1.05fr) minmax(320px,.95fr); gap:16px; margin-top:18px; }
  @media (max-width:820px){ .grid{grid-template-columns:1fr;} }
  .card { background:rgba(18,24,33,.94); border:1px solid var(--edge); border-radius:14px; padding:16px; box-shadow:0 12px 35px rgba(0,0,0,.18); }
  .card h2 { margin:0 0 10px; font-size:13px; color:var(--muted); font-weight:600; letter-spacing:.08em; text-transform:uppercase; }
  .canvas-wrap { background:#fff; border-radius:10px; overflow:hidden; border:1px solid #d5dde7; position:relative; }
  canvas { display:block; width:100%; height:auto; touch-action:none; cursor:crosshair; }
  .tools { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-top:12px; }
  select, button, input[type=range] { font:inherit; }
  select { background:#0b1118; color:var(--text); border:1px solid var(--edge); border-radius:8px; padding:8px 10px; max-width:100%; }
  button { border:1px solid var(--edge); background:#182231; color:var(--text); padding:9px 14px; border-radius:9px; cursor:pointer; font-size:13px; }
  button:hover { border-color:var(--accent); color:#fff; }
  button.primary { background:#1b4d7a; border-color:#2b6ba4; color:#fff; font-weight:600; }
  button:disabled { opacity:.5; cursor:wait; }
  .hint { color:var(--muted); font-size:12px; line-height:1.6; margin-top:10px; }
  .examples { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
  .ex { border:1px dashed #33465a; border-radius:7px; padding:5px 9px; font-size:19px; line-height:1.2; color:#c8d9ec; cursor:pointer; background:#0f1720; }
  .ex:hover { border-color:var(--accent); }
  .status { margin-top:10px; min-height:19px; color:var(--muted); font-size:12px; }
  .status.err { color:#ff8b8b; }
  .result { display:none; }
  .result.show { display:block; }
  .top-ids { font-size:27px; line-height:1.35; word-break:break-all; margin:4px 0 9px; }
  .chars { display:flex; gap:8px; flex-wrap:wrap; min-height:32px; align-items:center; }
  .char { background:#0c141d; border:1px solid #2e4052; border-radius:8px; padding:5px 9px; font-size:25px; line-height:1.2; }
  .codepoint { color:var(--muted); font-size:11px; margin-left:4px; }
  .meta { color:var(--muted); font-size:12px; line-height:1.6; margin-top:8px; }
  .cand { border-top:1px solid #243140; padding:9px 0; display:grid; grid-template-columns:30px 1fr; gap:9px; }
  .cand .idx { color:var(--muted); font-size:12px; padding-top:5px; }
  .cand .ids { word-break:break-all; line-height:1.5; font-size:16px; }
  .cand .matches { margin-top:6px; min-height:22px; }
  .cand .matches .char { font-size:20px; padding:2px 7px; margin-right:5px; display:inline-block; }
  .compare { display:grid; gap:14px; }
  .model-result { background:#0f1720; border:1px solid #253445; border-radius:11px; padding:13px; }
  .model-result.selected { border-color:#2c6ea8; }
  .model-title { font-weight:700; color:#dbe9f7; margin-bottom:3px; }
  .model-note { color:var(--muted); font-size:11px; margin-bottom:8px; }
  .notice { background:#151d27; border:1px solid #2c3c4f; border-radius:10px; padding:10px 12px; color:#b5c4d4; font-size:12px; line-height:1.6; margin-top:14px; }
  .kbd { color:#9fc3e8; }
</style>
</head>
<body>
<div class="wrap">
  <h1>IDS-OCR · 生僻字手写试写</h1>
  <div class="sub">在画布上写 <b>一个</b> 汉字，模型会输出这个字的 IDS 结构式，并尝试在 yedict 中反查对应字符。生僻字手写本身就是当前模型的弱项，这里用于观察它到底能读出多少结构。</div>

  <div class="grid">
    <div class="card">
      <h2>写一个字</h2>
      <div class="canvas-wrap"><canvas id="pad" width="512" height="512"></canvas></div>
      <div class="tools">
        <select id="model">
          <option value="mixed">v1.1-1223 · 综合（推荐）</option>
          <option value="hand">v1.1-1223-hand · 手写专家</option>
          <option value="v6">v1.1-1222 · clean v6</option>
        </select>
        <button id="run" class="primary">识别</button>
        <button id="compare">对比三个模型</button>
        <button id="clear">清空</button>
        <label class="hint" style="margin:0;display:flex;gap:5px;align-items:center;">笔画粗细
          <input id="brush" type="range" min="6" max="24" value="14" style="width:92px">
        </label>
      </div>
      <div class="hint">用鼠标/触控板写。尽量写在画布中央、占满画布三分之一以上；不要写多个字。</div>
      <div class="examples">
        <span class="ex" data-char="龘">龘</span>
        <span class="ex" data-char="齉">齉</span>
        <span class="ex" data-char="䶮">䶮</span>
        <span class="ex" data-char="𠮷">𠮷</span>
        <span class="ex" data-char="爨">爨</span>
        <span class="ex" data-char="灪">灪</span>
      </div>
      <div id="status" class="status"></div>
    </div>

    <div class="card">
      <h2>识别结果</h2>
      <div id="empty" class="meta">还没有识别。写一个字后点击“识别”。</div>
      <div id="result" class="result">
        <div class="meta" id="result-model"></div>
        <div class="top-ids" id="top-ids"></div>
        <div class="chars" id="top-chars"></div>
        <div class="meta" id="top-note"></div>
        <div id="cands"></div>
      </div>
    </div>
  </div>

  <div id="compare-wrap" class="card" style="margin-top:16px;display:none;">
    <h2>三个模型的对比</h2>
    <div id="compare-results" class="compare"></div>
  </div>

  <div class="notice">
    <b>怎么读：</b>IDS 里的 <span class="kbd">⿰ ⿱ ⿲ ⿳ ⿴ ⿵ ⿶ ⿷ ⿸ ⿹ ⿺ ⿻</span> 是结构操作符，<span class="kbd">#(...)</span> 是笔画程序，<span class="kbd">*</span> 是笔画边界。
    “字符候选”只在 yedict 中查到结构匹配时出现；查不到时仍然会显示模型的完整 IDS。手写模型训练在 CASIA 常用字上，生僻手写属于弱监督/零样本场景。
  </div>
</div>

<script>
(function(){
  const canvas=document.getElementById('pad'), ctx=canvas.getContext('2d');
  function clearPad(){ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.lineCap='round';ctx.lineJoin='round';}
  clearPad();
  let drawing=false, last=null;
  function pos(e){const r=canvas.getBoundingClientRect();return {x:(e.clientX-r.left)*canvas.width/r.width,y:(e.clientY-r.top)*canvas.height/r.height};}
  function start(e){drawing=true;last=pos(e);ctx.beginPath();ctx.moveTo(last.x,last.y);ctx.strokeStyle='#111';ctx.lineWidth=Number(document.getElementById('brush').value);ctx.lineCap='round';ctx.lineJoin='round';e.preventDefault();}
  function move(e){if(!drawing)return;const p=pos(e);ctx.lineTo(p.x,p.y);ctx.stroke();last=p;e.preventDefault();}
  function end(e){if(!drawing)return;drawing=false;ctx.closePath();e.preventDefault();}
  canvas.addEventListener('pointerdown',start);canvas.addEventListener('pointermove',move);window.addEventListener('pointerup',end);canvas.addEventListener('pointercancel',end);
  document.getElementById('clear').onclick=()=>{clearPad();document.getElementById('status').textContent='';document.getElementById('empty').style.display='block';document.getElementById('result').classList.remove('show');document.getElementById('compare-wrap').style.display='none';};
  document.querySelectorAll('.ex').forEach(el=>el.onclick=()=>{document.getElementById('status').className='status';document.getElementById('status').textContent='示例字：'+el.dataset.char+'（请自己写到画布上试试）';});

  function setStatus(t,err){const s=document.getElementById('status');s.textContent=t;s.className='status'+(err?' err':'');}
  function charChip(c){const cp=c.codePointAt(0).toString(16).toUpperCase().padStart(4,'0');return '<span class="char">'+c+'<span class="codepoint">U+'+cp+'</span></span>';}
  function charsHtml(cs){return (cs&&cs.length)?cs.map(charChip).join(''):'<span class="meta">yedict 未找到直接字符候选</span>';}
  function renderOne(r){
    document.getElementById('result-model').textContent=r.label+' · '+r.note;
    document.getElementById('top-ids').textContent=r.top||'（无输出）';
    document.getElementById('top-chars').innerHTML=charsHtml(r.top_chars);
    document.getElementById('top-note').textContent='字符候选来自 yedict 结构反查；若没有候选，IDS 仍是模型的真实输出。';
    const box=document.getElementById('cands');box.innerHTML='';
    r.candidates.forEach((cand,i)=>{
      const d=document.createElement('div');d.className='cand';
      d.innerHTML='<div class="idx">'+(i===0?'TOP':'#'+(i+1))+'</div><div><div class="ids">'+cand.ids+'</div><div class="matches">'+charsHtml(cand.chars)+'</div></div>';
      box.appendChild(d);
    });
    document.getElementById('empty').style.display='none';
    document.getElementById('result').classList.add('show');
  }
  async function call(modelKey, compare){
    const data=canvas.toDataURL('image/png');
    const res=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:data,model:modelKey,compare:!!compare})});
    const j=await res.json();
    if(!res.ok||!j.ok) throw new Error(j.error||'识别失败');
    return j.results||[];
  }
  document.getElementById('run').onclick=async()=>{
    const btn=document.getElementById('run');btn.disabled=true;setStatus('正在识别…');
    try{
      const results=await call(document.getElementById('model').value,false);
      renderOne(results[0]);document.getElementById('compare-wrap').style.display='none';setStatus('完成');
    }catch(e){setStatus(String(e.message||e),true);}finally{btn.disabled=false;}
  };
  document.getElementById('compare').onclick=async()=>{
    const btn=document.getElementById('compare');btn.disabled=true;document.getElementById('run').disabled=true;setStatus('正在用三个模型识别…');
    try{
      const results=await call('mixed',true);
      const wrap=document.getElementById('compare-results');wrap.innerHTML='';
      results.forEach(r=>{
        const div=document.createElement('div');div.className='model-result'+(r.key==='mixed'?' selected':'');
        div.innerHTML='<div class="model-title">'+r.label+'</div><div class="model-note">'+r.note+'</div><div class="top-ids" style="font-size:22px">'+(r.top||'（无输出）')+'</div><div class="chars">'+charsHtml(r.top_chars)+'</div>';
        wrap.appendChild(div);
      });
      document.getElementById('compare-wrap').style.display='block';
      document.getElementById('empty').style.display='none';
      document.getElementById('result').classList.remove('show');
      setStatus('对比完成');
    }catch(e){setStatus(String(e.message||e),true);}finally{btn.disabled=false;document.getElementById('run').disabled=false;}
  };
})();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "IDSOCRHandwriteDemo/1.0"

    def _send(self, code: int, payload: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if self.path == "/api/health":
            data = {
                "ok": True,
                "models": {k: {"label": v["label"], "loaded": k in RUNTIME.model_cache} for k, v in MODELS.items()},
            }
            self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/predict":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0 or n > 4_000_000:
                raise ValueError("请求太大或为空")
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            image = preprocess(req.get("image", ""))
            model_key = req.get("model", "mixed")
            compare = bool(req.get("compare", False))
            if model_key not in MODELS:
                raise ValueError("未知模型")
            keys = list(MODELS.keys()) if compare else [model_key]
            t0 = time.time()
            results = RUNTIME.predict(image, keys)
            payload = {"ok": True, "results": results, "elapsed": round(time.time() - t0, 2)}
            self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            payload = {"ok": False, "error": str(e)}
            self._send(400, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:
        # Keep the terminal readable; print only request line and status.
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))


def main() -> None:
    if not VOCAB.exists():
        raise SystemExit(f"missing vocab: {VOCAB}")
    srv = HTTPServer((HOST, PORT), Handler)
    print(f"IDS-OCR handwriting demo: http://{HOST}:{PORT}", flush=True)
    print("models:", ", ".join(f"{k}={v['label']}" for k, v in MODELS.items()), flush=True)
    # Load the reverse yedict dictionary and the default model up front so the
    # first browser click is not a long wait.
    RUNTIME.build_reverse()
    try:
        RUNTIME.get_model("mixed")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
