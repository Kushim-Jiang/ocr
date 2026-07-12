"""
Training dashboard — real-time loss curves + sample images in your browser.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
import webbrowser
import threading

HOST = "localhost"
PORT = 8808
LOG_FILE = Path("training_log.jsonl")

# Data directories to scan for sample images
_DATA_ROOTS = ["data_codecharts", "data_fonts"]


# ── HTML dashboard ────────────────────────────────────────────────────

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>IDS OCR 训练面板</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #0d1117; color: #c9d1d9; padding: 24px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; max-width: 1200px; margin: 0 auto; }
.card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; }
.card h2 { font-size: 14px; color: #8b949e; margin-bottom: 12px; text-transform: uppercase; letter-spacing: 0.5px; }
.stats { display: flex; gap: 16px; flex-wrap: wrap; }
.stat { background: #0d1117; border-radius: 6px; padding: 12px 16px; min-width: 100px; }
.stat .label { font-size: 11px; color: #8b949e; }
.stat .value { font-size: 22px; font-weight: 600; color: #58a6ff; margin-top: 2px; }
.stat .value.green { color: #3fb950; }
.stat .value.orange { color: #d29922; }
.chart-box { height:220px; position:relative; }
.chart-box svg { width:100%; height:100%; display:block; }
.full { grid-column: 1 / -1; }
.samples { display: grid; grid-template-columns: repeat(auto-fill, minmax(100px, 1fr)); gap: 12px; }
.sample { text-align: center; }
.sample img { width: 80px; height: 80px; border-radius: 4px; border: 1px solid #30363d; background: #fff; }
.sample .slabel { font-size: 10px; color: #8b949e; margin-top: 4px; word-break: break-all; max-height: 32px; overflow: hidden; }
#status { text-align: center; color: #8b949e; font-size: 13px; margin-top: 12px; }
</style>
</head>
<body>
<div class="grid">
  <div class="card full">
    <h2>训练状态</h2>
    <div class="stats" id="stats">
      <div class="stat"><div class="label">Epoch</div><div class="value" id="epoch">—</div></div>
      <div class="stat"><div class="label">进度</div><div class="value" id="progress">—</div></div>
      <div class="stat"><div class="label">当前 Loss</div><div class="value" id="curLoss">—</div></div>
      <div class="stat"><div class="label">最佳 Val Loss</div><div class="value green" id="bestLoss">—</div></div>
      <div class="stat"><div class="label">Learning Rate</div><div class="value orange" id="lr">—</div></div>
      <div class="stat"><div class="label">数据量</div><div class="value" id="dataCount">—</div></div>
    </div>
  </div>
  <div class="card"><h2>Train Loss</h2><div class="chart-box" id="chartTrain"><svg viewBox="0 0 600 220"></svg></div></div>
  <div class="card"><h2>Val Loss</h2><div class="chart-box" id="chartVal"><svg viewBox="0 0 600 220"></svg></div></div>
  <div class="card">
    <h2>相似度 (Val)</h2>
    <div class="chart-box" id="chartSim"><svg viewBox="0 0 600 220"></svg></div>
  </div>
  <div class="card full">
    <h2>验证集预测</h2>
    <div class="samples" id="samples"></div>
  </div>
</div>
<div id="status">📂 training_log.jsonl</div>
<script>
var COLORS = {train:'#58a6ff',val:'#3fb950',sim:'#d29922'};
var PAD = {t:20,r:20,b:30,l:50};
var W=600,H=220, PW=W-PAD.l-PAD.r, PH=H-PAD.t-PAD.b;

function drawChart(id, data, color) {
  var svg = document.getElementById(id).querySelector('svg');
  if (data.length < 2) { svg.innerHTML = '<text x="20" y="110" fill="#555" font-size="14">等待数据...</text>'; return; }
  var xMin=data[0].x, xMax=data[data.length-1].x||xMin+1;
  var yVals=data.map(function(d){return d.y;});
  var yMin=Math.min.apply(null,yVals), yMax=Math.max.apply(null,yVals);
  var yRng=yMax-yMin||1;
  var pts=data.map(function(d){
    var px = PAD.l + (d.x-xMin)/(xMax-xMin)*PW;
    var py = PAD.t + (yMax-d.y)/yRng*PH;
    return px+','+py;
  }).join(' ');
  var lastPx=pts.split(' ').pop().split(',')[0];
  var lastPy=pts.split(' ').pop().split(',')[1];
  var fillPts=pts+' '+(PAD.l+PW)+','+(PAD.t+PH)+' '+PAD.l+','+(PAD.t+PH);
  svg.innerHTML =
    '<text x="'+(PAD.l-8)+'" y="'+(PAD.t+12)+'" fill="#8b949e" font-size="11" text-anchor="end">'+yMax.toFixed(4)+'</text>'+
    '<text x="'+(PAD.l-8)+'" y="'+(PAD.t+PH)+'" fill="#8b949e" font-size="11" text-anchor="end">'+yMin.toFixed(4)+'</text>'+
    '<polygon points="'+fillPts+'" fill="'+color+'22"/>'+
    '<polyline points="'+pts+'" fill="none" stroke="'+color+'" stroke-width="1.5"/>'+
    '<circle cx="'+lastPx+'" cy="'+lastPy+'" r="3" fill="'+color+'"/>';
}

function refresh(){
  fetch('/data').then(function(r){return r.json();}).then(function(d){
    if(!d.entries||!d.entries.length) return;
    var last=d.entries[d.entries.length-1];
    document.getElementById('epoch').textContent=last.epoch||'—';
    document.getElementById('curLoss').textContent=last.loss?last.loss.toFixed(4):'—';
    document.getElementById('lr').textContent=last.lr?last.lr.toExponential(2):'—';
    document.getElementById('bestLoss').textContent=d.best_val_loss?d.best_val_loss.toFixed(4):'—';
    document.getElementById('progress').textContent=d.progress||'—';
    document.getElementById('dataCount').textContent=d.dataset_size||'—';
    drawChart('chartTrain', d.entries.filter(function(e){return e.loss!=null;}).map(function(e){return{x:e.step,y:e.loss};}), COLORS.train);
    drawChart('chartVal', d.entries.filter(function(e){return e.val_loss!=null;}).map(function(e){return{x:e.step,y:e.val_loss};}), COLORS.val);
    drawChart('chartSim', d.entries.filter(function(e){return e.avg_sim!=null;}).map(function(e){return{x:e.step,y:e.avg_sim};}), COLORS.sim);
    // Predictions table
    if (d.predictions && d.predictions.length) {
      var h = '<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:12px">'
            + '<tr style="color:#8b949e"><th style="padding:4px 8px;text-align:left">图片</th>'
            + '<th style="padding:4px 8px;text-align:left">预测 IDS</th>'
            + '<th style="padding:4px 8px;text-align:left">正确 IDS</th>'
            + '<th style="padding:4px 8px;text-align:left">相似度</th></tr>';
      for (var i = 0; i < d.predictions.length; i++) {
        var p = d.predictions[i];
        var simPct = (p.sim * 100).toFixed(1);
        var color = p.sim > 0.8 ? '#3fb950' : (p.sim > 0.4 ? '#d29922' : '#f85149');
        h += '<tr style="border-top:1px solid #21262d">'
           + '<td style="padding:4px 8px"><img src="/img/' + p.file + '" style="width:48px;height:48px;border-radius:4px;background:#fff;display:block"></td>'
           + '<td style="padding:4px 8px;font-family:monospace;max-width:300px;word-break:break-all">' + (p.pred || '—') + '</td>'
           + '<td style="padding:4px 8px;font-family:monospace;max-width:300px;word-break:break-all">' + (p.target || '—') + '</td>'
           + '<td style="padding:4px 8px;color:' + color + ';font-weight:600">' + simPct + '%</td></tr>';
      }
      h += '</table></div>';
      document.getElementById('samples').innerHTML = h;
    }
    document.getElementById('status').textContent='\uD83D\uDFE2 '+d.entries.length+'条记录';
  }).catch(function(e){document.getElementById('status').textContent='\u23F3 '+e.message;});
}
setInterval(refresh,3000);
refresh();
</script>
</body>
</html>"""


# ── HTTP server ───────────────────────────────────────────────────────


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode("utf-8"))
        elif self.path == "/data":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            data = _load_log()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/img/"):
            img_rel = self.path[5:]
            for root in _DATA_ROOTS:
                fp = Path(root) / "images" / img_rel
                if fp.exists():
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.end_headers()
                    self.wfile.write(fp.read_bytes())
                    return
            self.send_response(404)
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):  # suppress logs
        pass


def _load_log() -> dict:
    """Read the training log and return structured data."""
    entries = []
    best_val = None
    max_epoch = 0
    latest_predictions = None
    if LOG_FILE.exists():
        for line in LOG_FILE.read_text(encoding="utf-8").strip().splitlines():
            if line:
                try:
                    e = json.loads(line)
                    entries.append(e)
                    if e.get("epoch"):
                        max_epoch = max(max_epoch, e["epoch"])
                    if e.get("val_loss") is not None:
                        if best_val is None or e["val_loss"] < best_val:
                            best_val = e["val_loss"]
                    if "predictions" in e:
                        latest_predictions = e["predictions"]
                except json.JSONDecodeError:
                    pass
    # Count dataset size from available label files
    total = 0
    for root in _DATA_ROOTS:
        fp = Path(root) / "labels.jsonl"
        if fp.exists():
            total += sum(1 for _ in fp.read_text(encoding="utf-8").strip().splitlines() if _)
    result: dict = {
        "entries": entries,
        "best_val_loss": best_val,
        "progress": f"{max_epoch}/{max(max_epoch * 2, 100)}" if max_epoch else "—",
        "dataset_size": str(total),
    }
    if latest_predictions:
        result["predictions"] = latest_predictions
    return result


# ── Logger writer (imported by train.py) ──────────────────────────────


class TrainingLogger:
    """Write training metrics to the shared JSONL log file."""

    def __init__(self, path: str | Path = "training_log.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, **kwargs):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(kwargs, ensure_ascii=False) + "\n")


# ── Main ──────────────────────────────────────────────────────────────


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Launch training dashboard")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser")
    args = parser.parse_args()

    server = HTTPServer((HOST, args.port), Handler)
    url = f"http://{HOST}:{args.port}"

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    print(f"📊 Dashboard: {url}")
    print(f"   Reading: {LOG_FILE}")
    print("   Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
