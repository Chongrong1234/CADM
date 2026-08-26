#!/usr/bin/env python3
"""Tiny GPU watch server: serves a browser page with live GPU memory/usage.

Zero dependencies (stdlib only). Data comes from `nvidia-smi`.
Usage: python3 gpu_watch_server.py --port 6006 --interval 2
"""

import argparse
import json
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GPU_FIELDS = [
    "index", "uuid", "name", "temperature.gpu", "utilization.gpu",
    "utilization.memory", "memory.used", "memory.total", "power.draw",
    "power.limit",
]
PROC_FIELDS = ["gpu_uuid", "pid", "process_name", "used_memory"]


def query_nvidia_smi(fields):
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    rows = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(fields):
            rows.append(dict(zip(fields, parts)))
    return rows


def query_processes():
    cmd = [
        "nvidia-smi",
        f"--query-compute-apps={','.join(PROC_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    procs = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(PROC_FIELDS):
            procs.append(dict(zip(PROC_FIELDS, parts)))
    return procs


class Sampler(threading.Thread):
    def __init__(self, interval, history_len):
        super().__init__(daemon=True)
        self.interval = interval
        self.history = deque(maxlen=history_len)
        self.latest = None
        self.lock = threading.Lock()

    def run(self):
        while True:
            try:
                gpus = query_nvidia_smi(GPU_FIELDS)
                procs = query_processes()
                uuid_to_index = {g["uuid"]: g["index"] for g in gpus}
                for p in procs:
                    p["gpu_index"] = uuid_to_index.get(p["gpu_uuid"], "?")
                snap = {
                    "ts": time.time(),
                    "gpus": [
                        {
                            "index": int(g["index"]),
                            "name": g["name"],
                            "temp": float(g["temperature.gpu"]),
                            "util": float(g["utilization.gpu"]),
                            "mem_util": float(g["utilization.memory"]),
                            "mem_used": float(g["memory.used"]),
                            "mem_total": float(g["memory.total"]),
                            "power": float(g["power.draw"]),
                            "power_limit": float(g["power.limit"]),
                        }
                        for g in gpus
                    ],
                    "processes": procs,
                }
                with self.lock:
                    self.latest = snap
                    self.history.append(
                        {
                            "ts": snap["ts"],
                            "mem": [g["mem_used"] for g in snap["gpus"]],
                            "util": [g["util"] for g in snap["gpus"]],
                        }
                    )
            except Exception as exc:  # keep serving even if nvidia-smi hiccups
                with self.lock:
                    self.latest = {"ts": time.time(), "error": str(exc)}
            time.sleep(self.interval)

    def payload(self):
        with self.lock:
            return json.dumps(
                {"latest": self.latest, "history": list(self.history)}
            ).encode()


PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>GPU Watch</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { background:#111; color:#ddd; font-family:system-ui,monospace; margin:0; padding:16px; }
  h1 { font-size:18px; margin:0 0 12px; }
  .grid { display:flex; flex-wrap:wrap; gap:12px; }
  .card { background:#1c1c1c; border:1px solid #333; border-radius:8px; padding:12px 16px; min-width:320px; flex:1; }
  .card h2 { font-size:14px; margin:0 0 8px; color:#8fd; }
  .bar { background:#333; border-radius:4px; height:18px; overflow:hidden; margin:6px 0 2px; }
  .bar > div { height:100%; transition:width .5s; }
  .memfill { background:linear-gradient(90deg,#2e7,#fd4); }
  .small { font-size:12px; color:#999; }
  canvas { width:100%; height:220px; background:#1c1c1c; border:1px solid #333; border-radius:8px; margin-top:14px; }
  table { border-collapse:collapse; width:100%; margin-top:14px; font-size:12px; }
  th, td { text-align:left; padding:4px 8px; border-bottom:1px solid #333; }
  th { color:#8fd; }
</style>
</head>
<body>
<h1>GPU Watch <span class="small" id="updated"></span></h1>
<div class="grid" id="cards"></div>
<canvas id="chart"></canvas>
<h2 style="font-size:14px;margin-top:16px">进程</h2>
<table id="procs"><thead><tr><th>GPU</th><th>PID</th><th>进程</th><th>显存 (MiB)</th></tr></thead><tbody></tbody></table>
<script>
const COLORS = ['#4af','#f4a','#4fa','#fa4','#a4f','#ff4','#4ff','#f44'];
let maxMem = [24564, 24564];
function fmt(n){ return n.toLocaleString(); }
function drawChart(hist){
  const cv = document.getElementById('chart');
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth * dpr, h = cv.clientHeight * dpr;
  if (cv.width !== w) { cv.width = w; cv.height = h; }
  const ctx = cv.getContext('2d');
  ctx.clearRect(0,0,w,h);
  if (!hist || hist.length < 2) return;
  const nGpu = hist[0].mem.length;
  const yMax = Math.max(...maxMem.slice(0,nGpu)) * 1.05;
  const x0 = 46, x1 = w-8, y0 = 8, y1 = h-24;
  ctx.strokeStyle = '#333'; ctx.fillStyle = '#666';
  ctx.font = `${11*dpr}px monospace`; ctx.textAlign = 'right';
  for (let i=0;i<=4;i++){
    const y = y1 - (y1-y0)*i/4;
    ctx.beginPath(); ctx.moveTo(x0,y); ctx.lineTo(x1,y); ctx.stroke();
    ctx.fillText(fmt(Math.round(yMax*i/4)), x0-6, y+4*dpr);
  }
  const span = hist[hist.length-1].ts - hist[0].ts || 1;
  for (let g=0; g<nGpu; g++){
    ctx.strokeStyle = COLORS[g % COLORS.length]; ctx.lineWidth = 1.5*dpr;
    ctx.beginPath();
    hist.forEach((s,i)=>{
      const x = x0 + (x1-x0)*(s.ts-hist[0].ts)/span;
      const y = y1 - (y1-y0)*Math.min(s.mem[g]/yMax,1);
      i===0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
    });
    ctx.stroke();
  }
  ctx.textAlign = 'left'; ctx.fillStyle = '#888';
  const spanMin = span/60;
  ctx.fillText(`显存 MiB · 最近 ${spanMin<1?Math.round(span)+'s':spanMin.toFixed(1)+'min'}（每 2s 采样）`, x0, h-6*dpr);
}
async function tick(){
  try {
    const r = await fetch('/api/stats');
    const d = await r.json();
    const L = d.latest;
    if (!L || L.error) return;
    const cards = document.getElementById('cards');
    cards.innerHTML = '';
    maxMem = L.gpus.map(g=>g.mem_total);
    L.gpus.forEach(g=>{
      const pct = (100*g.mem_used/g.mem_total).toFixed(1);
      const div = document.createElement('div');
      div.className = 'card';
      div.innerHTML = `<h2>GPU ${g.index} · ${g.name}</h2>
        <div class="bar"><div class="memfill" style="width:${pct}%"></div></div>
        <div>${fmt(g.mem_used)} / ${fmt(g.mem_total)} MiB (${pct}%)</div>
        <div class="small">利用率 ${g.util}% · 显存带宽 ${g.mem_util}% · ${g.temp}°C · ${g.power.toFixed(0)}/${g.power_limit.toFixed(0)} W</div>`;
      cards.appendChild(div);
    });
    const tb = document.querySelector('#procs tbody');
    tb.innerHTML = '';
    (L.processes||[]).forEach(p=>{
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${p.gpu_index}</td><td>${p.pid}</td><td>${p.process_name}</td><td>${p.used_memory}</td>`;
      tb.appendChild(tr);
    });
    if (!(L.processes||[]).length) tb.innerHTML = '<tr><td colspan="4" class="small">（无计算进程）</td></tr>';
    document.getElementById('updated').textContent =
      '更新于 ' + new Date(L.ts*1000).toLocaleTimeString();
    drawChart(d.history);
  } catch(e) {}
}
setInterval(tick, 2000); tick();
window.addEventListener('resize', tick);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--interval", type=float, default=2.0, help="采样间隔秒")
    ap.add_argument("--history-hours", type=float, default=2.0)
    args = ap.parse_args()

    sampler = Sampler(args.interval, int(args.history_hours * 3600 / args.interval))
    sampler.start()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/stats"):
                body = sampler.payload()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
            else:
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"GPU watch on http://0.0.0.0:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
