"""Demo page: state what you want, see the ranked matches and why.

    python3 -m reco.server            # http://127.0.0.1:8000
    PORT=8124 python3 -m reco.server
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from . import catalogue, features, rank
from .towers import TwoTower

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "data", "towers.npz")

EXAMPLES = [
    {"label": "3 beds in New Cairo, 4M, parking, ready",
     "criteria": {"budget": 4000000, "beds": 3, "neighbourhoods": ["New Cairo"],
                  "must_haves": ["parking"], "delivery_max": "ready"}},
    {"label": "villa, 5 beds, garden, Sheikh Zayed, 12M",
     "criteria": {"budget": 12000000, "beds": 5, "type": "villa",
                  "neighbourhoods": ["Sheikh Zayed"], "must_haves": ["garden"]}},
    {"label": "studio under 1.2M",
     "criteria": {"budget": 1200000, "beds": 1, "type": "studio"}},
    {"label": "studio in Zamalek under 300k (nothing fits)",
     "criteria": {"budget": 300000, "type": "studio", "neighbourhoods": ["Zamalek"]}},
]

PAGE = """<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dar Real Estate - ranked matches</title>
<style>
  :root{--ink:#12211f;--muted:#5d6d6a;--line:#e0e8e5;--accent:#0f766e;--soft:#e9fbf6;--warn:#b45309}
  *{box-sizing:border-box}
  body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans Arabic",Arial,sans-serif;
       background:radial-gradient(900px 480px at 12% -10%,#d9f6ee 0,rgba(255,255,255,0) 60%),#f6faf9;color:var(--ink);
       min-height:100vh;display:flex;justify-content:center;padding:36px 18px}
  .wrap{width:100%;max-width:820px}
  h1{font-size:25px;margin:0 0 6px}
  .sub{color:var(--muted);font-size:15px;margin:0 0 20px;line-height:1.55}
  .card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:0 10px 30px rgba(12,32,29,.06)}
  .ask{font-size:15px;color:var(--ink);margin:0 0 14px;padding:10px 12px;background:var(--soft);border-radius:10px}
  .match{border-top:1px solid var(--line);padding:14px 0 6px}
  .match:first-of-type{border-top:0}
  .rank{display:inline-block;min-width:22px;height:22px;line-height:22px;text-align:center;border-radius:6px;
        background:var(--accent);color:#fff;font-size:12px;font-weight:700;margin-right:8px}
  .title{font-weight:650;font-size:16px}
  .meta{color:var(--muted);font-size:13.5px;margin:4px 0 6px}
  .why{margin:0;padding-left:0;list-style:none}
  .why li{font-size:13px;color:#0b4f47;background:var(--soft);display:inline-block;padding:3px 8px;border-radius:99px;margin:0 6px 6px 0}
  .none{color:var(--warn);font-weight:600;margin:0 0 10px}
  .ex{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px}
  .ex button{font:inherit;font-size:12.5px;padding:6px 10px;border-radius:99px;border:1px solid #bdece3;background:#f2fdfa;color:#0b4f47;cursor:pointer}
  .foot{color:var(--muted);font-size:12.5px;margin-top:16px;line-height:1.6}
  .score{float:right;color:var(--muted);font-size:12px}
</style>
</head>
<body>
<div class="wrap">
  <h1>Dar Real Estate &middot; ranked matches</h1>
  <p class="sub">The agency is fictional and every listing is invented. The two-tower model ranks the 240-listing
  catalogue against the criteria, the reasons are read off the fit terms the model scores, and when nothing
  meets the requirements it says so instead of showing a match that is not one.</p>
  <div class="card" id="card"><p class="sub">Loading…</p></div>
  <div class="ex" id="ex"></div>
  <p class="foot">Demo only. No client data, no live inventory, no payment. Prices are demo values.</p>
</div>
<script>
const EXAMPLES = __EXAMPLES__;
const ex = document.getElementById('ex');
EXAMPLES.forEach((e) => {
  const b = document.createElement('button');
  b.textContent = e.label;
  b.onclick = () => show(e);
  ex.appendChild(b);
});
function money(n){ return (n/1e6).toFixed(2) + 'M EGP'; }
function render(data){
  const card = document.getElementById('card');
  let html = `<p class="ask">${data.ask}</p>`;
  if (!data.fits){
    html += `<p class="none">Nothing in the catalogue meets those requirements.</p>`;
    html += `<p class="meta">Closest two, shown so the criteria can be adjusted:</p>`;
  }
  const list = data.fits ? data.results : data.closest;
  list.forEach((r, i) => {
    const L = r.listing;
    html += `<div class="match">
      <div><span class="rank">${i+1}</span><span class="title">${L.name}</span></div>
      <div class="meta">${L.type} &middot; ${L.beds} beds &middot; ${L.size_m2} m2 &middot; ${L.neighbourhood} &middot;
        ${money(L.price_egp)} &middot; ${L.finishing} finish &middot; ${L.delivery}</div>
      <ul class="why">${r.why.map(w => `<li>${w}</li>`).join('')}</ul>
    </div>`;
  });
  card.innerHTML = html;
}
async function show(ex){
  const card = document.getElementById('card');
  card.innerHTML = '<p class="sub">Ranking…</p>';
  const res = await fetch('/api/rank', {method:'POST', headers:{'Content-Type':'application/json'},
                                        body: JSON.stringify({ask: ex.label, criteria: ex.criteria})});
  render(await res.json());
}
show(EXAMPLES[0]);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    model = None
    rows = None

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if urlparse(self.path).path in ("/", "/index.html"):
            self._send(200, PAGE.replace("__EXAMPLES__", json.dumps(EXAMPLES, ensure_ascii=False)),
                       "text/html; charset=utf-8")
            return
        self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if urlparse(self.path).path != "/api/rank":
            self._send(404, json.dumps({"error": "not found"}))
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except (ValueError, UnicodeDecodeError):
            self._send(400, json.dumps({"error": "bad json"}))
            return
        criteria = body.get("criteria") or {}
        out = rank.rank(self.model, self.rows, criteria, k=5)
        out["ask"] = body.get("ask") or json.dumps(criteria)
        self._send(200, json.dumps(out, ensure_ascii=False))

    def log_message(self, *args):
        pass


def serve(port=8000, host="127.0.0.1"):
    Handler.model = TwoTower.load(MODEL)
    Handler.rows = catalogue.listings()
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"ranked matches on http://{host}:{port}")
    httpd.serve_forever()


if __name__ == "__main__":
    import sys
    serve(int(os.environ.get("PORT", 8000)))
