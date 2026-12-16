"""Minimal web UI (standard library only).

    python -m aegis.query.server            # http://127.0.0.1:8000
    GET /ask?q=<question>  -> JSON answer (same schema as the CLI --json)
    GET /                  -> single-page UI
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from .engine import TIER_LABEL, Engine

ROOT = Path(__file__).resolve().parents[3]
ENGINE = None
EXAMPLES = []

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Aegis HCS knowledge query</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--ink:#1d2330;--mut:#5b6474;--line:#e3e6ec;--bg:#f7f8fa;--acc:#2f5d9e;--ok:#1f7a4d;--warn:#a06400;--bad:#a33}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--ink);background:var(--bg)}
header{padding:18px 28px;border-bottom:1px solid var(--line);background:#fff}
h1{font-size:18px;margin:0}header p{margin:4px 0 0;color:var(--mut);font-size:13px}
main{display:grid;grid-template-columns:300px 1fr;gap:0;min-height:calc(100vh - 70px)}
aside{border-right:1px solid var(--line);background:#fff;padding:16px;overflow:auto;max-height:calc(100vh - 70px)}
aside h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut);margin:8px 0}
aside button{display:block;width:100%;text-align:left;border:0;background:none;padding:6px 8px;border-radius:6px;color:var(--ink);font:inherit;font-size:13px;cursor:pointer}
aside button:hover{background:var(--bg)}
section{padding:20px 28px;max-width:980px}
form{display:flex;gap:8px}input{flex:1;padding:10px 12px;border:1px solid var(--line);border-radius:8px;font:inherit}
form button{padding:10px 16px;border:0;border-radius:8px;background:var(--acc);color:#fff;font:inherit;cursor:pointer}
.meta{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0 8px}.pill{font-size:12px;padding:2px 9px;border-radius:99px;background:#eef1f6;color:var(--mut)}
.s-answered{background:#e6f4ec;color:var(--ok)}.s-answered_with_caveats{background:#fff3e0;color:var(--warn)}
.s-not_found,.s-not_determinable,.s-false_premise,.s-out_of_scope,.s-retrieval_only{background:#fbe9e9;color:var(--bad)}
.answer{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px 18px;font-size:16px}
.answer sup{color:var(--acc);font-size:11px;cursor:help}
h3{font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);margin:22px 0 8px}
.ev{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:8px;font-size:13px}
.ev b{color:var(--acc)}.ev .q{margin-top:6px;color:#333;border-left:3px solid var(--line);padding-left:8px}
.ev .tags{color:var(--mut);font-size:12px}.box{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:8px;font-size:13px}
.empty{color:var(--mut)}
</style></head><body>
<header><h1>Aegis Series-7 HCS &mdash; knowledge query</h1>
<p>Answers are built only from extracted claims; every bracketed number points to a verbatim quote with its source location.</p></header>
<main><aside><h2>Evaluation questions</h2><div id="ex"></div></aside>
<section><form id="f"><input id="q" placeholder="Ask about the Aegis HCS documentation..." autofocus><button>Ask</button></form>
<div id="out"><p class="empty">Pick a question on the left or type your own.</p></div></section></main>
<script>
const EX = __EXAMPLES__; const TIER = __TIERS__;
const ex = document.getElementById('ex');
EX.forEach(q => { const b = document.createElement('button'); b.textContent = q; b.onclick = () => ask(q); ex.appendChild(b); });
document.getElementById('f').onsubmit = e => { e.preventDefault(); ask(document.getElementById('q').value); };
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
async function ask(q){
  if(!q.trim()) return; document.getElementById('q').value = q;
  const out = document.getElementById('out'); out.innerHTML = '<p class="empty">Thinking...</p>';
  try{
    const r = await fetch('/ask?q=' + encodeURIComponent(q)); const a = await r.json();
    const quote = {}; a.evidence.forEach(e => quote[e.ref] = e.doc_title + ': ' + e.quote);
    const ans = esc(a.answer).replace(/\\[(\\d+)\\]/g, (m,n) => `<sup title="${esc(quote[n]||'')}">[${n}]</sup>`);
    let h = `<div class="meta"><span class="pill s-${a.status}">${a.status.replace(/_/g,' ')}</span>
      <span class="pill">confidence ${a.confidence} (${a.confidence_label})</span><span class="pill">intent: ${a.intent}</span></div>
      <div class="answer">${ans}</div>`;
    if(a.conflicts.length){ h += '<h3>Conflicts and scoping</h3>' + a.conflicts.map(x => `<div class="box"><b>${esc(x.kind.replace(/_/g,' '))}</b>: ${esc(x.explanation)}<div class="tags">Handling: ${esc(x.resolution)}</div></div>`).join(''); }
    if(a.unknowns.length){ h += '<h3>Could not determine</h3>' + a.unknowns.map(u => `<div class="box">${esc(u)}</div>`).join(''); }
    if(a.evidence.length){ h += '<h3>Evidence</h3>' + a.evidence.map(e => {
      const loc = Object.entries(e.locator).filter(([k]) => !/bbox|panel$|component/.test(k)).map(([k,v]) => k + '=' + v).join(', ');
      return `<div class="ev"><b>[${e.ref}]</b> ${esc(e.doc_title)} <span class="tags">(${esc(e.doc_id)}; ${esc(loc)}; ${e.method}, confidence ${e.confidence}; tier ${e.trust_tier} ${TIER[e.trust_tier]||''}; ${e.claim_status})</span><div class="q">${esc(e.quote)}</div></div>`; }).join(''); }
    out.innerHTML = h;
  }catch(err){ out.innerHTML = '<p class="empty">Error: ' + esc(err) + '</p>'; }
}
const pq = new URLSearchParams(location.search).get('q'); if (pq) ask(pq);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/ask":
            q = parse_qs(u.query).get("q", [""])[0]
            body = json.dumps(ENGINE.ask(q), ensure_ascii=False).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
        elif u.path == "/":
            html = PAGE.replace("__EXAMPLES__", json.dumps(EXAMPLES)).replace("__TIERS__", json.dumps(TIER_LABEL))
            self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
        else:
            self._send(404, "text/plain", b"not found")

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    global ENGINE, EXAMPLES
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    ENGINE = Engine()
    gold = yaml.safe_load((ROOT / "eval" / "gold.yaml").read_text(encoding="utf-8"))
    EXAMPLES = [q["question"] for q in gold["questions"]]
    print(f"Aegis query UI on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()
