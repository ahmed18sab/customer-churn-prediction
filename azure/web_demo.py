"""Local web demo for the deployed Azure ML churn endpoint.

Run from the project root:
    python azure/web_demo.py
then open  http://127.0.0.1:8000  in your browser.

How it works (explain this to the instructor):
    Browser form  ->  this small local server  ->  Azure ML endpoint  ->  prediction  ->  back to the page
The secret endpoint key never goes into the web page. This server signs in with your Azure account
and calls the endpoint for you.  Stop it with Ctrl+C.  Uses only the Python standard library + the azure SDK.
"""
import json
import logging
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

for name in ("azure", "azure.identity", "azure.core", "azure.ai.ml"):
    logging.getLogger(name).setLevel(logging.CRITICAL)
logging.disable(logging.ERROR)

import deploy_azureml as D

ENDPOINT = "churn-endpoint-ahmed-02"     # must match the endpoint you deployed
PORT = 8000

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Customer Churn Predictor</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Inter,Arial,sans-serif;background:#f3f6fc;color:#0f1b3d}
header{background:linear-gradient(90deg,#0e2f86,#2d7fe0);color:#fff;padding:22px 32px}
header h1{margin:0;font-size:28px}header p{margin:6px 0 0;opacity:.9}
main{max-width:1000px;margin:24px auto;padding:0 20px;display:grid;grid-template-columns:1.1fr .9fr;gap:22px}
.card{background:#fff;border-radius:16px;box-shadow:0 6px 20px rgba(30,50,110,.12);padding:22px}
h2{margin:0 0 14px;font-size:20px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px 16px}
label{font-size:13px;font-weight:600;color:#33446f;display:block;margin-bottom:4px}
input,select{width:100%;padding:9px 10px;border:1.5px solid #cfd8ee;border-radius:9px;font-size:15px;background:#fff}
.btns{display:flex;gap:10px;margin-top:18px;flex-wrap:wrap}
button{border:0;border-radius:10px;padding:11px 18px;font-size:15px;font-weight:700;cursor:pointer}
.go{background:#1f5fd6;color:#fff}.go:hover{background:#174bb0}
.ex{background:#e8eefc;color:#1d3f9c}
#res{text-align:center;padding:10px 0}
.tier{font-size:44px;font-weight:900;margin:8px 0}
.High{color:#d6371f}.Medium{color:#e08a00}.Low{color:#1f9d55}
.bar{height:16px;background:#e6ebf7;border-radius:10px;overflow:hidden;margin:14px 0 6px}
.fill{height:100%;width:0;transition:width .5s}
.pred{font-size:18px;font-weight:700}
.note{font-size:13px;color:#5c6b92;margin-top:16px;line-height:1.5}
.err{color:#b3261e;font-weight:600}
@media(max-width:800px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Customer Churn Predictor</h1><p>Live call to the model deployed on Azure ML &middot; Ahmed Sabri &middot; DEPI AI &amp; Data Science</p></header>
<main>
<div class="card"><h2>Customer details</h2>
<form id="f"><div class="grid">
<div><label>Age (18-65)</label><input name="Age" type="number" min="18" max="65" value="30"></div>
<div><label>Gender</label><select name="Gender"><option>Female</option><option>Male</option></select></div>
<div><label>Tenure, months (1-60)</label><input name="Tenure" type="number" min="1" max="60" value="39"></div>
<div><label>Usage frequency (1-30)</label><input name="Usage Frequency" type="number" min="1" max="30" value="14"></div>
<div><label>Support calls (0-10)</label><input name="Support Calls" type="number" min="0" max="10" value="5"></div>
<div><label>Payment delay, days (0-30)</label><input name="Payment Delay" type="number" min="0" max="30" value="18"></div>
<div><label>Subscription type</label><select name="Subscription Type"><option>Standard</option><option>Basic</option><option>Premium</option></select></div>
<div><label>Contract length</label><select name="Contract Length"><option>Annual</option><option>Quarterly</option><option>Monthly</option></select></div>
<div><label>Total spend (100-1000)</label><input name="Total Spend" type="number" min="100" max="1000" value="932"></div>
<div><label>Days since last interaction (1-30)</label><input name="Last Interaction" type="number" min="1" max="30" value="17"></div>
</div>
<div class="btns"><button class="go" type="submit">Predict churn</button>
<button class="ex" type="button" onclick="fill(1)">Example: unhappy customer</button>
<button class="ex" type="button" onclick="fill(0)">Example: loyal customer</button></div></form></div>
<div class="card"><h2>Prediction</h2><div id="res"><p class="note">Fill the form and press <b>Predict churn</b>. The page sends the data to the Azure ML endpoint and shows the answer.</p></div></div>
</main>
<script>
const EX=[{Age:35,Gender:"Male",Tenure:50,"Usage Frequency":25,"Support Calls":0,"Payment Delay":2,"Subscription Type":"Premium","Contract Length":"Annual","Total Spend":900,"Last Interaction":3},
{Age:30,Gender:"Female",Tenure:39,"Usage Frequency":14,"Support Calls":5,"Payment Delay":18,"Subscription Type":"Standard","Contract Length":"Annual","Total Spend":932,"Last Interaction":17}];
const f=document.getElementById('f'),res=document.getElementById('res');
function fill(i){for(const[k,v]of Object.entries(EX[i]))f.elements[k].value=v}
f.addEventListener('submit',async e=>{e.preventDefault();
 res.innerHTML='<p class="note">Calling Azure ML endpoint...</p>';
 const d={};for(const el of f.elements){if(el.name)d[el.name]=el.type==='number'?Number(el.value):el.value}
 try{const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});
  const j=await r.json();if(j.error){res.innerHTML='<p class="err">'+j.error+'</p>';return}
  const p=j.churn_probability,c=j.risk_tier==='High'?'#d6371f':j.risk_tier==='Medium'?'#e08a00':'#1f9d55';
  res.innerHTML='<div>Churn risk</div><div class="tier '+j.risk_tier+'">'+j.risk_tier+'</div>'+
   '<div class="bar"><div class="fill" id="fl" style="background:'+c+'"></div></div>'+
   '<div class="pred">'+(p*100).toFixed(2)+'% probability &middot; '+(j.churn_prediction?'WILL CHURN':'will stay')+'</div>'+
   '<p class="note">Model: Gradient Boosting served by an Azure ML managed online endpoint.<br>Tiers: Low &lt;40% &middot; Medium 40-70% &middot; High &gt;70%.</p>';
  setTimeout(()=>document.getElementById('fl').style.width=Math.max(p*100,1)+'%',30);
 }catch(err){res.innerHTML='<p class="err">Could not reach the server: '+err+'</p>'}});
</script></body></html>"""

ml = None


def predict(row):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump({"data": [row]}, tmp)
        path = tmp.name
    raw = ml.online_endpoints.invoke(endpoint_name=ENDPOINT, request_file=path)
    out = json.loads(raw) if isinstance(raw, str) else raw
    if isinstance(out, str):
        out = json.loads(out)
    if isinstance(out, dict) and "error" in out:
        raise RuntimeError(out["error"])
    return out[0]


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/predict":
            return self._send(404, "not found", "text/plain")
        try:
            row = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self._send(200, json.dumps(predict(row)), "application/json")
        except Exception as e:      # show the problem on the page instead of crashing the server
            self._send(200, json.dumps({"error": f"{type(e).__name__}: {str(e)[:300]}"}), "application/json")

    def log_message(self, *args):   # keep the terminal quiet
        pass


if __name__ == "__main__":
    print("Signing in to Azure (a browser window may open) ...")
    sys.stderr = open("nul" if sys.platform.startswith("win") else "/dev/null", "w")
    ml = D.client()
    sys.stderr = sys.__stderr__
    print(f"Ready.  Open  http://127.0.0.1:{PORT}  in your browser.   (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
