"""/v1/rerank stand-in (llama.cpp/TEI/Jina shape): score = share of query words in the document. Synthetic only.
GET / returns call and document counts, never text."""
import json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

calls = {"calls": 0, "docs": 0}

def score(query, doc):
    q = set(re.findall(r"\w+", query.lower()))
    d = set(re.findall(r"\w+", doc.lower()))
    return (len(q & d) + 1) / (len(q) + 2) * (1 - min(len(doc), 4000) / 40000)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self._send({"status": "ok", **calls})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        calls["calls"] += 1; calls["docs"] += len(req["documents"])
        results = sorted(({"index": i, "relevance_score": score(req["query"], d)} for i, d in enumerate(req["documents"])),
                         key=lambda r: -r["relevance_score"])
        self._send({"model": req.get("model") or "fake", "results": results[:req.get("top_n")], "usage": {}})

ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1])), H).serve_forever()
