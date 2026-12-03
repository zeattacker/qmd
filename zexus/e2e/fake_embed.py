"""OpenAI-compatible /v1/embeddings stand-in: hashed bag-of-words, 256 dims. Synthetic only."""
import hashlib, json, math, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = 256
calls = {"inputs": 0, "chars": 0}

def vec(text):
    v = [0.0] * DIM
    for w in re.findall(r"\w+", text.lower()):
        h = int.from_bytes(hashlib.blake2s(w.encode()).digest()[:4], "little")
        v[h % DIM] += 1.0
    v[0] += 1e-3
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        body = json.dumps({"status": "ok", **calls}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        inputs = req["input"] if isinstance(req["input"], list) else [req["input"]]
        calls["inputs"] += len(inputs); calls["chars"] += sum(map(len, inputs))
        body = json.dumps({"object": "list", "model": req["model"],
                           "data": [{"object": "embedding", "index": i, "embedding": vec(t)} for i, t in enumerate(inputs)]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1])), H).serve_forever()
