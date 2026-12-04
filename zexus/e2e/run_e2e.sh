#!/usr/bin/env bash
# Synthetic e2e on Docker Desktop: stock 2.9.0 vs the fork image, same corpus, a fake
# OpenAI-compatible embedder on the host, and the Hermes MCP client (mcp==1.26.0).
#   PY=<python with mcp==1.26.0> zexus/e2e/run_e2e.sh <stock-image> <fork-image>
# Stock fails with "Error parsing SSE message" (lone surrogate in a snippet) and hangs;
# the fork answers every call and downloads no GGUF. The QMD_RERANK=remote runs use a fake
# /v1/rerank on the host: rerank:false calls are still reranked (server policy), and with the
# reranker down every call still answers in RRF order.
set -u
S=$(cd "$(dirname "$0")" && pwd); D=${QMDZ_E2E_DIR:-/tmp/qmdz-e2e}; PY=${PY:-python3}
STOCK=${1:-zexus-qmd-trial:2.9.0}; FORK=${2:-zexus-qmd-trial:2.9.0-z2}
mkdir -p $D && python3 $S/make_corpus.py $D/corpus/syn
python3 $S/fake_embed.py 18000 & EMBED=$!; python3 $S/fake_rerank.py 18001 & RERANK=$!
trap 'kill $EMBED $RERANK' EXIT; sleep 1

run() {  # name image port extra-docker-args...
  local name=$1 img=$2 port=$3; shift 3
  # The index lives in a named volume: on Docker Desktop a bind mount (virtiofs)
  # does not keep SQLite's WAL/shm coherent between the MCP server and a
  # `docker exec` writer, and the server then reads "database disk image is malformed".
  docker rm -f qmdz-$name >/dev/null 2>&1; docker volume rm -f qmdz-$name-cache >/dev/null
  rm -rf $D/state/$name; mkdir -p $D/state/$name/config/qmd
  cat > $D/state/$name/config/qmd/index.yml <<YML
models:
  embed: "http://host.docker.internal:18000/v1#BAAI/bge-m3"
collections:
  syn:
    path: /collections/syn
    pattern: "**/*.md"
YML
  docker run -d --name qmdz-$name -e HOME=/home/node -e QMD_HOST=0.0.0.0 -e QMD_ALLOWED_HOSTS=localhost,127.0.0.1 "$@" \
    -p 127.0.0.1:$port:8282 -v $D/corpus:/collections:ro -v $D/state/$name/config:/home/node/.config \
    -v qmdz-$name-cache:/home/node/.cache $img >/dev/null
  local Q="docker exec -w /collections qmdz-$name node /app/dist/cli/qmd.js"
  $Q update 2>&1 | tail -1
  $Q embed -f --timeout 0 2>&1 | grep -E "Embedded|rror" | tail -2
  $Q status 2>&1 | grep -E "Vectors|Total" | tr -s ' '
  for _ in $(seq 1 30); do curl -sf -o /dev/null http://127.0.0.1:$port/health && break; sleep 1; done
  echo "-- mcp 1.26 client vs $name"
  timeout 150 $PY $S/mcp_check.py http://127.0.0.1:$port/mcp 2>&1 | grep -vE "^\s|Traceback|^pydantic|For further" | cut -c1-220
  echo "-- models dir: $(docker exec qmdz-$name sh -c 'ls /home/node/.cache/qmd/models 2>/dev/null | wc -l') files"
  echo "-- fake reranker: $(curl -s http://127.0.0.1:18001/)"
  docker logs qmdz-$name 2>&1 | grep -E "QMD_RERANK|QMD_EXPAND|rerank remote" | sed -E 's/ms=[0-9]+/ms=N/' | sort | uniq -c | head -6
  docker rm -f qmdz-$name >/dev/null; docker volume rm -f qmdz-$name-cache >/dev/null
}
echo "=== stock $STOCK"; run stock $STOCK 18283
echo "=== fork $FORK (defaults)"; run z1 $FORK 18284
echo "=== fork $FORK QMD_EMBED_CHUNK_CHARS=1800 QMD_EMBED_FORMAT=nomic"
run z1fine $FORK 18285 -e QMD_EMBED_CHUNK_CHARS=1800 -e QMD_EMBED_FORMAT=nomic
echo "=== fork $FORK QMD_RERANK=remote (fake reranker up)"
run z2remote $FORK 18286 -e QMD_RERANK=remote -e QMD_RERANK_URL=http://host.docker.internal:18001
echo "=== fork $FORK QMD_RERANK=remote (reranker down: RRF fallback)"
run z2down $FORK 18287 -e QMD_RERANK=remote -e QMD_RERANK_URL=http://host.docker.internal:18009 -e QMD_RERANK_TIMEOUT_MS=2000
