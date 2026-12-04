"""mcp==1.26.0 (the Hermes client) round-trip against a QMD MCP HTTP server. Prints counts only."""
import asyncio, json, sys
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

url = sys.argv[1]

async def main():
    async with streamablehttp_client(url) as (r, w, _sid):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            tools = {t.name: t for t in (await s.list_tools()).tools}
            rr = tools["query"].inputSchema["properties"]["rerank"]
            print("init", init.protocolVersion, init.serverInfo.version, "tools", sorted(tools), "rerank.default", rr.get("default"))
            ok = bad = 0
            for searches in ([{"type": "lex", "query": "zxqterm"}],
                             [{"type": "lex", "query": "zxqterm laporan"}, {"type": "vec", "query": "laporan harian emoji"}],
                             [{"type": "vec", "query": "中文报告"}]):
                try:
                    res = await asyncio.wait_for(s.call_tool("query", {"searches": searches, "limit": 20}), 30)
                    n = len((res.structuredContent or {}).get("results", []))
                    wf = all(x["snippet"].isascii() or x["snippet"].encode("utf-8", "strict") for x in (res.structuredContent or {}).get("results", []))
                    print("call ok", "isError", res.isError, "results", n, "utf8", bool(wf)); ok += 1
                except Exception as e:  # noqa: BLE001 — report and continue
                    print("call FAILED", type(e).__name__, str(e)[:160]); bad += 1
            res = await s.call_tool("query", {"query": "zxqterm laporan", "limit": 5, "rerank": True})
            print("plain query + rerank:true", "isError", res.isError, "results", len((res.structuredContent or {}).get("results", [])))
            # Hermes agents pass rerank:false; under QMD_RERANK=remote the server reranks anyway.
            res = await s.call_tool("query", {"searches": [{"type": "lex", "query": "laporan"}], "limit": 5, "rerank": False})
            scores = [round(x["score"], 3) for x in (res.structuredContent or {}).get("results", [])]
            print("lex + rerank:false", "isError", res.isError, "scores", scores)
            print(f"SUMMARY ok={ok} failed={bad}")

asyncio.run(asyncio.wait_for(main(), 120))
