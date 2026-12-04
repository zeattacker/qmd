/**
 * zexus-fork.test.ts — the dev-v2.9.0-zexus patches.
 *
 * Runs with CI=true: every local LLM operation throws, so a search that
 * succeeds under QMD_RERANK=off / QMD_EXPAND=off proves no model was called.
 */

import { describe, test, expect, beforeAll, afterAll, afterEach, beforeEach, vi } from "vitest";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createStore, extractSnippet, type QMDStore } from "../src/index.js";
import { RemoteEmbedder } from "../src/remote-embed.js";
import { formatDocForEmbedding, formatQueryForEmbedding } from "../src/llm.js";
import { remoteChunking, remoteSpaceFormatId } from "../src/zexus-env.js";
import { remoteRerankConfig, remoteRerankDocText, resetRemoteRerankLogThrottle } from "../src/remote-rerank.js";

const ZEXUS_ENV = [
  "QMD_RERANK", "QMD_EXPAND", "QMD_EMBED_CHUNK_CHARS", "QMD_EMBED_CHUNK_OVERLAP_CHARS", "QMD_EMBED_FORMAT",
  "QMD_RERANK_URL", "QMD_RERANK_MODEL_NAME", "QMD_RERANK_TOP_N", "QMD_RERANK_TIMEOUT_MS", "QMD_RERANK_DOC_CHARS", "QMD_RERANK_HONOR_CALLER", "QMD_RERANK_FUSION",
];
const savedEnv = Object.fromEntries(ZEXUS_ENV.map(k => [k, process.env[k]]));
afterEach(() => {
  for (const k of ZEXUS_ENV) {
    if (savedEnv[k] === undefined) delete process.env[k];
    else process.env[k] = savedEnv[k];
  }
});

/**
 * JSON.stringify emits a lone surrogate as a bare \uD83D escape, which strict
 * parsers (pydantic/jiter: "unexpected end of hex escape") reject.
 */
function jsonSafe(text: string): boolean {
  return text.isWellFormed();
}

describe("snippet never splits a surrogate pair", () => {
  test("truncation at maxLen keeps the emoji whole or drops it", () => {
    // Pads 0 and 1 put the maxLen-3 cut on both parities of the 2-unit emoji run.
    for (const pad of ["", "x"]) {
      const body = `# Title\n\nzxqterm ${pad}${"😀".repeat(400)}\n`;
      const { snippet } = extractSnippet(body, "zxqterm", 300);
      expect(snippet).toContain("zxqterm");
      expect(snippet.endsWith("...")).toBe(true);
      expect(jsonSafe(snippet)).toBe(true);
    }
  });

  test("chunk context window starting inside a pair keeps line numbers", () => {
    // The snippet starts one line above the match, i.e. at the cut emoji line.
    const body = `${"😀".repeat(60)}\nzxqterm target line\nafter\n`;
    // chunkPos-100 = 1 or 2: one of them lands between the high and low surrogate.
    for (const chunkPos of [101, 102]) {
      const res = extractSnippet(body, "zxqterm", 500, chunkPos, 50);
      expect(res.line).toBe(2);
      expect(res.snippet).toContain("😀");
      expect(jsonSafe(res.snippet)).toBe(true);
    }
  });

  test("non-BMP CJK (Extension B) is cut safely too", () => {
    const body = `zxqterm ${"𠀀".repeat(300)}`;
    for (const maxLen of [300, 301]) {
      expect(jsonSafe(extractSnippet(body, "zxqterm", maxLen).snippet)).toBe(true);
    }
  });
});

describe("remote embedding chunking and format", () => {
  const UPSTREAM_ID = "raw-query/title-newline-document/char3600-overlap540/v1";

  test("defaults are upstream 2.9.0: same chunking and the same vector space id", () => {
    expect(remoteChunking({})).toEqual({ maxChars: 3600, overlapChars: 540, windowChars: 800 });
    expect(remoteSpaceFormatId({})).toBe(UPSTREAM_ID);
    const uri = "http://embed.example:8000/v1#BAAI/bge-m3";
    const upstreamName = "remote-openai:" + createHash("sha256")
      .update(JSON.stringify(["http://embed.example:8000/v1", "BAAI/bge-m3", "server-default", "", UPSTREAM_ID]))
      .digest("hex");
    expect(new RemoteEmbedder(uri).modelName).toBe(upstreamName);
  });

  test("chunk size and format change the vector space id", () => {
    const uri = "http://embed.example:8000/v1#BAAI/bge-m3";
    const base = new RemoteEmbedder(uri).modelName;
    process.env.QMD_EMBED_CHUNK_CHARS = "1800";
    expect(remoteChunking()).toEqual({ maxChars: 1800, overlapChars: 270, windowChars: 400 });
    const finer = new RemoteEmbedder(uri).modelName;
    process.env.QMD_EMBED_FORMAT = "nomic";
    const nomic = new RemoteEmbedder(uri).modelName;
    expect(new Set([base, finer, nomic]).size).toBe(3);
    expect(remoteSpaceFormatId()).toBe("nomic-query/nomic-title-text-document/char1800-overlap270/v1");
  });

  test("malformed values fail loudly instead of re-chunking silently", () => {
    expect(() => remoteChunking({ QMD_EMBED_CHUNK_CHARS: "1.8k" })).toThrow(/whole number/);
    expect(() => remoteChunking({ QMD_EMBED_CHUNK_CHARS: "100" })).toThrow(/256\.\.12000/);
    expect(() => remoteChunking({ QMD_EMBED_CHUNK_CHARS: "1800", QMD_EMBED_CHUNK_OVERLAP_CHARS: "900" })).toThrow(/below half/);
    expect(() => remoteSpaceFormatId({ QMD_EMBED_FORMAT: "gemma" })).toThrow(/raw or nomic/);
  });

  test("nomic format reproduces the 2.5.x bge-m3 prefixes for remote models only", () => {
    const remote = "remote-openai:abc";
    expect(formatQueryForEmbedding("q", remote)).toBe("q");
    expect(formatDocForEmbedding("body", "T", remote)).toBe("T\nbody");
    process.env.QMD_EMBED_FORMAT = "nomic";
    expect(formatQueryForEmbedding("q", remote)).toBe("task: search result | query: q");
    expect(formatDocForEmbedding("body", "T", remote)).toBe("title: T | text: body");
    expect(formatQueryForEmbedding("q", "hf:Qwen/Qwen3-Embedding-0.6B-GGUF/x.gguf"))
      .toBe("Instruct: Retrieve relevant documents for the given query\nQuery: q");
  });
});

describe("kill switches and arm depth (CI=true: any LLM call throws)", () => {
  let dir: string;
  let store: QMDStore;

  beforeAll(async () => {
    process.env.CI = "true";
    dir = await mkdtemp(join(tmpdir(), "qmd-zexus-"));
    const docs = join(dir, "docs");
    await mkdir(docs);
    for (let i = 0; i < 30; i++) {
      await writeFile(join(docs, `note-${i}.md`), `# Note ${i}\n\nzxqalpha shared term ${"filler ".repeat(i)}\nzxqbeta ${i}\n`);
    }
    store = await createStore({ dbPath: join(dir, "index.sqlite"), config: { collections: { docs: { path: docs, pattern: "**/*.md" } } } });
    await store.update();
  });

  afterAll(async () => {
    await store.close();
    await rm(dir, { recursive: true, force: true });
  });

  test("QMD_RERANK=off: rerank:true takes the RRF path instead of calling a reranker", async () => {
    const lex = { queries: [{ type: "lex" as const, query: "zxqalpha" }], rerank: true, limit: 5 };
    await expect(store.search(lex)).rejects.toThrow();
    process.env.QMD_RERANK = "off";
    expect((await store.search(lex)).length).toBe(5);
    await expect(store.internal.rerank("q", [{ file: "a", text: "b" }])).rejects.toThrow(/QMD_RERANK=off/);
  });

  test("QMD_EXPAND=off: a plain query runs as given, no expansion model", async () => {
    const plain = { query: "zxqalpha zxqbeta", rerank: false, limit: 5 };
    await expect(store.search(plain)).rejects.toThrow();
    process.env.QMD_EXPAND = "off";
    expect((await store.search(plain)).length).toBe(5);
    expect(await store.internal.expandQuery("zxqalpha")).toEqual([]);
  });

  test("an explicit candidateLimit above 20 deepens each arm; the default stays 20", async () => {
    const lex = { queries: [{ type: "lex" as const, query: "zxqalpha" }], rerank: false, limit: 50 };
    expect((await store.search(lex)).length).toBe(20);
    expect((await store.search({ ...lex, candidateLimit: 50 })).length).toBe(30);
  });
});

describe("QMD_RERANK=remote (fake /v1/rerank server; CI=true: any local LLM call throws)", () => {
  type Mode = "ok" | "500" | "partial" | "slow" | "garbage";
  type RerankRequest = { model: string; query: string; documents: string[]; top_n: number };
  let mode: Mode = "ok";
  let requests: RerankRequest[] = [];
  let server: Server;
  let baseUrl: string;
  let refusedUrl: string;
  let dir: string;
  let store: QMDStore;
  let stderr: string[] = [];
  const noteNumber = (text: string) => Number(/Note (\d+)/.exec(text)![1]);

  beforeAll(async () => {
    process.env.CI = "true";
    server = createServer((req, res) => {
      let raw = "";
      req.on("data", chunk => { raw += chunk; });
      req.on("end", () => {
        const body = JSON.parse(raw) as RerankRequest;
        requests.push(body);
        if (mode === "500") { res.writeHead(500).end("{}"); return; }
        if (mode === "garbage") { res.writeHead(200, { "content-type": "application/json" }).end("not json"); return; }
        // Score = note number / 100: the reverse of the BM25 order (shorter notes rank first).
        let results = body.documents.map((d, index) => ({ index, relevance_score: noteNumber(d) / 100 }));
        if (mode === "partial") results = results.slice(1);
        const send = () => res.writeHead(200, { "content-type": "application/json" })
          .end(JSON.stringify({ model: body.model, results, usage: {} }));
        if (mode === "slow") setTimeout(send, 1500); else send();
      });
    });
    await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
    baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    const closed = createServer();
    await new Promise<void>(resolve => closed.listen(0, "127.0.0.1", resolve));
    refusedUrl = `http://127.0.0.1:${(closed.address() as AddressInfo).port}`;
    await new Promise(resolve => closed.close(resolve));

    dir = await mkdtemp(join(tmpdir(), "qmd-zexus-rr-"));
    const docs = join(dir, "docs");
    await mkdir(docs);
    for (let i = 0; i < 40; i++) {
      await writeFile(join(docs, `note-${i}.md`), `# Note ${i}\n\nzxqgamma shared term ${"filler ".repeat(i)}\n`);
    }
    store = await createStore({ dbPath: join(dir, "index.sqlite"), config: { collections: { docs: { path: docs, pattern: "**/*.md" } } } });
    await store.update();
  });

  afterAll(async () => {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    await store.close();
    await rm(dir, { recursive: true, force: true });
  });

  beforeEach(() => {
    mode = "ok";
    requests = [];
    stderr = [];
    resetRemoteRerankLogThrottle();
    vi.spyOn(process.stderr, "write").mockImplementation((chunk: string | Uint8Array) => {
      stderr.push(String(chunk));
      return true;
    });
    process.env.QMD_EXPAND = "off";
    process.env.QMD_RERANK = "remote";
    process.env.QMD_RERANK_URL = baseUrl;
    process.env.QMD_RERANK_MODEL_NAME = "fake-reranker";
    process.env.QMD_RERANK_TOP_N = "5";
  });
  afterEach(() => { vi.restoreAllMocks(); });

  const lex = (extra: Record<string, unknown> = {}) =>
    ({ queries: [{ type: "lex" as const, query: "zxqgamma" }], limit: 10, candidateLimit: 40, ...extra });

  async function rrfBaseline() {
    const saved = process.env.QMD_RERANK;
    process.env.QMD_RERANK = "off";
    try {
      return await store.search(lex());
    } finally {
      process.env.QMD_RERANK = saved;
    }
  }

  test("the top N follow pure rerank order with rerank scores; the rest keep RRF order below them", async () => {
    const base = await rrfBaseline();
    const results = await store.search(lex({ explain: true }));
    expect(requests).toHaveLength(1);
    expect(requests[0]!.documents).toHaveLength(5);
    expect(requests[0]!.top_n).toBe(5);
    expect(requests[0]!.model).toBe("fake-reranker");
    const head = base.slice(0, 5).map(r => noteNumber(r.title)).sort((a, b) => b - a);
    expect(results.slice(0, 5).map(r => noteNumber(r.title))).toEqual(head);
    expect(results.slice(0, 5).map(r => r.score)).toEqual(head.map(i => i / 100));
    expect(results.slice(5).map(r => r.file)).toEqual(base.slice(5, 10).map(r => r.file));
    for (let i = 1; i < results.length; i++) expect(results[i]!.score).toBeLessThanOrEqual(results[i - 1]!.score);
    expect(results[0]!.explain).toMatchObject({ rerankMode: "remote", rerankFusion: "pure", rerankScore: head[0]! / 100, rrf: { weight: 0 } });
    // Each document is title + display path + best chunk, capped at QMD_RERANK_DOC_CHARS.
    expect(requests[0]!.documents[0]).toMatch(/^Note \d+\n.*note-\d+\.md\n/);
  });

  test("QMD_RERANK_FUSION=rrf orders the head by 1/(60+rrfRank) + 1/(60+rerankRank), ties to the better rerank rank", async () => {
    const base = await rrfBaseline();
    process.env.QMD_RERANK_FUSION = "rrf";
    const results = await store.search(lex({ explain: true }));
    const head = base.slice(0, 5).map(r => noteNumber(r.title));
    const rerankRank = new Map([...head].sort((a, b) => b - a).map((n, i) => [n, i + 1]));
    const fused = (n: number) => 1 / (60 + head.indexOf(n) + 1) + 1 / (60 + rerankRank.get(n)!);
    const expected = [...head].sort((a, b) => fused(b) - fused(a) || rerankRank.get(a)! - rerankRank.get(b)!);
    // The fake reranker reverses the BM25 head, so rrf ranks are symmetric: [5,1,4,2,3] by RRF position.
    expect(expected).toEqual([4, 0, 3, 1, 2].map(i => head[i]!));
    expect(results.slice(0, 5).map(r => noteNumber(r.title))).toEqual(expected);
    expect(results.slice(0, 5).map(r => r.score)).toEqual(expected.map(n => n / 100));
    expect(results.slice(5).map(r => r.file)).toEqual(base.slice(5, 10).map(r => r.file));
    expect(results[0]!.explain).toMatchObject({ rerankMode: "remote", rerankFusion: "rrf", blendedScore: fused(expected[0]!) });
    expect(results[5]!.explain!.rerankFusion).toBeUndefined();
  });

  test("plain query (hybridQuery) is reranked the same way", async () => {
    const results = await store.search({ query: "zxqgamma shared", limit: 5, candidateLimit: 40, intent: "notes" });
    expect(requests).toHaveLength(1);
    expect(requests[0]!.query).toBe("notes\n\nzxqgamma shared");
    const scores = results.map(r => r.score);
    expect(scores).toEqual([...scores].sort((a, b) => b - a));
    expect(results.map(r => r.score)).toEqual(results.map(r => noteNumber(r.title) / 100));
  });

  test("rerank:false is overridden by server policy unless QMD_RERANK_HONOR_CALLER=1", async () => {
    const base = await rrfBaseline();
    const forced = await store.search(lex({ rerank: false }));
    expect(requests).toHaveLength(1);
    expect(forced.map(r => r.file)).not.toEqual(base.map(r => r.file));
    process.env.QMD_RERANK_HONOR_CALLER = "1";
    const honoured = await store.search(lex({ rerank: false }));
    expect(requests).toHaveLength(1);
    expect(honoured.map(r => [r.file, r.score])).toEqual(base.map(r => [r.file, r.score]));
    await store.search(lex({ rerank: true }));
    expect(requests).toHaveLength(2);
  });

  test.each([
    ["refused", () => { process.env.QMD_RERANK_URL = refusedUrl; }],
    ["timeout", () => { mode = "slow"; process.env.QMD_RERANK_TIMEOUT_MS = "100"; }],
    ["http", () => { mode = "500"; }],
    ["malformed", () => { mode = "garbage"; }],
    ["scores", () => { mode = "partial"; }],
  ] as const)("fallback on %s: RRF order unchanged, one log line per kind per minute", async (kind, arrange) => {
    const base = await rrfBaseline();
    arrange();
    const first = await store.search(lex());
    const second = await store.search(lex());
    for (const results of [first, second]) {
      expect(results.map(r => [r.file, r.score])).toEqual(base.map(r => [r.file, r.score]));
    }
    const lines = stderr.filter(l => l.includes("rerank remote fallback"));
    expect(lines).toHaveLength(1);
    expect(lines[0]).toContain(`kind=${kind}`);
  });

  test("query string: vec/hyde texts if any, else lex words; intent first", async () => {
    await store.search({ ...lex(), queries: [
      { type: "lex", query: "\"shared term\" zxqgamma -nothing" },
      { type: "lex", query: "filler" },
    ], intent: "find notes" });
    await store.search({ ...lex(), queries: [
      { type: "lex", query: "zxqgamma" },
      { type: "vec", query: "which note mentions gamma" },
      { type: "hyde", query: "A note about gamma." },
    ] });
    expect(requests.map(r => r.query)).toEqual([
      "find notes\n\nshared term zxqgamma filler",
      "which note mentions gamma A note about gamma.",
    ]);
  });

  test("logs carry counts and timings only, never query or document text", async () => {
    await store.search(lex({ intent: "secret intent" }));
    mode = "500";
    await store.search(lex({ intent: "secret intent" }));
    const log = stderr.join("");
    expect(log).toMatch(/rerank remote docs=5 ms=\d+/);
    expect(log).toMatch(/rerank remote fallback kind=http status=500 docs=5 ms=\d+/);
    for (const text of ["zxqgamma", "Note", "filler", "secret", "note-"]) expect(log).not.toContain(text);
  });

  test("misconfiguration fails loudly; the local GGUF reranker is refused", async () => {
    delete process.env.QMD_RERANK_URL;
    await expect(store.search(lex())).rejects.toThrow(/QMD_RERANK_URL/);
    process.env.QMD_RERANK_URL = "http://user:pw@rerank:8080";
    expect(() => remoteRerankConfig()).toThrow(/without credentials/);
    process.env.QMD_RERANK_URL = "http://zexus-rerank:8080/";
    expect(remoteRerankConfig()).toMatchObject({ url: "http://zexus-rerank:8080/v1/rerank", host: "zexus-rerank:8080", topN: 5, timeoutMs: 8000, docChars: 2400, fusion: "pure" });
    process.env.QMD_RERANK_FUSION = "blend";
    expect(() => remoteRerankConfig()).toThrow(/QMD_RERANK_FUSION/);
    delete process.env.QMD_RERANK_FUSION;
    process.env.QMD_RERANK_TOP_N = "65";
    expect(() => remoteRerankConfig()).toThrow(/QMD_RERANK_TOP_N/);
    await expect(store.internal.rerank("q", [{ file: "a", text: "b" }])).rejects.toThrow(/QMD_RERANK=remote/);
  });

  test("document text is capped at QMD_RERANK_DOC_CHARS without splitting a surrogate pair", () => {
    const text = remoteRerankDocText({ title: "T", displayPath: "docs/a.md", bestChunk: "x".repeat(195) + "😀".repeat(10) }, 200);
    expect(text.length).toBeLessThanOrEqual(200);
    expect(text.startsWith("T\ndocs/a.md\nxxx")).toBe(true);
    expect(text.isWellFormed()).toBe(true);
  });
});
