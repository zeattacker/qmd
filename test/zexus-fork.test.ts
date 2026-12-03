/**
 * zexus-fork.test.ts — the dev-v2.9.0-zexus patches.
 *
 * Runs with CI=true: every local LLM operation throws, so a search that
 * succeeds under QMD_RERANK=off / QMD_EXPAND=off proves no model was called.
 */

import { describe, test, expect, beforeAll, afterAll, afterEach } from "vitest";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createStore, extractSnippet, type QMDStore } from "../src/index.js";
import { RemoteEmbedder } from "../src/remote-embed.js";
import { formatDocForEmbedding, formatQueryForEmbedding } from "../src/llm.js";
import { remoteChunking, remoteSpaceFormatId } from "../src/zexus-env.js";

const ZEXUS_ENV = ["QMD_RERANK", "QMD_EXPAND", "QMD_EMBED_CHUNK_CHARS", "QMD_EMBED_CHUNK_OVERLAP_CHARS", "QMD_EMBED_FORMAT"];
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
