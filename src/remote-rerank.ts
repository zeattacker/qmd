/**
 * Zexus fork: QMD_RERANK=remote — a cross-encoder behind a TEI/Jina/llama.cpp
 * style `POST {QMD_RERANK_URL}/v1/rerank` reorders the head of the fused RRF
 * list by its relevance score alone (no RRF blend). No local GGUF reranker is
 * loaded in this mode. Any failure returns the RRF order unchanged.
 *
 * Env contract (read on every call):
 * - QMD_RERANK=remote          enables the mode
 * - QMD_RERANK_URL             required; http[s] base URL without credentials
 * - QMD_RERANK_MODEL_NAME      sent as `model` (default "")
 * - QMD_RERANK_TOP_N           head of the fused list reranked, 1..64 (default 30)
 * - QMD_RERANK_TIMEOUT_MS      per call, 100..120000 (default 8000)
 * - QMD_RERANK_DOC_CHARS       per document text, 200..16000 (default 2400)
 * - QMD_RERANK_FUSION=pure|rrf order of the reranked head (default pure):
 *                              pure = relevance_score descending; rrf =
 *                              1/(60+rrfRank) + 1/(60+rerankRank) descending,
 *                              ranks 1-based within the head, ties to the
 *                              better rerank rank
 * - QMD_RERANK_HONOR_CALLER=1  a caller's rerank:false keeps RRF order; unset,
 *                              the server policy wins and rerank:false is ignored
 *
 * Logs carry counts and timings only, never query or document text.
 */
import type { ExpandedQuery } from "./store.js";

export type RerankFusion = "pure" | "rrf";

export function rerankFusion(env: NodeJS.ProcessEnv = process.env): RerankFusion {
  const raw = env.QMD_RERANK_FUSION?.trim().toLowerCase();
  if (!raw || raw === "pure") return "pure";
  if (raw === "rrf") return "rrf";
  throw new Error(`QMD_RERANK_FUSION must be pure or rrf, got "${env.QMD_RERANK_FUSION}"`);
}

export type RemoteRerankConfig = Readonly<{
  url: string;          // full endpoint: <base>/v1/rerank
  host: string;         // for logs: host[:port] of the base URL
  model: string;
  topN: number;
  timeoutMs: number;
  docChars: number;
  fusion: RerankFusion;
}>;

export function isRerankRemote(env: NodeJS.ProcessEnv = process.env): boolean {
  return env.QMD_RERANK?.trim().toLowerCase() === "remote";
}

export function rerankHonorsCaller(env: NodeJS.ProcessEnv = process.env): boolean {
  return ["1", "true", "yes", "on"].includes(env.QMD_RERANK_HONOR_CALLER?.trim().toLowerCase() ?? "");
}

function boundedInt(env: NodeJS.ProcessEnv, name: string, fallback: number, min: number, max: number): number {
  const raw = env[name]?.trim();
  if (!raw) return fallback;
  if (!/^\d+$/.test(raw) || Number(raw) < min || Number(raw) > max) {
    throw new Error(`${name} must be a whole number in ${min}..${max}, got "${raw}"`);
  }
  return Number(raw);
}

/** Throws on a missing or malformed setting: a misconfigured server fails at startup, not per query. */
export function remoteRerankConfig(env: NodeJS.ProcessEnv = process.env): RemoteRerankConfig {
  const raw = env.QMD_RERANK_URL?.trim();
  if (!raw) throw new Error("QMD_RERANK=remote requires QMD_RERANK_URL (base URL; /v1/rerank is appended)");
  let base: URL;
  try {
    base = new URL(raw);
  } catch {
    throw new Error("QMD_RERANK_URL is not a valid URL");
  }
  if (!/^https?:$/.test(base.protocol) || base.username || base.password || base.search || base.hash) {
    throw new Error("QMD_RERANK_URL must be an http[s] base URL without credentials, query or fragment");
  }
  return Object.freeze({
    url: `${base.href.replace(/\/+$/, "")}/v1/rerank`,
    host: base.host,
    model: env.QMD_RERANK_MODEL_NAME?.trim() ?? "",
    topN: boundedInt(env, "QMD_RERANK_TOP_N", 30, 1, 64),
    timeoutMs: boundedInt(env, "QMD_RERANK_TIMEOUT_MS", 8000, 100, 120_000),
    docChars: boundedInt(env, "QMD_RERANK_DOC_CHARS", 2400, 200, 16_000),
    fusion: rerankFusion(env),
  });
}

/** null = the caller's rerank flag decides (local GGUF / off modes); a config = rerank remotely. */
export function remoteRerankFor(callerSkip: boolean | undefined, env: NodeJS.ProcessEnv = process.env): RemoteRerankConfig | null {
  if (!isRerankRemote(env)) return null;
  const config = remoteRerankConfig(env);
  return callerSkip && rerankHonorsCaller(env) ? null : config;
}

function withIntent(text: string, intent?: string): string {
  const i = intent?.trim();
  return i ? `${i}\n\n${text}` : text;
}

/** A lex query as words: negated terms and phrases dropped, quotes removed. */
function lexWords(query: string): string {
  return (query.match(/-?"[^"]*"|\S+/g) ?? [])
    .filter(token => !token.startsWith("-"))
    .map(token => token.replace(/"/g, "").trim())
    .filter(Boolean)
    .join(" ");
}

/**
 * Query sent with `searches`: `intent` (if any) + blank line + the vec and hyde
 * texts joined with ' '; with no vec/hyde search, the lex texts joined with ' '
 * (negated `-term`/`-"phrase"` dropped, quotes removed).
 */
export function structuredRerankQuery(searches: readonly ExpandedQuery[], intent?: string): string {
  const semantic = searches.filter(s => s.type === "vec" || s.type === "hyde").map(s => s.query.trim());
  const text = semantic.length > 0
    ? semantic.join(" ")
    : searches.filter(s => s.type === "lex").map(s => lexWords(s.query)).filter(Boolean).join(" ");
  return withIntent(text, intent);
}

/** Query sent with a plain `query`: `intent` (if any) + blank line + the query as given. */
export function hybridRerankQuery(query: string, intent?: string): string {
  return withIntent(query.trim(), intent);
}

function capChars(text: string, max: number): string {
  if (text.length <= max) return text;
  // Never leave a lone high surrogate at the cut.
  const end = /[\uD800-\uDBFF]/.test(text[max - 1]!) ? max - 1 : max;
  return text.slice(0, end);
}

/** `title` line + display path line + best chunk (or body start), capped at docChars. Empty lines are omitted. */
export function remoteRerankDocText(item: { title: string; displayPath: string; bestChunk: string }, docChars: number): string {
  return capChars([item.title.trim(), item.displayPath, item.bestChunk].filter(Boolean).join("\n"), docChars);
}

// ---------------------------------------------------------------------------
// Logging: counts and timings only; at most one line per failure kind per minute.
// ---------------------------------------------------------------------------

export type RemoteRerankFailure = "refused" | "timeout" | "http" | "malformed" | "scores";
const LOG_WINDOW_MS = 60_000;
const lastFailureLog = new Map<RemoteRerankFailure, { at: number; suppressed: number }>();

function logLine(line: string): void {
  process.stderr.write(`qmd: ${line}\n`);
}

function logFailure(kind: RemoteRerankFailure, docs: number, ms: number, detail = ""): void {
  const now = Date.now();
  const last = lastFailureLog.get(kind);
  if (last && now - last.at < LOG_WINDOW_MS) {
    last.suppressed++;
    return;
  }
  const suppressed = last?.suppressed ?? 0;
  lastFailureLog.set(kind, { at: now, suppressed: 0 });
  logLine(`rerank remote fallback kind=${kind}${detail} docs=${docs} ms=${ms}${suppressed ? ` suppressed=${suppressed}` : ""} (RRF order kept)`);
}

/** Test hook: forget the per-minute failure log throttle. */
export function resetRemoteRerankLogThrottle(): void {
  lastFailureLog.clear();
}

class RerankFailure extends Error {
  constructor(readonly kind: RemoteRerankFailure, readonly detail = "") {
    super(kind);
  }
}

const MAX_RESPONSE_BYTES = 1 << 20;

/** Scores in document order, or throws RerankFailure / the caller's abort. */
async function fetchScores(config: RemoteRerankConfig, query: string, documents: string[], signal?: AbortSignal): Promise<number[]> {
  const timeout = AbortSignal.timeout(config.timeoutMs);
  const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
  let response: Response;
  let raw: string;
  try {
    response = await fetch(config.url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: config.model, query, documents, top_n: documents.length }),
      signal: combined,
      redirect: "error",
    });
    if (!response.ok) {
      await response.body?.cancel().catch(() => {});
      throw new RerankFailure("http", ` status=${response.status}`);
    }
    const length = Number(response.headers.get("content-length") ?? 0);
    if (length > MAX_RESPONSE_BYTES) {
      await response.body?.cancel().catch(() => {});
      throw new RerankFailure("malformed");
    }
    raw = await response.text();
  } catch (error) {
    signal?.throwIfAborted();
    if (error instanceof RerankFailure) throw error;
    throw new RerankFailure(timeout.aborted ? "timeout" : "refused");
  }
  let body: unknown;
  try {
    body = JSON.parse(raw);
  } catch {
    throw new RerankFailure("malformed");
  }
  const results = (body as { results?: unknown } | null)?.results;
  if (!Array.isArray(results)) throw new RerankFailure("malformed");
  const scores: (number | undefined)[] = new Array(documents.length).fill(undefined);
  for (const r of results as { index?: unknown; relevance_score?: unknown }[]) {
    const index = r?.index;
    const score = r?.relevance_score;
    if (typeof index !== "number" || !Number.isInteger(index) || index < 0 || index >= documents.length
      || typeof score !== "number" || !Number.isFinite(score)) {
      throw new RerankFailure("scores");
    }
    scores[index] = score;
  }
  if (scores.some(s => s === undefined)) throw new RerankFailure("scores");
  return scores as number[];
}

type RerankableExplain = { rerankScore: number; blendedScore: number; rerankMode?: "remote"; rerankFusion?: RerankFusion; rrf: { weight: number } };
export type RemoteRerankable = {
  file: string;
  title: string;
  displayPath: string;
  bestChunk: string;
  score: number;
  explain?: RerankableExplain;
};

export type RemoteRerankHooks = {
  onRerankStart?: (chunkCount: number) => void;
  onRerankDone?: (elapsedMs: number) => void;
};

/**
 * `items` are unique files in fused RRF order. The first `topN` are scored and
 * ordered by QMD_RERANK_FUSION: pure = relevance_score descending (ties keep RRF
 * order); rrf = 1/(60+rrfRank) + 1/(60+rerankRank) descending (ranks 1-based
 * within the head; ties to the better rerank rank). Their `score` becomes the
 * relevance score in both modes (so under rrf it need not decrease down the
 * list). The rest follow in RRF order, their score capped at the lowest head
 * score. On any failure `items` is returned unchanged (RRF scores); only the
 * caller's own abort propagates.
 */
export async function remoteRerankOrder<T extends RemoteRerankable>(
  config: RemoteRerankConfig,
  query: string,
  items: T[],
  signal?: AbortSignal,
  hooks?: RemoteRerankHooks,
): Promise<T[]> {
  const head = items.slice(0, config.topN);
  if (head.length === 0) return items;
  const documents = head.map(item => remoteRerankDocText(item, config.docChars));
  hooks?.onRerankStart?.(head.length);
  const start = Date.now();
  let scores: number[];
  try {
    scores = await fetchScores(config, query, documents, signal);
  } catch (error) {
    if (!(error instanceof RerankFailure)) throw error;
    const ms = Date.now() - start;
    hooks?.onRerankDone?.(ms);
    logFailure(error.kind, head.length, ms, error.detail);
    return items;
  }
  const ms = Date.now() - start;
  hooks?.onRerankDone?.(ms);
  logLine(`rerank remote docs=${head.length} ms=${ms}`);

  const byScore = head.map((_, i) => i).sort((a, b) => scores[b]! - scores[a]! || a - b);
  const rerankRank = new Array<number>(head.length);
  byScore.forEach((i, rank) => { rerankRank[i] = rank + 1; });
  // i is the 0-based RRF position within the head.
  const fused = (i: number) => 1 / (60 + i + 1) + 1 / (60 + rerankRank[i]!);
  const order = config.fusion === "pure"
    ? byScore
    : head.map((_, i) => i).sort((a, b) => fused(b) - fused(a) || rerankRank[a]! - rerankRank[b]!);
  const floor = Math.min(...scores);
  const reranked = order.map(i => {
    const item = head[i]!;
    const explain = item.explain ? {
      ...item.explain,
      rerankMode: "remote" as const,
      rerankFusion: config.fusion,
      rerankScore: scores[i]!,
      blendedScore: config.fusion === "pure" ? scores[i]! : fused(i),
      rrf: { ...item.explain.rrf, weight: config.fusion === "pure" ? 0 : 0.5 },
    } : undefined;
    return { ...item, score: scores[i]!, ...(explain ? { explain } : {}) };
  });
  const tail = items.slice(head.length).map(item => {
    const score = Math.min(item.score, floor);
    return {
      ...item,
      score,
      ...(item.explain ? { explain: { ...item.explain, rerankMode: "remote" as const, blendedScore: score } } : {}),
    };
  });
  return [...reranked, ...tail];
}
