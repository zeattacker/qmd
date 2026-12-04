/**
 * Zexus fork switches (dev-v2.9.0-zexus). Read from the environment on every
 * call so long-lived processes and tests see the current value; a malformed
 * value throws instead of silently falling back, because a chunking or format
 * mismatch would put new vectors into a different space than the index holds.
 *
 * - QMD_RERANK=off   no reranker is ever called or loaded (CLI, SDK, MCP, HTTP);
 *                    results keep their fused RRF order and the MCP `rerank`
 *                    argument defaults to false and is ignored when true.
 * - QMD_RERANK=remote the fused list's head is reordered by a remote
 *                    cross-encoder and no local reranker is loaded; see
 *                    src/remote-rerank.ts for the QMD_RERANK_* contract.
 * - QMD_EXPAND=off   no query-expansion model is ever called or loaded; a plain
 *                    query runs as its own lex + vec search.
 * - QMD_EMBED_CHUNK_CHARS / QMD_EMBED_CHUNK_OVERLAP_CHARS
 *                    character chunking for remote (http[s]#model) embeddings;
 *                    default 3600/540 (upstream). The break-point search window
 *                    keeps upstream's 800/3600 ratio.
 * - QMD_EMBED_FORMAT raw (upstream remote default: raw query, "title\ndocument")
 *                    or nomic ("task: search result | query: …" and
 *                    "title: … | text: …", the format qmd 2.5.x used for every
 *                    non-Qwen embed model, bge-m3 included).
 * Chunking and format enter the remote vector-space identity, so changing
 * either one requires `qmd embed -f`, exactly like changing the model.
 */
const OFF_VALUES: Record<string, true> = { off: true, false: true, "0": true, no: true, none: true, disable: true, disabled: true };

export function isRerankDisabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return OFF_VALUES[env.QMD_RERANK?.trim().toLowerCase() ?? ""] === true;
}

export function isExpandDisabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return OFF_VALUES[env.QMD_EXPAND?.trim().toLowerCase() ?? ""] === true;
}

export const UPSTREAM_REMOTE_CHUNK_CHARS = 3600;
const UPSTREAM_REMOTE_CHUNK_WINDOW_CHARS = 800;

export type RemoteChunking = Readonly<{ maxChars: number; overlapChars: number; windowChars: number }>;

function intEnv(env: NodeJS.ProcessEnv, name: string, fallback: number): number {
  const raw = env[name]?.trim();
  if (!raw) return fallback;
  if (!/^\d+$/.test(raw)) throw new Error(`${name} must be a whole number of characters, got "${raw}"`);
  return Number(raw);
}

export function remoteChunking(env: NodeJS.ProcessEnv = process.env): RemoteChunking {
  const maxChars = intEnv(env, "QMD_EMBED_CHUNK_CHARS", UPSTREAM_REMOTE_CHUNK_CHARS);
  // An explicit size without an explicit overlap keeps upstream's 15% overlap.
  const overlapChars = intEnv(env, "QMD_EMBED_CHUNK_OVERLAP_CHARS", Math.floor(maxChars * 0.15));
  // 256 keeps a chunk meaningful; 12000 stays well under the 64 KiB per-input
  // request cap and the BGE-M3 8,192-token ceiling.
  if (maxChars < 256 || maxChars > 12000) throw new Error(`QMD_EMBED_CHUNK_CHARS must be 256..12000, got ${maxChars}`);
  if (overlapChars >= maxChars / 2) throw new Error(`QMD_EMBED_CHUNK_OVERLAP_CHARS must be below half of QMD_EMBED_CHUNK_CHARS, got ${overlapChars}`);
  const windowChars = maxChars === UPSTREAM_REMOTE_CHUNK_CHARS
    ? UPSTREAM_REMOTE_CHUNK_WINDOW_CHARS
    : Math.round(maxChars * UPSTREAM_REMOTE_CHUNK_WINDOW_CHARS / UPSTREAM_REMOTE_CHUNK_CHARS);
  return Object.freeze({ maxChars, overlapChars, windowChars });
}

export type RemoteEmbedFormat = "raw" | "nomic";

export function remoteEmbedFormat(env: NodeJS.ProcessEnv = process.env): RemoteEmbedFormat {
  const raw = env.QMD_EMBED_FORMAT?.trim().toLowerCase();
  if (!raw || raw === "raw") return "raw";
  if (raw === "nomic") return "nomic";
  throw new Error(`QMD_EMBED_FORMAT must be raw or nomic, got "${env.QMD_EMBED_FORMAT}"`);
}

/**
 * Identity suffix of a remote vector space. With every switch at its default
 * this is upstream's exact string, so an unconfigured fork shares stock 2.9.0's
 * vector space and a stock index needs no re-embed.
 */
export function remoteSpaceFormatId(env: NodeJS.ProcessEnv = process.env): string {
  const { maxChars, overlapChars } = remoteChunking(env);
  const format = remoteEmbedFormat(env) === "raw"
    ? "raw-query/title-newline-document"
    : "nomic-query/nomic-title-text-document";
  return `${format}/char${maxChars}-overlap${overlapChars}/v1`;
}
