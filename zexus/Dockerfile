# syntax=docker/dockerfile:1
# Zexus QMD image: tobi/qmd v2.9.0 + the dev-v2.9.0-zexus patches, CPU-only, slim.
# Build (repo root as context):
#   docker buildx build --platform linux/arm64 --build-arg QMD_COMMIT=$(git rev-parse --short HEAD) \
#     -f zexus/Dockerfile --load -t zexus-qmd-trial:2.9.0-z2 .
# The image is only produced when test/zexus-fork.test.ts passes (stage `test`).

FROM node:24-bookworm-slim AS toolchain
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 make g++ ca-certificates >/dev/null \
    && rm -rf /var/lib/apt/lists/*

FROM toolchain AS deps
# pnpm 10: still reads package.json "pnpm.onlyBuiltDependencies" (pnpm 11+ ignores it).
RUN npm i -g --no-fund --no-audit pnpm@10 >/dev/null
WORKDIR /src
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile --ignore-scripts --shamefully-hoist \
    && pnpm rebuild better-sqlite3 esbuild node-llama-cpp tree-sitter-go tree-sitter-python tree-sitter-rust tree-sitter-typescript

FROM deps AS build
ARG QMD_COMMIT=unknown
COPY . .
RUN node scripts/build.mjs \
    && printf '{\n  "commit": "%s",\n  "builtAt": "%s"\n}\n' "$QMD_COMMIT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > dist/cli/build-info.json

FROM build AS test
ENV CI=true
RUN node ./node_modules/vitest/vitest.mjs run --reporter=dot test/zexus-fork.test.ts && touch /tmp/zexus-tests-passed

FROM build AS pack
RUN npm pack --ignore-scripts --pack-destination /tmp >/dev/null && ls /tmp/tobilu-qmd-*.tgz

FROM toolchain AS install
COPY --from=test /tmp/zexus-tests-passed /tmp/
COPY --from=pack /tmp/tobilu-qmd-2.9.0.tgz /tmp/
RUN npm i -g --no-fund --no-audit /tmp/tobilu-qmd-2.9.0.tgz

FROM node:24-bookworm-slim
ARG QMD_COMMIT=unknown
LABEL org.opencontainers.image.source="https://github.com/zeattacker/qmd" \
      org.opencontainers.image.version="2.9.0-z2" \
      org.opencontainers.image.revision="$QMD_COMMIT" \
      com.zexus.qmd.branch="dev-v2.9.0-zexus"
COPY --from=install /usr/local/lib/node_modules/@tobilu/qmd /app
# Zexus defaults: no local reranker and no expansion model, ever. A container may
# set QMD_RERANK=remote + QMD_RERANK_URL to rerank with the zexus-rerank service. Chunking and embed
# format are set per container (QMD_EMBED_CHUNK_CHARS, QMD_EMBED_FORMAT): they
# define the vector space, so they belong next to models.embed, not in the image.
ENV HOME=/home/node QMD_RERANK=off QMD_EXPAND=off
WORKDIR /collections
EXPOSE 8282
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=5 \
  CMD ["node", "-e", "fetch('http://localhost:8282/health').then(r=>process.exit(r.ok?0:1),()=>process.exit(1))"]
ENTRYPOINT ["node", "/app/dist/cli/qmd.js"]
CMD ["mcp", "--http", "--port", "8282"]
