# ctxmem: a memory hierarchy for agent context

> An agent's context window is like GPU memory: scarce, expensive, and shared by everything the agent reads.
> **ctxmem** manages it the way an inference engine manages its KV cache.

---

## 1. What is this project about?

Most agents today treat context as if it were free. A typical RAG pipeline or MCP server:

- **floods** the context with the top-k chunks of full text on every call (P1),
- **never evicts** anything, so the window only grows,
- **breaks the prompt cache** whenever it rewrites earlier turns (P2),
- **serves stale data** from indexes that keep changing underneath a running agent (P4),
- returns **near-duplicates**, so k slots often hold the same thing k times (P5).

ctxmem is a research prototype that attacks these problems across the whole stack and **measures every
mechanism against a naive baseline**.

### The stress test: reverse engineering compiled code

We picked a domain where all of these problems are at their worst:

| Property | Why it hurts naive systems |
|---|---|
| **Huge** | Every function exists in every build of every release. |
| **Constantly changing** | New releases keep arriving, so a static index goes stale. |
| **Hard ground truth** | We compile the code ourselves, so we know exactly what the right answer is. |

**Corpus:** 7 C libraries (zlib, lz4, cJSON, SQLite, mbedTLS, libxml2, curl), 38 releases, 98 builds
(gcc/clang × O0/O2), giving **99,687 function records** extracted with `objdump`. Addresses are normalized
away, so unchanged code produces byte-identical text.

---

## 2. Our solution

ctxmem works in three layers. Each layer owns the problems it is best placed to solve.

| Problem | Mechanism | Layer | Inference-engine analogy |
|---|---|---|---|
| **P1** Context flooding | Tools return **handles** with one-line listings. Detail is paged in on demand: `summary < code < full`. A `diff` tool compares two variants without loading both. | MCP server | Paged memory + page table |
| **P2** Prompt-cache thrash | The history is append-only. `system` and `tools` stay frozen. Tool output is deterministic. Evictions are batched with high/low watermarks, and evicted results leave their handles behind. | Harness | Prefix / KV-cache reuse |
| **P4** Stale or expensive index | Chunks are **content-addressed** (sha256 of normalized code), so ingest is incremental. Every build is an **MVCC snapshot** and rows carry `[valid_from, valid_to)`. Sessions pin a snapshot, and pages whose lineage changed after the pin are flagged stale. | Vector DB | Copy-on-write, versioned storage |
| **P5** Near-duplicate explosion | Dedup is **version-aware**. Each function family is grouped across versions and builds, and a search returns one representative per family. Hybrid retrieval fuses HNSW vectors with a lexical `tsvector` index via Reciprocal Rank Fusion. | Vector DB + MCP | Deduplicated cache lines |


---

## 3. Results

All numbers below come from the code and scripts in this repo. Everything except the live pilot runs offline
with no LLM.

### 3.1 Incremental ingest (P4): embed only what is new

Code between consecutive releases barely changes, so most of the corpus never needs to be re-embedded.

<p align="center"><img src="docs/img/fig2_incremental_ingest.png" width="820" alt="Incremental ingest results"></p>

- **How much code is unchanged** depends on the project, from 95.5% (cJSON) down to 46.8% (curl). That unchanged
  share is exactly what content-addressing lets us skip.
- Across the whole corpus, ctxmem computes **35,655 embeddings instead of 99,687 (2.8× fewer)**. At the measured
  90 ms per chunk on CPU, that is **53.7 min instead of 150 min**.
- For the newest release (zlib 1.3.1, 116 functions), only **3** functions need embedding.
- Because rows carry validity intervals instead of being overwritten, the index can change underneath a running
  agent without the agent seeing inconsistent data.

### 3.2 Paged results and dedup (P1 + P5): offline, 40 tasks, k = 8, same candidate pool

Both arms search the same candidate pool, so the only difference is what the tool returns.

<p align="center"><img src="docs/img/fig3_offline_context.png" width="820" alt="Offline benchmark: tokens, slot composition, quality"></p>

| Metric | Naive RAG MCP (top-k full code) | ctxmem paged |
|---|---|---|
| Tokens returned, mean | 3,329 | **356 (9.4× fewer)** |
| Tokens returned, p90 | 5,648 | **414 (13.6× fewer)** |
| Distinct functions among 8 results | 2.5 | **8** |
| Release history visible to the agent | 42% | **67.5%** |
| Correct function at rank 1 / in top 8 | 47.5% / 50% | 47.5% / 55% |

- The p90 gap is larger than the mean gap, so paging helps most on the worst queries, which is where a
  context window actually overflows.
- A naive top-8 is mostly the same function repeated across versions and builds (**2.5 distinct out of 8**).
  Version-aware dedup turns every slot into a different function and exposes more of each function's release
  history.
- Retrieval quality is **not worse**: it ties at rank 1 and is slightly better in the top 8. The token savings
  are not bought with accuracy.

### 3.3 Prompt-cache friendliness (P2)

We measure **prefix reuse**: the fraction of each request that is byte-identical to the previous request's
prefix. That fraction is the upper bound of what any KV or prefix cache can reuse, and it can be measured
independently of the provider. In a 16-turn smoke run on NIM (Nemotron 3 Ultra), prefix reuse was **90%**, and
the provider itself reported cache hits of up to 8.7k tokens per request.

### 3.4 Live agent pilot

**Setup:** NVIDIA NIM, `nvidia/nemotron-3-ultra-550b-a55b`, 10 tasks × 4 arms. The arms are `naive` and `paged`,
each crossed with no eviction or watermark eviction (24k → 12k estimated tokens). On the paged arm, an evicted
result leaves its handles behind, so the agent can recover it with one `expand` call. On the naive arm, the
evicted content is simply gone.

<p align="center"><img src="docs/img/fig4_live_pilot.png" width="820" alt="Live pilot: tokens per turn, peak prompt, prefix reuse"></p>

| Arm | Completed runs | Prompt tokens per turn | Peak prompt | Prefix reuse |
|---|---|---|---|---|
| naive | 6 | 31,941 | 61,290 | 0.88 |
| **paged** | 5 | **6,440 (5.0× less)** | **11,760 (5.2× less)** | 0.90 |
| naive+evict | 4 | 22,096 | 36,067 | 0.85 |
| paged+evict | 4 | 6,290 | 10,801 | 0.91 |

- **Paging cuts the context an agent carries by about 5×**, and it does so without hurting prefix reuse
  (0.90 vs 0.88).
- **Eviction on the naive arm is a trade-off.** It lowers the peak from 61k to 36k tokens, but the evicted
  content is lost and prefix reuse drops.
- **On the paged arm the context almost never reaches the watermark** (0 evictions), so paging makes eviction
  largely unnecessary. Even paged *without* eviction stays far below naive *with* eviction.

---

## 4. Results

1. **Context is a managed resource, and managing it works.** Handles plus paging give **9 to 14× fewer tokens
   per tool call** offline and **about 5× smaller prompts** in a live agent loop.
2. **Version-aware dedup fixes a hidden failure.** Naive top-k retrieval on versioned data returns the same
   function over and over (2.5 distinct out of 8).
3. **Content addressing makes changing data cheap.** Re-embedding drops 2.8×, and 97% for the newest zlib release.
4. **Paging mostly removes the need for eviction**, and when eviction does happen, handles make it recoverable.

---

## 6. Run it

```bash
scripts/setup_wsl_sudo.sh        # one-time privileged setup (postgres role/db, pgvector, venv, cmake)
scripts/setup_venv.sh            # venv in ~/ctxmem/.venv
corpus/build.sh                  # build the 98-build corpus
python3 src/ctxmem/ingest/extract.py ~/ctxmem/corpus ~/ctxmem/functions.jsonl
ctxmem init-db && ctxmem ingest && ctxmem stats      # P4
ctxmem tasks --n 40 && ctxmem offline                # P1/P5 (free)
ctxmem run-nim --model nvidia/nemotron-3-ultra-550b-a55b --n 10   # live pilot (NIM free tier)
python3 scripts/summarize_runs.py ~/ctxmem/runs_nim.jsonl
```

**MCP server:** `CTXMEM_MODE=paged|naive python -m ctxmem.mcp_server` (stdio). Tools: `search`, `expand`, `diff`,
`working_set`, `changes_since`. Scripts `serve_http.sh` and `test_http.sh` run it over streamable HTTP with a
bearer token.
