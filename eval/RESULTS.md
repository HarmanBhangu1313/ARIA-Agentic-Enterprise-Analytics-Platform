# Core ARIA — Evaluation Results

Run with `eval/eval_core.py` against `ARIA_Enterprise_Intelligence_Platform.ipynb`
(Groq `openai/gpt-oss-120b` main model, `openai/gpt-oss-20b` router/critic), December 2026.

| Area | Metric | Result | Test set |
|---|---|---|---|
| Hybrid retrieval (FAISS + BM25 + RRF) | Hit@1 / MRR | **96.7% / 0.98** | 30 labeled queries, 10 docs (16 chunks) |
| ↳ BM25 alone | Hit@1 / MRR | 76.7% / 0.83 | same |
| ↳ FAISS alone | Hit@1 / MRR | 96.7% / 0.98 | same |
| Intent router | Accuracy | **93.3%** (28/30) | 30 labeled queries (analytics 100%, rag 83%, general 100%) |
| Text-to-SQL | Answer accuracy vs. gold SQL | **100%** (15/15) | 15 questions over 2 tables |
| Text-to-SQL | Execution success | 100% (15/15) | same |
| Telemetry | Requests logged | 23/23 | all end-to-end runs |

## Critic / validator: before vs. after the evidence fix

The critic originally saw only 600 chars of the answer and 300 chars of the SQL result, and
never the user's question or the RAG context. It now gets all of them (capped at 3,000 chars).

| | Before | After |
|---|---|---|
| SQL answers sent back for retry | 15/15 (100%) | **9/15 (60%)** |
| Overall critic pass rate (23 requests) | 39.1% | **60.9%** |
| Median end-to-end latency | 19.4 s | **9.4 s** |
| SQL answer accuracy | 100%* | 100% |

\* re-graded on a clean DB; see the duplicate-rows bug below. The "before" run used that
duplicated DB, so this is not a perfectly controlled A/B.

**What the critic flags now:** concrete arithmetic errors in the written analysis, e.g. a stage
share reported as 25% when it is 14/60 = 23%. The SQL was correct in all 15 cases; the errors
come from the formatter LLM computing its own percentages. Of the 9 flagged answers, 3 passed
after the one allowed retry and 6 were still flagged. Pushing derived figures into SQL (instead
of letting the formatter compute them) is the obvious next fix.

## Caveats
- Small test sets (15–30 queries) on synthetic tables and a 10-doc corpus.
- On this corpus hybrid retrieval ties dense-only retrieval; its gain is over BM25.
- In the end-to-end sample, 5 of 8 knowledge-base questions were routed to analytics/general:
  the router prompt doesn't tell it what the knowledge base covers.

## Bugs found by this evaluation (fixed)
- `build_enterprise_db()` appended a full second copy of every row on each re-run
  (`INSERT OR IGNORE` with no unique key), silently inflating every SUM/COUNT.
- Groq retired `llama-3.3-70b-versatile` / `llama-3.1-8b-instant`; models are now configurable
  via `ARIA_MAIN_MODEL` / `ARIA_FAST_MODEL`.
- Critic evidence truncation (above).

Raw outputs: `results/core_retrieval.json`, `results/core_all_duplicated_db.json` (before),
`results/core_e2e.json` (after).
