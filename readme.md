# 🏢 ARIA — Enterprise Decision Intelligence & Agentic Analytics Platform

**ARIA** (Agentic Reasoning & Intelligence Architecture) is a stateful multi-agent analytics system built on
LangGraph. It routes natural-language questions to a Text-to-SQL agent, a hybrid-retrieval (RAG) agent or a
conversation agent, checks every answer with a critic that can send it back for one corrected attempt, and
logs per-request telemetry to a Gradio dashboard.

- **Core ARIA**: [`ARIA_Enterprise_Intelligence_Platform.ipynb`](ARIA_Enterprise_Intelligence_Platform.ipynb), the main project, evaluated below.
- **Extended edition**: [`ARIA_Enterprise_Intelligence_Platform_Extended.ipynb`](ARIA_Enterprise_Intelligence_Platform_Extended.ipynb), which adds the Crunchbase dataset (1.3M rows across 9 tables), 7 routes, anomaly detection and forecasting. See [Extended edition](#extended-edition).

---

## Results

Measured with [`eval/eval_core.py`](eval/eval_core.py). Full write-up with caveats: [`eval/RESULTS.md`](eval/RESULTS.md).

| Component | Metric | Result | Test set |
|---|---|---|---|
| Text-to-SQL | Answer accuracy vs. gold SQL | **100%** (15/15) | 15 analytical questions |
| Intent router | Routing accuracy | **93.3%** (28/30) | 30 labeled queries |
| Hybrid retrieval (FAISS + BM25 + RRF) | Hit@1 / MRR | **96.7% / 0.98** | 30 labeled queries (BM25 alone: 76.7%) |
| Critic-Validator | Answers sent back for retry | **100% → 60%** after giving the critic full evidence | 15 SQL questions |
| End-to-end | Median latency | **19.4 s → 9.4 s** after the same fix | 23 requests |

The test sets are small (15–30 queries) and run on demo-scale data, and on this 10-document knowledge base hybrid
retrieval ties dense-only retrieval. `RESULTS.md` covers these limits and the bugs the evaluation surfaced.

---

## Architecture

```
User Query
    │
    ▼
Intent Router  (fast model)
    ├── analytics ──► Text-to-SQL Agent ──► enterprise_intelligence.db (read-only)
    ├── rag       ──► Hybrid RAG Agent  ──► FAISS + BM25 → Reciprocal Rank Fusion
    └── general   ──► Conversation Agent
            │
            ▼
    Critic / Validator  ──► fail? ──► back to the same agent once, with the critic's issues
            │                          folded into the prompt (analytics / rag only)
            ▼
    Telemetry Node  ──► latency split · estimated tokens · route · confidence · retries
            │
            ▼
    Gradio dashboard (chat · analytics · observability)
```

### Components

**Intent router.** A small, fast model classifies each query into `analytics`, `rag` or `general`. Invalid outputs fall back to `general`.

**Text-to-SQL agent.** The schema, including column types and two sample rows per table, is read from SQLite at startup and injected into the prompt. Generated SQL runs on a **read-only** connection, and a second LLM call turns the result into an insight.

**Hybrid retrieval.** Dense FAISS search (`all-MiniLM-L6-v2`) and sparse BM25 rankings are merged with Reciprocal Rank Fusion (`Σ 1/(60 + rank)`). RRF is rank-based, so it doesn't need FAISS distances and BM25 scores on the same scale.

**Critic-Validator self-correction loop.** The critic receives the user's question, the full answer, the SQL query and result, and (for RAG) the retrieved context. It returns pass/fail, a confidence score and a list of issues. When a check fails, the analytics or RAG agent regenerates once with those issues in its prompt. If the critic itself errors, the answer is let through ("fail-open") so a correct answer is never blocked.

**Telemetry.** Every request logs its route, total / retrieval / SQL / LLM latency, estimated tokens, confidence, sources cited, validator verdict and retry count. These records feed the dashboard's observability tab.

---

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file (it is git-ignored):

```env
GROQ_API_KEY=your_groq_api_key
# Optional: override models (defaults shown)
ARIA_MAIN_MODEL=openai/gpt-oss-120b
ARIA_FAST_MODEL=openai/gpt-oss-20b
```

In **Colab**, add `GROQ_API_KEY` under *Secrets* instead. Get a free key at [console.groq.com](https://console.groq.com).

Run all cells of `ARIA_Enterprise_Intelligence_Platform.ipynb`. The last cell launches the dashboard.

> **Models:** ARIA was built on LLaMA 3.3 70B / 3.1 8B, which Groq has since retired. It now defaults to `gpt-oss-120b` (SQL, answers) and `gpt-oss-20b` (router, critic). Both can be changed through the environment variables above.

### Reproduce the evaluation

```bash
python eval/eval_core.py ARIA_Enterprise_Intelligence_Platform.ipynb retrieval  # offline, no API key
python eval/eval_core.py ARIA_Enterprise_Intelligence_Platform.ipynb all        # routing + end-to-end
python eval/eval_core.py ARIA_Enterprise_Intelligence_Platform.ipynb e2e        # end-to-end only
```

A full run makes about 100 calls to each model. That matches Groq's free tier of 100 requests per day per model, so use `e2e` to stay under it.

---

## Data

**Core ARIA** builds its own SQLite database (`startup_funding`, `sales_pipeline`) and a 10-document knowledge base when the notebook runs, so it needs no downloads.

**Extended edition** uses the Crunchbase startup dataset (objects, acquisitions, IPOs, people, relationships, offices, milestones, degrees, funds). The raw CSVs are too large for the repository and are attached to the [`data-v1` release](../../releases/tag/data-v1) as `raw.zip`. The notebook downloads and extracts it into `data/raw/` automatically. To set it up manually, download `raw.zip` from the release and unzip it into `data/`.

---

## Extended edition

Built on top of core ARIA with AI assistance:

| | Core | Extended |
|---|---|---|
| Databases | 1 (2 tables) | 2 (+9 Crunchbase tables, ~1.34M rows, 18 indexes) |
| Routes | 3 | 7 (+forecasting, anomaly, investor, ecosystem) |
| RAG corpus | 10 docs | + ~3,400 startup / investor narratives from Crunchbase |
| Text-to-SQL | Single DB | Dual-DB auto-detection + 2-retry SQL error correction |
| Anomaly detection | — | Ops z-score, sector peer-group funding z-score, acquirer deal-velocity |
| Forecasting | — | Linear-trend KPI and sector funding forecasts |
| Dashboard | 3 tabs | 6 tabs |

---

## Project structure

```
├── ARIA_Enterprise_Intelligence_Platform.ipynb            ← core ARIA
├── ARIA_Enterprise_Intelligence_Platform_Extended.ipynb   ← extended edition
├── eval/
│   ├── eval_core.py         ← evaluation harness (retrieval, routing, Text-to-SQL, critic)
│   ├── RESULTS.md           ← results and caveats
│   └── results/*.json       ← raw outputs
├── requirements.txt
└── .env                     ← your API key (not committed)
```

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph `StateGraph` + `MemorySaver` |
| LLMs | Groq · `gpt-oss-120b` (main) · `gpt-oss-20b` (router / critic) |
| Dense retrieval | FAISS · `all-MiniLM-L6-v2` |
| Sparse retrieval | `rank-bm25` (BM25Okapi) |
| Fusion | Reciprocal Rank Fusion (k = 60) |
| Storage | SQLite |
| Dashboard | Gradio · Plotly |

## License

MIT
