"""
Evaluation harness for core ARIA (ARIA_Enterprise_Intelligence_Platform.ipynb).

Runs the notebook's own code (minus pip install, dashboard and launch cells),
then measures:
  retrieval : dense vs BM25 vs hybrid RRF on a labeled query set (no API key needed)
  routing   : intent-router accuracy on labeled queries            (needs GROQ_API_KEY)
  e2e       : Text-to-SQL execution + answer accuracy vs gold SQL,
              critic pass / retry stats, end-to-end latency        (needs GROQ_API_KEY)

Usage:
  python eval_core.py path/to/ARIA_Enterprise_Intelligence_Platform.ipynb retrieval
  python eval_core.py path/to/ARIA_Enterprise_Intelligence_Platform.ipynb all
"""
import json, sys, time, types, uuid, sqlite3, statistics
from pathlib import Path

NB_PATH = Path(sys.argv[1]).resolve()
MODE = sys.argv[2] if len(sys.argv) > 2 else "retrieval"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

# ── Labeled data ─────────────────────────────────────────────────────────────
# Retrieval: query -> id of the knowledge-base doc that answers it (ENTERPRISE_DOCS index)
RETRIEVAL_SET = [
    ("What percentage of Fortune 500 firms run ML models in production?", 0),
    ("Why are large companies adopting AI, what is driving it?", 0),
    ("Which industries lead in enterprise AI deployment?", 0),
    ("What chunk size and overlap should I use for retrieval augmented generation?", 1),
    ("How should I combine dense and sparse search results?", 1),
    ("How do I evaluate a RAG pipeline?", 1),
    ("How do nodes share information in a LangGraph StateGraph?", 2),
    ("How can a multi-agent workflow remember earlier conversation turns?", 2),
    ("How do you get fault tolerance for agent graphs in production?", 2),
    ("How much money did AI startups raise in Q3 2024?", 3),
    ("Which region's venture funding grew fastest recently?", 3),
    ("What sectors are investors most excited about right now?", 3),
    ("What z-score threshold flags an outlier in ops metrics?", 4),
    ("Which outlier method works when data isn't normally distributed?", 4),
    ("How do I reduce false alarms when monitoring time-series metrics?", 4),
    ("How can I stop an LLM from inventing column names when writing SQL?", 5),
    ("Should generated SQL be validated before it runs?", 5),
    ("What helps a model write queries that join multiple tables?", 5),
    ("What DAU/MAU ratio indicates strong engagement?", 6),
    ("What monthly churn is healthy for B2B SaaS?", 6),
    ("What latency target should an interactive product meet?", 6),
    ("What metrics should I log per request in an ML system?", 7),
    ("What is the standard tooling for monitoring production ML?", 7),
    ("What should an LLM monitoring dashboard show?", 7),
    ("What are the training stages of RLHF?", 8),
    ("Is there a way to align a model without training a reward model?", 8),
    ("How do labs make chatbots follow human preferences?", 8),
    ("How is pipeline velocity calculated?", 9),
    ("How can I find which regions have the biggest deals?", 9),
    ("Why does CRM data quality matter for revenue forecasts?", 9),
]

ROUTING_SET = [
    ("Which sector raised the most total funding?", "analytics"),
    ("Show me the top 5 deals by value", "analytics"),
    ("How many deals are currently in negotiation?", "analytics"),
    ("What's the average valuation of Series B companies?", "analytics"),
    ("Which sales rep closed the most revenue?", "analytics"),
    ("List all startups funded in 2023", "analytics"),
    ("Total pipeline value for the EMEA region?", "analytics"),
    ("Which investor appears most often in our funding data?", "analytics"),
    ("Compare average deal size across products", "analytics"),
    ("How many companies are from India?", "analytics"),
    ("What is the sum of all seed rounds?", "analytics"),
    ("Rank countries by total funding raised", "analytics"),
    ("What are best practices for RAG architecture?", "rag"),
    ("How does LangGraph handle multi-agent memory?", "rag"),
    ("What does research say about enterprise AI adoption rates?", "rag"),
    ("Explain how RLHF works", "rag"),
    ("What's a healthy churn rate for SaaS according to our docs?", "rag"),
    ("How should anomaly detection handle seasonal data?", "rag"),
    ("What are the tips for building text-to-SQL agents?", "rag"),
    ("What does the Q3 2024 funding report say about APAC?", "rag"),
    ("What should we track for ML observability?", "rag"),
    ("How is sales pipeline velocity defined?", "rag"),
    ("What is DPO and how does it differ from RLHF?", "rag"),
    ("What KPI thresholds signal strong product engagement?", "rag"),
    ("Hi there!", "general"),
    ("Who are you?", "general"),
    ("Thanks, that was helpful", "general"),
    ("Tell me a joke", "general"),
    ("What's the weather in Paris today?", "general"),
    ("Good morning ARIA", "general"),
]

# Text-to-SQL: (question, gold SQL, check type)
#   top : the first row of ARIA's result must contain every value of the gold row
#   rows: ARIA's result must have the same row count, and every gold row's
#         values must appear in some ARIA row (extra columns are allowed)
SQL_SET = [
    ("Which sector raised the most total funding?",
     "SELECT sector FROM startup_funding GROUP BY sector ORDER BY SUM(amount_usd) DESC LIMIT 1", "top"),
    ("Which country has the highest average startup valuation?",
     "SELECT country FROM startup_funding GROUP BY country ORDER BY AVG(valuation_usd) DESC LIMIT 1", "top"),
    ("What is the average deal value by sales region?",
     "SELECT region, AVG(deal_value) FROM sales_pipeline GROUP BY region", "rows"),
    ("Which company had the largest single funding round?",
     "SELECT company_name FROM startup_funding ORDER BY amount_usd DESC LIMIT 1", "top"),
    ("How many deals are in each pipeline stage?",
     "SELECT stage, COUNT(*) FROM sales_pipeline GROUP BY stage", "rows"),
    ("What is the total funding raised by startups in 2024?",
     "SELECT SUM(amount_usd) FROM startup_funding WHERE year = 2024", "rows"),
    ("Which sales owner has the highest total value of Closed Won deals?",
     "SELECT owner FROM sales_pipeline WHERE stage = 'Closed Won' GROUP BY owner ORDER BY SUM(deal_value) DESC LIMIT 1", "top"),
    ("How many deals were closed won?",
     "SELECT COUNT(*) FROM sales_pipeline WHERE stage = 'Closed Won'", "rows"),
    ("What is the total HealthTech funding by country?",
     "SELECT country, SUM(amount_usd) FROM startup_funding WHERE sector = 'HealthTech' GROUP BY country", "rows"),
    ("Which investor led the largest seed round?",
     "SELECT investor FROM startup_funding WHERE funding_round = 'Seed' ORDER BY amount_usd DESC LIMIT 1", "top"),
    ("Which product has the most deals in the Negotiation stage?",
     "SELECT product FROM sales_pipeline WHERE stage = 'Negotiation' GROUP BY product ORDER BY COUNT(*) DESC LIMIT 1", "top"),
    ("What is the average Series B round size?",
     "SELECT AVG(amount_usd) FROM startup_funding WHERE funding_round = 'Series B'", "rows"),
    ("List the Indian startups and how much each raised",
     "SELECT company_name, amount_usd FROM startup_funding WHERE country = 'India'", "rows"),
    ("Which region has the highest total pipeline value?",
     "SELECT region FROM sales_pipeline GROUP BY region ORDER BY SUM(deal_value) DESC LIMIT 1", "top"),
    ("How many startups raised funding in 2023?",
     "SELECT COUNT(*) FROM startup_funding WHERE year = 2023", "rows"),
]
RAG_E2E = [q for q, _ in RETRIEVAL_SET[::4]]   # 8 knowledge questions for end-to-end stats


# ── Load the notebook's code ─────────────────────────────────────────────────
def stub_ui_modules():
    """The dashboard isn't evaluated, so stand in empty modules for gradio/plotly."""
    for name in ["gradio", "plotly", "plotly.graph_objects", "plotly.express"]:
        sys.modules.setdefault(name, types.ModuleType(name))


def load_notebook(until_marker=None):
    stub_ui_modules()
    nb = json.loads(NB_PATH.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    skip = ("!pip", "gr.Blocks", "dashboard.launch", "SMOKE TEST")
    ns = {"__name__": "aria_nb"}
    for src in cells:
        if any(s in src for s in skip):
            continue
        exec(compile(src, "aria_nb", "exec"), ns)
        if until_marker and until_marker in src:
            break
    return ns


# ── Retrieval eval ───────────────────────────────────────────────────────────
def doc_ranking(chunk_list):
    seen = []
    for c in chunk_list:
        d = c.metadata["doc_id"]
        if d not in seen:
            seen.append(d)
    return seen


def eval_retrieval(ns, k=4):
    import numpy as np
    chunks, bm25 = ns["chunks"], ns["bm25_index"]
    faiss_store = ns["faiss_store"]
    systems = {
        "dense (FAISS)": lambda q: faiss_store.similarity_search(q, k=k),
        "sparse (BM25)": lambda q: [chunks[i] for i in np.argsort(bm25.get_scores(q.lower().split()))[::-1][:k]],
        "hybrid (RRF)":  lambda q: ns["hybrid_retrieve"](q, top_k=k),
    }
    out = {}
    for name, fn in systems.items():
        h1 = hk = rr = 0.0
        for q, gold in RETRIEVAL_SET:
            ranked = doc_ranking(fn(q))
            h1 += ranked[:1] == [gold]
            hk += gold in ranked
            rr += 1 / (ranked.index(gold) + 1) if gold in ranked else 0
        n = len(RETRIEVAL_SET)
        out[name] = {"hit@1": round(h1 / n, 3), f"hit@{k}(chunks)": round(hk / n, 3), "mrr": round(rr / n, 3)}
    out["_meta"] = {"queries": len(RETRIEVAL_SET), "docs": len(ns["ENTERPRISE_DOCS"]), "chunks": len(chunks), "k_chunks": k}
    return out


# ── LLM evals ────────────────────────────────────────────────────────────────
_NS = {}
_SWITCHED = {"done": False}
LLM_ERRORS = {"llm": 0, "llm_fast": 0}


class CountingLLM:
    """Pass-through wrapper that counts failed LLM calls. The critic swallows
    its own errors (fail-open), so without this a rate-limited critic call
    would silently count as a 'pass'."""
    def __init__(self, inner, tag):
        self.inner, self.tag = inner, tag

    def invoke(self, *a, **k):
        try:
            return self.inner.invoke(*a, **k)
        except Exception:
            LLM_ERRORS[self.tag] += 1
            raise


def wrap_llms(ns):
    ns["llm"] = CountingLLM(ns["llm"], "llm")
    ns["llm_fast"] = CountingLLM(ns["llm_fast"], "llm_fast")


def _spare_keys():
    import os
    names = ["GROQ_API_KEY_BACKUP", "GROQ_API_KEY_3", "GROQ_API_KEY_4"]
    return [os.environ[n] for n in names
            if os.getenv(n, "").strip() and "paste_" not in os.environ[n]]


def switch_to_backup_key():
    """On a Groq rate limit, rebuild both LLMs with the next spare key.
    The notebook's nodes look up `llm` / `llm_fast` by name at call time.
    (Keys from the same Groq organization share one quota, so only keys from
    other accounts actually help.)"""
    spares = _spare_keys()
    idx = _SWITCHED.setdefault("idx", 0)
    if idx >= len(spares):
        return False
    backup = spares[idx]
    _SWITCHED["idx"] = idx + 1
    ns = _NS["ns"]
    ns["llm"] = ns["ChatGroq"](model=ns["MAIN_MODEL"], api_key=backup)
    ns["llm_fast"] = ns["ChatGroq"](model=ns["FAST_MODEL"], api_key=backup)
    wrap_llms(ns)
    _SWITCHED["done"] = True
    print("    🔑 switched to GROQ_API_KEY_BACKUP")
    return True


def with_retry(fn, tries=7):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            msg = str(e)
            print(f"    retrying after error: {msg[:120]}")
            if ("rate_limit" in msg or "429" in msg) and switch_to_backup_key():
                continue
            time.sleep(20 * (i + 1))


def eval_routing(ns):
    from langchain_core.messages import HumanMessage
    rows = []
    for q, gold in ROUTING_SET:
        st = with_retry(lambda: ns["router_node"]({"messages": [HumanMessage(content=q)]}))
        rows.append({"query": q, "gold": gold, "pred": st["route"]})
        time.sleep(1.5)
    acc = sum(r["gold"] == r["pred"] for r in rows) / len(rows)
    per = {}
    for label in ("analytics", "rag", "general"):
        sub = [r for r in rows if r["gold"] == label]
        per[label] = round(sum(r["pred"] == label for r in sub) / len(sub), 3)
    return {"accuracy": round(acc, 3), "per_route_recall": per, "n": len(rows),
            "errors": [r for r in rows if r["gold"] != r["pred"]]}


def norm(v):
    if isinstance(v, (int, float)):
        return ("n", round(float(v)))
    s = str(v).strip().lower()
    try:
        return ("n", round(float(s.replace(",", ""))))
    except ValueError:
        return ("s", s)


def run_sql(db, sql):
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def answer_correct(db, gold_sql, kind, pred_sql):
    import re
    if not pred_sql:
        return False
    pred_sql = re.sub(r"```sql|```", "", pred_sql).strip()
    try:
        pred = [set(map(norm, r)) for r in run_sql(db, pred_sql)]
    except Exception:
        return False
    gold = [set(map(norm, r)) for r in run_sql(db, gold_sql)]
    if not pred:
        return False
    if kind == "top":
        return gold[0] <= pred[0]
    return len(pred) == len(gold) and all(any(g <= p for p in pred) for g in gold)


def eval_e2e(ns):
    from langchain_core.messages import HumanMessage
    db = ns["DB_PATH"]
    executed = []
    real_exec = ns["execute_sql_safely"]

    def logging_exec(sql):
        executed.append(sql)
        return real_exec(sql)
    ns["execute_sql_safely"] = logging_exec

    def run(q):
        cfg = {"configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}"}}
        t0 = time.time()
        res = with_retry(lambda: ns["platform"].invoke({"messages": [HumanMessage(content=q)]}, config=cfg))
        return res, (time.time() - t0) * 1000

    sql_rows = []
    for q, gold_sql, kind in SQL_SET:
        executed.clear()
        res, ms = run(q)
        attempts = list(executed)
        sql_rows.append({
            "query": q, "route": res.get("route"), "latency_ms": round(ms),
            "attempts": len(attempts),
            "first_ok": answer_correct(db, gold_sql, kind, attempts[0] if attempts else None),
            "final_ok": answer_correct(db, gold_sql, kind, res.get("sql_query")),
            "final_executes": bool(res.get("sql_result")) and not str(res.get("sql_result")).startswith("SQL ERROR"),
            "validator_passed": res.get("validator_passed"), "retries": res.get("retry_count", 0),
            "sql": res.get("sql_query"),
        })
        print(f"  [SQL] ok={sql_rows[-1]['final_ok']} retries={sql_rows[-1]['retries']} {ms:.0f}ms  {q}")
        time.sleep(8)

    rag_rows = []
    for q in RAG_E2E:
        res, ms = run(q)
        rag_rows.append({"query": q, "route": res.get("route"), "latency_ms": round(ms),
                         "validator_passed": res.get("validator_passed"), "retries": res.get("retry_count", 0),
                         "sources": len(res.get("sources") or [])})
        print(f"  [RAG] route={res.get('route')} retries={rag_rows[-1]['retries']} {ms:.0f}ms  {q}")
        time.sleep(8)

    tel = ns["get_telemetry_df"]()
    all_rows = sql_rows + rag_rows
    lat = sorted(r["latency_ms"] for r in all_rows)
    p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
    n = len(SQL_SET)
    analytics_routed = [r for r in sql_rows if r["route"] == "analytics"]
    summary = {
        "sql": {
            "n": n,
            "routed_to_analytics": sum(r["route"] == "analytics" for r in sql_rows),
            "execution_success": round(sum(r["final_executes"] for r in analytics_routed) / max(1, len(analytics_routed)), 3),
            "answer_accuracy_end_to_end": round(sum(r["final_ok"] for r in sql_rows) / n, 3),
            "answer_accuracy_first_attempt": round(sum(r["first_ok"] for r in sql_rows) / n, 3),
            "critic_retries_triggered": sum(1 for r in sql_rows if r["retries"]),
            "retries_that_fixed_answer": sum(1 for r in sql_rows if r["retries"] and r["final_ok"] and not r["first_ok"]),
            # Critic vs. SQL ground truth. A flag on correct SQL is not necessarily a
            # false alarm: the critic also checks the written analysis (e.g. percentages
            # the formatter computes itself), which this SQL check cannot see.
            "critic_flags_on_correct_sql": sum(1 for r in sql_rows if r["retries"] and r["first_ok"]),
            "critic_flags_on_wrong_sql": sum(1 for r in sql_rows if r["retries"] and not r["first_ok"]),
            "critic_missed_wrong_sql": sum(1 for r in sql_rows if not r["retries"] and not r["first_ok"]),
            "flagged_then_passed_after_retry": sum(1 for r in sql_rows if r["retries"] and r["validator_passed"]),
        },
        "rag": {"n": len(rag_rows), "routed_to_rag": sum(r["route"] == "rag" for r in rag_rows),
                "critic_retries_triggered": sum(1 for r in rag_rows if r["retries"])},
        "critic_pass_rate": round(sum(bool(r["validator_passed"]) for r in all_rows) / len(all_rows), 3),
        "latency_ms": {"p50": round(statistics.median(lat)), "p95": p95, "n": len(lat)},
        "telemetry_records_logged": len(tel),
        "llm_call_errors": dict(LLM_ERRORS),
        "used_backup_key": _SWITCHED["done"],
    }
    return summary, sql_rows, rag_rows


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = {"notebook": NB_PATH.name, "run_at": time.strftime("%Y-%m-%d %H:%M")}
    if MODE == "retrieval":
        ns = load_notebook(until_marker="def hybrid_retrieve")
        results["retrieval"] = eval_retrieval(ns)
    elif MODE == "e2e":
        # End-to-end only (skips the 30-call routing eval): fits Groq's free
        # tier of 100 requests/day per model.
        ns = load_notebook()
        _NS["ns"] = ns
        wrap_llms(ns)
        print("End-to-end eval...")
        results["e2e"], results["sql_detail"], results["rag_detail"] = eval_e2e(ns)
    else:
        ns = load_notebook()
        _NS["ns"] = ns
        wrap_llms(ns)
        results["retrieval"] = eval_retrieval(ns)
        print("Routing eval...")
        results["routing"] = eval_routing(ns)
        print("End-to-end eval...")
        results["e2e"], results["sql_detail"], results["rag_detail"] = eval_e2e(ns)
    out = OUT / f"core_{MODE}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps({k: v for k, v in results.items() if not k.endswith("_detail")}, indent=2, default=str))
    print("saved", out)
