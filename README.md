# Execution-Aware Text-to-SQL Agent

A Text-to-SQL agent that **tests its own SQL before returning it**. Instead of
trusting the model's first guess, the agent runs the query against a database
sandbox; if the database reports an error, the error is fed back into the model's
context and it rewrites the query - up to 3 times - before escalating to a human.

The point of the project is to measure how much this reflection loop helps:
**Zero-Shot Execution Rate** (works on the first try) vs. **Execution-Aware
Success Rate** (works after up to 3 revisions), plus a **Data Match Rate** that
checks the query returns the *right* data, not just runnable SQL.

## How it works

```
question + schema
       |
       v
  [ LLM writes SQL ]  <----------------------.
       |                                      |
       v                                      | error string
  [ run against sandbox DB ]                  |
       |                                      |
   error? --- yes ---> feed error back -------'   (up to MAX_ATTEMPTS)
       |
       no
       v
  valid SQL + data   (or escalate after 3 failed attempts)
```

- **LLM**: Llama-3 8B, via either **Groq** (cloud free tier, no download) or a
  **local Ollama** (fully offline, zero cost) - both through LangChain, both the
  same model family. Falls back to an offline **mock** if neither is configured, so
  the pipeline and tests always run. Pick with `LLM_PROVIDER` (`auto|groq|ollama|mock`).
- **Sandbox**: in-memory SQLite by default (no setup). Set `DATABASE_URL` to a Neon
  Postgres connection string to run against Neon instead. Each example gets a fresh,
  isolated schema.
- **Data-value hints**: before generating, the agent lists the real values of small
  text columns (region, status, type, ...) alongside the schema, so the model spells
  string literals the way they actually appear in the data. Toggle with
  `DATA_VALUE_HINTS`; see the Results section for the +8-point Data Match effect.
- **Dataset**: [Gretel synthetic Text-to-SQL](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql).
  Every example ships its own `CREATE TABLE` + `INSERT` and a ground-truth query.

## Why an explicit loop instead of a LangChain agent executor

LangChain drives the model and prompts (`ChatOllama`), but the reflect-and-revise
loop is written out plainly in [src/agent.py](src/agent.py) rather than delegated to
an opaque ReAct agent executor. With a local 8B model this is more reliable and far
easier to read, debug, and explain - which is the whole idea of "execution-aware."

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then edit if needed

# For real (non-mock) generation, pick ONE:
#   A) Groq (cloud, free, no download):  set GROQ_API_KEY in .env
#      get a free key at https://console.groq.com
#   B) Local Ollama (offline):  install https://ollama.com then `ollama pull llama3`
# Optional - to use Neon instead of SQLite:
#   set DATABASE_URL in .env
```

## Usage

```bash
# Demo one example with the full reflection trace
python main.py
python main.py --index 7

# Run the benchmark (writes results/ : csv, summary.json, improvement.png)
python benchmark.py

# Web API (for a frontend): serves at http://localhost:8000, docs at /docs
uvicorn api:app --reload

# Tests (offline, no model or DB needed)
pytest
```

## Web API and frontend

[api.py](api.py) exposes the agent over HTTP so a web UI can use it. You send a
question with either a built-in `sample_id` or your own `setup_sql`, and get back the
full reflection trace (every attempt and its error), the final query, and the result
table. Each request runs in its own throwaway in-memory SQLite database.

- `GET /health`, `GET /samples`, `POST /solve` - see [frontend_prompt.md](frontend_prompt.md)
  for the request/response shapes.
- [frontend_prompt.md](frontend_prompt.md) also has a ready-to-paste prompt for
  building the React UI in Lovable, and notes on deploying the backend.

## Metrics

| Metric | Meaning |
| --- | --- |
| Zero-Shot Execution Rate | Query runs on the **first** attempt |
| Execution-Aware Success Rate | Query runs within `MAX_ATTEMPTS` (the loop's payoff) |
| Data Match Rate | Successful query returns the **same rows** as the ground-truth query |
| Escalation Rate | Fraction still broken after all attempts (human-in-the-loop) |

## Results

100 examples from the Gretel dataset, SQLite sandbox, `MAX_ATTEMPTS=3`. Data Match
is scored only over examples whose gold query also runs on the backend (some gold
queries use Postgres-only SQL); that fair denominator is `n` below.

| Config | Zero-Shot EX | Execution-Aware | Data Match | Escalation |
| --- | --- | --- | --- | --- |
| Llama-3.1-**8B** | 85.6% | 86.6% | 56.3% (n=87) | 13.4% |
| 8B + self-consistency (N=3) | 87.6% | 87.6% | 54.0% (n=87) | 12.4% |
| **8B + data-value hints** | 85.6% | 87.6% | **64.4%** (n=87) | 12.4% |
| Llama-3.3-**70B** | 86.6% | **93.8%** | **67.5%** (n=83) | 6.2% |

![Model comparison](assets/model_comparison.png)

On the **hard-query subset** (subqueries, window functions, multiple joins, set
operations, CTEs), the 8B reflection loop lifts execution success **65.5% -> 72.4%**
(+6.9 pts) - far more than on the full set, because hard queries produce the
execution errors the loop exists to fix. (Reproduce with the `COMPLEXITY_FILTER`,
`RUN_LABEL`, `SELF_CONSISTENCY_N`, `GROQ_MODEL` env vars - see `config.py`.)

**What the experiments actually showed (including what didn't work):**

1. **Executable is not the same as correct.** The 8B model writes *runnable* SQL ~87%
   of the time but only ~56% of those return the *right rows*. Execution-awareness is
   a cheap deterministic guardrail against crashes; it does **not** guarantee semantic
   correctness. That gap (Data Match) is the real open problem.
2. **Showing the model the actual data closes most of that gap.** The failure analysis
   found the model was guessing string literals wrong (e.g. `'biosensor development'`
   vs. the stored `'Biosensor Development'`). Listing the real values of small text
   columns in the prompt lifted 8B Data Match **56.3% -> 64.4%** (+8 pts) - nearly
   matching the 70B, for the price of one extra `SELECT DISTINCT` per column. On by
   default (`DATA_VALUE_HINTS`).
3. **The reflection loop pays off most where SQL is hard** (+1 pt overall, +7 pts on
   complex queries) - it can only help when the database actually errors.
4. **Model size beat the decoding tricks.** Moving 8B -> 70B added +7 pts
   execution-aware and +11 pts data match, and halved escalations - though the value
   hints got the cheap 8B most of the way there.
5. **Negative results, kept for honesty:** (a) A longer prompt with explicit rules
   *lowered* 8B accuracy (it confused the small model) and was reverted. (b)
   Self-consistency (sample 3, majority-vote) barely moved execution and slightly
   *hurt* data match at 3x the API cost - it votes for the *popular* result, not the
   *correct* one - so it is off by default.

The failure analysis behind these numbers is in `analyze_failures.py`.

## Layout

```
config.py            all tunables (reads .env)
main.py              single-example demo with the full trace
api.py               FastAPI backend for a web frontend (/samples, /solve)
benchmark.py         runs N examples, computes metrics, writes results/ + chart
analyze_failures.py  buckets WHY Data Match fails (re-runs saved SQL, no LLM calls)
src/
  agent.py           reflection loop + self-consistency + data-match check
  database.py        SQLite / Postgres sandbox (reset, load schema, execute)
  llm.py             SQL generator: Groq or Ollama via LangChain + offline mock
  prompts.py         generation and error-revision prompts
  dataset.py         loads the Gretel dataset (+ optional complexity filter)
tests/               offline behavior tests
```

## Notes

- `MAX_ATTEMPTS` (default 3) and `BENCHMARK_SIZE` (default 100) live in `.env`/`config.py`.
- `notes/` and `results/` are gitignored.
