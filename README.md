# Execution-Aware Text-to-SQL Agent

A Text-to-SQL agent that **tests its own SQL before returning it** and **refuses to
run anything that isn't a read-only query**. Instead of trusting the model's first
guess, the agent picks the tables the question needs, generates SQL, checks it with
a read-only guardrail, runs it against a database sandbox, and - when the database
reports an error - feeds that error back to the model to rewrite the query, up to 3
times, before escalating to a human.

It's evaluated two ways: on the toy [Gretel](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
set, where every example is self-contained, and on
[**BIRD Mini-Dev**](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird),
the standard cross-domain benchmark with real multi-table databases. The headline
finding is the same on both, and it's an honest one: **executable is not the same as
correct** - a small model writes *runnable* SQL almost every time; the hard part is
returning the *right* rows. Measured with **Execution Accuracy** (does the query
return the same rows as the ground-truth query), plus a read-only **guardrail rate**
and per-step **McNemar tests** so each improvement is reported with a p-value, not a
bare percentage.

## How it works

```
question (+ evidence hint)
       |
       v
  [ retrieve relevant tables ]              (BIRD: pick the few from many)
       |
       v
  [ LLM writes SQL ]  <----------------------.
       |                                      |
       v                                      | error / rejection
  [ read-only guardrail ] -- not a SELECT? --|  (refuse writes, DDL, etc.)
       |                                      |
       v                                      |
  [ run against sandbox DB ]                  |
       |                                      |
   error? --- yes ---> feed error back -------'   (up to MAX_ATTEMPTS)
       |
       no
       v
  valid SQL + data   (or escalate after 3 failed attempts)
```

- **LLM**: a small open model whose only job is to write SQL - `openai/gpt-oss-20b`
  on **Groq**'s free tier (no download), a local model through **Ollama** (offline,
  zero token cost), or an offline **mock** so the tests always run. Pick with
  `LLM_PROVIDER` (`auto|groq|ollama|mock`). The results below were measured on
  Llama-3.1-8B, which Groq has since retired - see Notes.
- **Read-only guardrail** ([src/guardrail.py](src/guardrail.py)): every generated
  query is parsed with SQLGlot and only a single read-only `SELECT` is allowed to
  run - writes, DDL, `PRAGMA`, `ATTACH`, and stacked statements are refused before
  they touch the database. Read-only-by-construction, not by hoping the prompt behaves.
- **Schema retrieval** ([src/schema_retrieval.py](src/schema_retrieval.py)): real
  databases have too many tables to dump into the prompt, so the agent scores each
  table against the question and shows the model only the top few (`SCHEMA_TOP_K`).
- **Data-value hints**: before generating, the agent lists the real values of small
  text columns (region, status, type, ...) so the model spells string literals the
  way they actually appear in the data. Toggle with `DATA_VALUE_HINTS`.
- **Evidence**: BIRD ships a domain hint with each question (a formula, a
  date-parsing rule); feeding it to the model is the single biggest accuracy lever
  (see Results).
- **Sandbox**: in-memory SQLite for Gretel, a read-only file handle for BIRD's
  `.sqlite` databases, or Neon Postgres via `DATABASE_URL`. A per-query timeout
  (`QUERY_TIMEOUT_SECONDS`) kills a runaway query, and a row cap (`MAX_RESULT_ROWS`)
  bounds how much any single query can return - a governance limit against dumping
  a whole table.

## Why an explicit loop instead of a LangChain agent executor

LangChain drives the model and prompts, but the reflect-and-revise loop is written
out plainly in [src/agent.py](src/agent.py) rather than delegated to an opaque ReAct
agent executor. With a small model this is more reliable and far easier to read,
debug, and explain - which is the whole idea of "execution-aware."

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

To run the **BIRD Mini-Dev** benchmark, download its databases once (~500 MB,
gitignored) into `data/`:

```bash
pip install gdown
gdown 13VLWIwpw5E3d5DUkMvzw7hvHE67a4XkG -O data/minidev.zip   # BIRD Mini-Dev package
python -c "import zipfile; zipfile.ZipFile('data/minidev.zip').extractall('data')"
# expects data/minidev/MINIDEV/{dev_databases/, mini_dev_sqlite.json}
```

## Usage

```bash
# Demo one example with the full reflection trace
python main.py
python main.py --index 7

# Run the Gretel benchmark (writes results/ : csv, summary.json, improvement.png)
python benchmark.py

# Run the BIRD Mini-Dev ablation (5 arms + McNemar; default n=60)
python benchmark_bird.py                       # full ablation
python benchmark_bird.py 60 +value-hints +evidence   # just two arms (saves budget)
python analyze_bird_failures.py                # buckets the failures

# Web UI: opens in your browser
streamlit run streamlit_app.py

# Tests (offline, no model or DB needed)
pytest
```

## Web UI

[streamlit_app.py](streamlit_app.py) is a small browser app for the agent. Pick a
built-in sample or paste your own `CREATE TABLE` + `INSERT` SQL, ask a question, and
watch it work: the schema, every attempt with its database error, the final query,
and the result table. Each run happens in a throwaway in-memory SQLite database with
the **read-only guardrail on**, so a non-SELECT query is refused, not run. The
sidebar lets you toggle **data-value hints** on and off, and an optional **hint**
box mirrors BIRD's evidence - both let you watch grounding change the output live.

```bash
streamlit run streamlit_app.py
```

Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud): point it
at this repo and `streamlit_app.py`, and add `GROQ_API_KEY` under the app's secrets.

## Metrics

| Metric | Meaning |
| --- | --- |
| Zero-Shot Execution Rate | Query runs on the **first** attempt |
| Execution-Aware Success Rate | Query runs within `MAX_ATTEMPTS` (the loop's payoff) |
| Data Match Rate | Successful query returns the **same rows** as the ground-truth query |
| Escalation Rate | Fraction still broken after all attempts (human-in-the-loop) |

## Results

### BIRD Mini-Dev (the real benchmark)

60 questions, stratified by difficulty, Llama-3.1-8B, read-only file sandbox. The
ablation turns on **one lever at a time** so each is measured against the one above
it; the last column is an exact **McNemar** test on the paired per-question results.

| Arm (each adds one lever) | Execution Accuracy | simple | moderate | challenging | vs previous |
| --- | --- | --- | --- | --- | --- |
| no-retrieval (baseline) | 25.0% | 33% | 23% | 17% | — |
| + schema retrieval | 23.3% | 33% | 23% | 8% | +0 / −1, p=1.0 |
| + data-value hints | 31.7% | 44% | 27% | 25% | +8 / −3, p=0.23 |
| **+ evidence** | **41.7%** | 44% | 43% | 33% | +7 / −1, **p=0.07** |
| + execution repair (full agent) | **43.3%** | 44% | 47% | 33% | +1 / −0, p=1.0 |

**25.0% → 43.3% Execution Accuracy - +18.3 points, +73% relative.** Every arm produced
valid, read-only SQL 100% of the time (0% unsafe queries).

![BIRD ablation](assets/bird_ablation.png)

**What the ablation shows (including what didn't work):**

1. **Evidence grounding is the biggest lever** (+10 pts, p=0.07 at n=60 - nearly
   significant even on a small run). BIRD ships a domain hint with each question, and
   showing it to the model fixes exactly the questions that need a formula or a
   date-parsing rule - the gains land on **moderate and challenging**, not the simple
   questions that never needed it.
2. **Data-value hints help again** (+8 pts), the same lever that worked on Gretel -
   grounding the model in the real data beats leaving it to guess.
3. **Schema retrieval is a no-op *here*** - and that's a measured result, not an
   omission. At `top_k=6` the retriever already returns every needed table (recall
   below), so there's nothing to gain. It only bites under a tighter context budget:

   | tables shown (`top_k`) | 2 | 3 | 4 | **6** | 8 |
   | --- | --- | --- | --- | --- | --- |
   | recall over all 500 questions | 55% | 73% | 84% | **94%** | 97% |

4. **Execution repair barely moves the needle** (+1 question). This is the sharpest
   version of the project's thesis: on BIRD **100% of the remaining failures are
   "reasoning" errors** - the right tables, valid SQL, wrong logic - not crashes. The
   reflection loop only reacts to database errors, so it *cannot* fix a query that
   runs but computes the wrong thing. Execution-awareness is a crash guardrail, not a
   correctness mechanism.

Alongside execution accuracy, `benchmark_bird.py` reports **valid-SQL** and
**unsafe-query** rates, **retries per question**, **p95 latency**, an estimated
**dollar cost** (from token usage), and accuracy broken down by **join count** (how
many tables the gold query touches) as well as difficulty. The failure breakdown is
in `analyze_bird_failures.py`. Because the free Groq tier caps daily tokens, the
default run is `n=60`; scale up with a paid tier or across days.

### Gretel synthetic set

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
config.py               all tunables (reads .env)
main.py                 single-example demo with the full trace
streamlit_app.py        browser UI: ask a question, watch the loop, see the result
benchmark.py            Gretel: runs N examples, computes metrics, writes results/
benchmark_bird.py       BIRD: the 5-arm ablation + McNemar (arm-filter CLI)
analyze_failures.py     Gretel: buckets WHY Data Match fails (re-runs saved SQL)
analyze_bird_failures.py BIRD: buckets failures into retrieval / unsafe / reasoning
src/
  agent.py              reflection loop + guardrail + self-consistency + data-match
  database.py           SQLite / read-only file / Postgres sandbox (+ query timeout)
  guardrail.py          SQLGlot read-only check on generated SQL
  schema_retrieval.py   picks the top-k relevant tables for a question
  llm.py                SQL generator: Groq or Ollama via LangChain + offline mock
  prompts.py            generation and error-revision prompts
  dataset.py            loads the Gretel dataset (+ optional complexity filter)
  bird.py               loads BIRD questions and reads a database's schema
tests/                  offline behavior tests
```

## Notes

- All tunables live in `.env`/`config.py`: `MAX_ATTEMPTS` (3), `BENCHMARK_SIZE` (100),
  `SCHEMA_TOP_K` (6), `QUERY_TIMEOUT_SECONDS` (30), `MAX_RESULT_ROWS` (10000),
  `DATA_VALUE_HINTS`, `HINT_MAX_DISTINCT`.
- `notes/`, `results/`, and `data/` (the downloaded BIRD databases) are gitignored.
- **Model availability**: the results above were measured on `llama-3.1-8b-instant`
  and `llama-3.3-70b-versatile`. Groq has since retired those IDs, so the code now
  defaults to `openai/gpt-oss-20b` (set `GROQ_MODEL` to any model your key can access).
  Re-running reproduces the *method*; the exact figures are model-specific.
- **Reasoning models**: gpt-oss reasons before answering, which burns tokens on a task
  that barely needs it. `GROQ_REASONING_EFFORT=low` (the default) cuts output tokens
  ~6x for the same SQL, keeping the agent cheap and fast - the point of using a small
  model. For a zero-token-cost run, use the local Ollama backend instead.
