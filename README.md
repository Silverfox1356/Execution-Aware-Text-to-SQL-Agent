# Execution-Aware Text-to-SQL Agent

A Text-to-SQL agent that runs its own SQL before handing it back, and refuses to run
anything that isn't a read-only query. Instead of trusting the model's first guess,
it picks the tables the question needs, writes the query, checks it with a read-only
guardrail, runs it against a sandbox database, and when the database throws an error,
feeds that error back and asks for a fix. After three failed tries it gives up and
flags the case for a human.

I evaluated it two ways: on the [Gretel](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
synthetic set, where each example carries its own tables, and on
[BIRD Mini-Dev](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird), the
usual cross-domain benchmark built on real multi-table databases. Both land on the
same uncomfortable point: a small model writes runnable SQL nearly every time, but
runnable and correct are different things. The metric that matters is execution
accuracy, meaning the query returns the same rows as the reference answer, and I pair
every reported gain with a McNemar p-value instead of a lone percentage.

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

- LLM: a small open model whose one job is writing SQL. It defaults to
  `openai/gpt-oss-20b` on Groq's free tier (nothing to download), but it can run a
  local model through Ollama, or an offline mock so the tests work with no model at
  all. Choose with `LLM_PROVIDER` (`auto|groq|ollama|mock`). The results below came
  from Llama-3.1-8B, which Groq has since retired (see Notes).
- Read-only guardrail ([src/guardrail.py](src/guardrail.py)): every generated query
  passes through SQLGlot, and only a single read-only SELECT gets to run. Writes,
  DDL, PRAGMA, ATTACH, and two statements stacked behind a semicolon are all refused
  before they reach the database. It's read-only because the parser says so, not
  because the prompt asked politely.
- Schema retrieval ([src/schema_retrieval.py](src/schema_retrieval.py)): a real
  database has more tables than fit in a prompt, so the agent scores each table
  against the question and shows the model only the top few (`SCHEMA_TOP_K`).
- Data-value hints: before writing SQL, the agent lists the real values of small text
  columns (a status column with three options, say) so the model spells a literal the
  way it's actually stored instead of guessing. Turn it off with `DATA_VALUE_HINTS`.
- Evidence: BIRD attaches a hint to each question, usually a formula or a note about
  how a date is stored. Handing it to the model was the biggest single win in the
  whole ablation (see Results).
- Sandbox: in-memory SQLite for Gretel, a read-only file handle for BIRD's `.sqlite`
  databases, or Neon Postgres when you set `DATABASE_URL`. A per-query timeout
  (`QUERY_TIMEOUT_SECONDS`) stops a runaway query, and a row cap (`MAX_RESULT_ROWS`)
  keeps one query from pulling a whole table.

## Why an explicit loop instead of a LangChain agent executor

LangChain makes the model calls and holds the prompts, but the generate-run-revise
loop is written out in [src/agent.py](src/agent.py) rather than handed to a ReAct
executor you can't see inside. With a small model that's more reliable, and it's far
easier to read and explain, which is the whole idea behind calling it execution-aware.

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

To run the BIRD Mini-Dev benchmark, download its databases once (~500 MB, gitignored)
into `data/`:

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
built-in sample or paste your own CREATE TABLE + INSERT SQL, ask a question, and watch
it work through the schema, each attempt with whatever error it hit, the final query,
and the result table. Every run uses a throwaway in-memory SQLite database with the
guardrail on, so a non-SELECT query gets refused rather than run. The sidebar toggles
data-value hints, and an optional hint box plays the role of BIRD's evidence, so you
can watch grounding change the answer as it happens.

```bash
streamlit run streamlit_app.py
```

Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud): point it at
this repo and `streamlit_app.py`, and put `GROQ_API_KEY` in the app's secrets.

## Metrics

| Metric | Meaning |
| --- | --- |
| Zero-Shot Execution Rate | Query runs on the first attempt |
| Execution-Aware Success Rate | Query runs within `MAX_ATTEMPTS` (the loop's payoff) |
| Data Match Rate | Successful query returns the same rows as the ground-truth query |
| Escalation Rate | Fraction still broken after all attempts (human-in-the-loop) |

## Results

### BIRD Mini-Dev (the real benchmark)

60 questions, stratified by difficulty, Llama-3.1-8B, read-only file sandbox. The
ablation switches on one lever at a time, so each row is measured against the one
above it; the last column is an exact McNemar test on the paired per-question results.

| Arm (each adds one lever) | Execution Accuracy | simple | moderate | challenging | vs previous |
| --- | --- | --- | --- | --- | --- |
| no-retrieval (baseline) | 25.0% | 33% | 23% | 17% | — |
| + schema retrieval | 23.3% | 33% | 23% | 8% | +0 / −1, p=1.0 |
| + data-value hints | 31.7% | 44% | 27% | 25% | +8 / −3, p=0.23 |
| + evidence | 41.7% | 44% | 43% | 33% | +7 / −1, p=0.07 |
| + execution repair (full agent) | 43.3% | 44% | 47% | 33% | +1 / −0, p=1.0 |

That's 25.0% to 43.3% execution accuracy, a jump of 18.3 points, or 73% relative.
Every arm produced valid read-only SQL every time, so the unsafe-query rate stayed
at zero.

![BIRD ablation](assets/bird_ablation.png)

What the ablation shows, including what didn't work:

1. Evidence grounding is the biggest lever, worth +10 points (p=0.07 at n=60, close
   to significant even on a run this small). BIRD's hint fixes the questions that need
   a formula or a date-parsing rule, so the gains land on the moderate and challenging
   questions and skip the simple ones that never needed help.
2. Data-value hints help again (+8 points), the same lever that worked on Gretel.
   Grounding the model in the real data beats leaving it to guess.
3. Schema retrieval does nothing here, and that's a measured result, not something I
   forgot to add. At `top_k=6` the retriever already returns every table the answer
   needs (recall below), so there's no room to improve. It would only start to matter
   under a tighter token budget:

   | tables shown (`top_k`) | 2 | 3 | 4 | 6 | 8 |
   | --- | --- | --- | --- | --- | --- |
   | recall over all 500 questions | 55% | 73% | 84% | 94% | 97% |

4. Execution repair barely moves the needle, worth one extra question. That's the
   clearest illustration of the project's point: on BIRD every remaining failure is a
   reasoning error, the right tables and valid SQL computing the wrong logic, not a
   crash. The loop only reacts to database errors, so it can't rescue a query that
   runs and returns the wrong thing. Execution-awareness catches crashes; it doesn't
   make an answer correct.

Alongside execution accuracy, `benchmark_bird.py` reports the valid-SQL and
unsafe-query rates, retries per question, p95 latency, an estimated dollar cost from
token usage, and accuracy split by join count (how many tables the gold query touches)
as well as by difficulty. `analyze_bird_failures.py` breaks the failures down further.
The free Groq tier caps daily tokens, so the default run is `n=60`; scale up with a
paid tier or spread it across days.

### Gretel synthetic set

100 examples from the Gretel dataset, SQLite sandbox, `MAX_ATTEMPTS=3`. Data Match is
scored only over examples whose gold query also runs on the backend (some gold queries
use Postgres-only SQL); that fair denominator is `n` below.

| Config | Zero-Shot EX | Execution-Aware | Data Match | Escalation |
| --- | --- | --- | --- | --- |
| Llama-3.1-8B | 85.6% | 86.6% | 56.3% (n=87) | 13.4% |
| 8B + self-consistency (N=3) | 87.6% | 87.6% | 54.0% (n=87) | 12.4% |
| 8B + data-value hints | 85.6% | 87.6% | 64.4% (n=87) | 12.4% |
| Llama-3.3-70B | 86.6% | 93.8% | 67.5% (n=83) | 6.2% |

![Model comparison](assets/model_comparison.png)

On the hard-query subset (subqueries, window functions, multiple joins, set
operations, CTEs), the 8B loop lifts execution success from 65.5% to 72.4% (+6.9
points), far more than on the full set, because hard queries are where the execution
errors the loop exists to fix actually show up. Reproduce it with the
`COMPLEXITY_FILTER`, `RUN_LABEL`, `SELF_CONSISTENCY_N`, and `GROQ_MODEL` env vars in
`config.py`.

What the experiments actually showed, including what didn't work:

1. Executable isn't the same as correct. The 8B writes runnable SQL about 87% of the
   time, but only ~56% of those return the right rows. Execution-awareness is a cheap
   deterministic guard against crashes; it says nothing about whether the answer is
   right. That gap, Data Match, is the real problem.
2. Showing the model the actual data closes most of the gap. The failure analysis
   found it guessing string literals wrong, `'biosensor development'` where the table
   stored `'Biosensor Development'`. Listing the real values of small text columns took
   8B Data Match from 56.3% to 64.4% (+8 points), nearly the 70B's number, for the
   price of one `SELECT DISTINCT` per column. On by default (`DATA_VALUE_HINTS`).
3. The loop pays off most where the SQL is hard (+1 point overall, +7 on complex
   queries), since it can only help when the database actually errors.
4. Model size beat the decoding tricks. Going 8B to 70B added +7 points
   execution-aware and +11 points Data Match and halved escalations, though the value
   hints got the cheap 8B most of the way there for far less money.
5. Two negative results I kept for honesty. A longer prompt full of explicit rules
   lowered 8B accuracy (it confused the small model), so I reverted it. And
   self-consistency (sample 3, take the majority) barely touched execution and slightly
   hurt Data Match at 3x the API cost, because it votes for the popular result set
   rather than the correct one. Off by default.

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
- On model availability: the results above were measured on `llama-3.1-8b-instant` and
  `llama-3.3-70b-versatile`. Groq has since retired both IDs, so the code defaults to
  `openai/gpt-oss-20b` (set `GROQ_MODEL` to whatever your key can reach). Re-running
  reproduces the method; the exact figures are model-specific.
- On reasoning models: gpt-oss reasons before it answers, which burns tokens on a task
  that barely needs it. `GROQ_REASONING_EFFORT=low` (the default) cuts output tokens
  roughly 6x for the same SQL, which keeps a small model cheap and fast, the reason to
  use one in the first place. For a run that costs no tokens at all, use local Ollama.
