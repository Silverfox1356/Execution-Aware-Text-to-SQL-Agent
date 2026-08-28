# Execution-Aware Text-to-SQL Agent

A Text-to-SQL agent that runs its own SQL before handing it back, and refuses to run
anything that isn't a read-only query. Instead of trusting the model's first guess,
it picks the tables the question needs, writes the query, checks it with a read-only
guardrail, runs it against a sandbox database, and when the database throws an error,
feeds that error back and asks for a fix. After three failed tries it gives up and
flags the case for a human.

The whole point is to take a small, cheap, general open model and turn it into a
usable Text-to-SQL agent through cheap scaffolding rather than a bigger model. The
main evaluation is [BIRD Mini-Dev](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird),
the standard cross-domain benchmark built on real multi-table databases. The metric
that matters is execution accuracy: does the generated query return the same rows as
the reference answer. Every reported gain is paired with a McNemar p-value instead of
a lone percentage, so an improvement has to clear noise, not just look good.

The base model is Qwen3.5-9B, a small general model run for a fraction of a cent per
query. The headline result is that a stack of add-one-at-a-time levers raises its BIRD
execution accuracy from 15% to 63%, and that the cost per query is 20-70x lower than a
frontier model (see Results).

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

- LLM: a small open model whose one job is writing SQL. The results below use
  `Qwen/Qwen3.5-9B` on Together's serverless tier. Qwen3 is a reasoning model, so the
  code sends `enable_thinking=False` to switch the hidden reasoning off and keep it a
  cheap, direct SQL writer (~90 output tokens per query instead of hundreds). Pick a
  backend with `LLM_PROVIDER` (`auto|groq|together|deepinfra|ollama|mock`); an offline
  mock lets the tests and demo run with no model at all.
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
  how a date is stored. Handing it to the model was one of the two biggest levers in
  the ablation (see Results).
- Sandbox: in-memory SQLite for the synthetic harness, a read-only file handle for
  BIRD's `.sqlite` databases, or Neon Postgres when you set `DATABASE_URL`. A per-query
  timeout (`QUERY_TIMEOUT_SECONDS`) stops a runaway query, and a row cap
  (`MAX_RESULT_ROWS`) keeps one query from pulling a whole table.

## Why an explicit loop instead of a LangChain agent executor

LangChain makes the model calls and holds the prompts, but the generate-run-revise
loop is written out in [src/agent.py](src/agent.py) rather than handed to a ReAct
executor you can't see inside. With a small model that's more reliable, and it's far
easier to read and explain, which is the whole idea behind calling it execution-aware.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then edit if needed

# For real (non-mock) generation, pick ONE and set it in .env:
#   A) Together (cloud, per-token) - the base model, Qwen3.5-9B:
#      set TOGETHER_API_KEY and LLM_PROVIDER=together   (https://api.together.xyz)
#   B) DeepInfra (cloud, per-token) - other small open models cheaply:
#      set DEEPINFRA_API_KEY and LLM_PROVIDER=deepinfra (https://deepinfra.com)
#   C) Groq (cloud, free tier) - the gpt-oss family:
#      set GROQ_API_KEY (Groq retired the Llama-3.x models)
#   D) Local Ollama (offline):  install https://ollama.com then `ollama pull llama3`
# Optional - to use Neon Postgres instead of SQLite: set DATABASE_URL in .env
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

# Run the BIRD Mini-Dev ablation (6 arms + McNemar; default n=60)
python benchmark_bird.py                             # full ablation
python benchmark_bird.py 60 +value-hints +evidence   # just two arms
python analyze_bird_failures.py                      # buckets the failures

# A second harness on the Gretel synthetic set also exists (each example carries its
# own tables): python benchmark.py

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

Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud): point it at
this repo and `streamlit_app.py`, and put your provider key (`TOGETHER_API_KEY`, etc.)
in the app's secrets.

## Results

### BIRD Mini-Dev

60 questions, stratified by difficulty, Qwen3.5-9B (reasoning switched off), read-only
file sandbox. The first four rows build up the full agent one lever at a time, so each
row is measured against the one above it; the last column is an exact McNemar test on
the paired per-question results.

| Arm (each adds one lever) | Execution Accuracy | simple | moderate | challenging | vs previous |
| --- | --- | --- | --- | --- | --- |
| no-retrieval (baseline) | 15.0% | 33% | 7% | 8% | — |
| + schema retrieval | 20.0% | 28% | 17% | 17% | +4 / −1, p=0.38 |
| + data-value hints | 40.7% | 50% | 34% | 42% | +12 / −0, p=0.0005 |
| + evidence | 52.5% | 61% | 45% | 58% | +10 / −3, p=0.09 |
| + execution repair (full agent) | 62.7% | 67% | 59% | 67% | +6 / −0, p=0.03 |

That's 15.0% to 62.7% execution accuracy, a jump of 47.7 points, or about 4.2x
(no-retrieval to full agent: +30 / −2, p well under 0.001). Every arm produced valid
read-only SQL every time, so the unsafe-query rate stayed at zero. (Scoring is over the
59 questions whose reference query runs; one is dropped on a SQL-parse edge case.)

![BIRD ablation](assets/bird_ablation.png)

What the ablation shows, including what didn't work:

1. Data-value hints are the single biggest lever, worth +21 points (p=0.0005).
   Grounding the model in the values actually stored in the columns stops it guessing
   string literals wrong, and the gain is large and clearly significant even at n=60.
2. Evidence grounding is the next biggest, worth +12 points (p=0.09 at n=60, close to
   significant on a run this small). BIRD's hint fixes the questions that need a formula
   or a date-parsing rule, so the gains land on the moderate and challenging questions.
3. Execution repair works here, worth +10 points (p=0.03). About one question in ten
   throws a runtime error the reflection loop then fixes. This is the clearest
   vindication of the execution-aware idea: on this model, feeding the database error
   back is a real correctness mechanism, not just a crash guard.
4. Schema retrieval does almost nothing, and that's a measured result. At `top_k=6` the
   retriever already returns nearly every table the answer needs, so there's no room to
   improve. It would only start to matter under a tighter token budget:

   | tables shown (`top_k`) | 2 | 3 | 4 | 6 | 8 |
   | --- | --- | --- | --- | --- | --- |
   | recall over all 500 questions | 55% | 73% | 84% | 94% | 97% |

5. Few-shot examples are a measured null. Layered on data-value hints, cross-database
   solved examples took accuracy from 40.7% to 37.3% (+5 / −7, p=0.77), even slightly
   negative: they helped the simple questions but confused the hard ones. The
   literature's large few-shot gains come from same-schema examples that leak the
   answer, which are excluded here on purpose. Kept as a documented negative result,
   not in the final pipeline.

### Cost per query vs frontier models

The full agent uses about 1,500 input and 90 output tokens per question. Priced at the
same workload across models (measured tokens times each model's published rate), the
cheap 9B is 20-70x cheaper per query than a frontier model, and the gap is wider still
against reasoning models, whose thinking tokens are not counted here.

| Model | $ / query | $ / 1k queries | vs ours |
| --- | --- | --- | --- |
| Qwen3.5-9B (ours) | $0.00028 | $0.28 | 1x |
| GPT-5.6 Luna (budget) | $0.00041 | $0.41 | 1.5x |
| Claude Haiku 4.5 | $0.00197 | $1.97 | 7x |
| GPT-5.6 Terra (mid) | $0.00412 | $4.12 | 15x |
| Claude Sonnet 5 | $0.00590 | $5.90 | 21x |
| GPT-5.6 Sol (flagship) | $0.00787 | $7.87 | 28x |
| Claude Opus 4.8 | $0.00983 | $9.83 | 35x |
| Claude Fable 5 | $0.01967 | $19.66 | 71x |

### Where 63% sits

For context on the benchmark: human performance on BIRD is about 93%, the current
single-model state of the art is ~80% (Gemini-SQL2, on a frontier base model plus
orchestration), and the strongest smaller model is a 32B model fine-tuned specifically
for SQL with reinforcement learning at ~72%. Reaching 63% with a general 9B and a
handful of prompt-level levers, for a fraction of a cent per query, lands within a few
points of that fine-tuned specialist. The residual failures are semantic reasoning
errors (right tables, valid SQL, wrong logic) that prompt scaffolding structurally
can't close; getting past them needs a stronger base model, query decomposition, or
fine-tuning, all of which trade away the cheap-and-small premise.

Alongside execution accuracy, `benchmark_bird.py` reports the valid-SQL and
unsafe-query rates, retries per question, p95 latency, a per-token dollar cost, and
accuracy split by join count and by difficulty. `analyze_bird_failures.py` breaks the
failures down further.

## Layout

```
config.py               all tunables (reads .env)
main.py                 single-example demo with the full trace
streamlit_app.py        browser UI: ask a question, watch the loop, see the result
benchmark_bird.py       BIRD: the 6-arm ablation + McNemar (arm-filter CLI)
benchmark.py            Gretel synthetic set: runs N examples, computes metrics
analyze_bird_failures.py BIRD: buckets failures into retrieval / unsafe / reasoning
analyze_failures.py     Gretel: buckets WHY a result set is wrong (re-runs saved SQL)
src/
  agent.py              reflection loop + guardrail + self-consistency + data-match
  database.py           SQLite / read-only file / Postgres sandbox (+ query timeout)
  guardrail.py          SQLGlot read-only check on generated SQL
  schema_retrieval.py   picks the top-k relevant tables for a question
  few_shot.py           leak-safe cross-database example retrieval (a measured null)
  llm.py                SQL generator: Together / DeepInfra / Groq / Ollama + mock
  prompts.py            generation and error-revision prompts
  dataset.py            loads the Gretel dataset (+ optional complexity filter)
  bird.py               loads BIRD questions and reads a database's schema
tests/                  offline behavior tests
```

## Notes

- All tunables live in `.env`/`config.py`: `MAX_ATTEMPTS` (3), `SCHEMA_TOP_K` (6),
  `QUERY_TIMEOUT_SECONDS` (30), `MAX_RESULT_ROWS` (10000), `DATA_VALUE_HINTS`,
  `HINT_MAX_DISTINCT`, and the per-provider `*_MODEL` ids.
- `notes/`, `results/`, and `data/` (the downloaded BIRD databases) are gitignored.
- On model availability: small open models keep getting retired from cheap serverless
  tiers (Groq dropped the Llama-3.x family, Together dropped Llama-3.1-8B). The project
  settled on `Qwen/Qwen3.5-9B` on Together because it is still served cheaply; the
  method reproduces on any small open model, the exact figures are model-specific.
- On reasoning models: Qwen3 (and gpt-oss) reason before answering, which burns output
  tokens on a task that barely needs it. The code turns thinking off for Qwen3 models
  automatically; for gpt-oss, `GROQ_REASONING_EFFORT=low` does the same. For a run that
  costs nothing at all, use a local model through Ollama.
```

