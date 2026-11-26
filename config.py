"""Everything you can tune lives here or in .env, so nothing is hard-coded deeper in."""

import os

from dotenv import load_dotenv

load_dotenv()


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Database sandbox. Empty DATABASE_URL means "use local SQLite".
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

# Which model backend to use: "auto", "groq", "together", "deepinfra", "ollama",
# or "mock". "auto" uses Groq if there's an API key, then a local Ollama, then the
# mock. "together" and "deepinfra" are explicit-only (paid tiers).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()

# Groq's free cloud tier. Runs Llama-3 8B with nothing to download.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# The gpt-oss models reason before answering, which burns tokens. Writing SQL needs
# little of that, so keep it low. Values: low | medium | high; blank to omit (use for
# a plain non-reasoning model that rejects the parameter).
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low").strip()

# Together AI (cloud, prepaid). Hosts the real open-weight Llama-3.1-8B-Instruct,
# which Groq retired. Non-reasoning, so no reasoning_effort and no reasoning-token
# burn. Needs a key with prepaid credit from https://api.together.xyz. Verify the
# exact model id on Together's models page; the Turbo build is the cheap default.
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "").strip()
TOGETHER_MODEL = os.getenv("TOGETHER_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo")

# DeepInfra (cloud, prepaid but with free signup credit). Unlike Groq and Together,
# it still serves the real open-weight Llama-3.1-8B-Instruct - the exact model behind
# the 25->43 EX record - on a cheap per-token serverless tier ($0.02/$0.04 per Mtok).
# OpenAI-compatible, so we drive it through langchain-openai's ChatOpenAI, no extra
# package. Get a key at https://deepinfra.com; set LLM_PROVIDER=deepinfra.
DEEPINFRA_API_KEY = os.getenv("DEEPINFRA_API_KEY", "").strip()
# Qwen2.5-7B-Instruct: a small, plain (non-reasoning) model that's cheap and reliably
# served - a clean barebones base to specialize into a text-to-SQL agent via the
# levers. Swap for Qwen/Qwen2.5-Coder-7B-Instruct to lean harder into code.
DEEPINFRA_MODEL = os.getenv("DEEPINFRA_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEEPINFRA_BASE_URL = os.getenv("DEEPINFRA_BASE_URL", "https://api.deepinfra.com/v1/openai")

# Local model through Ollama.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# Give up on a single model call that hasn't answered after this long. Without it a
# dropped connection leaves the client waiting forever (a 500-question run once sat
# stalled for hours on one call); with it the call raises and the benchmark retries.
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

# How many times the agent may retry a query before giving up.
MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", "3"))

# Kill any single query that runs longer than this. On the toy Gretel tables it
# never matters, but BIRD has multi-hundred-MB databases where one bad generated
# query (an accidental cross join, say) would otherwise run for hours. A query
# this slow isn't a usable answer anyway, so we treat the timeout as a failure.
QUERY_TIMEOUT_SECONDS = int(os.getenv("QUERY_TIMEOUT_SECONDS", "30"))

# Cap on how many rows any query may return - a governance limit so a generated
# query can't dump a whole table. Generous enough not to affect benchmark scoring
# (BIRD answers are far smaller), but bounds memory and data exposure.
MAX_RESULT_ROWS = int(os.getenv("MAX_RESULT_ROWS", "10000"))

# Approximate prices per 1M tokens (input, output), used only for the benchmark's
# cost estimate. Keyed by the provider's model id. Update if a provider reprices.
PRICE_PER_MTOK = {
    "openai/gpt-oss-20b": (0.10, 0.50),
    "openai/gpt-oss-120b": (0.15, 0.75),
    "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": (0.18, 0.18),
    "meta-llama/Meta-Llama-3.1-8B-Instruct": (0.02, 0.04),  # DeepInfra serverless
    "Qwen/Qwen2.5-7B-Instruct": (0.04, 0.10),               # DeepInfra serverless
    "Qwen/Qwen2.5-Coder-7B-Instruct": (0.04, 0.10),         # DeepInfra serverless
    "Qwen/Qwen3.5-9B": (0.17, 0.25),                        # Together serverless (FP8)
}

# Show the model the real values of small text columns (region, status, ...) so it
# stops guessing string literals wrong. HINT_MAX_DISTINCT caps how many distinct
# values a column can have before we consider it too big to be worth listing.
DATA_VALUE_HINTS = _as_bool(os.getenv("DATA_VALUE_HINTS", "true"))
HINT_MAX_DISTINCT = int(os.getenv("HINT_MAX_DISTINCT", "20"))
# Only look at the first this-many rows when collecting a column's distinct values.
# On a small table it reads everything; on a BIRD table with millions of rows it
# stops early, and a sample that size is plenty to show what a category looks like.
HINT_SCAN_ROWS = int(os.getenv("HINT_SCAN_ROWS", "5000"))

# Self-consistency: on the first try, ask for N queries, run them all, and keep the
# answer most of them agree on. Set to 1 to turn it off (the default).
SELF_CONSISTENCY_N = int(os.getenv("SELF_CONSISTENCY_N", "1"))
SELF_CONSISTENCY_TEMPERATURE = float(os.getenv("SELF_CONSISTENCY_TEMPERATURE", "0.7"))

# Benchmark.
BENCHMARK_SIZE = int(os.getenv("BENCHMARK_SIZE", "100"))
DATASET_NAME = "gretelai/synthetic_text_to_sql"

# BIRD Mini-Dev: real databases with many tables. Downloaded separately (see
# README), not committed. BIRD_DIR points at the folder holding dev_databases/
# and the mini_dev_sqlite.json questions file.
BIRD_DIR = os.getenv("BIRD_DIR", os.path.join(os.path.dirname(__file__),
                                              "data", "minidev", "MINIDEV"))
# How many tables the retriever puts in front of the model. BIRD databases top out
# around a dozen tables, so a handful is usually enough to cover the answer.
SCHEMA_TOP_K = int(os.getenv("SCHEMA_TOP_K", "6"))

# How many solved question->SQL examples the few-shot retriever shows the model.
# A handful is enough to convey the pattern without bloating the prompt.
FEW_SHOT_K = int(os.getenv("FEW_SHOT_K", "3"))

# Tacked onto output filenames so separate runs don't clobber each other.
RUN_LABEL = os.getenv("RUN_LABEL", "").strip()

# Comma-separated sql_complexity values to keep, e.g. "subqueries,window functions".
# Leave empty to use every example.
COMPLEXITY_FILTER = {c.strip() for c in os.getenv("COMPLEXITY_FILTER", "").split(",") if c.strip()}

# Benchmark output goes here (this folder is gitignored).
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
