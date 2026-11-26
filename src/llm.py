"""Turns a question and schema into a SQL string. Four backends, one class.

  - groq    : gpt-oss on Groq's free cloud tier. Fast, nothing to download.
  - together : the open-weight Llama-3.1-8B on Together's cloud (paid). NOTE: as of
               2026 Together retired the 8B from serverless - kept for reference.
  - deepinfra: the real open-weight Llama-3.1-8B-Instruct on DeepInfra's serverless
               tier (cheap, per-token). This is how we still reach the 8B online now
               that Groq and Together both dropped it. OpenAI-compatible.
  - ollama   : a model running locally through Ollama. Offline, free.
  - mock    : a fake used when there's no model around, so tests and the demo still
              run. It just returns `SELECT * FROM <first table>`, which is enough to
              exercise the code but is not a real answer.

config.LLM_PROVIDER decides which one. "auto" tries Groq, then Ollama, then mock;
"together" is explicit-only (LLM_PROVIDER=together) since it's a paid tier.
"""

import re
import urllib.request

import config
from src import prompts


def _ollama_is_up() -> bool:
    try:
        urllib.request.urlopen(f"{config.OLLAMA_HOST}/api/tags", timeout=2)
        return True
    except Exception:
        return False


def _resolve_backend() -> str:
    provider = config.LLM_PROVIDER
    if provider in {"groq", "together", "deepinfra", "ollama", "mock"}:
        return provider
    # provider == "auto": use Groq if we have a key, otherwise a local Ollama,
    # otherwise fall back to the mock.
    if config.GROQ_API_KEY:
        return "groq"
    if _ollama_is_up():
        return "ollama"
    return "mock"


def _strip_code_fence(text: str) -> str:
    # Models like to wrap SQL in ```sql ... ``` blocks. Pull the query back out.
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def _first_table(schema: str) -> str:
    match = re.search(r"CREATE TABLE\s+([^\s(]+)", schema, re.IGNORECASE)
    return match.group(1) if match else "unknown_table"


class SQLGenerator:
    def __init__(self):
        # Running token totals, so the benchmark can estimate cost per question.
        self.input_tokens = 0
        self.output_tokens = 0
        self.backend = _resolve_backend()
        if self.backend == "groq":
            from langchain_groq import ChatGroq

            # max_retries handles the free tier's rate limits by backing off.
            kwargs = dict(model=config.GROQ_MODEL, api_key=config.GROQ_API_KEY,
                          temperature=0, max_retries=5,
                          timeout=config.LLM_TIMEOUT_SECONDS)
            # The gpt-oss models are reasoning models: left alone they spend a lot of
            # tokens "thinking" before writing one SELECT. Writing SQL barely needs
            # that, so we turn reasoning down to keep this a cheap, fast SQL writer.
            # Blank the setting to omit it (e.g. for a non-reasoning model).
            if config.GROQ_REASONING_EFFORT:
                kwargs["reasoning_effort"] = config.GROQ_REASONING_EFFORT
            self._model = ChatGroq(**kwargs)
        elif self.backend == "together":
            from langchain_together import ChatTogether

            # temperature 0 for deterministic SQL, max_retries to ride out rate limits.
            extra_body = {}
            # Qwen3 models "think" before answering, spending hundreds of hidden
            # reasoning tokens we don't want for SQL. Switch thinking off so the model
            # answers directly - turns a reasoning model back into a cheap SQL writer.
            # It rides in extra_body so it lands in the request body Together reads,
            # not as an OpenAI client argument (which would be rejected).
            if "qwen3" in config.TOGETHER_MODEL.lower():
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            self._model = ChatTogether(
                model=config.TOGETHER_MODEL,
                api_key=config.TOGETHER_API_KEY,
                temperature=0,
                max_retries=5,
                timeout=config.LLM_TIMEOUT_SECONDS,
                extra_body=extra_body,
            )
        elif self.backend == "deepinfra":
            from langchain_openai import ChatOpenAI

            # DeepInfra is OpenAI-compatible: same ChatOpenAI client, just pointed at
            # their base_url. Llama-3.1-8B is a plain (non-reasoning) model, so
            # temperature 0 for deterministic SQL and no reasoning_effort.
            self._model = ChatOpenAI(
                model=config.DEEPINFRA_MODEL,
                api_key=config.DEEPINFRA_API_KEY,
                base_url=config.DEEPINFRA_BASE_URL,
                temperature=0,
                max_retries=5,
                timeout=config.LLM_TIMEOUT_SECONDS,
            )
        elif self.backend == "ollama":
            from langchain_ollama import ChatOllama

            self._model = ChatOllama(
                model=config.OLLAMA_MODEL,
                base_url=config.OLLAMA_HOST,
                temperature=0,
            )

    @property
    def name(self) -> str:
        # What to print in logs and the demo header.
        if self.backend == "groq":
            return f"groq ({config.GROQ_MODEL})"
        if self.backend == "together":
            return f"together ({config.TOGETHER_MODEL})"
        if self.backend == "deepinfra":
            return f"deepinfra ({config.DEEPINFRA_MODEL})"
        if self.backend == "ollama":
            return f"ollama ({config.OLLAMA_MODEL})"
        return "mock"

    @property
    def model_id(self) -> str:
        # The provider's model string, used to price tokens against PRICE_PER_MTOK.
        if self.backend == "groq":
            return config.GROQ_MODEL
        if self.backend == "together":
            return config.TOGETHER_MODEL
        if self.backend == "deepinfra":
            return config.DEEPINFRA_MODEL
        if self.backend == "ollama":
            return config.OLLAMA_MODEL
        return "mock"

    def _messages(self, question, schema, previous_sql, error):
        if previous_sql and error:
            return prompts.revision_messages(question, schema, previous_sql, error)
        return prompts.generation_messages(question, schema)

    def _record_usage(self, response):
        # LangChain fills usage_metadata for backends that report it (Groq does).
        usage = getattr(response, "usage_metadata", None) or {}
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)

    def generate(self, question: str, schema: str, previous_sql=None, error=None) -> str:
        """One query, no randomness. Switches to the fix-it prompt after a failure."""
        system, user = self._messages(question, schema, previous_sql, error)

        if self.backend == "mock":
            return f"SELECT * FROM {_first_table(schema)}"

        response = self._model.invoke([("system", system), ("human", user)])
        self._record_usage(response)
        return _strip_code_fence(response.content)

    def sample(self, question: str, schema: str, n: int) -> list[str]:
        """n queries with the temperature turned up, for the self-consistency vote."""
        if self.backend == "mock" or n <= 1:
            return [self.generate(question, schema)]

        system, user = self._messages(question, schema, None, None)
        # Bump the temperature so the samples aren't all identical.
        sampler = self._model.bind(temperature=config.SELF_CONSISTENCY_TEMPERATURE)
        candidates = []
        for _ in range(n):
            response = sampler.invoke([("system", system), ("human", user)])
            self._record_usage(response)
            candidates.append(_strip_code_fence(response.content))
        return candidates
