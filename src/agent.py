"""The reflection loop: generate SQL, run it, and fix it when the database complains.

We don't trust the model's first query. We run it against the sandbox, and if the
database throws an error we hand that error back to the model and ask it to try
again, up to MAX_ATTEMPTS times. If it still can't produce a working query we give
up and mark the case for a human to look at.
"""

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

import config
from src import database, guardrail


@dataclass
class Attempt:
    sql: str
    error: str | None  # None if the query ran


@dataclass
class AgentResult:
    question: str
    attempts: list[Attempt] = field(default_factory=list)
    final_sql: str | None = None
    rows: list | None = None
    success: bool = False
    escalated: bool = False  # gave up after MAX_ATTEMPTS
    setup_failed: bool = False  # couldn't even load the example's tables


def _execute(sandbox, sql, enforce_read_only):
    """Run one query, but when the guardrail is on, check it first and refuse to run
    anything that isn't a read-only SELECT. A refusal comes back as an error string,
    so the reflection loop treats it like any other failure and asks for a fix."""
    if enforce_read_only:
        verdict = guardrail.inspect(sql)
        if not verdict.ok:
            return None, f"query rejected ({verdict.status}): {verdict.reason}"
    return sandbox.execute(sql)


def run_agent(example, sandbox, generator, max_attempts: int = None,
              self_consistency_n: int = None, enforce_read_only: bool = False) -> AgentResult:
    """Answer one example. Leaves the sandbox loaded with the data on the way out,
    so the caller can run the gold query against it for scoring."""
    max_attempts = max_attempts or config.MAX_ATTEMPTS

    result = AgentResult(question=example.question)

    sandbox.reset()
    try:
        sandbox.load_schema(example.setup_sql)
    except Exception:
        # A few examples seed their tables with Postgres-only SQL that SQLite
        # can't run. That's a limitation of the sandbox, not the agent, so we
        # skip these instead of blaming the model for them.
        result.setup_failed = True
        return result

    # Optionally append the real values of small text columns to the schema, so the
    # model spells string literals the way they actually appear in the data.
    schema = example.schema
    if config.DATA_VALUE_HINTS:
        hints = database.value_hints(sandbox, example.schema, config.HINT_MAX_DISTINCT)
        if hints:
            schema = f"{example.schema}\n\n{hints}"

    self_consistency_n = self_consistency_n or config.SELF_CONSISTENCY_N
    previous_sql, error = None, None

    for attempt_index in range(max_attempts):
        if attempt_index == 0 and self_consistency_n > 1:
            sql, rows, error = _self_consistent_attempt(
                example, sandbox, generator, schema, self_consistency_n, enforce_read_only)
        else:
            sql = generator.generate(example.question, schema, previous_sql, error)
            rows, error = _execute(sandbox, sql, enforce_read_only)
        result.attempts.append(Attempt(sql=sql, error=error))

        if error is None:
            result.final_sql = sql
            result.rows = rows
            result.success = True
            return result

        previous_sql = sql

    # Out of attempts. Hand it off to a human.
    result.final_sql = result.attempts[-1].sql
    result.escalated = True
    return result


def _self_consistent_attempt(example, sandbox, generator, schema, n, enforce_read_only=False):
    """Ask for n queries, run them all, and go with the answer most of them agree on.
    If none of them run, return the last error so the revision loop can take over."""
    candidates = generator.sample(example.question, schema, n)

    votes = Counter()
    winners = {}  # result key -> (sql, rows)
    last_failure = (candidates[-1], None, "no candidate executed")
    for sql in candidates:
        rows, error = _execute(sandbox, sql, enforce_read_only)
        if error is None:
            key = _result_key(rows)
            votes[key] += 1
            winners.setdefault(key, (sql, rows))
        else:
            last_failure = (sql, None, error)

    if votes:
        best_key = votes.most_common(1)[0][0]
        sql, rows = winners[best_key]
        return sql, rows, None
    return last_failure


def _normalize_cell(value):
    # Different backends hand back numbers as int, float, or Decimal. Round them
    # to a common form so 5, 5.0 and Decimal('5') all compare equal.
    if isinstance(value, (int, float, Decimal)):
        return round(float(value), 4)
    return str(value).strip()


def _result_key(rows):
    """Turn a result set into something hashable that ignores row order."""
    if rows is None:
        return None
    try:
        return tuple(sorted(tuple(_normalize_cell(c) for c in row) for row in rows))
    except TypeError:
        # Mixed types that won't sort cleanly - compare them as strings instead.
        return tuple(sorted(str(tuple(row)) for row in rows))


def rows_match(left, right) -> bool:
    """True if two result sets hold the same rows.

    Row order doesn't matter (a query without ORDER BY can return rows in any
    order), but column order does - selecting different columns is a different answer.
    """
    if left is None or right is None:
        return False
    return _result_key(left) == _result_key(right)
