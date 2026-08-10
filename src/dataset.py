"""Loads examples from the Gretel synthetic Text-to-SQL dataset.

Every row comes with everything it needs:
  - sql_prompt : the question in plain English
  - sql_context: the CREATE TABLE and INSERT statements (schema plus data)
  - sql        : the correct query

We hand the sandbox the whole sql_context, but we only show the model the CREATE
TABLE parts. The model should work out the answer from the table definitions, not
by peeking at the rows we happened to seed.
"""

from dataclasses import dataclass

import config


@dataclass
class Example:
    id: str
    domain: str
    question: str
    schema: str  # just the CREATE TABLEs, this is what the model sees
    setup_sql: str  # CREATE + INSERT, this goes into the sandbox
    gold_sql: str  # the correct query, only used for scoring


def _schema_only(setup_sql: str) -> str:
    # Drop the INSERTs and keep the CREATE TABLEs so the prompt isn't cluttered
    # with rows the model shouldn't be reading anyway.
    statements = [s.strip() for s in setup_sql.split(";") if s.strip()]
    creates = [s for s in statements if s.upper().startswith("CREATE")]
    return ";\n".join(creates) + ";"


def load_examples(limit: int = None, complexities: set[str] = None) -> list[Example]:
    """Load up to `limit` examples. Pass `complexities` (e.g. {"subqueries",
    "window functions"}) to keep only harder queries, which is how we build the
    subset where the reflection loop actually has errors to fix."""
    from datasets import load_dataset  # imported here so the tests stay light

    limit = limit or config.BENCHMARK_SIZE
    if complexities:
        # Hard queries are a small slice of the data, so read a bigger chunk and
        # filter it down.
        rows = load_dataset(config.DATASET_NAME, split="train[:20000]")
        rows = [r for r in rows if r["sql_complexity"] in complexities][:limit]
    else:
        rows = load_dataset(config.DATASET_NAME, split=f"train[:{limit}]")
    return [
        Example(
            id=str(row["id"]),
            domain=row["domain"],
            question=row["sql_prompt"],
            schema=_schema_only(row["sql_context"]),
            setup_sql=row["sql_context"],
            gold_sql=row["sql"],
        )
        for row in rows
    ]
