"""Dynamic few-shot: retrieve solved question->SQL pairs to guide generation.

This is the biggest non-model lever in the Text-to-SQL literature (LinkedIn's SQL
Bot, DAIL-SQL, Pinterest): instead of asking the model to invent SQL from a cold
prompt, show it a few verified question->SQL examples similar to the current
question so it copies the pattern.

We draw examples only from databases *other* than the one being queried. That keeps
it leakage-free: a different schema means the model can't copy an example's SQL as
the answer, it can only learn the transferable structure (window functions,
GROUP BY/HAVING, date filters, nested subqueries). Retrieval reuses the same
keyword scorer as table selection, so no new dependency and nothing to explain twice.

Note: the literature's large few-shot gains come from same-schema examples, which
leak the answer and are excluded here. The leak-safe cross-database version measured
as a null on this benchmark (see README) - kept as a documented negative result.
"""

from src.schema_retrieval import _tokens


def select_examples(question: str, evidence: str, pool, current_db_id: str, k: int):
    """Return up to k solved examples from other databases, ranked by word overlap
    with the question and evidence. Same-database examples are skipped so an example
    can never leak the answer to a same-schema question."""
    query_tokens = _tokens(f"{question} {evidence}")

    scored = []
    for index, example in enumerate(pool):
        if example.db_id == current_db_id:
            continue
        overlap = len(query_tokens & _tokens(f"{example.question} {example.evidence}"))
        if overlap:
            scored.append((overlap, -index, example))

    scored.sort(reverse=True)
    return [example for _, _, example in scored[:k]]


def format_examples(examples) -> str:
    """Format retrieved pairs as a prompt block. Returns "" when there are none."""
    if not examples:
        return ""
    blocks = [f"Q: {example.question}\nSQL: {example.gold_sql}" for example in examples]
    return ("Similar solved examples from other databases (for pattern only, the "
            "tables differ):\n\n" + "\n\n".join(blocks))
