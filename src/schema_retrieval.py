"""Pick the tables a question actually needs, so the prompt stays small.

Real databases (like the ones in BIRD) have dozens of tables. Dumping every
CREATE TABLE into the prompt is wasteful and, worse, distracts the model with
tables that have nothing to do with the question. So before generating, we score
each table against the question and keep only the top few.

The scoring here is deliberately simple: overlap between the words in the question
and the words in each table's name and columns. It's easy to explain and easy to
check. Whether something fancier (embeddings) would do better is exactly what the
ablation is meant to answer - so we start with the plain version and measure.
"""

import re
from dataclasses import dataclass

# Words that carry no signal about which table to use. Kept short on purpose -
# a long hand-tuned stoplist is its own kind of overfitting.
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "by", "with",
    "how", "many", "much", "what", "which", "who", "list", "show", "give", "find",
    "all", "each", "per", "is", "are", "was", "were", "that", "this", "from",
    "count", "number", "total", "average", "sum", "name", "names", "id",
}


@dataclass
class Table:
    name: str
    columns: list[str]
    ddl: str  # the CREATE TABLE statement, shown to the model as-is


def _tokens(text: str) -> set[str]:
    """Break text into lowercase word tokens, splitting snake_case and camelCase
    so `order_items` and `orderItems` both contribute `order` and `items`."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)  # camelCase -> camel Case
    words = re.split(r"[^a-zA-Z0-9]+", spaced)
    return {w.lower() for w in words if len(w) > 2 and w.lower() not in _STOPWORDS}


def _table_tokens(table: Table) -> set[str]:
    tokens = _tokens(table.name)
    for column in table.columns:
        tokens |= _tokens(column)
    return tokens


def select_tables(question: str, tables: list[Table], top_k: int,
                  evidence: str = "") -> list[Table]:
    """Return the `top_k` tables most relevant to the question.

    Tables are ranked by how many question words overlap their name and columns,
    with a table whose name is mentioned outright pushed to the top. Ties keep the
    schema's original order, so the result is stable and reproducible.
    """
    query_tokens = _tokens(f"{question} {evidence}")

    scored = []
    for index, table in enumerate(tables):
        overlap = len(query_tokens & _table_tokens(table))
        named = 2 if _tokens(table.name) & query_tokens else 0
        scored.append((overlap + named, -index, table))

    scored.sort(reverse=True)
    return [table for _, _, table in scored[:top_k]]


def schema_text(tables: list[Table]) -> str:
    """Stitch the selected tables' DDL back into one schema string for the prompt.

    Each statement is terminated with a semicolon. SQLite's stored DDL doesn't
    include one, and the value-hint step relies on semicolons to tell the CREATE
    TABLE statements apart, so we add them here."""
    return "\n\n".join(table.ddl.strip().rstrip(";") + ";" for table in tables)
