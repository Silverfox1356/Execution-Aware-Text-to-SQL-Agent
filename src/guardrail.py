"""A safety gate the model's SQL has to pass before we run it.

The agent writes queries against a live database, so we don't want a generated
query to ever write, drop, or reach outside the current database - by mistake or
otherwise. Before executing anything we parse it with SQLGlot and check that it's
a single read-only SELECT. Anything else is refused, not run.

This gives us two things: a real safety story (read-only by construction, not by
hoping the prompt behaves), and two numbers for the benchmark - how often the model
produces valid SQL at all, and how often it tries something unsafe.
"""

from dataclasses import dataclass

import sqlglot
from sqlglot import expressions as exp

# Statement types that read data. A plain SELECT, plus the set operations
# (UNION / INTERSECT / EXCEPT), which are just SELECTs combined. WITH ... SELECT
# parses as a Select with a `with` arg, so it's covered by Select too.
_READ_ONLY_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)

# Anything from this list appearing anywhere in the tree means the query writes,
# changes structure, or reaches outside the database. PRAGMA, ATTACH, and VACUUM
# don't get their own classes in SQLGlot - they parse as a generic Command - so we
# catch those by keyword separately below.
_FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
    exp.Into, exp.Set, exp.Command, exp.Transaction, exp.Merge,
)


@dataclass
class GuardrailResult:
    status: str  # "ok", "invalid" (didn't parse), or "unsafe" (parsed but writes)
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def inspect(sql: str) -> GuardrailResult:
    """Decide whether `sql` is safe to run: one statement, read-only, nothing else."""
    try:
        statements = sqlglot.parse(sql, dialect="sqlite")
    # A TokenError (an unclosed quote, say) fails before parsing even starts. It's
    # still just broken SQL, so it gets the same "invalid" verdict and the loop can
    # ask for a fix, instead of escaping and crashing the whole question.
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError) as error:
        return GuardrailResult("invalid", f"couldn't parse the SQL: {error}")

    statements = [s for s in statements if s is not None]
    if not statements:
        return GuardrailResult("invalid", "no SQL statement found")
    # More than one statement is how a write sneaks in behind a SELECT
    # ("SELECT 1; DROP TABLE users"), so we only ever allow a single statement.
    if len(statements) > 1:
        return GuardrailResult("unsafe", "only a single statement is allowed")

    tree = statements[0]
    if not isinstance(tree, _READ_ONLY_ROOTS):
        return GuardrailResult("unsafe", f"not a read-only query ({tree.key.upper()})")

    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return GuardrailResult("unsafe", f"contains a forbidden operation ({node.key.upper()})")

    return GuardrailResult("ok")
