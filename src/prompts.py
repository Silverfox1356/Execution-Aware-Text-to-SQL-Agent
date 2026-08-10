"""The two prompts: one to write a query, one to fix a broken one.

They live here (not inside the LLM client) so the wording is easy to find and
change. Each function returns a (system, user) pair.
"""

# I tried a longer version of this prompt with extra rules (join to get names,
# always include the GROUP BY columns, and so on). It made the 8B model worse, not
# better, so I went back to keeping it short. The README's Results section has the
# numbers. Turns out a bigger model handled the extra rules fine and the small one
# didn't, which is worth remembering.
SYSTEM = (
    "You are an expert data analyst who writes correct SQL. "
    "You are given a database schema and a question. "
    "Reply with a single SQL query and nothing else - no explanation, no markdown. "
    "Only use tables and columns that appear in the schema."
)


def generation_messages(question: str, schema: str):
    """First try: write a query from just the schema and the question."""
    user = (
        f"Database schema:\n{schema}\n\n"
        f"Question: {question}\n\n"
        "Write the SQL query that answers the question."
    )
    return SYSTEM, user


def revision_messages(question: str, schema: str, previous_sql: str, error: str):
    """Retry: show the query that broke and the database error, and ask for a fix."""
    user = (
        f"Database schema:\n{schema}\n\n"
        f"Question: {question}\n\n"
        f"This query failed:\n{previous_sql}\n\n"
        f"The database returned this error:\n{error}\n\n"
        "Fix the query so it runs. Check table names, column names, and table "
        "aliases against the schema. Reply with the corrected SQL query only."
    )
    return SYSTEM, user
