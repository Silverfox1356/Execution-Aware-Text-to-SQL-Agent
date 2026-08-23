"""Tests for the sandbox, the data-match check, and the reflection loop.

Everything here runs offline - no model, no Neon, no dataset download. We swap in a
fake generator that returns canned queries, so we can pin down exactly how the loop
behaves when queries fail.
"""

import sqlite3

import config
from src import agent, database
from src.database import FileSandbox, SQLiteSandbox
from src.dataset import Example


SETUP = (
    "CREATE TABLE fruit (id INT, name TEXT, qty INT);"
    "INSERT INTO fruit (id, name, qty) VALUES (1, 'apple', 5), (2, 'pear', 3);"
)
EXAMPLE = Example(
    id="t1",
    domain="test",
    question="How many of each fruit?",
    schema="CREATE TABLE fruit (id INT, name TEXT, qty INT);",
    setup_sql=SETUP,
    gold_sql="SELECT name, qty FROM fruit",
)


class ScriptedGenerator:
    """Hands back a fixed list of queries, one per call, and ignores the prompt."""

    def __init__(self, queries):
        self._queries = list(queries)
        self.calls = 0

    def generate(self, question, schema, previous_sql=None, error=None):
        sql = self._queries[self.calls]
        self.calls += 1
        return sql


def test_sandbox_runs_schema_and_query():
    sandbox = SQLiteSandbox()
    sandbox.load_schema(SETUP)
    rows, error = sandbox.execute("SELECT name, qty FROM fruit ORDER BY id")
    assert error is None
    assert rows == [("apple", 5), ("pear", 3)]


def test_sandbox_reports_error_on_bad_sql():
    sandbox = SQLiteSandbox()
    sandbox.load_schema(SETUP)
    rows, error = sandbox.execute("SELECT missing_col FROM fruit")
    assert rows is None
    assert "missing_col" in error


def test_rows_match_ignores_row_order():
    assert agent.rows_match([("apple", 5), ("pear", 3)], [("pear", 3), ("apple", 5)])


def test_rows_match_normalizes_numeric_types():
    assert agent.rows_match([(5,)], [(5.0,)])


def test_rows_match_detects_difference():
    assert not agent.rows_match([("apple", 5)], [("apple", 6)])


def test_value_hints_lists_small_columns_and_skips_big_ones():
    sandbox = SQLiteSandbox()
    sandbox.load_schema(
        "CREATE TABLE sales (id INT, region TEXT, note TEXT);"
        "INSERT INTO sales VALUES (1,'North','a'),(2,'South','b'),(3,'North','c');"
    )
    schema = "CREATE TABLE sales (id INT, region TEXT, note TEXT);"
    hints = database.value_hints(sandbox, schema, max_distinct=2)

    # region has 2 distinct values, so it's listed with the real spelling.
    assert "region" in hints and "'North'" in hints and "'South'" in hints
    # note has 3 distinct values (over the limit), so it's left out.
    assert "note" not in hints


def test_loop_recovers_after_errors():
    # Fails twice (bad column, bad table), succeeds on the third try.
    generator = ScriptedGenerator([
        "SELECT nope FROM fruit",
        "SELECT * FROM missing_table",
        "SELECT name, qty FROM fruit",
    ])
    result = agent.run_agent(EXAMPLE, SQLiteSandbox(), generator, max_attempts=3)

    assert result.success is True
    assert result.escalated is False
    assert len(result.attempts) == 3
    assert result.attempts[0].error is not None
    assert result.attempts[2].error is None


def test_loop_escalates_when_never_valid():
    generator = ScriptedGenerator(["SELECT bad FROM fruit"] * 3)
    result = agent.run_agent(EXAMPLE, SQLiteSandbox(), generator, max_attempts=3)

    assert result.success is False
    assert result.escalated is True
    assert len(result.attempts) == 3


class VotingGenerator:
    """Feeds fixed candidates to sample(). generate() isn't used in this test."""

    def __init__(self, candidates):
        self._candidates = candidates

    def sample(self, question, schema, n):
        return list(self._candidates)


def test_self_consistency_picks_majority_result():
    # Two candidates agree on a valid result, one errors and one is a valid
    # outlier. Majority vote should keep the agreed-upon result.
    generator = VotingGenerator([
        "SELECT name, qty FROM fruit",
        "SELECT name, qty FROM fruit",
        "SELECT nope FROM fruit",          # errors, ignored
        "SELECT name FROM fruit",          # runs but different shape (minority)
    ])
    result = agent.run_agent(EXAMPLE, SQLiteSandbox(), generator,
                             max_attempts=3, self_consistency_n=4)

    assert result.success is True
    assert len(result.attempts) == 1
    assert result.final_sql == "SELECT name, qty FROM fruit"


def test_loop_stops_early_on_first_success():
    generator = ScriptedGenerator(["SELECT name FROM fruit", "SELECT nope FROM fruit"])
    result = agent.run_agent(EXAMPLE, SQLiteSandbox(), generator, max_attempts=3)

    assert result.success is True
    assert len(result.attempts) == 1
    assert generator.calls == 1  # did not waste a second generation


def test_file_sandbox_reads_but_cannot_write(tmp_path):
    # Build a small database file, then reopen it through the read-only FileSandbox.
    path = tmp_path / "demo.sqlite"
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE t (id INT); INSERT INTO t VALUES (1), (2);")
    con.commit()
    con.close()

    sandbox = FileSandbox(str(path))
    rows, error = sandbox.execute("SELECT count(*) FROM t")
    assert error is None and rows == [(2,)]

    # The file is opened read-only, so a write is rejected by SQLite itself - a
    # backstop behind the guardrail.
    _, write_error = sandbox.execute("INSERT INTO t VALUES (3)")
    assert write_error is not None
    sandbox.close()


def test_guarded_loop_refuses_write_and_escalates():
    # With the guardrail on, a query that isn't read-only never reaches the database:
    # it's refused, fed back as an error, and after the retries the run escalates.
    generator = ScriptedGenerator(["DROP TABLE fruit"] * 3)
    result = agent.run_agent(EXAMPLE, SQLiteSandbox(), generator,
                             max_attempts=3, enforce_read_only=True)

    assert result.success is False and result.escalated is True
    assert all("rejected" in attempt.error for attempt in result.attempts)


def test_execute_caps_rows_at_max_result_rows():
    # The row limit is a governance guard so a query can't dump a whole table.
    original = config.MAX_RESULT_ROWS
    config.MAX_RESULT_ROWS = 3
    try:
        sandbox = SQLiteSandbox()
        sandbox.load_schema("CREATE TABLE n (x INT); INSERT INTO n VALUES (1),(2),(3),(4),(5);")
        rows, error = sandbox.execute("SELECT x FROM n")
        assert error is None and len(rows) == 3
    finally:
        config.MAX_RESULT_ROWS = original


def test_query_timeout_interrupts_runaway_query():
    # A runaway query (an infinite recursive CTE stands in for BIRD's accidental
    # cross joins) is cut off and reported as an error instead of hanging forever.
    original = config.QUERY_TIMEOUT_SECONDS
    config.QUERY_TIMEOUT_SECONDS = 1
    try:
        sandbox = SQLiteSandbox()
        sandbox.load_schema(SETUP)
        rows, error = sandbox.execute(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
            "SELECT count(*) FROM c")
        assert rows is None and error == "interrupted"
        # The connection still works for the next query.
        assert sandbox.execute("SELECT qty FROM fruit WHERE id = 1")[0] == [(5,)]
        sandbox.close()
    finally:
        config.QUERY_TIMEOUT_SECONDS = original
