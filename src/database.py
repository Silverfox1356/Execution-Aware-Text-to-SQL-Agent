"""The database the agent runs its queries against.

Three backends, same handful of methods (reset, load_schema, execute):
  - SQLiteSandbox   : in-memory, nothing to set up. The default for Gretel.
  - FileSandbox     : an existing .sqlite file opened read-only, used for BIRD.
  - PostgresSandbox : a throwaway schema on Neon, used when DATABASE_URL is set.

For the first two the query methods are identical, so they share a small base.
Every example starts clean: reset() wipes the database, load_schema() creates that
example's tables and rows, and execute() returns (rows, error) with one of them set
to None. That error string is what the reflection loop reacts to.
"""

import re
import sqlite3
import threading

import config


def create_sandbox():
    # Use Neon if the user gave us a connection string, otherwise local SQLite.
    if config.DATABASE_URL:
        return PostgresSandbox(config.DATABASE_URL)
    return SQLiteSandbox()


class _SqliteBackend:
    """Shared query methods for the two SQLite-based sandboxes. Subclasses just set
    up `self._connection` and decide what reset/load_schema mean for them."""

    def _guard(self):
        # interrupt() is safe to call from another thread and stops whatever query is
        # running on the connection. We arm a timer before a query and cancel it after,
        # so a runaway query raises instead of hanging forever. Returns the timer.
        timer = threading.Timer(config.QUERY_TIMEOUT_SECONDS, self._connection.interrupt)
        timer.start()
        return timer

    def execute(self, sql: str):
        timer = self._guard()
        try:
            cursor = self._connection.execute(sql)
            return cursor.fetchmany(config.MAX_RESULT_ROWS), None
        except Exception as error:
            return None, str(error)
        finally:
            timer.cancel()

    def run_with_columns(self, sql: str):
        # Like execute(), but also returns the column names. The web UI uses this
        # to label the result table; the agent loop doesn't need the names.
        timer = self._guard()
        try:
            cursor = self._connection.execute(sql)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            return columns, cursor.fetchmany(config.MAX_RESULT_ROWS), None
        except Exception as error:
            return [], [], str(error)
        finally:
            timer.cancel()

    def close(self):
        self._connection.close()


class SQLiteSandbox(_SqliteBackend):
    def __init__(self):
        self._connection = sqlite3.connect(":memory:")

    def reset(self):
        # Easiest way to wipe an in-memory database is to open a new one.
        self._connection.close()
        self._connection = sqlite3.connect(":memory:")

    def load_schema(self, setup_sql: str):
        self._connection.executescript(setup_sql)
        self._connection.commit()


class FileSandbox(_SqliteBackend):
    """Runs queries against a pre-built .sqlite file, opened read-only.

    BIRD ships each database as one big file shared by many questions, so there's
    nothing to build or wipe - the data is already there and we never write to it.
    reset() and load_schema() are therefore no-ops that keep the same interface the
    agent loop expects, and read-only mode is a second line of defence behind the
    guardrail: even a query that slipped past it can't change the file.
    """

    def __init__(self, path: str):
        self._connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)

    def reset(self):
        pass

    def load_schema(self, setup_sql: str):
        pass


def _split_columns(body: str) -> list[str]:
    # Split a column list on commas, but not the commas inside things like
    # VARCHAR(255) or DECIMAL(10, 2).
    parts, depth, current = [], 0, ""
    for char in body:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    if current.strip():
        parts.append(current)
    return parts


def _text_columns(schema: str):
    """Yield (table, column) for every text-typed column in the CREATE statements."""
    text_types = ("TEXT", "VARCHAR", "CHAR", "STRING")
    for statement in schema.split(";"):
        match = re.match(r"\s*CREATE TABLE\s+([^\s(]+)\s*\((.*)\)\s*$",
                         statement, re.IGNORECASE | re.DOTALL)
        if not match:
            continue
        table = match.group(1)
        for column_def in _split_columns(match.group(2)):
            tokens = column_def.split()
            if len(tokens) < 2:
                continue
            column, column_type = tokens[0].strip('"'), " ".join(tokens[1:]).upper()
            if any(t in column_type for t in text_types):
                yield table, column


def value_hints(sandbox, schema: str, max_distinct: int) -> str:
    """Build a few '-- table.column values: ...' lines listing the real values of
    small text columns, so the model doesn't have to guess how a literal is spelled.

    We only list a column if it has a handful of distinct values (a category like
    region or status). Columns with lots of values, like names, are skipped -
    listing five sample names would just mislead the model.
    """
    lines = []
    for table, column in _text_columns(schema):
        # Read distinct values from a bounded sample of rows, not the whole table,
        # so this stays fast on BIRD's multi-hundred-MB databases.
        rows, error = sandbox.execute(
            f"SELECT DISTINCT {column} FROM "
            f"(SELECT {column} FROM {table} LIMIT {config.HINT_SCAN_ROWS}) "
            f"LIMIT {max_distinct + 1}")
        if error or not rows:
            continue
        values = [r[0] for r in rows if r[0] is not None]
        if 0 < len(values) <= max_distinct:
            shown = ", ".join(repr(str(v)) for v in values)
            lines.append(f"-- {table}.{column} values: {shown}")
    return "\n".join(lines)


class PostgresSandbox:
    """Reuses one 'sandbox' schema that we drop and recreate for each example.

    Neon's free tier gives you a single database, so we isolate examples by schema
    instead of by database. Dropping the schema is also quick.
    """

    SCHEMA = "sandbox"

    def __init__(self, database_url: str):
        import psycopg2  # only needed for the Postgres path, so import it here

        self._connection = psycopg2.connect(database_url)
        self._connection.autocommit = True

    def reset(self):
        with self._connection.cursor() as cursor:
            cursor.execute(f"DROP SCHEMA IF EXISTS {self.SCHEMA} CASCADE;")
            cursor.execute(f"CREATE SCHEMA {self.SCHEMA};")
            cursor.execute(f"SET search_path TO {self.SCHEMA};")

    def load_schema(self, setup_sql: str):
        with self._connection.cursor() as cursor:
            cursor.execute(f"SET search_path TO {self.SCHEMA};")
            cursor.execute(setup_sql)

    def execute(self, sql: str):
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(f"SET search_path TO {self.SCHEMA};")
                cursor.execute(sql)
                rows = cursor.fetchall()
            return rows, None
        except Exception as error:
            # A failed query aborts the transaction, but autocommit means it's
            # already rolled back, so the next example isn't affected.
            return None, str(error).strip()

    def close(self):
        self._connection.close()
