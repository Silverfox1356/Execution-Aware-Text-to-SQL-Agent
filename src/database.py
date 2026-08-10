"""The database the agent runs its queries against.

Two backends, same three methods (reset, load_schema, execute):
  - SQLiteSandbox   : in-memory, nothing to set up. The default.
  - PostgresSandbox : a throwaway schema on Neon, used when DATABASE_URL is set.

Every example starts clean: reset() wipes the database, load_schema() creates that
example's tables and rows, and execute() returns (rows, error) with one of them set
to None. That error string is what the reflection loop reacts to.
"""

import sqlite3

import config


def create_sandbox():
    # Use Neon if the user gave us a connection string, otherwise local SQLite.
    if config.DATABASE_URL:
        return PostgresSandbox(config.DATABASE_URL)
    return SQLiteSandbox()


class SQLiteSandbox:
    def __init__(self):
        self._connection = sqlite3.connect(":memory:")

    def reset(self):
        # Easiest way to wipe an in-memory database is to open a new one.
        self._connection.close()
        self._connection = sqlite3.connect(":memory:")

    def load_schema(self, setup_sql: str):
        self._connection.executescript(setup_sql)
        self._connection.commit()

    def execute(self, sql: str):
        try:
            cursor = self._connection.execute(sql)
            return cursor.fetchall(), None
        except Exception as error:
            return None, str(error)

    def close(self):
        self._connection.close()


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
