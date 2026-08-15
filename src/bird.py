"""Loads the BIRD Mini-Dev benchmark: real SQLite databases plus questions.

Unlike the Gretel set, BIRD ships each database as its own .sqlite file that many
questions share, so we point a FileSandbox at the file instead of building tables
from inline SQL. The databases have up to a dozen tables, which is why this project
needs schema retrieval at all - we read a database's schema out as Table objects and
let the retriever pick the few that a given question needs.

Download the data once (it's ~500MB, gitignored) as described in the README; this
module just reads what's already on disk.
"""

import json
import os
from dataclasses import dataclass

import config
from src.schema_retrieval import Table


@dataclass
class BirdQuestion:
    question_id: int
    db_id: str
    question: str
    evidence: str  # a hint that ships with the question (a formula, a column note)
    gold_sql: str
    difficulty: str  # "simple", "moderate", or "challenging"


def _questions_file() -> str:
    return os.path.join(config.BIRD_DIR, "mini_dev_sqlite.json")


def db_path(db_id: str) -> str:
    return os.path.join(config.BIRD_DIR, "dev_databases", db_id, f"{db_id}.sqlite")


def load_questions(limit: int = None, difficulties: set[str] = None) -> list[BirdQuestion]:
    """Read the questions, optionally keeping only some difficulties and capping the
    count. The cap is taken after filtering, so `difficulties` and `limit` compose."""
    with open(_questions_file(), encoding="utf-8") as f:
        rows = json.load(f)

    questions = [
        BirdQuestion(
            question_id=row["question_id"],
            db_id=row["db_id"],
            question=row["question"],
            evidence=row.get("evidence", ""),
            gold_sql=row["SQL"],
            difficulty=row["difficulty"],
        )
        for row in rows
        if not difficulties or row["difficulty"] in difficulties
    ]
    return questions[:limit] if limit else questions


def read_tables(sandbox) -> list[Table]:
    """Pull a database's schema out as Table objects for the retriever: the table
    name, its column names, and the original CREATE TABLE statement to show the model."""
    rows, _ = sandbox.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    tables = []
    for name, ddl in rows:
        columns_info, _ = sandbox.execute(f'PRAGMA table_info("{name}")')
        columns = [column[1] for column in columns_info]
        tables.append(Table(name=name, columns=columns, ddl=ddl))
    return tables
