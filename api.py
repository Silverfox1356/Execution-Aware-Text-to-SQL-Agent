"""Web API around the agent, so a frontend can send a question and get the answer.

Two ways to ask:
  - pass a sample_id to use a built-in Gretel example (its tables and rows are
    already there), or
  - pass your own setup_sql (CREATE TABLE + INSERT) along with the question.

Every request runs in its own throwaway in-memory SQLite database, so anything a
user pastes stays isolated and disappears when the request finishes.

Run it with:  uvicorn api:app --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from src import agent, dataset
from src.database import SQLiteSandbox
from src.dataset import Example, _schema_only
from src.llm import SQLGenerator

# Keep pasted input from getting silly-large.
MAX_QUESTION_CHARS = 2000
MAX_SETUP_SQL_CHARS = 20000

app = FastAPI(title="Execution-Aware Text-to-SQL")
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# One generator for the whole process, and a small set of samples for the picker.
generator = SQLGenerator()
samples = dataset.load_examples(30)
samples_by_id = {example.id: example for example in samples}


class SolveRequest(BaseModel):
    question: str = ""
    sample_id: str | None = None
    setup_sql: str | None = None


class AttemptOut(BaseModel):
    sql: str
    error: str | None


class SolveResponse(BaseModel):
    backend: str
    question: str
    schema_sql: str
    attempts: list[AttemptOut]
    success: bool
    escalated: bool
    final_sql: str | None
    columns: list[str]
    rows: list[list]
    row_count: int
    data_match: bool | None  # None when there's no gold query to compare against
    gold_sql: str | None


@app.get("/health")
def health():
    return {"status": "ok", "backend": generator.name}


@app.get("/samples")
def list_samples():
    """The examples the frontend offers in its 'pick a sample' dropdown."""
    return [
        {"id": e.id, "domain": e.domain, "question": e.question, "schema_sql": e.schema}
        for e in samples
    ]


def _build_example(req: SolveRequest) -> Example:
    if req.sample_id:
        base = samples_by_id.get(req.sample_id)
        if base is None:
            raise HTTPException(404, "unknown sample_id")
        # Let the user tweak the sample's question if they typed one.
        question = req.question.strip() or base.question
        return Example(base.id, base.domain, question, base.schema, base.setup_sql, base.gold_sql)

    if req.setup_sql:
        if not req.question.strip():
            raise HTTPException(400, "question is required with setup_sql")
        if len(req.question) > MAX_QUESTION_CHARS or len(req.setup_sql) > MAX_SETUP_SQL_CHARS:
            raise HTTPException(413, "question or setup_sql is too long")
        return Example("custom", "custom", req.question.strip(),
                       _schema_only(req.setup_sql), req.setup_sql, "")

    raise HTTPException(400, "send either a sample_id or your own setup_sql")


@app.post("/solve", response_model=SolveResponse)
def solve(req: SolveRequest):
    example = _build_example(req)
    sandbox = SQLiteSandbox()
    try:
        result = agent.run_agent(example, sandbox, generator)
        if result.setup_failed:
            raise HTTPException(400, "couldn't load that schema - check the CREATE TABLE / INSERT SQL")

        columns, rows, data_match = [], [], None
        if result.success:
            columns, raw_rows, _ = sandbox.run_with_columns(result.final_sql)
            rows = [list(r) for r in raw_rows]
            if example.gold_sql:
                _, gold_rows, gold_error = sandbox.run_with_columns(example.gold_sql)
                if gold_error is None:
                    data_match = agent.rows_match(result.rows, gold_rows)

        return SolveResponse(
            backend=generator.name,
            question=example.question,
            schema_sql=example.schema,
            attempts=[AttemptOut(sql=a.sql, error=a.error) for a in result.attempts],
            success=result.success,
            escalated=result.escalated,
            final_sql=result.final_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            data_match=data_match,
            gold_sql=example.gold_sql or None,
        )
    finally:
        sandbox.close()
