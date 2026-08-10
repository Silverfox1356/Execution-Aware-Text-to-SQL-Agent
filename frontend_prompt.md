# Frontend: API contract + Lovable prompt

The frontend talks to the FastAPI backend in [api.py](api.py). Run the backend
locally with:

```bash
uvicorn api:app --reload    # serves at http://localhost:8000
```

Interactive API docs are at `http://localhost:8000/docs`.

---

## API contract

Base URL: your deployed backend (e.g. `https://your-app.onrender.com`) or
`http://localhost:8000` while developing.

### `GET /health`
```json
{ "status": "ok", "backend": "groq (llama-3.1-8b-instant)" }
```

### `GET /samples`
Returns the built-in examples for the "pick a sample" dropdown.
```json
[
  {
    "id": "5097",
    "domain": "forestry",
    "question": "What is the total volume of timber sold by each salesperson...",
    "schema_sql": "CREATE TABLE salesperson (...);\nCREATE TABLE timber_sales (...);"
  }
]
```

### `POST /solve`
Send **either** a `sample_id` **or** your own `setup_sql`, plus a `question`.

Request (sample mode):
```json
{ "sample_id": "5097", "question": "" }
```
Request (bring-your-own mode):
```json
{
  "question": "average salary per department",
  "setup_sql": "CREATE TABLE emp (id INT, name TEXT, dept TEXT, salary INT); INSERT INTO emp VALUES (1,'Ana','Eng',120),(2,'Bo','Eng',100);"
}
```

Response:
```json
{
  "backend": "groq (llama-3.1-8b-instant)",
  "question": "average salary per department",
  "schema_sql": "CREATE TABLE emp (...);",
  "attempts": [
    { "sql": "SELECT dept, AVG(salary) FROM emp GROUP BY dept;", "error": null }
  ],
  "success": true,
  "escalated": false,
  "final_sql": "SELECT dept, AVG(salary) FROM emp GROUP BY dept;",
  "columns": ["dept", "AVG(salary)"],
  "rows": [["Eng", 110.0], ["Sales", 90.0]],
  "row_count": 2,
  "data_match": null,
  "gold_sql": null
}
```

Notes for the UI:
- `attempts` is the reflection loop. Each item is one try; `error` is `null` if that
  query ran, or the database's error message if it failed and got sent back for a fix.
- `success` false + `escalated` true means it gave up after 3 tries.
- `data_match` is `true`/`false` only for samples whose gold query also runs; it's
  `null` when there's nothing to compare against (custom SQL, or a gold query that
  won't run on SQLite).
- Errors come back as HTTP 400/404/413 with `{ "detail": "..." }`.

---

## Paste this into Lovable

> Build a single-page web app called **"Execution-Aware Text-to-SQL"**. It sends a
> question to a backend API and shows how the AI writes SQL, runs it, and fixes its
> own errors.
>
> The API base URL is configurable (env var), default `http://localhost:8000`.
>
> **Layout:**
> - A header with the title and a small badge showing the model, from `GET /health`
>   (`backend` field).
> - An input card with two tabs:
>   - **"Use a sample"**: a dropdown filled from `GET /samples` (show `domain` -
>     `question`). When one is picked, show its `schema_sql` in a read-only code
>     block and put its `question` in an editable text field.
>   - **"Bring your own"**: a large code textarea labelled "Schema + data (CREATE
>     TABLE and INSERT)" and a text field for the question.
> - A primary **"Run"** button. While waiting, show a loading state.
>
> **On Run**, POST to `/solve`:
> - sample tab: `{ "sample_id": <id>, "question": <edited question> }`
> - bring-your-own tab: `{ "question": <question>, "setup_sql": <textarea> }`
>
> **Results panel** (from the response):
> - Show the schema being queried (`schema_sql`) in a code block.
> - Show the **reflection loop** as a vertical timeline, one card per item in
>   `attempts`: the `sql` in a code block, and a status pill - green "ran" if
>   `error` is null, red "failed" with the `error` text underneath if not. This is
>   the highlight of the app, so make it clear that a failed attempt feeds the error
>   into the next one.
> - If `success`, show the **final query** (`final_sql`) prominently and a **result
>   table** from `columns` and `rows`.
> - Show a badge: if `data_match` is true "Matches expected data" (green), if false
>   "Differs from expected" (amber), if null nothing (or a subtle "no reference
>   answer").
> - If `escalated` is true, show a clear "Gave up after 3 attempts" message instead
>   of a result table.
> - Handle API errors by showing the `detail` message.
>
> Make it clean and modern, responsive, with light and dark mode. Use a monospace
> font for all SQL. No backend or database in Lovable - it only calls this API.

---

## Deploying the backend (so Lovable can reach it)

Lovable's frontend needs a public API URL. Host `api.py` on a free tier, e.g. Render:

1. Push this repo to GitHub.
2. New Render **Web Service** from the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
5. Set env vars: `GROQ_API_KEY` (required) and `CORS_ORIGINS` = your Lovable app URL.

Then point the Lovable app's API base URL at the Render URL.
