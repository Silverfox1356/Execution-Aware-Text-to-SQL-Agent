"""A small web UI for the agent. Pick a sample or paste your own schema, ask a
question, and watch the agent write SQL, run it, and fix its own errors.

Run it with:  streamlit run streamlit_app.py
"""

import re
import time

import pandas as pd
import streamlit as st

import config
from src import agent, dataset
from src.database import SQLiteSandbox
from src.dataset import Example, _schema_only
from src.llm import SQLGenerator
from src import llm

st.set_page_config(page_title="Execution-Aware Text-to-SQL", page_icon="🛠️", layout="centered")

# Model choices for the Groq backend (gpt-oss family; Groq retired Llama-3.x). Only
# shown when the backend resolves to groq - other backends take their model from .env
# (e.g. LLM_PROVIDER=together -> Qwen3.5-9B, the project's current base model).
MODELS = {
    "GPT-OSS 20B (fast)": "openai/gpt-oss-20b",
    "GPT-OSS 120B (accurate)": "openai/gpt-oss-120b",
}

# Starter questions for the e-commerce dataset in examples/ecommerce.sql.
EXAMPLE_QUESTIONS = [
    "Total revenue per product category for completed orders",
    "Top 5 customers by total amount spent",
    "Which products have never been ordered?",
    "Average order value per city",
]


@st.cache_resource
def get_generator(model_id):
    return SQLGenerator()


@st.cache_data(show_spinner="Loading examples...")
def get_samples():
    return dataset.load_examples(30)


@st.cache_data(show_spinner=False)
def get_table_data(setup_sql):
    """Load an example's tables and return the rows in each, for the data preview.
    Returns None if the schema can't be loaded on SQLite."""
    sandbox = SQLiteSandbox()
    try:
        try:
            sandbox.load_schema(setup_sql)
        except Exception:
            return None
        tables = re.findall(r'CREATE TABLE\s+["\']?([^\s("\']+)', setup_sql, re.IGNORECASE)
        preview = {}
        for table in tables:
            columns, rows, error = sandbox.run_with_columns(f"SELECT * FROM {table}")
            if error is None:
                preview[table] = (columns, rows)
        return preview
    finally:
        sandbox.close()


def render_data_preview(setup_sql, max_rows=10):
    """Show the rows in each table, so you can see what the query runs against."""
    preview = get_table_data(setup_sql)
    if preview is None:
        st.caption("Couldn't preview the data - the schema didn't load on SQLite.")
        return
    for table, (columns, rows) in preview.items():
        st.caption(f"{table} ({len(rows)} rows)")
        if rows:
            st.dataframe(pd.DataFrame(rows[:max_rows], columns=columns),
                         width="stretch", hide_index=True)
            if len(rows) > max_rows:
                st.caption(f"showing the first {max_rows} of {len(rows)} rows")
        else:
            st.caption("(empty)")


def solve(example, max_attempts):
    """Run the agent and pull back the columns and rows for the final query."""
    sandbox = SQLiteSandbox()
    try:
        # enforce_read_only turns on the guardrail: anything that isn't a read-only
        # SELECT is refused before it can touch the database.
        result = agent.run_agent(example, sandbox, generator, max_attempts=max_attempts,
                                 enforce_read_only=True)
        columns, rows, data_match = [], [], None
        if result.success:
            columns, rows, _ = sandbox.run_with_columns(result.final_sql)
            if example.gold_sql:
                _, gold_rows, gold_error = sandbox.run_with_columns(example.gold_sql)
                if gold_error is None:
                    data_match = agent.rows_match(result.rows, gold_rows)
        return result, columns, rows, data_match
    finally:
        sandbox.close()


def use_question(text):
    st.session_state["question_box"] = text


st.title("Execution-Aware Text-to-SQL")
st.caption("Watch the agent write SQL, run it against a database, and fix its own mistakes.")

backend = llm._resolve_backend()

with st.sidebar:
    st.subheader("Setup")
    # The model picker only does anything on the Groq backend; on together/deepinfra/
    # ollama the model comes from .env, so hide the dead control there.
    if backend == "groq":
        model_label = st.selectbox("Model", list(MODELS))
        config.GROQ_MODEL = MODELS[model_label]
    max_attempts = st.slider("Max attempts", 1, 5, config.MAX_ATTEMPTS)
    value_hints_on = st.toggle(
        "Data-value hints", value=config.DATA_VALUE_HINTS,
        help="List the real values of small text columns next to the schema so the "
             "model spells string literals right. Toggle it and re-run to see the effect.")
    st.write("**Database:** in-memory SQLite")
    st.write("**Guardrail:** read-only (SELECT only)")

config.DATA_VALUE_HINTS = value_hints_on
generator = get_generator(config.GROQ_MODEL if backend == "groq" else config.LLM_PROVIDER)
st.sidebar.caption(f"Active backend: {generator.name}")
st.sidebar.divider()
st.sidebar.caption(
    "Every run happens in a throwaway database that's created for the request "
    "and thrown away after. Nothing you enter is saved."
)

mode = st.radio(
    "Input mode",
    ["Use a sample", "Bring your own schema"],
    horizontal=True,
    label_visibility="collapsed",
)

example = None

if mode == "Use a sample":
    samples = get_samples()
    index = st.selectbox(
        "Pick an example",
        range(len(samples)),
        format_func=lambda i: f"{samples[i].domain} — {samples[i].question[:70]}",
    )
    base = samples[index]
    st.markdown("**Schema**")
    st.code(base.schema, language="sql")

    st.markdown("**Data**")
    render_data_preview(base.setup_sql)

    # Prefill the question box with the sample's own question when the sample changes.
    if st.session_state.get("last_sample") != index:
        st.session_state["question_box"] = base.question
        st.session_state["last_sample"] = index

    question = st.text_input("Question", key="question_box")
    if question.strip():
        example = Example(base.id, base.domain, question.strip(),
                          base.schema, base.setup_sql, base.gold_sql)
else:
    uploaded = st.file_uploader("Upload a .sql file (CREATE TABLE + INSERT)", type=["sql"])
    if uploaded is not None:
        setup_sql = uploaded.getvalue().decode("utf-8", errors="ignore")
        st.caption(f"Loaded **{uploaded.name}** ({len(setup_sql):,} characters).")
        with st.expander("Show the uploaded SQL"):
            st.code(setup_sql, language="sql")
    else:
        setup_sql = st.text_area(
            "...or paste schema and data (SQLite syntax)",
            height=220,
            placeholder="CREATE TABLE employees (id INT, name TEXT, dept TEXT, salary INT);\n"
                        "INSERT INTO employees VALUES\n"
                        "  (1, 'Ana', 'Engineering', 120000),\n"
                        "  (2, 'Bo', 'Engineering', 100000),\n"
                        "  (3, 'Cy', 'Sales', 90000);",
        )
        st.caption(
            "Paste `CREATE TABLE` statements **and** `INSERT` statements, each ending "
            "with a semicolon. The tables live only for this run."
        )

    if setup_sql.strip():
        st.markdown("**Data**")
        render_data_preview(setup_sql)
        st.caption("Try one (fits the sample e-commerce dataset):")
        button_cols = st.columns(2)
        for i, suggestion in enumerate(EXAMPLE_QUESTIONS):
            button_cols[i % 2].button(suggestion, key=f"suggest_{i}", width="stretch",
                                      on_click=use_question, args=(suggestion,))

    question = st.text_input("Question", key="question_box",
                             placeholder="e.g. revenue per product category")
    if setup_sql.strip() and question.strip():
        example = Example("custom", "custom", question.strip(),
                          _schema_only(setup_sql), setup_sql, "")

# An optional hint, the same idea as BIRD's "evidence": extra domain context (a
# formula, a definition) that gets appended to the question. Great for showing how
# much a small nudge helps on a question the model gets wrong on its own.
hint = st.text_input(
    "Optional hint",
    placeholder="e.g. revenue = price × quantity; 'completed' orders only",
    help="Extra context appended to the question, like BIRD's evidence field.")
if example is not None and hint.strip():
    example = Example(example.id, example.domain,
                      f"{example.question}\n\nUseful context: {hint.strip()}",
                      example.schema, example.setup_sql, example.gold_sql)

if st.button("Run", type="primary", width="stretch", key="run", disabled=example is None):
    start = time.perf_counter()
    with st.spinner("Generating and testing SQL..."):
        result, columns, rows, data_match = solve(example, max_attempts)
    # Keep the result in session state so it survives later button clicks
    # (downloading a CSV, picking a suggestion) instead of vanishing on rerun.
    st.session_state["last_run"] = {
        "result": result, "columns": columns, "rows": rows,
        "data_match": data_match, "seconds": time.perf_counter() - start,
    }

last_run = st.session_state.get("last_run")
if last_run:
    result = last_run["result"]
    rows, columns = last_run["rows"], last_run["columns"]

    if result.setup_failed:
        st.error("Couldn't load that schema. Check the CREATE TABLE and INSERT statements.")
        st.stop()

    st.divider()
    tail = f"{len(rows)} row(s)" if result.success else "escalated"
    st.caption(f"⏱ {last_run['seconds']:.1f}s · {len(result.attempts)} attempt(s) · {tail}")

    st.subheader("Reflection loop")
    for number, attempt in enumerate(result.attempts, start=1):
        with st.container(border=True):
            st.markdown(f"**Attempt {number}**")
            st.code(attempt.sql, language="sql")
            if attempt.error is None:
                st.success("Ran successfully")
            elif "rejected" in attempt.error:
                st.warning(f"Refused by the read-only guardrail — {attempt.error}")
            else:
                st.error(f"Database error: {attempt.error}")

    st.divider()
    if result.success:
        st.subheader("Result")
        st.code(result.final_sql, language="sql")

        if last_run["data_match"] is True:
            st.success("Matches the expected answer.")
        elif last_run["data_match"] is False:
            st.warning("Runs, but returns different rows than the expected answer.")
        else:
            st.caption("No reference answer to compare against.")

        if rows:
            table = pd.DataFrame(rows, columns=columns)
            st.dataframe(table, width="stretch", hide_index=True)
            st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"),
                               "result.csv", "text/csv")
        else:
            st.info("The query ran but returned no rows.")
    else:
        st.error(
            f"Gave up after {len(result.attempts)} attempts. In a real system this "
            "would be handed to a person to sort out."
        )
