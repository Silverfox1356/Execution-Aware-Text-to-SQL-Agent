"""A small web UI for the agent. Pick a sample or paste your own schema, ask a
question, and watch the agent write SQL, run it, and fix its own errors.

Run it with:  streamlit run streamlit_app.py
"""

import re

import pandas as pd
import streamlit as st

from src import agent, dataset
from src.database import SQLiteSandbox
from src.dataset import Example, _schema_only
from src.llm import SQLGenerator

st.set_page_config(page_title="Execution-Aware Text-to-SQL", page_icon="🛠️", layout="centered")


@st.cache_resource
def get_generator():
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


def render_data_preview(setup_sql, max_rows=50):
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


def solve(example):
    """Run the agent and pull back the columns and rows for the final query."""
    sandbox = SQLiteSandbox()
    try:
        result = agent.run_agent(example, sandbox, generator)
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


generator = get_generator()

st.title("Execution-Aware Text-to-SQL")
st.caption("Watch the agent write SQL, run it against a database, and fix its own mistakes.")

with st.sidebar:
    st.subheader("Setup")
    st.write(f"**Model:** {generator.name}")
    st.write("**Database:** in-memory SQLite")
    st.write(f"**Max attempts:** {agent.config.MAX_ATTEMPTS}")
    st.divider()
    st.caption(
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

    question = st.text_input("Question", value=base.question)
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

    question = st.text_input("Question", placeholder="e.g. revenue per product category")
    if setup_sql.strip() and question.strip():
        example = Example("custom", "custom", question.strip(),
                          _schema_only(setup_sql), setup_sql, "")

run = st.button("Run", type="primary", width="stretch", disabled=example is None)

if run and example is not None:
    with st.spinner("Generating and testing SQL..."):
        result, columns, rows, data_match = solve(example)

    if result.setup_failed:
        st.error("Couldn't load that schema. Check the CREATE TABLE and INSERT statements.")
        st.stop()

    st.divider()
    st.subheader("Reflection loop")
    for number, attempt in enumerate(result.attempts, start=1):
        with st.container(border=True):
            st.markdown(f"**Attempt {number}**")
            st.code(attempt.sql, language="sql")
            if attempt.error is None:
                st.success("Ran successfully")
            else:
                st.error(f"Database error: {attempt.error}")

    st.divider()
    if result.success:
        st.subheader("Result")
        st.code(result.final_sql, language="sql")

        if data_match is True:
            st.success("Matches the expected answer.")
        elif data_match is False:
            st.warning("Runs, but returns different rows than the expected answer.")
        else:
            st.caption("No reference answer to compare against.")

        if rows:
            st.dataframe(pd.DataFrame(rows, columns=columns),
                         width="stretch", hide_index=True)
        else:
            st.info("The query ran but returned no rows.")
    else:
        st.error(
            f"Gave up after {len(result.attempts)} attempts. In a real system this "
            "would be handed to a person to sort out."
        )
