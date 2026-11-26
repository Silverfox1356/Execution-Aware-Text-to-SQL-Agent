"""Tests for the two new offline pieces: the read-only guardrail and the schema
retriever. Both are pure functions, so no model or database is needed here.
"""

from src import guardrail
from src.schema_retrieval import Table, select_tables


def test_guardrail_allows_plain_select():
    assert guardrail.inspect("SELECT name FROM t WHERE region = 'East'").ok


def test_guardrail_allows_cte_and_set_operations():
    assert guardrail.inspect("WITH x AS (SELECT 1 AS a) SELECT a FROM x").ok
    assert guardrail.inspect("SELECT a FROM t UNION SELECT a FROM u").ok


def test_guardrail_blocks_writes_and_ddl():
    for sql in ["DELETE FROM t", "UPDATE t SET a=1", "INSERT INTO t VALUES (1)",
                "DROP TABLE t", "CREATE TABLE x (a int)"]:
        result = guardrail.inspect(sql)
        assert result.status == "unsafe", sql


def test_guardrail_blocks_stacked_statement():
    # The classic way a write hides behind a SELECT.
    assert guardrail.inspect("SELECT 1; DROP TABLE t").status == "unsafe"


def test_guardrail_blocks_pragma_and_attach():
    assert guardrail.inspect("PRAGMA table_info(t)").status == "unsafe"
    assert guardrail.inspect("ATTACH DATABASE 'x.db' AS y").status == "unsafe"


def test_guardrail_flags_unparseable_sql_as_invalid():
    assert guardrail.inspect("this is not sql at all").status == "invalid"


def test_guardrail_flags_unclosed_quote_as_invalid():
    # An unescaped apostrophe fails in SQLGlot's tokenizer, before the parser. It
    # used to escape as an exception and knock the question out of the benchmark.
    sql = "SELECT COUNT(*) FROM event WHERE event_name = 'Women's Soccer'"
    assert guardrail.inspect(sql).status == "invalid"


TABLES = [
    Table("customers", ["customer_id", "name", "city"], "CREATE TABLE customers"),
    Table("products", ["product_id", "name", "category", "price"], "CREATE TABLE products"),
    Table("orders", ["order_id", "customer_id", "status"], "CREATE TABLE orders"),
    Table("order_items", ["order_id", "product_id", "quantity"], "CREATE TABLE order_items"),
    Table("employees", ["employee_id", "name", "department", "salary"], "CREATE TABLE employees"),
]


def test_retrieval_ranks_relevant_tables_first():
    picked = [t.name for t in select_tables("total price per product category", TABLES, top_k=2)]
    assert "products" in picked


def test_retrieval_splits_snake_case_column_names():
    # "items" only appears inside the table name order_items, via snake_case split.
    picked = [t.name for t in select_tables("how many items per order", TABLES, top_k=2)]
    assert "order_items" in picked


def test_retrieval_returns_top_k_even_without_overlap():
    picked = select_tables("xyzzy foobar", TABLES, top_k=3)
    assert len(picked) == 3  # falls back to schema order rather than returning nothing


from dataclasses import dataclass

from src import few_shot


@dataclass
class _Ex:
    db_id: str
    question: str
    evidence: str
    gold_sql: str


POOL = [
    _Ex("sales", "total revenue per product category", "", "SELECT category, SUM(price) FROM p GROUP BY category"),
    _Ex("sales", "top 5 customers by amount spent", "", "SELECT name FROM c ORDER BY spent DESC LIMIT 5"),
    _Ex("school", "average score per district", "", "SELECT district, AVG(score) FROM s GROUP BY district"),
]


def test_few_shot_skips_the_same_database():
    # Querying the 'sales' database must not retrieve 'sales' examples (leakage guard).
    picked = few_shot.select_examples("revenue per category", "", POOL,
                                      current_db_id="sales", k=3)
    assert all(ex.db_id != "sales" for ex in picked)


def test_few_shot_ranks_relevant_examples_first():
    picked = few_shot.select_examples("average score per district", "", POOL,
                                      current_db_id="sales", k=1)
    assert picked and picked[0].db_id == "school"


def test_few_shot_format_is_empty_without_examples():
    assert few_shot.format_examples([]) == ""


from benchmark_bird import stratified_subset


@dataclass
class _Q:
    question_id: int
    db_id: str
    difficulty: str


# Sorted by database like the real questions file: 40 'a', 40 'b', 20 'c'.
QUESTIONS = [_Q(i, db, ["simple", "moderate"][i % 2])
             for i, db in enumerate(["a"] * 40 + ["b"] * 40 + ["c"] * 20)]


def test_subset_has_exact_size_and_reaches_every_database():
    subset = stratified_subset(QUESTIONS, 10)
    assert len(subset) == 10
    assert {q.db_id for q in subset} == {"a", "b", "c"}
    assert sum(q.db_id == "a" for q in subset) == 4  # proportional: 40% of 10


def test_subset_is_the_same_on_every_call():
    # Every arm must score the same questions, or the paired McNemar test breaks.
    assert stratified_subset(QUESTIONS, 10) == stratified_subset(QUESTIONS, 10)
