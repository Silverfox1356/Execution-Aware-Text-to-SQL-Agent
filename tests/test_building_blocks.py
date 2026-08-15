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
