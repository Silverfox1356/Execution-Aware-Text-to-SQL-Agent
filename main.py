"""Run one example and print the whole thing: the question, each attempt, and the
answer. Handy for seeing the loop work (or fail) on a single case.

    python main.py            # first example in the dataset
    python main.py --index 7  # pick a different one
"""

import argparse

import config
from src import agent, dataset, llm
from src.database import create_sandbox


def _preview(rows, limit=10):
    if not rows:
        return "  (no rows)"
    shown = [f"  {row}" for row in rows[:limit]]
    if len(rows) > limit:
        shown.append(f"  ... ({len(rows) - limit} more rows)")
    return "\n".join(shown)


def main():
    parser = argparse.ArgumentParser(description="Execution-aware Text-to-SQL demo")
    parser.add_argument("--index", type=int, default=0, help="dataset example index")
    args = parser.parse_args()

    examples = dataset.load_examples(args.index + 1)
    example = examples[args.index]

    generator = llm.SQLGenerator()
    sandbox = create_sandbox()

    print(f"LLM backend: {generator.name}")
    print(f"DB backend : {'postgres (neon)' if config.DATABASE_URL else 'sqlite (in-memory)'}\n")
    print(f"Domain  : {example.domain}")
    print(f"Schema  :\n{example.schema}\n")
    print(f"Question: {example.question}\n")

    result = agent.run_agent(example, sandbox, generator)

    for i, attempt in enumerate(result.attempts, start=1):
        status = "OK" if attempt.error is None else f"ERROR: {attempt.error}"
        print(f"--- Attempt {i} ---")
        print(f"SQL  : {attempt.sql}")
        print(f"Result: {status}\n")

    if result.success:
        gold_rows, gold_error = sandbox.execute(example.gold_sql)
        data_match = gold_error is None and agent.rows_match(result.rows, gold_rows)
        print(f"Final query succeeded after {len(result.attempts)} attempt(s).")
        print(f"Data:\n{_preview(result.rows)}\n")
        print(f"Ground-truth SQL: {example.gold_sql}")
        print(f"Data match with ground truth: {data_match}")
    else:
        print(f"Escalated to human after {len(result.attempts)} failed attempts.")

    sandbox.close()


if __name__ == "__main__":
    main()
