"""Groups the Data Match failures by what actually went wrong.

The benchmark scores Data Match as pass/fail against one gold query, which is a bit
harsh: a query can be perfectly reasonable and still differ from the gold (a few
extra columns, a different but valid ordering). This script takes every query that
ran but didn't match, runs it again next to the gold query, and sorts the failures
into buckets, so you can see how much is a real mistake versus a strict metric.

It doesn't call the model at all - it just re-runs the SQL already saved in the CSV.
Reads results/benchmark_results.csv and writes notes/failure_analysis.md.
"""

import os
from collections import Counter

import pandas as pd

import config
from src import agent, dataset
from src.database import create_sandbox


def _shape(rows):
    # (row count, column count). Column count is None when there are no rows.
    if not rows:
        return 0, None
    return len(rows), len(rows[0])


def _classify(agent_rows, gold_rows):
    n_a, c_a = _shape(agent_rows)
    n_g, c_g = _shape(gold_rows)

    if n_a == 0 and n_g > 0:
        return "empty result (gold has rows)"
    if n_g == 0 and n_a > 0:
        return "returned rows (gold is empty)"
    if c_a is not None and c_g is not None and c_a != c_g:
        # The usual near-miss: the model picked a different set of columns than the
        # gold query, like dropping the name column or doing SELECT *.
        more = "extra" if c_a > c_g else "fewer"
        return f"different columns ({more} than gold)"
    if n_a != n_g:
        return "same columns, different row count (filter/group/limit)"
    return "same shape, different values (order+limit or wrong logic)"


def main():
    csv_path = os.path.join(config.RESULTS_DIR, "benchmark_results.csv")
    df = pd.read_csv(csv_path)
    examples = {e.id: e for e in dataset.load_examples(config.BENCHMARK_SIZE)}
    sandbox = create_sandbox()

    mismatches = df[df["final_success"] & ~df["data_match"]]
    buckets = Counter()
    samples = {}

    for _, row in mismatches.iterrows():
        example = examples.get(str(row["id"]))
        if example is None:
            continue
        sandbox.reset()
        sandbox.load_schema(example.setup_sql)
        agent_rows, _ = sandbox.execute(row["final_sql"])
        gold_rows, gold_error = sandbox.execute(example.gold_sql)
        if gold_error:
            buckets["gold query not runnable on this backend"] += 1
            continue

        category = _classify(agent_rows, gold_rows)
        buckets[category] += 1
        samples.setdefault(category, (example.question, row["final_sql"], example.gold_sql))

    sandbox.close()

    total = len(df)
    matched = int(df["data_match"].sum())
    lines = ["# Data Match failure analysis\n"]
    lines.append(f"Scored: {total} | matched gold: {matched} ({matched/total:.0%}) | "
                 f"executed-but-mismatched: {len(mismatches)}\n")
    lines.append("## Mismatch reasons\n")
    for category, count in buckets.most_common():
        lines.append(f"- **{category}**: {count} "
                     f"({count/len(mismatches):.0%} of mismatches)")
    lines.append("\n## One example per reason\n")
    for category, (question, got, gold) in samples.items():
        lines.append(f"### {category}\n- Q: {question}\n- got : `{got}`\n- gold: `{gold}`\n")

    report = "\n".join(lines)
    os.makedirs("notes", exist_ok=True)
    with open(os.path.join("notes", "failure_analysis.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
