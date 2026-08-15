"""Sorts the full agent's BIRD failures into where they actually came from.

The interesting question on BIRD isn't "how many did it get wrong" but "why". A
wrong answer can come from three very different places:

  - retrieval : we never gave the model a table the gold answer needs, so it had
                no chance (a schema-linking miss).
  - unsafe/invalid : the model produced something that wasn't a runnable read-only
                query, so the guardrail refused it.
  - reasoning : we handed it the right tables and it wrote valid SQL, but the logic
                was wrong (the join, the filter, the aggregation).

The split matters because the fixes are different, and BIRD's own write-ups say the
reasoning bucket usually dominates - grammar is rarely the problem. This reads the
'+repair' arm (the full agent) out of results/bird_results.csv; no model calls.
"""

import os

import pandas as pd

import config

DIFFICULTIES = ["simple", "moderate", "challenging"]


def bucket(row):
    if not row["retrieved_all_gold"]:
        return "retrieval (missing gold table)"
    if row["first_sql_status"] != "ok":
        return "unsafe/invalid output"
    return "reasoning (right tables, wrong logic)"


def main():
    suffix = f"_{config.RUN_LABEL}" if config.RUN_LABEL else ""
    df = pd.read_csv(os.path.join(config.RESULTS_DIR, f"bird_results{suffix}.csv"))
    df = df[(df["arm"] == "+repair") & df["gold_runnable"] & ~df["errored"]]

    failures = df[~df["correct"]].copy()
    failures["bucket"] = failures.apply(bucket, axis=1)

    lines = ["# BIRD failure analysis (full agent)\n"]
    lines.append(f"Scored: {len(df)} | correct: {int(df['correct'].sum())} "
                 f"({df['correct'].mean():.0%}) | wrong: {len(failures)}\n")

    lines.append("## Where the failures come from\n")
    for name, count in failures["bucket"].value_counts().items():
        lines.append(f"- **{name}**: {count} ({count/len(failures):.0%})")

    lines.append("\n## Accuracy by difficulty\n")
    for difficulty in DIFFICULTIES:
        part = df[df["difficulty"] == difficulty]
        if len(part):
            lines.append(f"- **{difficulty}**: {part['correct'].mean():.0%} "
                         f"correct ({len(part)} questions)")

    lines.append("\n## A wrong answer from each bucket\n")
    for name in failures["bucket"].unique():
        example = failures[failures["bucket"] == name].iloc[0]
        got = str(example["final_sql"]).replace("\n", " ") if "final_sql" in example else "(not saved)"
        lines.append(f"### {name}\n- db: {example['db_id']} | {example['difficulty']}\n"
                     f"- got: `{got[:160]}`\n")

    report = "\n".join(lines)
    os.makedirs("notes", exist_ok=True)
    with open(os.path.join("notes", "bird_failure_analysis.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
