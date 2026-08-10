"""Runs the agent over a batch of examples and measures how much the loop helps.

What it reports:
  - Zero-Shot Execution Rate     : the query ran on the first try.
  - Execution-Aware Success Rate : the query ran within MAX_ATTEMPTS.
  - Data Match Rate              : the query returned the same rows as the gold query.
  - Success per attempt          : how the numbers climb as you allow more retries.

What it writes (all under results/, which is gitignored):
  - benchmark_results.csv : one row per example
  - summary.json          : the numbers above
  - improvement.png       : the two charts
"""

import json
import os

import matplotlib

matplotlib.use("Agg")  # save PNGs without opening a window
import matplotlib.pyplot as plt
import pandas as pd

import config
from src import agent, dataset, llm
from src.database import create_sandbox


def _run_all():
    examples = dataset.load_examples(config.BENCHMARK_SIZE, config.COMPLEXITY_FILTER or None)
    generator = llm.SQLGenerator()
    sandbox = create_sandbox()

    if config.COMPLEXITY_FILTER:
        print(f"Complexity filter: {sorted(config.COMPLEXITY_FILTER)}")

    db = "postgres (neon)" if config.DATABASE_URL else "sqlite (in-memory)"
    print(f"Running {len(examples)} examples | LLM: {generator.name} | DB: {db}\n")

    records = []
    skipped = 0
    for i, example in enumerate(examples, start=1):
        result = agent.run_agent(example, sandbox, generator)

        if result.setup_failed:
            skipped += 1
            print(f"[{i}/{len(examples)}] SKIP (seed DDL unsupported by this backend)")
            continue

        # We can only check Data Match if the gold query runs here too. Some gold
        # queries use Postgres-only SQL that SQLite can't run, so we leave those out
        # of the Data Match rate instead of counting them as wrong.
        data_match = False
        gold_runnable = True
        if result.success:
            gold_rows, gold_error = sandbox.execute(example.gold_sql)
            gold_runnable = gold_error is None
            data_match = gold_runnable and agent.rows_match(result.rows, gold_rows)

        records.append(
            {
                "id": example.id,
                "domain": example.domain,
                "num_attempts": len(result.attempts),
                "zero_shot_success": result.attempts[0].error is None,
                "final_success": result.success,
                "escalated": result.escalated,
                "gold_runnable": gold_runnable,
                "data_match": data_match,
                "final_sql": result.final_sql,
            }
        )
        print(f"[{i}/{len(examples)}] {'OK ' if result.success else 'ESC'} "
              f"attempts={len(result.attempts)} match={data_match}")

    sandbox.close()
    if skipped:
        print(f"\nSkipped {skipped} example(s) whose seed DDL this backend can't host "
              f"(use Neon Postgres to run more of them).")
    return pd.DataFrame(records)


def _summarize(df: pd.DataFrame) -> dict:
    total = len(df)
    # How many we'd have solved if we'd stopped after k attempts.
    per_attempt = {}
    for k in range(1, config.MAX_ATTEMPTS + 1):
        solved_by_k = df[df["final_success"] & (df["num_attempts"] <= k)]
        per_attempt[f"success_within_{k}_attempts"] = round(len(solved_by_k) / total, 4)

    # Score Data Match only over the examples whose gold query actually runs here.
    gold_ok = df[df["gold_runnable"]] if "gold_runnable" in df else df
    data_match_rate = round(df["data_match"].sum() / len(gold_ok), 4) if len(gold_ok) else 0.0

    return {
        "scored_examples": total,
        "zero_shot_execution_rate": round(df["zero_shot_success"].mean(), 4),
        "execution_aware_success_rate": round(df["final_success"].mean(), 4),
        "data_match_rate": data_match_rate,
        "data_match_denominator": int(len(gold_ok)),
        "escalation_rate": round(df["escalated"].mean(), 4),
        "avg_attempts": round(df["num_attempts"].mean(), 2),
        "cumulative_success_per_attempt": per_attempt,
    }


def _plot(summary: dict, path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    zero = summary["zero_shot_execution_rate"] * 100
    aware = summary["execution_aware_success_rate"] * 100
    match = summary["data_match_rate"] * 100
    bars = ax1.bar(
        ["Zero-Shot\nExecution", "Execution-Aware\nSuccess", "Data\nMatch"],
        [zero, aware, match],
        color=["#9aa0a6", "#1a73e8", "#34a853"],
    )
    ax1.set_ylabel("Rate (%)")
    ax1.set_ylim(0, 115)  # headroom so the value labels clear the title
    ax1.set_title("Reflection loop lift")
    for bar, value in zip(bars, [zero, aware, match]):
        ax1.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.0f}%", ha="center")

    per_attempt = summary["cumulative_success_per_attempt"]
    ks = list(range(1, len(per_attempt) + 1))
    values = [per_attempt[f"success_within_{k}_attempts"] * 100 for k in ks]
    ax2.plot(ks, values, marker="o", color="#1a73e8")
    ax2.set_xlabel("Attempts allowed")
    ax2.set_ylabel("Cumulative success (%)")
    ax2.set_xticks(ks)
    ax2.set_ylim(0, 115)  # headroom so the value labels clear the title
    ax2.set_title("Success vs. revision iterations")
    for k, value in zip(ks, values):
        ax2.text(k, value + 1.5, f"{value:.0f}%", ha="center")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\nChart saved to {path}")


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df = _run_all()
    if df.empty:
        print("No runnable examples for this backend. Try Neon Postgres or a larger size.")
        return

    suffix = f"_{config.RUN_LABEL}" if config.RUN_LABEL else ""
    df.to_csv(os.path.join(config.RESULTS_DIR, f"benchmark_results{suffix}.csv"), index=False)

    summary = _summarize(df)
    with open(os.path.join(config.RESULTS_DIR, f"summary{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    _plot(summary, os.path.join(config.RESULTS_DIR, f"improvement{suffix}.png"))

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
