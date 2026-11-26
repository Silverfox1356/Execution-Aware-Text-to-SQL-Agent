"""Benchmarks the agent on BIRD Mini-Dev and runs the ablation.

BIRD is the real test: cross-domain databases with up to a dozen tables, so the
whole schema no longer fits in the prompt and the model has to be pointed at the
right tables first. We measure Execution Accuracy - did the query return the same
rows as the gold query - which is BIRD's official metric and exactly what
rows_match already does.

The ablation adds one thing at a time so we can see what each is worth:
  no-retrieval : dump the full schema, one shot            (baseline)
  +retrieval   : show only the tables the retriever picks
  +value-hints : also list the real values of small columns
  +evidence    : also hand over BIRD's per-question hint
  +repair      : also let the reflection loop fix errors   (the full agent)
  +few-shot    : value-hints plus solved question->SQL pairs from other databases
                 (a side lever, tested independently - a measured null here)

For each pair of neighbouring arms we run a McNemar test on the per-question
correct/wrong results, so an improvement is reported with a p-value rather than as
a bare percentage that might just be noise.

Usage:
  python benchmark_bird.py            # stratified 60-question subset (default)
  python benchmark_bird.py 20         # quick dry run
  python benchmark_bird.py all        # the full 500

The default is 60 keeps a full run cheap on a per-token backend; the no-retrieval arm
alone puts the whole schema in every prompt, so a much larger run costs proportionally
more. Pick the backend and model with LLM_PROVIDER / the *_MODEL vars in .env.
"""

import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sqlglot
from sqlglot import expressions as exp

import config
from src import agent, bird, few_shot, guardrail, llm
from src.database import FileSandbox
from src.dataset import Example
from src.schema_retrieval import schema_text, select_tables

# Each arm turns one more thing on. value-hints, evidence, and repair build up the
# full agent in order; few_shot is an independent lever layered on value-hints (a
# strong lever in the literature but a measured null here - see README), so it sits
# beside evidence rather than in the winning path.
ARMS = [
    ("no-retrieval", dict(retrieval=False, value_hints=False, evidence=False, few_shot=False, max_attempts=1)),
    ("+retrieval",   dict(retrieval=True,  value_hints=False, evidence=False, few_shot=False, max_attempts=1)),
    ("+value-hints", dict(retrieval=True,  value_hints=True,  evidence=False, few_shot=False, max_attempts=1)),
    ("+few-shot",    dict(retrieval=True,  value_hints=True,  evidence=False, few_shot=True,  max_attempts=1)),
    ("+evidence",    dict(retrieval=True,  value_hints=True,  evidence=True,  few_shot=False, max_attempts=1)),
    ("+repair",      dict(retrieval=True,  value_hints=True,  evidence=True,  few_shot=False, max_attempts=3)),
]

DIFFICULTIES = ["simple", "moderate", "challenging"]

# Fixed once, never tuned: picking whichever seed gives the best score would be a
# quiet way of overfitting the benchmark.
SAMPLE_SEED = 42


def stratified_subset(questions, n, seed=SAMPLE_SEED):
    """Take a random n questions that keep the full set's mix of databases and
    difficulties, so a small run still looks like the whole benchmark.

    The questions file is sorted by database, so taking the first few of each
    difficulty (what this used to do) only ever reached 3 of the 11 databases. Here
    every (database, difficulty) cell gets its proportional share, rounded with the
    largest-remainder rule so the shares add up to exactly n, and the questions
    inside a cell are drawn at random. The fixed seed means every run, and every arm
    of a run, scores the same questions, which the paired McNemar test relies on."""
    if n >= len(questions):
        return questions
    cells = defaultdict(list)
    for question in questions:
        cells[(question.db_id, question.difficulty)].append(question)

    keys = sorted(cells)
    quotas = {key: n * len(cells[key]) / len(questions) for key in keys}
    takes = {key: math.floor(quotas[key]) for key in keys}
    # Hand the seats lost to rounding down to the cells with the largest remainders.
    by_remainder = sorted(keys, key=lambda key: quotas[key] - takes[key], reverse=True)
    for key in by_remainder[:n - sum(takes.values())]:
        takes[key] += 1

    rng = random.Random(seed)
    subset = []
    for key in keys:
        subset.extend(rng.sample(cells[key], takes[key]))
    return sorted(subset, key=lambda question: question.question_id)


def gold_table_names(sql):
    """The tables a query reads from, lowercased. Used to check whether the
    retriever actually handed the model the tables the gold answer needs."""
    try:
        tree = sqlglot.parse_one(sql, dialect="sqlite")
    except Exception:
        return set()
    return {table.name.lower() for table in tree.find_all(exp.Table)}


def cost_usd(input_tokens, output_tokens, model_id=None):
    """Rough dollar cost of a question's model calls, priced for the model actually
    in use (falls back to GROQ_MODEL if no id is given)."""
    model_id = model_id or config.GROQ_MODEL
    price_in, price_out = config.PRICE_PER_MTOK.get(model_id, (0.0, 0.0))
    return round(input_tokens / 1e6 * price_in + output_tokens / 1e6 * price_out, 6)


def join_bucket(gold_tables):
    """Group questions by how many tables the gold query touches, as a stand-in for
    join complexity: 1 table (no join), 2 tables (one join), 3+ (multi-join)."""
    if gold_tables <= 1:
        return "1 table"
    return "2 tables" if gold_tables == 2 else "3+ tables"


def build_schema(question, tables, use_retrieval):
    """Return the schema string to show the model and the table names in it."""
    chosen = select_tables(question.question, tables, config.SCHEMA_TOP_K,
                           question.evidence) if use_retrieval else tables
    return schema_text(chosen), {table.name.lower() for table in chosen}


def run_with_retry(example, sandbox, generator, max_attempts, retries=4):
    """Run one question, retrying a few times if the model call hits a transient
    network or rate-limit error. A full run makes hundreds of calls, so one blip
    shouldn't be allowed to sink the whole thing."""
    for attempt in range(retries):
        try:
            return agent.run_agent(example, sandbox, generator,
                                   max_attempts=max_attempts, enforce_read_only=True)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def run_arm(arm_name, settings, questions, generator, pool):
    """Run one ablation arm over every question and collect a row of facts each.
    `pool` is the full question set the few-shot retriever draws examples from."""
    config.DATA_VALUE_HINTS = settings["value_hints"]
    records = []

    # Group by database so each .sqlite file is opened once, not per question.
    by_db = defaultdict(list)
    for question in questions:
        by_db[question.db_id].append(question)

    done = 0
    for db_id, group in by_db.items():
        sandbox = FileSandbox(bird.db_path(db_id))
        tables = bird.read_tables(sandbox)
        for question in group:
            schema, chosen_names = build_schema(question, tables, settings["retrieval"])
            # BIRD ships a hint (a formula, a date-parsing rule) with each question.
            # Feeding it to the model is the intended way to use the benchmark and the
            # main lever against reasoning errors, so it's a toggle we ablate.
            # Dynamic few-shot: append solved question->SQL examples from other
            # databases so the model copies the pattern instead of guessing.
            if settings["few_shot"]:
                examples = few_shot.select_examples(
                    question.question, question.evidence, pool, db_id, config.FEW_SHOT_K)
                block = few_shot.format_examples(examples)
                if block:
                    schema = f"{schema}\n\n{block}"
            question_text = question.question
            if settings["evidence"] and question.evidence:
                question_text = f"{question.question}\n\nUseful context: {question.evidence}"
            example = Example(str(question.question_id), db_id, question_text,
                              schema, "", question.gold_sql)

            start = time.perf_counter()
            tokens_before = (generator.input_tokens, generator.output_tokens)
            gold = gold_table_names(question.gold_sql)
            record = {
                "question_id": question.question_id,
                "db_id": db_id,
                "difficulty": question.difficulty,
                "gold_tables": len(gold),  # a proxy for join complexity
                "retrieved_all_gold": gold <= chosen_names,
            }
            try:
                result = run_with_retry(example, sandbox, generator, settings["max_attempts"])
            except Exception as error:
                # The model was unreachable even after retries. Note it and move on
                # so one question doesn't cost us the whole run; it's left out of the
                # accuracy denominator below.
                record.update(errored=True, correct=False, gold_runnable=False,
                              num_attempts=0, seconds=time.perf_counter() - start,
                              first_sql_status="error", final_sql=None)
                print(f"  {arm_name}: question {question.question_id} errored: {error}")
            else:
                gold_rows, gold_error = sandbox.execute(question.gold_sql)
                gold_runnable = gold_error is None
                record.update(
                    errored=False,
                    correct=result.success and gold_runnable and agent.rows_match(result.rows, gold_rows),
                    gold_runnable=gold_runnable,
                    num_attempts=len(result.attempts),
                    seconds=time.perf_counter() - start,
                    first_sql_status=guardrail.inspect(result.attempts[0].sql).status,
                    final_sql=result.final_sql,
                )

            spent_in = generator.input_tokens - tokens_before[0]
            spent_out = generator.output_tokens - tokens_before[1]
            # Store raw token counts, not just the priced cost, so a run can be
            # re-priced at any rate afterwards. This matters when the model is served
            # on a dedicated (per-GPU-minute) endpoint, where the per-token cost we
            # report for the CV is the model's serverless market rate, not the GPU rent.
            record["input_tokens"] = spent_in
            record["output_tokens"] = spent_out
            record["cost_usd"] = cost_usd(spent_in, spent_out, generator.model_id)
            records.append(record)
            done += 1
            if done % 25 == 0 or done == len(questions):
                print(f"  {arm_name}: {done}/{len(questions)}", flush=True)
        sandbox.close()
    return pd.DataFrame(records)


def summarize(df):
    ran = df[~df["errored"]]  # questions the model actually answered
    scored = ran[ran["gold_runnable"]]
    accuracy_by_difficulty = {
        d: round(scored[scored["difficulty"] == d]["correct"].mean(), 4)
        for d in DIFFICULTIES if (scored["difficulty"] == d).any()
    }
    buckets = scored["gold_tables"].apply(join_bucket)
    accuracy_by_joins = {
        b: round(scored["correct"][buckets == b].mean(), 4)
        for b in ["1 table", "2 tables", "3+ tables"] if (buckets == b).any()
    }
    return {
        "scored": int(len(scored)),
        "errored": int(df["errored"].sum()),
        "execution_accuracy": round(scored["correct"].mean(), 4),
        "accuracy_by_difficulty": accuracy_by_difficulty,
        "accuracy_by_join_count": accuracy_by_joins,
        "valid_sql_rate": round((ran["first_sql_status"] == "ok").mean(), 4),
        "unsafe_rate": round((ran["first_sql_status"] == "unsafe").mean(), 4),
        "invalid_rate": round((ran["first_sql_status"] == "invalid").mean(), 4),
        "retrieval_recall": round(ran["retrieved_all_gold"].mean(), 4),
        "avg_attempts": round(ran["num_attempts"].mean(), 2),
        "p95_seconds": round(ran["seconds"].quantile(0.95), 2),
        "cost_usd": round(df["cost_usd"].sum(), 4),
    }


def mcnemar(correct_before, correct_after):
    """Exact two-sided McNemar test on paired correct/wrong results. Only the
    questions the two arms disagree on carry any signal: b flipped right->wrong,
    c flipped wrong->right. Under 'the change did nothing' each flip is a coin toss."""
    b = int((correct_before & ~correct_after).sum())
    c = int((~correct_before & correct_after).sum())
    n = b + c
    if n == 0:
        return {"gained": c, "lost": b, "p_value": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"gained": c, "lost": b, "p_value": round(min(1.0, 2 * tail), 4)}


def plot(summaries, names, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    overall = [summaries[name]["execution_accuracy"] * 100 for name in names]
    bars = ax1.bar(names, overall, color="#1a73e8")
    ax1.set_ylabel("Execution accuracy (%)")
    ax1.set_ylim(0, max(overall) + 15)
    ax1.set_title("What each lever is worth")
    for bar, value in zip(bars, overall):
        ax1.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%", ha="center")
    ax1.tick_params(axis="x", rotation=15)

    width = 0.2
    for offset, difficulty in zip((-width, 0, width), DIFFICULTIES):
        values = [summaries[name]["accuracy_by_difficulty"].get(difficulty, 0) * 100
                  for name in names]
        positions = [i + offset for i in range(len(names))]
        ax2.bar(positions, values, width, label=difficulty)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=15)
    ax2.set_ylabel("Execution accuracy (%)")
    ax2.set_title("By question difficulty")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\nChart saved to {path}")


def parse_size(argv):
    if len(argv) < 2 or argv[1].startswith("+") or argv[1] == "no-retrieval":
        return 60
    return None if argv[1] == "all" else int(argv[1])


def parse_arms(argv):
    """Any arm names on the command line limit the run to those arms, so you can
    spend a tight token budget on just the comparison you care about. No names
    means run the whole ablation."""
    picked = [a for a in argv[1:] if a in dict(ARMS)]
    return [(name, settings) for name, settings in ARMS if not picked or name in picked]


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    size = parse_size(sys.argv)
    arms = parse_arms(sys.argv)

    # The full question set doubles as the few-shot example pool; the subset is what
    # we actually score. Drawing examples from the full pool (minus the same database)
    # gives the retriever more to work with than the scored subset alone.
    pool = bird.load_questions()
    questions = stratified_subset(pool, size) if size is not None else pool

    generator = llm.SQLGenerator()
    mix = {d: sum(q.difficulty == d for q in questions) for d in DIFFICULTIES}
    print(f"BIRD Mini-Dev | {len(questions)} questions {mix} | LLM: {generator.name}")
    print(f"Arms: {[name for name, _ in arms]}\n")

    suffix = f"_{config.RUN_LABEL}" if config.RUN_LABEL else ""
    csv_path = os.path.join(config.RESULTS_DIR, f"bird_results{suffix}.csv")

    frames, summaries = {}, {}
    for arm_name, settings in arms:
        df = run_arm(arm_name, settings, questions, generator, pool)
        df["arm"] = arm_name
        frames[arm_name] = df
        summaries[arm_name] = summarize(df)
        # Checkpoint after every arm so a later stall can't wipe out finished work.
        pd.concat(frames.values()).to_csv(csv_path, index=False)

    # McNemar for each step between arms we actually ran, matching questions by id
    # and skipping any that errored in either arm (an infra hiccup isn't a wrong answer).
    ran = [name for name, _ in arms]
    steps = {}
    for before, after in zip(ran, ran[1:]):
        left = frames[before].set_index("question_id")
        right = frames[after].set_index("question_id")
        common = left.index[~left["errored"]].intersection(right.index[~right["errored"]])
        steps[f"{before} -> {after}"] = mcnemar(
            left.loc[common, "correct"], right.loc[common, "correct"])

    report = {"questions": len(questions), "arms": summaries, "mcnemar_steps": steps}
    with open(os.path.join(config.RESULTS_DIR, f"bird_summary{suffix}.json"), "w") as f:
        json.dump(report, f, indent=2)
    plot(summaries, ran, os.path.join(config.RESULTS_DIR, f"bird_ablation{suffix}.png"))

    print("\n=== Ablation ===")
    for name in ran:
        s = summaries[name]
        print(f"{name:14} EX {s['execution_accuracy']*100:5.1f}%  "
              f"valid {s['valid_sql_rate']*100:4.0f}%  recall {s['retrieval_recall']*100:4.0f}%  "
              f"attempts {s['avg_attempts']}  p95 {s['p95_seconds']}s  ${s['cost_usd']:.3f}")
    print("\n=== McNemar (is each step real?) ===")
    for step, r in steps.items():
        verdict = "significant" if r["p_value"] < 0.05 else "not significant"
        print(f"{step:28} +{r['gained']} / -{r['lost']}  p={r['p_value']}  ({verdict})")

    # Accuracy by join complexity for the full agent (the last arm).
    print(f"\n=== {ran[-1]}: accuracy by join count ===")
    for bucket, acc in summaries[ran[-1]]["accuracy_by_join_count"].items():
        print(f"{bucket:10} {acc*100:5.1f}%")


if __name__ == "__main__":
    main()
