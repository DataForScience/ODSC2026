"""Regression gate: compare a candidate config with a baseline on a held out MMLU split.

Usage:
    python run_evals.py --baseline configs/baseline.json --candidate configs/candidate.json --judge

Exits with code 1 when the candidate is significantly worse than the baseline.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from harness import (PROMPTS, bootstrap_ci, config_key, cost_per_1k_questions, holm, judge_run,
                     load_split, run_config, sign_test, wilcoxon_test)


def load_config(path):
    config = json.loads(Path(path).read_text())
    config["prompt"] = json.loads(Path(config["prompt"]).read_text())
    return config


def main():
    parser = argparse.ArgumentParser(description="LLM regression gate")
    parser.add_argument("--baseline", required=True, help="config file: {prompt, model}")
    parser.add_argument("--candidate", required=True, help="config file: {prompt, model}")
    parser.add_argument("--split", default="regression")
    parser.add_argument("--judge", action="store_true", help="also compare rubric scores of the rationales")
    parser.add_argument("--rubric", default=str(PROMPTS / "rationale_rubric_v1.0.0.json"))
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args()

    split = load_split(args.split)
    configs = {"baseline": load_config(args.baseline), "candidate": load_config(args.candidate)}
    runs = {name: run_config(config["prompt"], config["model"], split, args.split)
            for name, config in configs.items()}
    base, cand = runs["baseline"], runs["candidate"]

    print(f"\nsplit = {args.split}  n = {len(split)}")
    rows = {}
    for name, run in runs.items():
        config = configs[name]
        low, high = bootstrap_ci(run["correct"])
        rows[name] = {
            "prompt": f"v{config['prompt']['version']}",
            "model": config["model"],
            "accuracy": f"{run['correct'].mean():.3f} [{low:.3f}, {high:.3f}]",
            "usd_per_1k": round(cost_per_1k_questions(run, config["model"]), 3),
            "latency_p95_s": round(run["latency_s"].quantile(0.95), 2),
        }
    print(pd.DataFrame(rows).T.to_string())

    # Accuracy: paired difference, bootstrap interval, sign test
    delta = cand["correct"] - base["correct"]
    low, high = bootstrap_ci(delta)
    wins, losses, p_value = sign_test(delta)
    print(f"\naccuracy delta (candidate minus baseline): {delta.mean():+.3f}  95% CI [{low:+.3f}, {high:+.3f}]")
    print(f"candidate wins {wins}, loses {losses}, sign test p = {p_value:.4f}")
    flagged = ["accuracy"] if delta.mean() < 0 and p_value < args.alpha else []

    by_subject = pd.DataFrame({
        "baseline": base.groupby("subject")["correct"].mean(),
        "candidate": cand.groupby("subject")["correct"].mean(),
    })
    by_subject["delta"] = by_subject["candidate"] - by_subject["baseline"]
    by_subject["p_holm"] = holm(delta.groupby(base["subject"]).apply(lambda d: sign_test(d)[2]))
    print("\n" + by_subject.round(3).to_string())
    flagged += [f"accuracy/{subject}" for subject, row in by_subject.iterrows()
                if row["delta"] < 0 and row["p_holm"] < args.alpha]

    # Rationale quality: rubric scores, Wilcoxon signed rank, Holm across dimensions
    if args.judge:
        rubric = json.loads(Path(args.rubric).read_text())
        dimensions = list(rubric["dimensions"])
        judged = {name: judge_run(runs[name], rubric, config_key(config["prompt"], config["model"], args.split))
                  for name, config in configs.items()}
        judge_delta = judged["candidate"][dimensions] - judged["baseline"][dimensions]
        by_dimension = pd.DataFrame({
            "baseline": judged["baseline"][dimensions].mean(),
            "candidate": judged["candidate"][dimensions].mean(),
            "delta": judge_delta.mean(),
        })
        by_dimension["p_holm"] = holm(judge_delta.apply(wilcoxon_test))
        print("\n" + by_dimension.round(3).to_string())
        flagged += [f"rationale/{dimension}" for dimension, row in by_dimension.iterrows()
                    if row["delta"] < 0 and row["p_holm"] < args.alpha]

    # Examples: the questions the candidate lost, then the ones it won
    for label, ids in [("lost", delta.index[delta < 0]), ("won", delta.index[delta > 0])]:
        print(f"\nquestions the candidate {label} ({len(ids)}):")
        for question_id in ids[:args.examples]:
            row = cand.loc[question_id]
            answers = [answer if isinstance(answer, str) else "invalid"
                       for answer in (base.loc[question_id, "answer"], row["answer"])]
            print(f"  {question_id}  gold={row['gold']}  baseline={answers[0]}  "
                  f"candidate={answers[1]}  {row['question'][:70]!r}")

    if flagged:
        print(f"\nFAIL: significant regression in {', '.join(flagged)}. Blocking the deploy.")
        sys.exit(1)
    print("\nPASS: no significant regression.")


if __name__ == "__main__":
    main()
