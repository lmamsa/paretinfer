"""Build the headline Pareto plot: accuracy vs $/1000 problems.

Reads all result CSVs in results/, computes cost-per-1k-problems from
wall-time and a hardware rate card, and emits the figure used in every
application and the blog post.

Usage:
    python experiments/plot_pareto.py --results-dir results --rate-card configs/rate_card.yaml
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd
import yaml

# $/hr spot-ish rates for the cost axis (update as needed)
DEFAULT_RATES = {
    "t4": 0.35,        # gcp n1-standard-4 + T4, us-central
    "tpu_v5e_8": 1.20, # colab/tpu v5e-8 on-demand approx
    "a100": 3.10,
    "h100": 4.68,
}


def load_rates(path):
    if path and os.path.exists(path):
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        return {**DEFAULT_RATES, **cfg.get("rates", {})}
    return DEFAULT_RATES


def load_runs(results_dir: str) -> pd.DataFrame:
    """One row per result CSV. run_gsm8k.py writes per-question rows, so
    aggregate: accuracy = mean(correct), elapsed = total wall time,
    strategy derived from n_samples."""
    runs = []
    for csv in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        base = os.path.basename(csv)
        if base == "summary.csv":
            continue
        df = pd.read_csv(csv)
        if df.empty or "correct" not in df.columns:
            continue
        n_samples = int(df["n_samples"].iloc[0]) if "n_samples" in df.columns else 1
        runs.append({
            "source": base,
            "model": df["model"].iloc[0],
            "quant": df["quant"].iloc[0],
            "strategy": f"majority_vote@{n_samples}" if n_samples > 1 else "greedy",
            "hardware": df["hardware"].iloc[0] if "hardware" in df.columns else "t4",
            "accuracy": df["correct"].mean(),
            "n_problems": len(df),
            "elapsed_s": df["elapsed_s"].iloc[0],
        })
    return pd.DataFrame(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--rate-card", default="configs/rate_card.yaml")
    ap.add_argument("--out", default="results/pareto.png")
    args = ap.parse_args()

    rates = load_rates(args.rate_card)
    data = load_runs(args.results_dir)
    if data.empty:
        raise SystemExit(f"no result CSVs found in {args.results_dir} — run experiments first")

    # cost per 1000 problems = (elapsed_s / n_problems) * 1000 * rate_per_hr / 3600
    data["cost_per_1k"] = (data["elapsed_s"] / data["n_problems"]) * 1000 * \
        data["hardware"].map(rates).fillna(rates["t4"]) / 3600

    fig, ax = plt.subplots(figsize=(9, 6))
    for (model, quant, strat), grp in data.groupby(["model", "quant", "strategy"]):
        label = f"{model.split('/')[-1]} · {quant} · {strat}"
        ax.scatter(grp["cost_per_1k"], grp["accuracy"], s=45, alpha=0.8, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1,000 problems ($, log scale)")
    ax.set_ylabel("Accuracy")
    ax.set_title("ParetoInfer: accuracy vs. inference cost")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")

    # also dump the clean summary table for the README
    summary = data.groupby(["model", "quant", "strategy", "hardware"]).agg(
        accuracy=("accuracy", "mean"),
        n_problems=("n_problems", "first"),
        cost_per_1k=("cost_per_1k", "mean"),
    ).round(4).sort_values("accuracy", ascending=False)
    summary.to_csv(os.path.join(args.results_dir, "summary.csv"))
    print(summary.to_string())


if __name__ == "__main__":
    main()