"""ParetoInfer live leaderboard — HuggingFace Space (Gradio, ZeroGPU).

Renders the Pareto frontier (accuracy vs $/1k problems) plus a run table
from every results/*.csv committed to the repo. Upload extra CSVs via the
file uploader to preview them before committing.

Space setup: New Space -> Gradio -> hardware ZeroGPU -> app_file: leaderboard/app.py
"""
import glob
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import gradio as gr

RATES = {"t4": 0.35, "tpu_v5e_8": 1.20, "a100": 3.10, "h100": 4.68}
REPO_RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def load_runs(extra_files=None):
    csvs = sorted(glob.glob(os.path.join(REPO_RESULTS, "*.csv")))
    csvs += [f for f in (extra_files or []) if f.lower().endswith(".csv")]
    runs = []
    for csv in csvs:
        base = os.path.basename(csv)
        if base == "summary.csv":
            continue
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        if df.empty or "correct" not in df.columns:
            continue
        n = int(df["n_samples"].iloc[0]) if "n_samples" in df.columns else 1
        hw = df["hardware"].iloc[0] if "hardware" in df.columns else "t4"
        rate = RATES.get(hw, RATES["t4"])
        elapsed = df["elapsed_s"].iloc[0]
        runs.append({
            "run": base,
            "model": df["model"].iloc[0],
            "quant": df["quant"].iloc[0],
            "strategy": f"majority_vote@{n}" if n > 1 else "greedy",
            "hardware": hw,
            "accuracy": round(df["correct"].mean(), 4),
            "n_problems": len(df),
            "cost_per_1k": round(elapsed / len(df) * 1000 * rate / 3600, 4),
        })
    return pd.DataFrame(runs)


def render(df: pd.DataFrame):
    if df.empty:
        return None, "No results yet — run experiments and commit CSVs to results/."
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for (model, quant, strat), grp in df.groupby(["model", "quant", "strategy"]):
        ax.scatter(grp["cost_per_1k"], grp["accuracy"], s=70, alpha=0.85,
                   label=f"{model.split('/')[-1]} · {quant} · {strat}")
    # Pareto frontier: sort by cost, keep runs that beat all cheaper ones
    s = df.sort_values("cost_per_1k")
    best = -1
    frontier = []
    for _, r in s.iterrows():
        if r["accuracy"] > best:
            frontier.append(r)
            best = r["accuracy"]
    if len(frontier) > 1:
        fx = [r["cost_per_1k"] for r in frontier]
        fy = [r["accuracy"] for r in frontier]
        ax.plot(fx, fy, "k--", alpha=0.4, linewidth=1, label="Pareto frontier")
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1,000 problems ($, log scale)")
    ax.set_ylabel("Accuracy")
    ax.set_title("ParetoInfer leaderboard: accuracy vs. inference cost")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    table = df.sort_values("accuracy", ascending=False).reset_index(drop=True)
    return buf, table


with gr.Blocks(title="ParetoInfer Leaderboard") as demo:
    gr.Markdown("# ParetoInfer Leaderboard\n"
                "Accuracy vs. inference cost across model size × quantization × "
                "test-time compute, on T4s and TPUs. Data: `results/` in the repo.")
    with gr.Row():
        with gr.Column(scale=3):
            plot = gr.Image(label="Pareto frontier", type="filepath")
        with gr.Column(scale=2):
            uploader = gr.File(label="Add result CSVs (preview before committing)",
                               file_count="multiple", file_types=[".csv"])
            refresh = gr.Button("Refresh", variant="primary")
    table = gr.Dataframe(label="All runs", interactive=False)

    def update(files):
        extra = [f.name for f in (files or [])]
        df = load_runs(extra)
        img, tbl = render(df)
        return img, tbl

    demo.load(fn=update, inputs=uploader, outputs=[plot, table])
    refresh.click(fn=update, inputs=uploader, outputs=[plot, table])

if __name__ == "__main__":
    demo.launch()