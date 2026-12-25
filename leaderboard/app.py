"""ParetoInfer live leaderboard — Gradio Space. Data: data.csv (from results/v2, v2_supp, math500 summaries)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import gradio as gr

try:
    import spaces
    @spaces.GPU
    def _zerogpu_ping():
        return "ok"
except Exception:
    pass

DF = pd.read_csv(os.path.join(os.path.dirname(__file__), "data.csv"))

def render(benchmark):
    df = DF[DF.benchmark == benchmark].sort_values("accuracy", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for _, r in df.iterrows():
        ax.scatter(r.cost_per_1k_usd, r.accuracy, s=80, alpha=0.85)
        ax.annotate(r.run.replace("gsm8k_", "").replace("math500_", ""),
                    (r.cost_per_1k_usd, r.accuracy), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    s = df.sort_values("cost_per_1k_usd"); best = -1; fx, fy = [], []
    for _, r in s.iterrows():
        if r.accuracy > best:
            fx.append(r.cost_per_1k_usd); fy.append(r.accuracy); best = r.accuracy
    ax.plot(fx, fy, "k--", alpha=0.4, label="Pareto frontier")
    ax.set_xscale("log"); ax.set_xlabel("Cost per 1,000 problems ($, log, T4 @ $0.35/hr assumed)")
    ax.set_ylabel("Accuracy"); ax.set_title(f"ParetoInfer — {benchmark}: accuracy vs inference cost")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    return fig, df.reset_index(drop=True)

with gr.Blocks(title="ParetoInfer Leaderboard") as demo:
    gr.Markdown("# ParetoInfer Leaderboard\n"
                "Model size x 4-bit quantization (AWQ/GPTQ) x test-time compute (greedy / majority@8) "
                "on a single NVIDIA T4 (vLLM, chat template). Qwen2.5 AWQ checkpoints collapse on GSM8K; "
                "Llama-3.2 AWQ is healthy; GPTQ collapses only at 1.5B. "
                "Code, per-question data and paper: https://github.com/lmamsa/paretinfer")
    bench = gr.Radio(["GSM8K", "MATH-500"], value="GSM8K", label="Benchmark")
    plot = gr.Plot(label="Pareto frontier")
    table = gr.Dataframe(label="All runs", interactive=False)
    demo.load(render, bench, [plot, table])
    bench.change(render, bench, [plot, table])

if __name__ == "__main__":
    demo.launch()
