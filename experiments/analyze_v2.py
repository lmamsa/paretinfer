#!/usr/bin/env python3
"""Validate + analyse paretinfer_rerun_v2_results.zip -> summary, stats, figures."""
import io, json, math, sys, zipfile
from pathlib import Path
import pandas as pd

def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (max(0, c-h), min(1, c+h))

def mcnemar(a, b):
    """Paired exact-ish McNemar (chi2 with continuity corr) on correct 0/1 series."""
    b01 = int(((a == 0) & (b == 1)).sum()); b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    if n == 0: return b01, b10, 1.0
    chi2 = (abs(b01-b10)-1)**2 / n
    p = math.erfc(math.sqrt(chi2/2))  # chi2 df=1 survival
    return b01, b10, p

def main(zip_path, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    summaries, frames, problems = {}, {}, []
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for name in names:
            base = Path(name).name
            if base.endswith("_summary.json"):
                summaries[base] = json.loads(z.read(name))
            elif base.endswith(".csv") and "smoke" not in base:
                frames[base] = pd.read_csv(io.BytesIO(z.read(name)))
    rows = []
    for sname, s in sorted(summaries.items()):
        if "smoke" in sname: continue
        csv = Path(s["out_csv"]).name
        df = frames.get(csv)
        checks = {
            "csv present": df is not None,
            "n=500": df is not None and len(df) == 500,
            "engine vllm": s.get("engine") == "vllm",
            "chat template": s.get("prompt_format") == "chat_template",
            "quant not int8": s.get("quant") != "int8",
            "accuracy recomputes": df is not None and abs(df.correct.mean() - s["accuracy"]) < 1e-9,
        }
        bad = [k for k, v in checks.items() if not v]
        if bad: problems.append(f"{csv}: FAILED {bad}")
        k = int(df.correct.sum()) if df is not None else 0
        lo, hi = wilson(k, len(df)) if df is not None else (None, None)
        rows.append({**{kk: s.get(kk) for kk in
            ["model","quant","accuracy","mv_at_1","mv_at_2","mv_at_4","mv_at_8",
             "pass_at_n","mean_sample_accuracy","n_problems","load_s","gen_s",
             "completion_tokens","completion_tok_per_s","cost_per_1k_gen_usd",
             "cost_per_1k_total_usd","weights_gb","truncated_completions",
             "extraction_failures","gpu"]},
            "correct": k, "ci95_lo": lo, "ci95_hi": hi, "source_csv": csv,
            "valid": not bad})
        print(csv, "OK" if not bad else f"FAILED {bad}",
              f"acc={s['accuracy']:.3f} CI[{lo:.3f},{hi:.3f}]" if lo else "")
    summary = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    # Pareto frontier on generation cost (lower cost, higher acc dominates)
    def dominated(r):
        return bool(((summary.cost_per_1k_gen_usd <= r.cost_per_1k_gen_usd) &
                     (summary.accuracy >= r.accuracy) &
                     ((summary.cost_per_1k_gen_usd < r.cost_per_1k_gen_usd) |
                      (summary.accuracy > r.accuracy))).any())
    summary["pareto_optimal"] = [not dominated(r) for _, r in summary.iterrows()]
    summary.to_csv(out/"summary_v2.csv", index=False)
    # paired tests vs fp16 within model family/size
    pairs = []
    by_key = {(r.model, r.quant): frames[r.source_csv] for _, r in summary.iterrows()}
    for _, r in summary.iterrows():
        base_model = r.model.replace("-AWQ", "")
        ref = by_key.get((base_model, "fp16"))
        if ref is None or r.quant == "fp16": continue
        a = ref.sort_values("question_idx").correct.reset_index(drop=True)
        b = frames[r.source_csv].sort_values("question_idx").correct.reset_index(drop=True)
        b01, b10, p = mcnemar(a, b)
        pairs.append(dict(model=base_model, quant=r.quant,
                          fp16_only_correct=b10, quant_only_correct=b01,
                          acc_delta_pp=100*(r.accuracy - a.mean()), mcnemar_p=p))
    pd.DataFrame(pairs).to_csv(out/"paired_vs_fp16.csv", index=False)
    print(summary.to_string(index=False)); print(pd.DataFrame(pairs).to_string(index=False))
    # figures
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,5.5))
    for _, r in summary.iterrows():
        ax.errorbar(r.cost_per_1k_gen_usd, 100*r.accuracy,
                    yerr=[[100*(r.accuracy-r.ci95_lo)],[100*(r.ci95_hi-r.accuracy)]],
                    fmt="o", ms=8 if r.pareto_optimal else 5,
                    alpha=1 if r.pareto_optimal else .45, capsize=3)
        ax.annotate(f"{r.model.split('/')[-1]} {r.quant}",
                    (r.cost_per_1k_gen_usd, 100*r.accuracy), fontsize=7,
                    xytext=(5,5), textcoords="offset points")
    ax.set_xlabel("Generation cost, USD per 1k problems (T4 @ $0.35/hr, mv@8)")
    ax.set_ylabel("GSM8K accuracy % (majority@8, n=500, 95% Wilson CI)")
    ax.set_title("ParetoInfer v2: accuracy vs cost"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out/"pareto_v2.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,5.5))
    for _, r in summary.iterrows():
        ax.plot([1,2,4,8], [100*r.mv_at_1,100*r.mv_at_2,100*r.mv_at_4,100*r.mv_at_8],
                marker="o", label=f"{r.model.split('/')[-1]} {r.quant}")
    ax.set_xscale("log", base=2); ax.set_xticks([1,2,4,8]); ax.set_xticklabels(["1","2","4","8"])
    ax.set_xlabel("Majority-vote samples k (prefix of same 8 samples)")
    ax.set_ylabel("GSM8K accuracy %"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax.set_title("Test-time compute: majority@k scaling")
    fig.tight_layout(); fig.savefig(out/"mv_at_k.png", dpi=200)
    print(f"wrote {out}/summary_v2.csv, paired_vs_fp16.csv, pareto_v2.png, mv_at_k.png")
    if problems:
        print("DO NOT PUBLISH:"); [print(" -", p) for p in problems]; sys.exit(1)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ".")
