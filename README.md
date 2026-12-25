# ParetoInfer

**Compute-optimal LLM inference on constrained hardware: quantization × test-time compute × accelerators.**

Given a fixed compute budget and VRAM ceiling, what combination of model size, post-training
quantization, and test-time compute strategy maximizes accuracy per dollar — and does the
optimal recipe change across accelerators (NVIDIA T4 vs. Cloud TPU)?

ParetoInfer is an open benchmark harness answering exactly that for small LLMs (0.5B–8B).

## Status

🟢 Active — experiments running on free-tier NVIDIA T4 (Kaggle) and Cloud TPU v5e (Colab).
Datacenter-scale runs (A100/H100, 7B–13B) planned with research compute credits.

## Experimental matrix

| Dimension | Arms |
|---|---|
| Models | Llama-3.2-1B/3B, Qwen2.5-1.5B/3B/7B, Phi-3-mini, SmolLM2-1.7B |
| Quantization | FP16, INT8 (bitsandbytes), AWQ-4bit, GPTQ-4bit, GGUF Q4_K_M |
| Test-time compute | greedy, majority vote @n=4/8/16, best-of-n (answer-checker / unit-test reward), budget-forced |
| Benchmarks | GSM8K, MATH500, HumanEval |
| Hardware | NVIDIA T4 (16GB), Cloud TPU v5e-8, (planned: A100/H100) |

## Results

### v2 corrected rerun (25 Dec 2026) — GSM8K, majority@8, n=500, single NVIDIA T4, vLLM, chat template, temp 0.7, seed 42

Cost assumes $0.35/hr per T4, generation time only. Per-question data: `results/v2/`.

| Model | Quant | GSM8K mv@8 | 95% CI | mv@1 | pass@8 | tok/s | $/1k problems |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | fp16 | **0.888** | [0.857, 0.913] | 0.804 | 0.948 | 1466 | 0.163 |
| Qwen2.5-3B-Instruct | GPTQ-Int4 | **0.852** | [0.818, 0.880] | 0.790 | 0.946 | 1521 | 0.140 |
| Qwen2.5-1.5B-Instruct | fp16 | **0.788** | [0.750, 0.822] | 0.672 | 0.912 | 2291 | 0.094 |
| Qwen2.5-1.5B-Instruct | AWQ-4bit | 0.572 | [0.528, 0.615] | 0.390 | 0.820 | 2243 | 0.057 |
| Qwen2.5-3B-Instruct | AWQ-4bit | 0.552 | [0.508, 0.595] | 0.440 | 0.848 | 1526 | 0.131 |
| SmolLM2-1.7B-Instruct | fp16 | 0.486 | [0.442, 0.530] | 0.278 | 0.724 | 629 | 0.297 |
| Qwen2.5-1.5B-Instruct | GPTQ-Int4 | 0.218 | [0.184, 0.256] | 0.174 | 0.594 | 2277 | 0.062 |

**Key finding:** the 4-bit quantization penalty is a method x scale interaction, not a
uniform tax. AWQ collapses at both 1.5B (-21.6pp, paired McNemar p~5e-19) and 3B
(-33.6pp, p~4e-34); GPTQ collapses at 1.5B (-57.0pp) but is nearly free at 3B
(-3.6pp) while being cheaper per 1k problems than fp16. Greedy baselines and a
second-seed replication confirm the pattern (1.5B greedy: fp16 0.692, AWQ 0.244,
GPTQ 0.116; seed-123 mv@8: 1.5B fp16 0.782, AWQ 0.544).

### Supplementary arms (25 Dec 2026) — GSM8K n=500, single T4, vLLM 0.36.0

Per-question data: `results/v2_supp/`.

| Arm | Protocol | Accuracy | mv@1 | pass@8 |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct GPTQ-Int4 | mv@8 seed 42 | **0.934** | 0.914 | 0.968 |
| Qwen2.5-3B-Instruct fp16 | mv@8 seed 123 | 0.896 | 0.802 | 0.950 |
| Qwen2.5-3B-Instruct fp16 | greedy | 0.822 | — | — |
| Llama-3.2-3B-Instruct AWQ-4bit | mv@8 seed 42 | **0.820** | 0.710 | 0.940 |
| Qwen2.5-3B-Instruct GPTQ-Int4 | greedy | 0.802 | — | — |
| Qwen2.5-1.5B-Instruct fp16 | mv@8 seed 123 | 0.782 | 0.638 | 0.904 |
| Qwen2.5-1.5B-Instruct fp16 | greedy | 0.692 | — | — |
| Qwen2.5-7B-Instruct AWQ-4bit | mv@8 seed 42 | 0.632 | 0.610 | 0.828 |
| Qwen2.5-1.5B-Instruct AWQ-4bit | mv@8 seed 123 | 0.544 | 0.362 | 0.848 |
| Qwen2.5-3B-Instruct AWQ-4bit | mv@8 seed 123 | 0.536 | 0.442 | 0.852 |
| Qwen2.5-3B-Instruct AWQ-4bit | greedy | 0.404 | — | — |
| Qwen2.5-1.5B-Instruct AWQ-4bit | greedy | 0.244 | — | — |
| Qwen2.5-1.5B-Instruct GPTQ-Int4 | greedy | 0.116 | — | — |

**Updated finding:** AWQ collapse is Qwen-checkpoint-specific, not an AWQ property —
Llama-3.2-3B AWQ scores 0.820 mv@8 while Qwen AWQ collapses at 1.5B, 3B and 7B
(0.632). GPTQ is healthy at 3B/7B (7B: 0.934, best overall) and collapses only at
1.5B. Greedy decoding confirms the collapse is not a voting artifact, and a greedy
diagnostic (`results/v2_supp/diagnostic_greedy.txt`) shows the collapsed Qwen
checkpoints emit a wrong `#### answer` *before* reasoning, while fp16 reasons first.
### MATH-500 (25 Dec 2026) — majority@8, n=250, single T4, vLLM 0.36.0

Per-question data: `results/math500/`. Extraction failures/truncations affect
9–20% of samples; absolute numbers are lower bounds under this protocol.

| Model | Quant | MATH-500 mv@8 | 95% CI | mv@1 | pass@8 | $/1k |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | fp16 | **0.688** | [0.628, 0.742] | 0.608 | 0.784 | 0.462 |
| Qwen2.5-3B-Instruct | GPTQ-Int4 | 0.664 | [0.603, 0.720] | 0.560 | 0.760 | 0.438 |
| Qwen2.5-3B-Instruct | AWQ-4bit | 0.636 | [0.575, 0.693] | 0.540 | 0.756 | 0.439 |
| Qwen2.5-1.5B-Instruct | fp16 | 0.572 | [0.510, 0.632] | 0.416 | 0.704 | 0.319 |
| Qwen2.5-1.5B-Instruct | AWQ-4bit | 0.488 | [0.427, 0.550] | 0.344 | 0.652 | 0.304 |

AWQ penalty here is −8.4pp (1.5B, McNemar p=0.0038) / −5.2pp (3B, p=0.029), vs
−21.6/−33.6pp on GSM8K — the collapse is benchmark/format-dependent. GPTQ 3B is
statistically indistinguishable from fp16 (p=0.33).

**Paper:** [`paper/paretinfer.md`](paper/paretinfer.md) · [`paper/paretinfer.pdf`](paper/paretinfer.pdf)

**Live leaderboard:** https://huggingface.co/spaces/lmamsa/paretinfer-leaderboard

![Pareto frontier](results/v2/pareto_v2.png)

> **v1 results are superseded.** The v1 "int8 76.0%" row was invalid (the runner
> ignored `--quant int8` and re-ran fp16); v1 also used raw completion prompts for
> instruct models and muddy timing. See `results/v1_invalid/README.md`.

## Reproduce

```bash
pip install -r requirements.txt

# GSM8K majority voting on a T4
python experiments/run_gsm8k.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --quant awq --n-problems 500 --n-samples 8 --seed 42

# Quantization sweep (perplexity + throughput + VRAM)
python experiments/quant_sweep.py --model meta-llama/Llama-3.2-3B --methods fp16,int8,awq

# TPU replication (Colab runtime)
python experiments/tpu_run.py --model Qwen/Qwen2.5-1.5B
```

All configs live in `configs/`. Raw results are committed as CSVs under `results/`.

## Why this exists

Prior work studied these axes separately: inference scaling laws on A100s (Snell et al., ICLR'25),
speculative decoding for small models on CUDA (EACL'26), quantization + test-time scaling on
L40S (EuroMLSys'26). Nobody has unified them across budget hardware **and** TPUs as a
reproducible open harness. That gap is this project.

## Citation

```bibtex
@software{mamsa2026paretinfer,
  title  = {ParetoInfer: Compute-Optimal LLM Inference on Constrained Hardware},
  author = {Mamsa, Lukman},
  year   = {2026},
  url    = {https://github.com/lmamsa/paretinfer}
}
```

## Contact

Lukman Mamsa — MS Computer Science, Arizona State University