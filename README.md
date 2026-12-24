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

*Pareto plot coming with the first full sweep — accuracy vs. $/1000 problems per (model, quant, strategy, hardware) combination.*

| Model | Quant | Strategy | Hardware | GSM8K acc | tok/s | VRAM (GB) | $/1k problems |
|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — |

## Reproduce

```bash
pip install -r requirements.txt

# GSM8K majority voting on a T4
python experiments/run_gsm8k.py --model Qwen/Qwen2.5-1.5B --quant awq --n-samples 8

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