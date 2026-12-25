# ParetoInfer: When 4-Bit Quantization Collapses — Model Size, Quantization Method, and Test-Time Compute on a Budget GPU

**Lukman Mamsa** — 25 December 2026
Code and per-question data: https://github.com/lmamsa/paretinfer

## Abstract

We benchmark small instruction-tuned LLMs (1.5B–7B) under fp16, AWQ-4bit and GPTQ-Int4
quantization with greedy decoding and majority voting (self-consistency, mv@8) on GSM8K
(n=500) and MATH-500 (n=250), served by vLLM on a single NVIDIA T4, and report accuracy
jointly with wall-clock cost per 1,000 problems. The 4-bit quantization penalty is not a
uniform tax: it is a method × scale × checkpoint × benchmark interaction. On GSM8K,
Qwen2.5 AWQ checkpoints collapse at every scale tested (1.5B: 78.8%→57.2%; 3B:
88.8%→55.2%; 7B AWQ 63.2% vs GPTQ 93.4%), while Llama-3.2-3B AWQ is healthy (82.0%).
GPTQ collapses only at 1.5B (78.8%→21.8%) and is nearly free at 3B (85.2%, cheaper per
1k problems than fp16) and 7B (93.4%, best overall). On MATH-500 the AWQ penalty shrinks
to −5 to −8 points. Greedy baselines, a second-seed replication, and a generation
diagnostic (collapsed checkpoints emit a wrong final answer before reasoning) show the
effect is a format degeneration of specific checkpoints, not a voting or sampling
artifact. Majority voting rescues much, but not all, of the loss. Practically: on a
budget GPU, checkpoint choice dominates quantization method; validate the exact
checkpoint before trusting 4-bit serving.

## 1. Introduction

Test-time compute (majority voting / self-consistency) and weight-only 4-bit
quantization are the two standard levers for accuracy per dollar with small models, but
they are usually studied separately, on datacenter GPUs, and reported without
wall-clock dollar cost. ParetoInfer asks: given a fixed budget GPU (one NVIDIA T4,
16 GB, Turing, no BF16/FP8 tensor cores), which combination of model size, quantization
method, and sampling budget maximizes accuracy per dollar?

We found no prior work reporting wall-clock dollar-costed accuracy for AWQ vs fp16 vs
GPTQ under majority@8 for 1.5–3B models on T4-class hardware; we do not claim priority,
only that this cell of the design space was unmeasured in sources we could verify.

## 2. Related work

GSM8K (Cobbe et al., 2021, arXiv:2110.14168); self-consistency (Wang et al., ICLR 2023,
arXiv:2203.11171); test-time scaling (Snell et al., ICLR 2025, arXiv:2408.03314, MATH
with verifiers — motivates accuracy-per-dollar framing); AWQ (Lin et al., MLSys 2024,
arXiv:2306.00978); GPTQ (Frantar et al., ICLR 2023, arXiv:2210.17323); QLoRA/NF4
(Dettmers et al., NeurIPS 2023, arXiv:2305.14314); LLM.int8 (NeurIPS 2022,
arXiv:2208.07339); Qwen2.5 (arXiv:2412.15115); SmolLM2 (arXiv:2502.02737); vLLM (Kwon
et al., SOSP 2023, arXiv:2309.06180). Prior small-model quantization audits report
single-digit GSM8K drops under different protocols (e.g. 4-shot exact match); our
chat-template majority-vote protocol exposes far larger, checkpoint-specific drops.

## 3. Methods

**Protocol (v2, corrected).** Chat template via `tokenizer.apply_chat_template`;
vLLM only (0.35.0 main stage, 0.36.0 supplementary/MATH stages), dtype float16 (Qwen
native BF16 cast to fp16 on Turing), `gpu_memory_utilization=0.85`, single GPU
(tensor parallel 1) of a Kaggle T4×2 session for clean single-T4 cost accounting.
GSM8K: `openai/gsm8k` test, first 500; MATH-500: `HuggingFaceH4/MATH-500` test, first
250. Majority@8: temperature 0.7, top_p 0.95, max_tokens 512 (GSM8K) / 1024 (MATH-500),
seed 42 (replication seed 123), per-problem seeds, deterministic tie-break. Greedy:
temperature 0, n=1, same 500 problems. Cost: generation wall-clock only, converted at an
assumed $0.35/hr per T4 (stated assumption; GPU-seconds are in the raw summaries).
Real prompt/completion token counts, truncation and extraction failures are recorded
per arm; per-question CSVs with all sample answers are committed.

**Quantization configs** are identical across Qwen2.5 1.5B/3B checkpoints (AWQ: 4-bit,
group 128, zero-point, gemm; GPTQ: 4-bit, group 128, symmetric, desc_act=false), so
differing penalties are checkpoint/scale effects, not config differences. Kaggle's vLLM
build rejects bitsandbytes quantization, so no NF4 arm was run. Marlin kernels require
Ampere+; plain awq/gptq is the T4 configuration.

**v1 correction.** An earlier v1 run is superseded and quarantined in
`results/v1_invalid/`: its "int8 76.0%" row was invalid (the runner ignored the int8
flag and re-ran fp16), it used raw completion prompts for instruct models, and its
timing included model load. All numbers below are v2.

**Statistics.** Wilson 95% CIs; paired McNemar tests vs fp16 on identical problems.

## 4. Results: GSM8K majority@8 (n=500)

| Model | Quant | mv@8 | 95% CI | mv@1 | pass@8 | tok/s | $/1k |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | GPTQ | **0.934** | — | 0.914 | 0.968 | 719 | 0.248 |
| Qwen2.5-3B | fp16 | 0.888 | [0.857,0.913] | 0.804 | 0.948 | 1466 | 0.163 |
| Qwen2.5-3B | GPTQ | 0.852 | [0.818,0.880] | 0.790 | 0.946 | 1521 | 0.140 |
| Llama-3.2-3B | AWQ | 0.820 | — | 0.710 | 0.940 | 824 | 0.170 |
| Qwen2.5-1.5B | fp16 | 0.788 | [0.750,0.822] | 0.672 | 0.912 | 2291 | 0.094 |
| Qwen2.5-7B | AWQ | 0.632 | — | 0.610 | 0.828 | 684 | 0.180 |
| Qwen2.5-1.5B | AWQ | 0.572 | [0.528,0.615] | 0.390 | 0.820 | 2243 | 0.057 |
| Qwen2.5-3B | AWQ | 0.552 | [0.508,0.595] | 0.440 | 0.848 | 1526 | 0.131 |
| SmolLM2-1.7B | fp16 | 0.486 | [0.442,0.530] | 0.278 | 0.724 | 629 | 0.297 |
| Qwen2.5-1.5B | GPTQ | 0.218 | [0.184,0.256] | 0.174 | 0.594 | 2277 | 0.062 |

Paired McNemar vs fp16: AWQ 1.5B −21.6pp (p≈5e-19), AWQ 3B −33.6pp (p≈4e-34).
Pareto-optimal on generation cost (main stage): 1.5B AWQ (cheapest), 1.5B fp16,
3B GPTQ, 3B fp16. Note the cheapest point is a collapsed checkpoint — cost-Pareto
without an accuracy floor is misleading.

## 5. Controls: greedy, second seed, diagnostic

Greedy (n=500): 1.5B fp16 0.692 / AWQ 0.244 / GPTQ 0.116; 3B fp16 0.822 / GPTQ 0.802 /
AWQ 0.404. The collapse is present without sampling or voting; mv@8 rescues AWQ by
roughly +15–33pp but never to fp16-greedy level. Seed-123 mv@8 replicates the pattern
(1.5B fp16 0.782, AWQ 0.544; 3B fp16 0.896, AWQ 0.536; seed variance ≤2.8pp).

Diagnostic greedy generations (`results/v2_supp/diagnostic_greedy.txt`): fp16 reasons
step-by-step then answers; collapsed Qwen AWQ/GPTQ checkpoints emit a wrong
`#### answer` first, then reasoning that sometimes contradicts it. This is a format
degeneration: answer extraction (first `####` / boxed) faithfully records the emitted
answer, so measured accuracy reflects what a downstream consumer of the checkpoint
would receive.

## 6. Results: MATH-500 majority@8 (n=250)

| Model | Quant | mv@8 | 95% CI | mv@1 | pass@8 | $/1k | extract fail / trunc (of 2000) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | fp16 | 0.688 | [0.628,0.742] | 0.608 | 0.784 | 0.462 | 206 / 206 |
| Qwen2.5-3B | GPTQ | 0.664 | [0.603,0.720] | 0.560 | 0.760 | 0.438 | 177 / 179 |
| Qwen2.5-3B | AWQ | 0.636 | [0.575,0.693] | 0.540 | 0.756 | 0.439 | 200 / 202 |
| Qwen2.5-1.5B | fp16 | 0.572 | [0.510,0.632] | 0.416 | 0.704 | 0.319 | 277 / 223 |
| Qwen2.5-1.5B | AWQ | 0.488 | [0.427,0.550] | 0.344 | 0.652 | 0.304 | 396 / 192 |

McNemar vs fp16: AWQ 1.5B p=0.0038, AWQ 3B p=0.029, GPTQ 3B p=0.33 (n.s.). The AWQ
penalty is real but an order of magnitude smaller than on GSM8K, consistent with a
format/extraction-mediated failure rather than uniform capability loss. Extraction
failures and 1024-token truncations affect 9–20% of samples and depress all arms;
absolute MATH-500 numbers should be read as lower bounds under this protocol.

## 7. Discussion

1. **Checkpoint > method.** Identical AWQ configs collapse on Qwen2.5 (1.5B/3B/7B) and
   are healthy on Llama-3.2-3B. "AWQ costs ~1 point" is not a property of AWQ; it is a
   property of a checkpoint × serving-stack pair.
2. **Scale does not rescue a bad checkpoint** (7B AWQ 63.2% < 1.5B fp16 78.8%), while
   GPTQ's penalty vanishes with scale (1.5B −57pp, 3B −3.6pp, 7B best overall).
3. **Test-time compute is insurance, not a cure.** mv@8 recovers a large share of
   quantization loss at ~8× generation cost; greedy fp16 often beats mv@8 quantized.
   Budget comparisons must compare across (quant, k) jointly.
4. **Benchmark format matters.** GSM8K's `#### answer` convention interacts with the
   degeneration; MATH-500 boxed answers show smaller penalties.

## 8. Limitations

Single serving engine (vLLM; version drift 0.35→0.36 between stages), single GPU type
(T4; no TPU arm yet), $0.35/hr is an assumed rate, single-GPU use inside a T4×2
session, MATH-500 extraction/truncation losses, first-N problem subsets, no
second-engine (e.g. Transformers/llama.cpp) cross-check to fully separate checkpoint
quality from vLLM/Turing kernel effects. Greedy + diagnostic + Llama-control evidence
supports a genuine checkpoint effect, but the cross-check remains future work, as do
NF4/GGUF arms, HumanEval, and a TPU replication.

## 9. Reproducibility

Notebooks (`kaggle/`), runner (`experiments/`), per-question CSVs and summary JSONs
(`results/v2/`, `results/v2_supp/`, `results/math500/`) are committed. Every headline
number recomputes exactly from the per-question CSVs.

## References

Cobbe et al. 2021 arXiv:2110.14168 · Wang et al. ICLR 2023 arXiv:2203.11171 ·
Snell et al. ICLR 2025 arXiv:2408.03314 · Lin et al. MLSys 2024 arXiv:2306.00978 ·
Frantar et al. ICLR 2023 arXiv:2210.17323 · Dettmers et al. NeurIPS 2023
arXiv:2305.14314 · Dettmers et al. NeurIPS 2022 arXiv:2208.07339 · Qwen2.5 report
arXiv:2412.15115 · SmolLM2 arXiv:2502.02737 · Kwon et al. SOSP 2023 arXiv:2309.06180
