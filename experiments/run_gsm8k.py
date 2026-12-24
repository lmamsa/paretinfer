"""GSM8K evaluation with majority voting (self-consistency).

Runs on a single T4 (16GB). Uses vLLM when available, falls back to HF generate.

Usage:
    python experiments/run_gsm8k.py --model Qwen/Qwen2.5-1.5B --quant awq --n-samples 8 --limit 200
"""
import argparse
import re
import time
from collections import Counter

import pandas as pd
from datasets import load_dataset

ANSWER_RE = re.compile(r"####\s*(-?[\d,]+\.?\d*)")


def extract_answer(text: str):
    """Pull the final numeric answer out of a chain-of-thought completion."""
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].replace(",", "")
    # fallback: last number in the text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


COT_PROMPT = """Solve the following math problem step by step. \
End your answer strictly in the format: #### <final answer>

Problem: {question}
Solution:"""


def run_vllm(model_id: str, quant: str, n_samples: int, prompts: list[str]) -> list[list[str]]:
    from vllm import LLM, SamplingParams

    kwargs = dict(model=model_id, gpu_memory_utilization=0.85, max_model_len=2048)
    if quant == "awq":
        kwargs["quantization"] = "awq"
    llm = LLM(**kwargs)
    params = SamplingParams(n=n_samples, temperature=0.7, top_p=0.95, max_tokens=512)
    outs = llm.generate(prompts, params)
    return [[c.text for c in o.outputs] for o in outs]


def run_hf(model_id: str, quant: str, n_samples: int, prompts: list[str]):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = dict(torch_dtype=torch.float16, device_map="auto")
    tok = AutoTokenizer.from_pretrained(model_id)
    if quant == "int8":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)

    batches = []
    for p in prompts:
        enc = tok(p, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        gen = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95,
                             max_new_tokens=512, num_return_sequences=n_samples,
                             pad_token_id=tok.eos_token_id)
        batches.append([tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                        for g in gen])
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--quant", default="awq", choices=["fp16", "int8", "awq"])
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default="results/gsm8k.csv")
    ap.add_argument("--hardware", default="t4",
                    help="rate-card key for the cost axis: t4, tpu_v5e_8, a100, h100")
    args = ap.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(args.limit))
    prompts = [COT_PROMPT.format(question=r["question"]) for r in ds]
    golds = [extract_answer(r["answer"]) for r in ds]

    t0 = time.time()
    engine = "vllm"
    try:
        completions = run_vllm(args.model, args.quant, args.n_samples, prompts)
    except ImportError:
        engine = "hf_fallback"
        completions = run_hf(args.model, args.quant, args.n_samples, prompts)
    elapsed = time.time() - t0

    votes, correct = [], 0
    for comps, gold in zip(completions, golds):
        answers = [extract_answer(c) for c in comps]
        answers = [a for a in answers if a is not None]
        majority = Counter(answers).most_common(1)[0][0] if answers else None
        votes.append(majority)
        correct += int(majority == gold)

    acc = correct / len(ds)
    n_tokens_est = sum(len(c.split()) for comps in completions for c in comps) * 1.3
    print(f"model={args.model} quant={args.quant} n={args.n_samples} engine={engine}")
    print(f"GSM8K accuracy (majority vote): {acc:.4f}  ({correct}/{len(ds)})")
    print(f"wall time: {elapsed:.1f}s  ~{n_tokens_est / elapsed:.1f} tok/s (est)")

    pd.DataFrame({
        "question_idx": range(len(ds)),
        "gold": golds,
        "majority_vote": votes,
        "correct": [v == g for v, g in zip(votes, golds)],
        "model": args.model,
        "quant": args.quant,
        "n_samples": args.n_samples,
        "hardware": args.hardware,
        "engine": engine,
        "accuracy": acc,
        "elapsed_s": elapsed,
    }).to_csv(args.out, index=False)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()