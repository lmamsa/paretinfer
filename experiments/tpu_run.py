"""TPU replication arm: same GSM8K greedy + majority-vote eval on Cloud TPU (Colab).

Runs under a Colab TPU runtime via PyTorch/XLA. Compares accuracy and
throughput against the CUDA T4 arm to answer: does the optimal recipe
change across accelerators?

Usage (Colab, Runtime -> Change runtime type -> TPU v5e-8):
    !pip install torch_xla[tpu] transformers datasets -f https://storage.googleapis.com/libtpu-releases/index.html
    !python experiments/tpu_run.py --model Qwen/Qwen2.5-1.5B
"""
import argparse
import re
import time
from collections import Counter

import torch
import torch_xla.core.xla_model as xm
import torch_xla.distributed.data_parallel as dp
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ANSWER_RE = re.compile(r"####\s*(-?[\d,]+\.?\d*)")
COT_PROMPT = (
    "Solve the following math problem step by step. "
    "End your answer strictly in the format: #### <final answer>\n\n"
    "Problem: {question}\nSolution:"
)


def extract_answer(text: str):
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].replace(",", "")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    device = xm.xla_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
    model = dp.DistributedDataParallel(model, device_ids=[device])

    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(args.limit))
    prompts = [COT_PROMPT.format(question=r["question"]) for r in ds]
    golds = [extract_answer(r["answer"]) for r in ds]

    t0 = time.time()
    correct = 0
    for prompt, gold in zip(prompts, golds):
        enc = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95,
                                 max_new_tokens=512, num_return_sequences=args.n_samples,
                                 pad_token_id=tok.eos_token_id)
        xm.mark_step()
        texts = [tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True) for g in gen]
        answers = [a for a in (extract_answer(t) for t in texts) if a is not None]
        majority = Counter(answers).most_common(1)[0][0] if answers else None
        correct += int(majority == gold)

    elapsed = time.time() - t0
    acc = correct / len(ds)
    print(f"TPU arm | model={args.model} n={args.n_samples}")
    print(f"GSM8K accuracy (majority vote): {acc:.4f} ({correct}/{len(ds)})")
    print(f"wall time: {elapsed:.1f}s")
    print("-> compare against results/gsm8k.csv T4 rows for the accelerator delta")


if __name__ == "__main__":
    main()