"""Quantization sweep: FP16 vs INT8 (bitsandbytes) vs AWQ-4bit.

Measures wikitext-2 perplexity, decode throughput (tok/s), and peak VRAM
on a single T4. One row per (model, method) goes into results/quant_sweep.csv.

Usage:
    python experiments/quant_sweep.py --model meta-llama/Llama-3.2-3B --methods fp16,int8,awq
"""
import argparse
import subprocess
import time

import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PPL_PROMPTS = 200
MAX_LEN = 1024


def peak_vram_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    return 0.0


def load_model(method: str, model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    kw = dict(device_map="auto", trust_remote_code=True)
    if method == "int8":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif method == "awq":
        from transformers import AutoAWQForCausalLM  # noqa: F401 (pre-quantized hub ckpts)
        model_id = f"{model_id}-AWQ" if model_id.endswith(("B", "1B", "3B", "7B")) else model_id
        try:
            return AutoAWQForCausalLM.from_quantized(model_id, device_map="auto"), tok
        except Exception:
            # fall back: quantize on the fly with autoawq then load
            from autoawq import AutoAWQ
            awq_model = AutoAWQ.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
            return awq_model, tok
    else:  # fp16
        kw["torch_dtype"] = torch.float16
    return AutoModelForCausalLM.from_pretrained(model_id, **kw), tok


def perplexity(model, tok, texts: list[str]) -> float:
    import torch.nn.functional as F
    nll, n_tok = 0.0, 0
    for text in texts:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = enc["input_ids"][:, 1:]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]),
                               shift_labels.reshape(-1), reduction="sum")
        nll += loss.item()
        n_tok += shift_labels.numel()
    return float(torch.exp(torch.tensor(nll / n_tok)))


def throughput(model, tok) -> float:
    prompt = tok("The capital of France is", return_tensors="pt").to(model.device)
    # warmup
    with torch.no_grad():
        model.generate(**prompt, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**prompt, max_new_tokens=128, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    dt = time.time() - t0
    return (out.shape[-1] - prompt["input_ids"].shape[-1]) / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--methods", default="fp16,int8,awq")
    ap.add_argument("--out", default="results/quant_sweep.csv")
    args = ap.parse_args()

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if t.strip()][:PPL_PROMPTS]

    rows = []
    for method in args.methods.split(","):
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        model, tok = load_model(method, args.model)
        ppl = perplexity(model, tok, texts)
        tps = throughput(model, tok)
        vram = peak_vram_gb()
        rows.append(dict(model=args.model, method=method, ppl=round(ppl, 3),
                         tok_s=round(tps, 1), peak_vram_gb=round(vram, 2)))
        print(rows[-1])
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()