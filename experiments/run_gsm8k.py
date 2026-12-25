"""GSM8K majority-vote eval, v2 (corrected rerun).

Fixes vs v1 (which produced the inaccurate repo numbers):
- Instruct chat template via tokenizer.apply_chat_template (v1 used a raw
  completion prompt for instruct models).
- No HF fallback and no silent quant relabelling: engine is vLLM only;
  --quant int8/bnb4 removed: Kaggle's vLLM build rejects bitsandbytes
  quantization outright (verified in the 24 Dec run), so the second 4-bit
  arm is GPTQ-Int4 from the pre-quantized hub checkpoint.
- Load time and generation time measured separately; cost/1k reported both
  generation-only and total (v1 folded model load into elapsed).
- Real token counts from vLLM outputs (v1 estimated tok/s from word count).
- Per-sample extracted answers saved, so majority@k for k=1,2,4,8 and
  pass@8 can be recomputed/audited offline.
- Deterministic per-problem seeds; deterministic majority tie-breaking
  (highest count, then earliest first occurrence).
- Versions, GPU, prompt format, truncation and extraction-failure rates
  recorded in a summary JSON next to the per-question CSV.
"""
import argparse, json, platform, re, time
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ANSWER_RE = re.compile(r"####\s*(-?[\d,]+\.?\d*)")
RATES = {"t4": 0.35, "tpu_v5e_8": 1.20, "a100": 3.10, "h100": 4.68}  # USD/hr


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    if m:
        return m[-1].replace(",", "").rstrip(".")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text or "")
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def norm(a):
    if a is None:
        return None
    try:
        f = float(a)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return a


def majority(answers):
    """Highest count; ties broken by earliest first occurrence. Deterministic."""
    ans = [a for a in answers if a is not None]
    if not ans:
        return None
    counts = Counter(ans)
    best = max(counts.values())
    for a in ans:
        if counts[a] == best:
            return a


PROMPT = ("Solve the following math problem step by step. "
          "End your answer strictly in the format: #### <final answer>\n\n"
          "Problem: {question}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", required=True, choices=["fp16", "awq", "gptq"],
                    help="int8/bnb4 unsupported in Kaggle vLLM build (verified 25 Dec 2026: Unknown quantization method: bitsandbytes); use gptq")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--hardware", default="t4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(args.limit))
    prompts, prompt_format = [], "chat_template"
    for r in ds:
        msgs = [{"role": "user", "content": PROMPT.format(question=r["question"])}]
        try:
            prompts.append(tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            prompt_format = "plain_fallback"
            prompts.append(PROMPT.format(question=r["question"]) + "\nSolution:")
    golds = [norm(extract_answer(r["answer"])) for r in ds]

    from vllm import LLM, SamplingParams
    import torch, vllm, transformers
    kwargs = dict(model=args.model, gpu_memory_utilization=0.85,
                  max_model_len=2048, seed=args.seed, dtype="float16")
    if args.quant == "awq":
        kwargs["quantization"] = "awq"          # T4 (sm75): no awq_marlin
    elif args.quant == "gptq":
        kwargs["quantization"] = "gptq"  # GPTQ-Int4 hub checkpoint; T4: no gptq_marlin
    t0 = time.time()
    llm = LLM(**kwargs)
    load_s = time.time() - t0

    params = [SamplingParams(n=args.n_samples, temperature=args.temperature,
                             top_p=args.top_p, max_tokens=args.max_tokens,
                             seed=args.seed + i) for i in range(len(prompts))]
    t1 = time.time()
    outs = llm.generate(prompts, params)
    gen_s = time.time() - t1

    rows, truncated, no_answer = [], 0, 0
    prompt_toks = completion_toks = 0
    for i, (o, gold) in enumerate(zip(outs, golds)):
        answers = [norm(extract_answer(c.text)) for c in o.outputs]
        truncated += sum(c.finish_reason == "length" for c in o.outputs)
        no_answer += sum(a is None for a in answers)
        prompt_toks += len(o.prompt_token_ids)
        ct = sum(len(c.token_ids) for c in o.outputs)
        completion_toks += ct
        maj = majority(answers)
        rows.append(dict(question_idx=i, gold=gold,
                         sample_answers=json.dumps(answers),
                         majority_vote=maj, correct=int(maj == gold),
                         n_correct_samples=sum(a == gold for a in answers),
                         prompt_tokens=len(o.prompt_token_ids),
                         completion_tokens=ct))
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    def mv_at(k):
        return float(pd.Series(
            [int(majority(json.loads(a)[:k]) == g)
             for a, g in zip(df.sample_answers, df.gold)]).mean())

    rate = RATES.get(args.hardware, RATES["t4"])
    n = len(df)
    summary = dict(
        model=args.model, quant=args.quant, engine="vllm",
        strategy=f"majority_vote@{args.n_samples}", hardware=args.hardware,
        n_problems=n, n_samples=args.n_samples, seed=args.seed,
        temperature=args.temperature, top_p=args.top_p,
        max_tokens=args.max_tokens, prompt_format=prompt_format,
        accuracy=float(df.correct.mean()),
        mv_at_1=mv_at(1), mv_at_2=mv_at(2), mv_at_4=mv_at(4),
        mv_at_8=mv_at(8) if args.n_samples >= 8 else None,
        pass_at_n=float((df.n_correct_samples > 0).mean()),
        mean_sample_accuracy=float(df.n_correct_samples.mean() / args.n_samples),
        load_s=load_s, gen_s=gen_s, total_s=load_s + gen_s,
        prompt_tokens=int(prompt_toks), completion_tokens=int(completion_toks),
        completion_tok_per_s=completion_toks / gen_s if gen_s else None,
        truncated_completions=int(truncated),
        extraction_failures=int(no_answer),
        total_completions=int(n * args.n_samples),
        cost_per_1k_gen_usd=gen_s / n * 1000 * rate / 3600,
        cost_per_1k_total_usd=(load_s + gen_s) / n * 1000 * rate / 3600,
        rate_usd_per_hr=rate,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        versions=dict(python=platform.python_version(), vllm=vllm.__version__,
                      torch=torch.__version__,
                      transformers=transformers.__version__),
        out_csv=args.out)
    try:  # checkpoint weights size = VRAM floor for the arm
        from huggingface_hub import HfApi
        info = HfApi().model_info(args.model, files_metadata=True)
        summary["weights_gb"] = sum(
            s.size or 0 for s in info.siblings
            if s.rfilename.endswith(".safetensors")) / 1e9
    except Exception as e:
        summary["weights_gb"] = None
        summary["weights_gb_error"] = type(e).__name__
    summ_path = str(Path(args.out).with_suffix("")) + "_summary.json"
    Path(summ_path).write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in
          ["model", "quant", "accuracy", "mv_at_1", "mv_at_4", "pass_at_n",
           "load_s", "gen_s", "completion_tok_per_s",
           "cost_per_1k_gen_usd", "truncated_completions",
           "extraction_failures"]}, indent=2))
    print(f"saved -> {args.out} and {summ_path}")


if __name__ == "__main__":
    main()
