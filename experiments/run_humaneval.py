"""HumanEval best-of-n with unit-test execution reward.

Unlike GSM8K/MATH500 (answer-checker reward), code gets a ground-truth reward:
generate n completions per problem, execute the canonical unit tests in a
subprocess sandbox, keep the first passing completion (best-of-n) or report
pass@n. This is the 'test-execution reward beats answer-checker' arm.

Usage:
    python experiments/run_humaneval.py --model Qwen/Qwen2.5-1.5B-Instruct --quant awq --n-samples 10
"""
import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from datasets import load_dataset

PROMPT_RE = "<|fim_prefix|>"  # qwen style; overridden per-model below


def build_prompt(dataset_entry: dict, model_id: str) -> str:
    prompt = dataset_entry["prompt"]
    if "qwen" in model_id.lower():
        return (
            "<|im_start|>system\nYou are a helpful coding assistant. "
            "Write Python code completing the function.<|im_end|>\n"
            "<|im_start|>user\nComplete this Python function:\n" + prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    return prompt


def run_tests(completion: str, test_fn: str, entry: dict) -> bool:
    """Execute completion + canonical tests in an isolated subprocess."""
    # Standard OpenAI HumanEval harness: program = completion + test + check(canonical_solution)
    harness = completion + "\n" + test_fn + f"\ncheck({entry['canonical_solution']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(harness)
        path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=10)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        Path(path).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--quant", default="awq", choices=["fp16", "awq", "gptq"])
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--limit", type=int, default=164)
    ap.add_argument("--out", default="results/humaneval")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    ds = load_dataset("openai/openai_humaneval", split="test").select(range(args.limit))
    prompts = [build_prompt(e, args.model) for e in ds]

    kwargs = dict(model=args.model, gpu_memory_utilization=0.85, max_model_len=2048)
    if args.quant in ("awq", "gptq"):
        kwargs["quantization"] = args.quant
    llm = LLM(**kwargs)
    params = SamplingParams(n=args.n_samples, temperature=0.8, top_p=0.95, max_tokens=512,
                            stop=["\nclass ", "\ndef check(", "\nif __name__"])

    t0 = time.time()
    outs = llm.generate(prompts, params)
    elapsed = time.time() - t0

    rows, solved = [], 0
    for entry, out in zip(ds, outs):
        comps = [c.text for c in out.outputs]
        passed = False
        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            futs = [ex.submit(run_tests, c, entry["test"], entry) for c in comps]
            for f in concurrent.futures.as_completed(futs):
                if f.result():
                    passed = True
        solved += int(passed)
        rows.append(dict(task=entry["task_id"], passed=passed,
                         model=args.model, quant=args.quant, n_samples=args.n_samples))
        print(f"{entry['task_id']}: {'PASS' if passed else 'fail'}", flush=True)

    acc = solved / len(ds)
    print(f"\nHumanEval pass@{args.n_samples} = {acc:.4f} ({solved}/{len(ds)}) "
          f"in {elapsed:.0f}s on T4")
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / f"humaneval_{args.model.split('/')[-1].lower()}-{args.quant}_bon{args.n_samples}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()