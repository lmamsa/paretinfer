"""MATH-500 majority-vote eval (ParetoInfer v2 supplementary benchmark).
Answer extraction: last \\boxed{...} (nested-brace aware), normalized string match.
Same protocol as GSM8K v2: chat template, per-problem seeds, load/gen split,
per-sample answers saved, summary JSON."""
import argparse, json, platform, re, time
from collections import Counter
from pathlib import Path
import pandas as pd
from datasets import load_dataset

def extract_boxed(text):
    idx = (text or "").rfind(r"\boxed")
    if idx < 0: return None
    i = text.find("{", idx)
    if i < 0: return None
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{": depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0: return text[i+1:j]
        j += 1
    return None

def norm(a):
    if a is None: return None
    a = a.strip().replace("\\left","").replace("\\right","").replace("\\!","")
    a = a.replace("\\dfrac","\\frac").replace("$","").replace("\\%","%")
    a = re.sub(r"\s+","",a).rstrip(".")
    try:
        f=float(a.replace(",","")); return str(int(f)) if f==int(f) else str(f)
    except ValueError:
        return a

def majority(answers):
    ans=[a for a in answers if a is not None]
    if not ans: return None
    counts=Counter(ans); best=max(counts.values())
    for a in ans:
        if counts[a]==best: return a

PROMPT=("Solve the following math problem step by step. "
        "Put your final answer in \\boxed{{}}.\n\nProblem: {q}")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",required=True)
    ap.add_argument("--quant",required=True,choices=["fp16","awq","gptq"])
    ap.add_argument("--n-samples",type=int,default=8)
    ap.add_argument("--limit",type=int,default=250)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--temperature",type=float,default=0.7)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.model)
    ds=load_dataset("HuggingFaceH4/MATH-500",split="test").select(range(args.limit))
    prompts=[tok.apply_chat_template(
        [{"role":"user","content":PROMPT.format(q=r["problem"])}],
        tokenize=False,add_generation_prompt=True) for r in ds]
    golds=[norm(r["answer"]) for r in ds]
    from vllm import LLM, SamplingParams
    import torch, vllm, transformers
    kw=dict(model=args.model,gpu_memory_utilization=0.85,max_model_len=4096,
            seed=args.seed,dtype="float16")
    if args.quant in ("awq","gptq"): kw["quantization"]=args.quant
    t0=time.time(); llm=LLM(**kw); load_s=time.time()-t0
    params=[SamplingParams(n=args.n_samples,temperature=args.temperature,
            top_p=0.95,max_tokens=1024,seed=args.seed+i) for i in range(len(prompts))]
    t1=time.time(); outs=llm.generate(prompts,params); gen_s=time.time()-t1
    rows=[]; trunc=noans=ctoks=0
    for i,(o,gold) in enumerate(zip(outs,golds)):
        answers=[norm(extract_boxed(c.text)) for c in o.outputs]
        trunc+=sum(c.finish_reason=="length" for c in o.outputs)
        noans+=sum(a is None for a in answers)
        ct=sum(len(c.token_ids) for c in o.outputs); ctoks+=ct
        maj=majority(answers)
        rows.append(dict(question_idx=i,level=ds[i].get("level"),subject=ds[i].get("subject"),
            gold=gold,sample_answers=json.dumps(answers),majority_vote=maj,
            correct=int(maj==gold),n_correct_samples=sum(a==gold for a in answers),
            completion_tokens=ct))
    df=pd.DataFrame(rows); Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.out,index=False)
    def mv(k): return float(pd.Series([int(majority(json.loads(a)[:k])==g)
                                       for a,g in zip(df.sample_answers,df.gold)]).mean())
    s=dict(benchmark="MATH-500",model=args.model,quant=args.quant,engine="vllm",
        strategy=f"majority_vote@{args.n_samples}",hardware="t4",
        n_problems=len(df),n_samples=args.n_samples,seed=args.seed,
        temperature=args.temperature,accuracy=float(df.correct.mean()),
        mv_at_1=mv(1),mv_at_4=mv(4),mv_at_8=mv(8),
        pass_at_n=float((df.n_correct_samples>0).mean()),
        load_s=load_s,gen_s=gen_s,completion_tokens=int(ctoks),
        completion_tok_per_s=ctoks/gen_s if gen_s else None,
        cost_per_1k_gen_usd=gen_s/len(df)*1000*0.35/3600,
        truncated_completions=int(trunc),extraction_failures=int(noans),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        versions=dict(python=platform.python_version(),vllm=vllm.__version__,
                      torch=torch.__version__,transformers=transformers.__version__),
        out_csv=args.out)
    Path(str(Path(args.out).with_suffix(""))+"_summary.json").write_text(json.dumps(s,indent=2))
    print(json.dumps({k:s[k] for k in ["model","quant","accuracy","mv_at_1","pass_at_n","gen_s","extraction_failures"]},indent=2))

if __name__=="__main__": main()
