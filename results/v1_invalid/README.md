# Invalid v1 results — do not quote

`gsm8k_qwen2.5-1.5b_int8_mv8.csv` is **not** an int8 measurement. In v1,
`run_vllm()` ignored `--quant int8`, so the arm silently re-ran fp16 in vLLM;
its 76.0% vs fp16 75.0% (n=200) is sampling noise, not a quantization effect.
Kaggle's vLLM build also rejects `quantization="bitsandbytes"` outright
(verified 25 Dec 2026), so no bitsandbytes arm exists in this repo.

All v1 numbers (raw completion prompt, load time folded into elapsed, no
seed, n=200) are superseded by the v2 rerun in `results/v2/` and the paper
in `paper/`. This file is kept only for provenance.
