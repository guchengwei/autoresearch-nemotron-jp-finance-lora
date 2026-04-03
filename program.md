# AutoResearch Program for JaFIn -> Japanese Financial Benchmark on 1x H100

This file is written for Codex.

## Mission

Improve the benchmark score of `nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese` after LoRA fine-tuning on `Sakaji-Lab/JaFIn`, using a disciplined edit -> train -> evaluate -> keep/discard loop.

The target environment is one H100 80GB GPU. The benchmark is the local patched `japanese-lm-fin-harness` checkout.

## Repo layout

Keep `program.md` at the repository root.

Operational layout:
- root docs and metadata: `program.md`, `README.md`, `README.ja.md`, `.gitignore`, `.env.example`
- implementation code: `scripts/` and `src/autoresearch_nemotron_jp/`
- research bookkeeping: `research/`
- benchmark harness: `japanese-lm-fin-harness/` at root

Execution rule:
- use the commands under `scripts/` and `src/` directly
- do not reintroduce redundant root-level wrappers

## Success criterion

Primary objective: maximize `score_primary` on the fixed benchmark task set.

`score_primary` is the arithmetic mean of:
- `chabsa_f1`
- `cma_basics_acc_norm`
- `cpa_audit_acc_norm`
- `fp2_acc_norm`
- `security_sales_1_acc_norm`

Use the exact same patched benchmark repo, task names, dataset loaders, and W&B benchmark logging contract for every experiment.

Lower-level sanity checks:
- training must complete without crash
- merged checkpoint must save successfully
- benchmark must finish successfully
- no interactive prompts are allowed
- benchmark result JSON and score summary must be logged to W&B

## Trust boundary

Treat these files as fixed and do not modify them during the search loop:
- `scripts/setup_env.sh`
- `scripts/run_train_jafin.sh`
- `scripts/run_fin_benchmark.sh`
- `scripts/run_api_fin_benchmark.sh`
- `src/autoresearch_nemotron_jp/score_benchmark.py`
- `japanese-lm-fin-harness/jlm_fin_eval/tasks/**/*.yaml`
- `japanese-lm-fin-harness/jlm_fin_eval/datasets/chabsa/chabsa.py`
- `japanese-lm-fin-harness/jlm_fin_eval/datasets/cpa/cpa_audit.py`
- any file under `outputs/`
- any baseline JSON, TSV, or logs

The only mutable research file is:
- `src/autoresearch_nemotron_jp/train_jafin_nemotron_lora.py`

Do not read or touch anything in nemotron-finance-demo/ folder.

## Fixed benchmark contract

Always evaluate with this exact task string:

```bash
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1'
```

Always use:
- `--num_fewshot 0`
- `trust_remote_code=True`
- `dtype=bfloat16`
- W&B benchmark logging enabled

Never rely on task auto-discovery for scored comparisons.

## Baseline and comparison policy

There are two baselines:
1. `base_model`: the original pretrained Nemotron checkpoint
2. `current_best`: the best accepted LoRA-derived merged checkpoint so far

Every candidate must be compared against `current_best` using the same benchmark contract.

A candidate is accepted only if:
- `score_primary` improves by at least `0.002` absolute, or
- `score_primary` is within `0.002` of the current best and at least two component tasks improve without a meaningful regression elsewhere

Use `src/autoresearch_nemotron_jp/score_benchmark.py` for the acceptance decision.

## Training launcher

The blessed train entrypoint is:

```bash
bash scripts/run_train_jafin.sh
```

The launcher already encodes the current default recipe:
- `target_preset=official_hf_names`
- `--force_torch_mamba`
- `max_length=1024`
- `lora_r=32`
- `lora_alpha=64`
- `lora_dropout=0.05`
- `gradient_accumulation_steps=16`
- `num_train_epochs=2`
- `learning_rate=3e-5`
- `report_to=wandb`

Pass extra trainer overrides after the script name.

Examples:

```bash
RUN_NAME=jafin_official_full_len1024_r32_lr3e-5_1xh100 bash scripts/run_train_jafin.sh
RUN_NAME=jafin_try_lr2e-5_ep3 bash scripts/run_train_jafin.sh --learning_rate 2e-5 --num_train_epochs 3
```

## Benchmark launcher

Run base:

```bash
RUN_NAME=<RUN_NAME> \
BENCH_MODE=base \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash scripts/run_fin_benchmark.sh
```

Run merged:

```bash
RUN_NAME=<RUN_NAME> \
BENCH_MODE=merged \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash scripts/run_fin_benchmark.sh
```

The benchmark wrapper will:
- run `main.py`
- write `benchmark/base/result.json` or `benchmark/merged/result.json`
- call `src/autoresearch_nemotron_jp/score_benchmark.py`
- write `score_summary.json`
- log benchmark metrics and artifacts to W&B

Default W&B behavior:
- project: `WANDB_PROJECT` or `BENCH_WANDB_PROJECT`
- group: `RUN_NAME`
- run name: `<RUN_NAME>-base` or `<RUN_NAME>-merged`

## API benchmark launcher

Run API-backed benchmark models with:

```bash
RUN_NAME=<RUN_NAME> \
API_PROVIDER=openrouter \
API_MODEL=anthropic/claude-sonnet-4 \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash scripts/run_api_fin_benchmark.sh
```

The API benchmark wrapper will:
- run `api_models.py`
- write `benchmark/api/result.json`
- call `src/autoresearch_nemotron_jp/score_benchmark.py`
- write `score_summary.json`
- log benchmark metrics and artifacts to W&B

Supported providers include:
- `openai`
- `openrouter`
- `anthropic`
- `azure-openai`
- `vertexai`
- `self-hosted-1`
- `self-hosted-chat-1`
- `nvidia-openai`

Official-comparison note:
- the upstream `japanese-lm-fin-harness` leaderboard mixes local HF models and API-backed models in one table
- this repo may run API checks under that same official convention
- the API path still uses the upstream generation-and-match approximation rather than true multiple-choice loglikelihood scoring

## W&B tracking contract

Training and benchmark must both be tracked.

Training:
- `src/autoresearch_nemotron_jp/train_jafin_nemotron_lora.py` logs to W&B via `--report_to wandb`
- use the same `RUN_NAME` for the training run and benchmark group

Benchmark:
- `scripts/run_fin_benchmark.sh` calls `src/autoresearch_nemotron_jp/score_benchmark.py --wandb-log`
- `scripts/run_api_fin_benchmark.sh` calls `src/autoresearch_nemotron_jp/score_benchmark.py --wandb-log`
- benchmark runs must log:
  - `benchmark/score_primary`
  - per-task component metric values
  - per-task sample counts
  - comparison delta to baseline, when baseline JSON is available
  - `result.json` artifact
  - `score_summary.json` artifact

## Search loop

For each experiment:

1. Start from a clean git state.
2. Edit only `src/autoresearch_nemotron_jp/train_jafin_nemotron_lora.py`.
3. Choose a new `RUN_NAME`.
4. Run training with `bash scripts/run_train_jafin.sh`.
5. Run base benchmark if it does not already exist for that benchmark contract.
6. Run merged benchmark.
7. Score using the `score_summary.json` written by `scripts/run_fin_benchmark.sh`.
8. Append one row to `research/results.tsv`.
9. Add a short note to `research/notes.md`.
10. If accepted, update `research/current_best_benchmark.json`.
11. If rejected, revert the code change.

## Search space suggestions

Good places to explore in `src/autoresearch_nemotron_jp/train_jafin_nemotron_lora.py`:
- LoRA target coverage or target preset behavior
- LoRA rank, alpha, dropout
- learning rate
- epoch count
- train/val split strategy
- prompt formatting
- loss masking details
- checkpoint selection policy

Avoid changing multiple unrelated things in a single experiment.

## Known benchmark caveats

- CPA audit is currently a patched cleaned subset with 360 examples. Base and tuned must always be compared on the same patched loader.
- CHABSA must remain aligned with the patched 2-class benchmark definition.
- `map_norm` registration warnings are noisy but non-blocking as long as final metrics are present in the JSON.

## Minimum output per experiment

Each completed experiment should produce:
- one training output dir under `outputs/<RUN_NAME>/`
- one merged checkpoint under `outputs/<RUN_NAME>/merged/`
- one base benchmark JSON
- one merged benchmark JSON
- one score summary JSON
- one line in `research/results.tsv`
- one note block in `research/notes.md`
- W&B training run plus W&B benchmark runs
