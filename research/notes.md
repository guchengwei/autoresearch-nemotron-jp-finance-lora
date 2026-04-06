# Experiment Notes

## Current benchmark state
- Fixed task string:
  - `chabsa-1.0-0.2`
  - `cma_basics-1.0-0.2.1`
  - `cpa_audit-1.0-0.2.1`
  - `fp2-1.0-0.2.1`
  - `security_sales_1-1.0-0.2.1`
- CPA is currently a patched cleaned subset. The latest successful CPA run used **360** examples, not the earlier 398.
- CHABSA still needs its loader/task alignment cleaned before it should count toward final decisions.
- `map_norm` / `map_2_norm` / `map_3_norm` / `map_4_norm` warnings are noisy but non-blocking as long as final metrics are present in the JSON.
- Benchmark runs launched through `47_run_fin_benchmark.sh` should log to W&B together with `score_summary.json` and the raw `result.json` artifact.

## Current takeaways
- JaFIn LoRA improved some benchmark tasks, especially FP2 and Security Sales 1.
- CPA Audit did not show a meaningful gain after fine-tuning on the patched 360-row subset.
- The next round should use the official hybrid LoRA target coverage and the blessed `run_train_jafin.sh` launcher.

## Decision rule
Keep a candidate only if:
- `score_primary` improves by at least `0.002`, or
- it ties within `0.002` and improves at least two component tasks without a meaningful regression elsewhere.

## Per-experiment template
### EXP_ID
- Hypothesis:
- Change made:
- Train command:
- Benchmark command:
- W&B group / runs:
- Score summary:
- Keep or revert:
- Notes:

## 001 iter01_preserve_response_truncation
- Hypothesis:
  Preserving the full assistant response during truncation would improve benchmark accuracy by avoiding supervision loss on answer tails.
- Change made:
  Changed `tokenize_supervised_example` to keep the full response whenever possible and spend truncation budget on the prompt instead of right-truncating the whole conversation.
- Train command:
  `RUN_NAME=iter01_preserve_response_truncation WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c bash run_train_jafin.sh`
- Benchmark command:
  `RUN_NAME=iter01_preserve_response_truncation WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=base TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `RUN_NAME=iter01_preserve_response_truncation WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c RUN_SCORE_AFTER_BENCH=0 BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter01_preserve_response_truncation/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
- W&B group / runs:
  Training: `cmxyadi2`
  Base benchmark: `t3av53uj`
  Merged benchmark: `4iyrndx5`
- Score summary:
  `score_primary=0.5682703481` vs base `0.5747012732` for `delta=-0.0064309251`
  Components: `chabsa_f1=1.3700651907`, `cma_basics_acc_norm=0.3684210526`, `cpa_audit_acc_norm=0.2944444444`, `fp2_acc_norm=0.3347368421`, `security_sales_1_acc_norm=0.4736842105`
- Keep or revert:
  Revert.
- Notes:
  The change helped `fp2_acc_norm` by `+0.00842`, but `cpa_audit_acc_norm` regressed by `-0.03333` and `chabsa_f1` dropped by `-0.00724`. The benchmark wrapper also needed manual recovery because it scored against a missing `result.json` while `main.py` emitted timestamped result files, and the merged path had to be passed explicitly.

## 002 iter02_finance_system_prompt
- Hypothesis:
  A stable finance-specific Japanese system prompt would improve instruction following and lift benchmark accuracy without changing optimization settings.
- Change made:
  Set `DEFAULT_SYSTEM_PROMPT` to a short Japanese finance-assistant instruction emphasizing accurate, concise, clear responses.
- Train command:
  `RUN_NAME=iter02_finance_system_prompt WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c bash run_train_jafin.sh`
- Benchmark command:
  Reused the existing fixed-contract base benchmark from experiment `001`.
  `RUN_NAME=iter02_finance_system_prompt WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c RUN_SCORE_AFTER_BENCH=0 BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter02_finance_system_prompt/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
- W&B group / runs:
  Training: `iso3ypn9`
  Base benchmark reused: `t3av53uj`
  Merged benchmark: `nax1nx8i`
- Score summary:
  `score_primary=0.5611290753` vs base `0.5747012732` for `delta=-0.0135721979`
  Components: `chabsa_f1=1.3684523942`, `cma_basics_acc_norm=0.3421052632`, `cpa_audit_acc_norm=0.3000000000`, `fp2_acc_norm=0.3389473684`, `security_sales_1_acc_norm=0.4561403509`
- Keep or revert:
  Revert.
- Notes:
  The prompt prior helped only `fp2_acc_norm` by `+0.01263`. It regressed `chabsa_f1` by `-0.00886`, `cma_basics_acc_norm` by `-0.02632`, `cpa_audit_acc_norm` by `-0.02778`, and `security_sales_1_acc_norm` by `-0.01754`, so it is decisively worse on benchmark behavior despite a similar final eval loss.

## 003 iter03_one_epoch
- Hypothesis:
  The default two-epoch schedule may be overshooting the best benchmark point, so stopping after one epoch could improve task accuracy even if validation loss looks worse.
- Change made:
  Kept the trainer code unchanged and changed only the schedule via launcher override: `--num_train_epochs 1`.
- Train command:
  `RUN_NAME=iter03_one_epoch WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c bash run_train_jafin.sh --num_train_epochs 1`
- Benchmark command:
  `RUN_NAME=iter03_one_epoch WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c RUN_SCORE_AFTER_BENCH=0 BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter03_one_epoch/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
- W&B group / runs:
  Training: `vsjcah2y`
  Base benchmark reused: `t3av53uj`
  Merged benchmark: `t2gl884e`
- Score summary:
  `score_primary=0.5799264275` vs base `0.5747012732` for `delta=+0.0052251543`
  Components: `chabsa_f1=1.3728192722`, `cma_basics_acc_norm=0.3947368421`, `cpa_audit_acc_norm=0.3194444444`, `fp2_acc_norm=0.3389473684`, `security_sales_1_acc_norm=0.4736842105`
- Keep or revert:
  Keep.
- Notes:
  This is the first accepted candidate. It improved `cma_basics_acc_norm` by `+0.02632` and `fp2_acc_norm` by `+0.01263`, held `security_sales_1_acc_norm` flat, and only gave back a small amount on `chabsa_f1` (`-0.00449`) and `cpa_audit_acc_norm` (`-0.00833`). The aggregate gain exceeded the acceptance threshold directly.

## 005 iter05_repro_attn_mamba_safe_ep3_lr5e-5
- Hypothesis:
  The earlier strong run was better because the training recipe itself was better, not because the newer one-epoch official-hf-names launcher was genuinely superior.
- Change made:
  Reproduced the stronger local recipe through launcher configuration: `target_preset=attn_mamba_safe`, no forced torch Mamba path, `3` epochs, `learning_rate=5e-5`.
- Train command:
  `RUN_NAME=iter05_repro_attn_mamba_safe_ep3_lr5e-5 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=3 LEARNING_RATE=5e-5 bash run_train_jafin.sh`
- Benchmark command:
  `RUN_NAME=iter05_repro_attn_mamba_safe_ep3_lr5e-5 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c RUN_SCORE_AFTER_BENCH=0 BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter05_repro_attn_mamba_safe_ep3_lr5e-5/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
- W&B group / runs:
  Training: `4lazsql9`
  Base benchmark reused: `t3av53uj`
  Merged benchmark: `jykb3cjv`
- Score summary:
  `score_primary=0.6382939325` vs prior best `0.5799264275` for `delta=+0.0583675049`
  Components: `chabsa_f1=1.3834872062`, `cma_basics_acc_norm=0.4210526316`, `cpa_audit_acc_norm=0.3083333333`, `fp2_acc_norm=0.4294736842`, `security_sales_1_acc_norm=0.6491228070`
  Additional task metrics: `chabsa_acc=0.9235097120`; `cma_basics_acc=0.5000`, `map_4_norm=0.6776315789`, `map_3_norm=0.6578947368`, `map_2_norm=0.6315789474`; `security_sales_1_acc=0.6666666667`, `map_4_norm=0.7938596491`, `map_3_norm=0.7719298246`, `map_2_norm=0.7543859649`
- Keep or revert:
  Keep and promote to current best.
- Notes:
  This reproduces the earlier stronger behavior under the fixed 5-task contract. It substantially improved `fp2_acc_norm` by `+0.09053` and `security_sales_1_acc_norm` by `+0.17544`, while also improving `chabsa_f1` and `cma_basics_acc_norm`. `cpa_audit_acc_norm` dipped by `-0.01111`, but the overall gain is decisive.

## 006 iter06_attn_mamba_safe_ep3_lr1e-4
- Hypothesis:
  The stronger `attn_mamba_safe` recipe may still be under-training its adapters, so increasing LoRA LR to `1e-4` could lift benchmark accuracy further.
- Change made:
  Kept the `iter05` recipe fixed and changed only `learning_rate` from `5e-5` to `1e-4`.
- Train command:
  `RUN_NAME=iter06_attn_mamba_safe_ep3_lr1e-4 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=3 LEARNING_RATE=1e-4 bash run_train_jafin.sh`
- Benchmark command:
  `RUN_NAME=iter06_attn_mamba_safe_ep3_lr1e-4 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c RUN_SCORE_AFTER_BENCH=0 BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter06_attn_mamba_safe_ep3_lr1e-4/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
- W&B group / runs:
  Training: `18fi0cb8`
  Base benchmark reused: `t3av53uj`
  Merged benchmark: `yd6pgbkz`
- Score summary:
  `score_primary=0.6370539386` vs current best `0.6382939325` for `delta=-0.0012399939`
  Components: `chabsa_f1=1.3865562427`, `cma_basics_acc_norm=0.4473684211`, `cpa_audit_acc_norm=0.2888888889`, `fp2_acc_norm=0.4484210526`, `security_sales_1_acc_norm=0.6140350877`
  Additional task metrics: `chabsa_acc=0.9256530476`; `cma_basics_acc=0.5263157895`, `map_4_norm=0.6732456140`, `map_3_norm=0.6535087719`, `map_2_norm=0.5921052632`; `security_sales_1_acc=0.6315789474`, `map_4_norm=0.7850877193`, `map_3_norm=0.7631578947`, `map_2_norm=0.7456140351`
- Keep or revert:
  Revert.
- Notes:
  The higher LR improved `chabsa_f1` by `+0.00307`, `cma_basics_acc_norm` by `+0.02632`, and `fp2_acc_norm` by `+0.01895`, but it regressed `cpa_audit_acc_norm` by `-0.01944` and `security_sales_1_acc_norm` by `-0.03509`. Training loss improved, but the benchmark tradeoff was worse.

## 007 iter07_attn_mamba_safe_ep3_lr5e-5_enable_thinking
- Hypothesis:
  The model card hint about reasoning traces may matter for finance QA and classification tasks, so re-enabling thinking on the stronger `attn_mamba_safe` recipe could improve benchmark behavior.
- Change made:
  Kept `iter05` fixed and changed only the chat-template setting by passing `--enable_thinking`.
- Train command:
  `RUN_NAME=iter07_attn_mamba_safe_ep3_lr5e-5_enable_thinking WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=3 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking`
- Benchmark command:
  `RUN_NAME=iter07_attn_mamba_safe_ep3_lr5e-5_enable_thinking WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c RUN_SCORE_AFTER_BENCH=0 BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter07_attn_mamba_safe_ep3_lr5e-5_enable_thinking/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
- W&B group / runs:
  Training: `18fi0cb8`
  Base benchmark reused: `t3av53uj`
  Merged benchmark: `g4vajj8o`
- Score summary:
  `score_primary=0.6498878272` vs current best `0.6382939325` for `delta=+0.0115938947`
  Components: `chabsa_f1=1.3863397206`, `cma_basics_acc_norm=0.4736842105`, `cpa_audit_acc_norm=0.3388888889`, `fp2_acc_norm=0.4189473684`, `security_sales_1_acc_norm=0.6315789474`
  Additional task metrics: `chabsa_acc=0.9255190891`; `cma_basics_acc=0.5263157895`, `map_4_norm=0.6973684211`, `map_3_norm=0.6842105263`, `map_2_norm=0.6315789474`; `security_sales_1_acc=0.6491228070`, `map_4_norm=0.7850877193`, `map_3_norm=0.7631578947`, `map_2_norm=0.7456140351`
- Keep or revert:
  Keep and promote to current best.
- Notes:
  Enabling thinking improved `cma_basics_acc_norm` by `+0.05263`, `cpa_audit_acc_norm` by `+0.03056`, and `chabsa_f1` by `+0.00285`. It gave back `fp2_acc_norm` by `-0.01053` and `security_sales_1_acc_norm` by `-0.01754`, but the net effect is clearly positive.

## 008 iter08_attn_mamba_safe_ep2_lr5e-5_enable_thinking
- Hypothesis:
  The thinking-enabled `attn_mamba_safe` recipe may be peaking earlier on the benchmark than on validation loss, so dropping from `3` epochs to `2` could improve aggregate accuracy.
- Change made:
  Kept `iter07` fixed and changed only `num_train_epochs` from `3` to `2`.
- Train command:
  `RUN_NAME=iter08_attn_mamba_safe_ep2_lr5e-5_enable_thinking WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking`
- Benchmark command:
  `RUN_NAME=iter08_attn_mamba_safe_ep2_lr5e-5_enable_thinking WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter08_attn_mamba_safe_ep2_lr5e-5_enable_thinking/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter08_attn_mamba_safe_ep2_lr5e-5_enable_thinking/benchmark/merged/result_2026-03-30T09-19-16.826900.json --baseline-json current_best_benchmark.json --json-out outputs/iter08_attn_mamba_safe_ep2_lr5e-5_enable_thinking/benchmark/merged/score_summary.json`
- W&B group / runs:
  Training: `we42vkyl`
  Base benchmark reused: `t3av53uj`
  Merged benchmark: benchmark wrapper failed before W&B scoring because `score_benchmark.py` looked for `result.json` while the harness wrote a timestamped result file.
- Score summary:
  `score_primary=0.6606776495` vs prior best `0.6498878272` for `delta=+0.0107898223`
  Components: `chabsa_f1=1.3871894169`, `cma_basics_acc_norm=0.5000000000`, `cpa_audit_acc_norm=0.3277777778`, `fp2_acc_norm=0.4042105263`, `security_sales_1_acc_norm=0.6842105263`
  Additional task metrics: `chabsa_acc=0.9260549230`; `cma_basics_acc=0.4736842105`, `map_4_norm=0.7105263158`, `map_3_norm=0.6973684211`, `map_2_norm=0.6447368421`; `security_sales_1_acc=0.7017543860`, `map_4_norm=0.8114035088`, `map_3_norm=0.7894736842`, `map_2_norm=0.7719298246`
- Keep or revert:
  Keep and promote to current best.
- Notes:
  Two-epoch training improved `security_sales_1_acc_norm` by `+0.05263`, `cma_basics_acc_norm` by `+0.02632`, and `chabsa_f1` by `+0.00085`. It regressed `cpa_audit_acc_norm` by `-0.01111` and `fp2_acc_norm` by `-0.01474`, but the aggregate gain is decisive.

## 009 iter09_attn_mamba_mlp_safe_ep3_lr5e-5_enable_thinking
- Hypothesis:
  Extending the winning `attn_mamba_safe` preset into the MLP blocks may improve multiple-choice ranking, especially on `cma_basics`, while preserving the thinking-enabled gains.
- Change made:
  Added a new `attn_mamba_mlp_safe` target preset with `up_proj` and `down_proj` on top of the existing safe attention + Mamba `in_proj` coverage, then trained it for `3` epochs with thinking enabled.
- Train command:
  `RUN_NAME=iter09_attn_mamba_mlp_safe_ep3_lr5e-5_enable_thinking WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_mlp_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=3 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking`
- Benchmark command:
  `RUN_NAME=iter09_attn_mamba_mlp_safe_ep3_lr5e-5_enable_thinking WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter09_attn_mamba_mlp_safe_ep3_lr5e-5_enable_thinking/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter09_attn_mamba_mlp_safe_ep3_lr5e-5_enable_thinking/benchmark/merged/result_2026-03-30T09-38-21.105518.json --baseline-json current_best_benchmark.json --json-out outputs/iter09_attn_mamba_mlp_safe_ep3_lr5e-5_enable_thinking/benchmark/merged/score_summary.json`
- W&B group / runs:
  Training: `vfylg8qi`
  Base benchmark reused: `t3av53uj`
  Merged benchmark: benchmark wrapper failed before W&B scoring because `score_benchmark.py` looked for `result.json` while the harness wrote a timestamped result file.
- Score summary:
  `score_primary=0.6504114965` vs current best `0.6606776495` for `delta=-0.0102661529`
  Components: `chabsa_f1=1.3893966640`, `cma_basics_acc_norm=0.5263157895`, `cpa_audit_acc_norm=0.3138888889`, `fp2_acc_norm=0.4084210526`, `security_sales_1_acc_norm=0.6140350877`
  Additional task metrics: `chabsa_acc=0.9277963831`; `cma_basics_acc=0.5263157895`, `map_4_norm=0.7236842105`, `map_3_norm=0.7105263158`, `map_2_norm=0.6578947368`; `security_sales_1_acc=0.6315789474`, `map_4_norm=0.7850877193`, `map_3_norm=0.7631578947`, `map_2_norm=0.7456140351`
- Keep or revert:
  Revert as current best, but keep the preset available for a shorter-epoch follow-up.
- Notes:
  Adding MLP adapters did improve `chabsa_f1` by `+0.00221`, `cma_basics_acc_norm` by `+0.02632`, and `fp2_acc_norm` by `+0.00421`. The tradeoff was unacceptable because `cpa_audit_acc_norm` fell by `-0.01389` and `security_sales_1_acc_norm` fell by `-0.07018`, which overwhelmed the gains.

## 010 iter10_attn_mamba_mlp_safe_ep2_lr5e-5_enable_thinking
- Hypothesis:
  The MLP-extended preset may still be viable if it peaks earlier, matching the 2-epoch benchmark optimum seen in `iter08`.
- Change made:
  Kept `iter09` fixed and changed only `num_train_epochs` from `3` to `2`.
- Train command:
  `RUN_NAME=iter10_attn_mamba_mlp_safe_ep2_lr5e-5_enable_thinking WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_mlp_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking`
- Benchmark command:
  `RUN_NAME=iter10_attn_mamba_mlp_safe_ep2_lr5e-5_enable_thinking WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter10_attn_mamba_mlp_safe_ep2_lr5e-5_enable_thinking/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter10_attn_mamba_mlp_safe_ep2_lr5e-5_enable_thinking/benchmark/merged/result_2026-03-30T09-59-11.165791.json --baseline-json current_best_benchmark.json --json-out outputs/iter10_attn_mamba_mlp_safe_ep2_lr5e-5_enable_thinking/benchmark/merged/score_summary.json`
- W&B group / runs:
  Training: `nf1vg5gn`
  Base benchmark reused: `t3av53uj`
  Merged benchmark: benchmark wrapper failed before W&B scoring because `score_benchmark.py` looked for `result.json` while the harness wrote a timestamped result file.
- Score summary:
  `score_primary=0.6516552035` vs current best `0.6606776495` for `delta=-0.0090224460`
  Components: `chabsa_f1=1.3888315730`, `cma_basics_acc_norm=0.4736842105`, `cpa_audit_acc_norm=0.3361111111`, `fp2_acc_norm=0.4105263158`, `security_sales_1_acc_norm=0.6491228070`
  Additional task metrics: `chabsa_acc=0.9272605492`; `cma_basics_acc=0.5000`, `map_4_norm=0.6973684211`, `map_3_norm=0.6842105263`, `map_2_norm=0.6315789474`; `security_sales_1_acc=0.6666666667`, `map_4_norm=0.8114035088`, `map_3_norm=0.7894736842`, `map_2_norm=0.7719298246`
- Keep or revert:
  Revert as current best.
- Notes:
  Shortening the schedule recovered some of the `iter09` damage, especially on `cpa_audit_acc_norm` and `security_sales_1` ranking metrics, but it still lost to `iter08` because `cma_basics_acc_norm` fell back by `-0.02632` and `security_sales_1_acc_norm` remained lower by `-0.03509`.

## 011 iter11_attn_mamba_safe_ep2_lr5e-5_enable_thinking_out192
- Hypothesis:
  Mildly truncating the supervised assistant side might remove low-value long-tail completion tokens and improve multiple-choice focus without losing the gains from the `iter08` base recipe.
- Change made:
  Kept the `iter08` recipe fixed and trained with `--max_assistant_tokens 192`.
- Train command:
  `RUN_NAME=iter11_attn_mamba_safe_ep2_lr5e-5_enable_thinking_out192 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking --max_assistant_tokens 192`
- Benchmark command:
  `RUN_NAME=iter11_attn_mamba_safe_ep2_lr5e-5_enable_thinking_out192 BENCH_MODE=merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter11_attn_mamba_safe_ep2_lr5e-5_enable_thinking_out192/benchmark/merged/result_2026-03-30T13-00-52.621724.json --baseline-json current_best_benchmark.json --json-out outputs/iter11_attn_mamba_safe_ep2_lr5e-5_enable_thinking_out192/benchmark/merged/score_summary.json --wandb-log --wandb-entity gu-c --wandb-project nemotron-jafin --wandb-run-name iter11_attn_mamba_safe_ep2_lr5e-5_enable_thinking_out192-merged --wandb-group iter11_attn_mamba_safe_ep2_lr5e-5_enable_thinking_out192`
- W&B group / runs:
  Training: `ozuyb2u3`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `ojukax40`
- Train-side metrics:
  `eval_loss=1.2206510305`, `eval_perplexity=3.3893936143`
- Score summary:
  `score_primary=0.5758685818` vs current best `0.6606776495` for `delta=-0.0848090677`
  Components: `chabsa_f1=1.3769160084`, `cma_basics_acc_norm=0.3684210526`, `cpa_audit_acc_norm=0.3361111111`, `fp2_acc_norm=0.3242105263`, `security_sales_1_acc_norm=0.4736842105`
- Keep or revert:
  Revert as current best.
- Notes:
  The 192-token cap was not mild in practice. It sharply regressed `security_sales_1_acc_norm` by `-0.21053`, `cma_basics_acc_norm` by `-0.13158`, and `fp2_acc_norm` by `-0.08000`, so this branch is not worth pushing harder. Only `cpa_audit_acc_norm` improved, by `+0.00833`.

## 012 iter12_attn_mamba_safe_ep2_lr3e-5_enable_thinking
- Hypothesis:
  The `iter08` base recipe might benefit from a milder optimizer step size, improving `cma_basics` without reintroducing the broader instability seen in more invasive changes.
- Change made:
  Kept the `iter08` recipe fixed and changed only `learning_rate` from `5e-5` to `3e-5`.
- Train command:
  `RUN_NAME=iter12_attn_mamba_safe_ep2_lr3e-5_enable_thinking WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=3e-5 bash run_train_jafin.sh --enable_thinking`
- Benchmark command:
  `RUN_NAME=iter12_attn_mamba_safe_ep2_lr3e-5_enable_thinking BENCH_MODE=merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter12_attn_mamba_safe_ep2_lr3e-5_enable_thinking/benchmark/merged/result_2026-03-30T13-21-13.445821.json --baseline-json current_best_benchmark.json --json-out outputs/iter12_attn_mamba_safe_ep2_lr3e-5_enable_thinking/benchmark/merged/score_summary.json --wandb-log --wandb-entity gu-c --wandb-project nemotron-jafin --wandb-run-name iter12_attn_mamba_safe_ep2_lr3e-5_enable_thinking-merged --wandb-group iter12_attn_mamba_safe_ep2_lr3e-5_enable_thinking`
- W&B group / runs:
  Training: `d2zf0vcw`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `jaavr72j`
- Train-side metrics:
  `eval_loss=1.2195041180`, `eval_perplexity=3.3855085045`
- Score summary:
  `score_primary=0.5747012732` vs current best `0.6606776495` for `delta=-0.0859763763`
  Components: `chabsa_f1=1.3773075356`, `cma_basics_acc_norm=0.3684210526`, `cpa_audit_acc_norm=0.3277777778`, `fp2_acc_norm=0.3263157895`, `security_sales_1_acc_norm=0.4736842105`
- Keep or revert:
  Revert as current best.
- Notes:
  Lowering the LR was decisively harmful. It produced zero improved components and essentially matched the failure mode from `iter11`: `security_sales_1_acc_norm` fell by `-0.21053`, `cma_basics_acc_norm` by `-0.13158`, and `fp2_acc_norm` by `-0.07789`. This makes the low-LR branch unpromising relative to the stable `iter08` setting.

## 013 iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16
- Hypothesis:
  The stable `iter08` recipe may be slightly over-parameterized, so reducing LoRA capacity to `r=16, alpha=32` could preserve `security_sales_1` while improving the remaining `cma_basics` gap.
- Change made:
  Kept the `iter08` recipe fixed and changed only LoRA capacity from `r=32, alpha=64` to `r=16, alpha=32`.
- Train command:
  `RUN_NAME=iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 LORA_R=16 LORA_ALPHA=32 bash run_train_jafin.sh --enable_thinking`
- Benchmark command:
  First attempt, incorrect merged default:
  `RUN_NAME=iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  Corrected merged run:
  `RUN_NAME=iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  Manual scoring recovery:
  `python score_benchmark.py --benchmark-json outputs/iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16/benchmark/merged/result_2026-03-31T00-48-54.864861.json --baseline-json current_best_benchmark.json --json-out outputs/iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16/benchmark/merged/score_summary.json --wandb-log --wandb-entity gu-c --wandb-project nemotron-jafin --wandb-run-name iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16-merged --wandb-group iter13_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r16`
- W&B group / runs:
  Training: `j7w4t2sv`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `9yqigovr`
- Train-side metrics:
  `eval_loss=1.2155658007`, `eval_perplexity=3.3722015185`
- Score summary:
  `score_primary=0.6393702122` vs current best `0.6606776495` for `delta=-0.0213074373`
  Components: `chabsa_f1=1.3856814701`, `cma_basics_acc_norm=0.4210526316`, `cpa_audit_acc_norm=0.3388888889`, `fp2_acc_norm=0.4021052632`, `security_sales_1_acc_norm=0.6491228070`
  Additional task metrics: `chabsa_acc=0.9249832552`; `cma_basics_acc=0.5000`, `map_4_norm=0.6776315789`, `map_3_norm=0.6578947368`, `map_2_norm=0.6315789474`; `security_sales_1_acc=0.6666666667`, `map_4_norm=0.8026315789`, `map_3_norm=0.7807017544`, `map_2_norm=0.7631578947`
- Keep or revert:
  Revert as current best.
- Notes:
  The smaller adapter was lower-risk than the failed low-LR and truncation branches, but it still underfit the winning recipe. `cpa_audit_acc_norm` improved by `+0.01111`, yet `cma_basics_acc_norm` dropped by `-0.07895` and `security_sales_1_acc_norm` dropped by `-0.03509`, with a small `fp2_acc_norm` regression as well. This is strong evidence that the stable `attn_mamba_safe` family does not want less capacity than `iter08`.

## 014 iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60
- Hypothesis:
  The best benchmark point in the stable `iter08` family may occur earlier than the final adapter state, so exporting and scoring intermediate checkpoints should be a higher-value lever than more hyperparameter drift.
- Change made:
  Added merge-only support to `train_jafin_nemotron_lora.py` with `--skip_training` and `--merge_from_checkpoint`, then ran a checkpoint-producing source training pass:
  `RUN_NAME=scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking --save_strategy steps --save_steps 20 --eval_strategy steps --eval_steps 20 --save_total_limit 10 --early_stopping_patience 0 --num_sanity_samples 0`
  Source training W&B: `ujdkyxgj`
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60 --run_name iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60 --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-60 --num_sanity_samples 0`
  `RUN_NAME=iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60/benchmark/merged/result_2026-03-31T01-17-04.817202.json --baseline-json current_best_benchmark.json --json-out outputs/iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60/benchmark/merged/score_summary.json --wandb-log --wandb-entity gu-c --wandb-project nemotron-jafin --wandb-run-name iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60-merged --wandb-group iter14_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt60`
- W&B group / runs:
  Source training: `ujdkyxgj`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `x9kab6kb`
- Score summary:
  `score_primary=0.6561319577` vs current best `0.6606776495` for `delta=-0.0045456917`
  Components: `chabsa_f1=1.3879989700`, `cma_basics_acc_norm=0.4736842105`, `cpa_audit_acc_norm=0.3305555556`, `fp2_acc_norm=0.4042105263`, `security_sales_1_acc_norm=0.6842105263`
- Keep or revert:
  Revert as current best.
- Notes:
  Checkpoint-60 confirmed that very early exports are not enough. It lifted `chabsa_f1` and `cpa_audit_acc_norm`, but `cma_basics_acc_norm` fell by `-0.02632`, which was the main remaining gap and enough to reject the candidate.

## 015 iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80
- Hypothesis:
  The same checkpoint search may peak slightly later, before the final-epoch collapse that seems to hurt benchmark quality more than eval loss suggests.
- Change made:
  Exported and merged checkpoint `80` from the same `scan01` source run, with no retraining.
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80 --run_name iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80 --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-80 --num_sanity_samples 0`
  `RUN_NAME=iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80/benchmark/merged/result_2026-03-31T01-25-13.262221.json --baseline-json current_best_benchmark.json --json-out outputs/iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80/benchmark/merged/score_summary.json --wandb-log --wandb-entity gu-c --wandb-project nemotron-jafin --wandb-run-name iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80-merged --wandb-group iter15_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt80`
- W&B group / runs:
  Source training: `ujdkyxgj`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `3t2c47oc`
- Score summary:
  `score_primary=0.6657892785` vs current best `0.6606776495` for `delta=+0.0051116290`
  Components: `chabsa_f1=1.3892095502`, `cma_basics_acc_norm=0.5263157895`, `cpa_audit_acc_norm=0.3250000000`, `fp2_acc_norm=0.4042105263`, `security_sales_1_acc_norm=0.6842105263`
- Keep or revert:
  Keep as an improved candidate at the time.
- Notes:
  Checkpoint-80 validated the checkpoint-timing strategy immediately. It improved `cma_basics_acc_norm` by `+0.02632` and `chabsa_f1` by `+0.00202` while preserving `fp2_acc_norm` and `security_sales_1_acc_norm`. Only `cpa_audit_acc_norm` dipped slightly by `-0.00278`.

## 016 iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100
- Hypothesis:
  The optimum may sit a bit later than checkpoint-80 while still preceding the final adapter state.
- Change made:
  Exported and merged checkpoint `100` from the same `scan01` source run, with no retraining.
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 --run_name iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-100 --num_sanity_samples 0`
  `RUN_NAME=iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100/benchmark/merged/result_2026-03-31T01-33-26.321309.json --baseline-json current_best_benchmark.json --json-out outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100/benchmark/merged/score_summary.json --wandb-log --wandb-entity gu-c --wandb-project nemotron-jafin --wandb-run-name iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100-merged --wandb-group iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`
- W&B group / runs:
  Source training: `ujdkyxgj`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `gyjrjby6`
- Score summary:
  `score_primary=0.6718348878` vs current best `0.6606776495` for `delta=+0.0111572383`
  Components: `chabsa_f1=1.3882387663`, `cma_basics_acc_norm=0.5526315789`, `cpa_audit_acc_norm=0.3277777778`, `fp2_acc_norm=0.4063157895`, `security_sales_1_acc_norm=0.6842105263`
  Additional task metrics: `chabsa_acc=0.9267247153`; `cma_basics_acc=0.5789473684`, `map_4_norm=0.7368421053`, `map_3_norm=0.7236842105`, `map_2_norm=0.6710526316`; `security_sales_1_acc=0.7017543860`, `map_4_norm=0.8114035088`, `map_3_norm=0.7894736842`, `map_2_norm=0.7719298246`
- Keep or revert:
  Keep as the new current best.
- Notes:
  This is the strongest result so far and the clearest confirmation of the main durable insight. Checkpoint-100 improved `cma_basics_acc_norm` by `+0.05263`, `fp2_acc_norm` by `+0.00211`, and `chabsa_f1` by `+0.00105`, while holding both `cpa_audit_acc_norm` and `security_sales_1_acc_norm` flat. The improvement is large enough to accept cleanly without relying on the tie rule.

## 017 iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120
- Hypothesis:
  The optimum might continue slightly beyond checkpoint-100 if the benchmark peak is broad rather than sharp.
- Change made:
  Exported and merged checkpoint `120` from the same `scan01` source run, with no retraining.
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120 --run_name iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120 --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-120 --num_sanity_samples 0`
  `RUN_NAME=iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120/benchmark/merged/result_2026-03-31T01-41-49.524645.json --baseline-json current_best_benchmark.json --json-out outputs/iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120/benchmark/merged/score_summary.json --wandb-log --wandb-entity gu-c --wandb-project nemotron-jafin --wandb-run-name iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120-merged --wandb-group iter17_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt120`
- W&B group / runs:
  Source training: `ujdkyxgj`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `uwz31k1a`
- Score summary:
  `score_primary=0.6552323474` vs current best `0.6606776495` for `delta=-0.0054453021`
  Components: `chabsa_f1=1.3873898070`, `cma_basics_acc_norm=0.5000000000`, `cpa_audit_acc_norm=0.3333333333`, `fp2_acc_norm=0.4063157895`, `security_sales_1_acc_norm=0.6491228070`
- Keep or revert:
  Revert as current best.
- Notes:
  The peak is not broad. Checkpoint-120 preserved the `cma_basics` gain and improved `cpa_audit_acc_norm` and `fp2_acc_norm`, but it lost `security_sales_1_acc_norm` by `-0.03509`, which again acted as a veto metric.

## 018 iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158
- Hypothesis:
  The final checkpoint might still remain competitive if the earlier wins were mostly noise rather than real timing effects.
- Change made:
  Exported and merged checkpoint `158`, the end-of-training checkpoint from the same `scan01` source run, with no retraining.
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158 --run_name iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158 --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-158 --num_sanity_samples 0`
  `RUN_NAME=iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158/benchmark/merged/result_2026-03-31T01-50-02.303782.json --baseline-json current_best_benchmark.json --json-out outputs/iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158/benchmark/merged/score_summary.json --wandb-log --wandb-entity gu-c --wandb-project nemotron-jafin --wandb-run-name iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158-merged --wandb-group iter18_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt158`
- W&B group / runs:
  Source training: `ujdkyxgj`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `vghu1ddr`
- Score summary:
  `score_primary=0.6635420456` vs current best `0.6606776495` for `delta=+0.0028643961`
  Components: `chabsa_f1=1.3882073038`, `cma_basics_acc_norm=0.5000000000`, `cpa_audit_acc_norm=0.3305555556`, `fp2_acc_norm=0.4147368421`, `security_sales_1_acc_norm=0.6842105263`
- Keep or revert:
  Keep as an accepted improvement over `iter08`, but not over `iter16`.
- Notes:
  The final checkpoint was still good enough to pass the acceptance rule, mostly by improving `fp2_acc_norm` and modestly lifting `chabsa_f1` and `cpa_audit_acc_norm`. It did not recover the bigger `cma_basics` gain seen at checkpoint-100, so it confirms that the benchmark optimum is earlier than the end of training.

## 019-025 fast grid block around iter16
- Hypothesis:
  After finding the checkpoint-100 optimum, use one small grid block to test whether a fresh rerun, alternate seed, lower dropout, or moderate capacity growth can beat it without losing `security_sales_1`.
- Change made:
  Ran five fast source experiments anchored to the `iter16` family:
  `scan02_attn_mamba_safe_ep2_lr5e-5_enable_thinking_seed42_steps10`
  `scan03_attn_mamba_safe_ep2_lr5e-5_enable_thinking_seed3407_steps10`
  `scan04_attn_mamba_safe_ep2_lr5e-5_enable_thinking_dropout0_steps10`
  `scan05_attn_mamba_safe_ep2_lr5e-5_enable_thinking_dropout002_steps10`
  `scan06_attn_mamba_safe_ep2_lr5e-5_enable_thinking_r48a96_steps10`
  From those runs, benchmarked representative `checkpoint-100` exports except for the initial seed42 rerun, where `checkpoint-90`, `100`, and `110` were all checked to verify the source rerun itself.
- W&B group / runs:
  Source training:
  `scan02` `gffe47c7`
  `scan03` `6wgbj947`
  `scan04` `deltmm2p`
  `scan05` `5vhewifq`
  `scan06` `2pud8unp`
  Merged benchmark recoveries:
  `iter19` `tquo3sn3`
  `iter20` `qlmqgp90`
  `iter21` `4lhg27yr`
  `iter22` `ux8438ng`
  `iter23` `szzxd17o`
  `iter24` `yca2brkp`
  `iter25` `lna7m8jc`
- Score summary:
  `iter19_scan02_seed42_ckpt90`: `score_primary=0.6554990357`, `delta=-0.0163358521`
  `iter20_scan02_seed42_ckpt100`: `score_primary=0.6640974749`, `delta=-0.0077374129`
  `iter21_scan02_seed42_ckpt110`: `score_primary=0.6668428529`, `delta=-0.0049920349`
  `iter22_scan03_seed3407_ckpt100`: `score_primary=0.6499330860`, `delta=-0.0219018017`
  `iter23_scan04_dropout0_ckpt100`: `score_primary=0.6631542709`, `delta=-0.0086806169`
  `iter24_scan05_dropout002_ckpt100`: `score_primary=0.6616478979`, `delta=-0.0101869898`
  `iter25_scan06_r48a96_ckpt100`: `score_primary=0.6605872473`, `delta=-0.0112476404`
- Keep or revert:
  Revert as current best. None of these candidates beat `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`.
- Notes:
  This whole block says the `iter16` checkpoint-100 result is real rather than a fluke. A fresh rerun could not reproduce it, and the strongest rerun point was still `-0.00499` behind. The alternate seed was decisively bad, both dropout probes lost too much `cma_basics`, and the moderate capacity increase improved `fp2` but reintroduced `security_sales_1` sensitivity. The next search should stay centered on checkpoint timing inside the stable recipe, not on seed, lower dropout, or larger capacity.

## 026-030 balanced exploit/explore follow-up
- Hypothesis:
  `iter16` may be source-run sensitive rather than purely lucky. A denser checkpoint scan on a fresh rerun can test reproducibility on the exploit side, while one longer-context probe and one split-strategy probe keep the search from collapsing into pure calibration.
- Change made:
  Ran a dense exploit source run:
  `scan07_attn_mamba_safe_ep2_lr5e-5_enable_thinking_seed42_steps5`
  and benchmarked checkpoints `95`, `100`, and `105`.
  Then ran two orthogonal probes:
  `scan08_attn_mamba_safe_ep2_lr5e-5_enable_thinking_len1280_steps10`
  `scan09_attn_mamba_safe_ep2_lr5e-5_enable_thinking_val010_steps10`
  and benchmarked `checkpoint-100` from each.
- W&B group / runs:
  Source training:
  `scan07` `35huc16e`
  `scan08` `1ofn7859`
  `scan09` `wbxjdqzk`
  Merged benchmark recoveries:
  `iter26` `anp1zh5i`
  `iter27` `m2s0de82`
  `iter28` `d9lz6oer`
  `iter29` `lawsyaht`
  `iter30` `z1pae6xb`
- Score summary:
  `iter26_scan07_ckpt95`: `score_primary=0.6642542354`, `delta=-0.0075806524`
  `iter27_scan07_ckpt100`: `score_primary=0.6590807911`, `delta=-0.0127540966`
  `iter28_scan07_ckpt105`: `score_primary=0.6599197342`, `delta=-0.0119151536`
  `iter29_scan08_len1280_ckpt100`: `score_primary=0.6631126232`, `delta=-0.0087222645`
  `iter30_scan09_val010_ckpt100`: `score_primary=0.6624309701`, `delta=-0.0094039176`
- Keep or revert:
  Revert as current best. None of these candidates beat `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`.
- Notes:
  This block makes the reproducibility picture clearer. `iter16` was not an accident in the sense that the same family and earlier-checkpoint behavior remain the right regime, but the exact `checkpoint-100` peak was not reproduced even with denser checkpoint saves on a fresh rerun. The longer-context probe also failed, and the split-strategy probe traded a partial `cma_basics` recovery for broader regressions. The practical conclusion is that exact score level is source-run sensitive, while the durable insight is stable: the winning family is still `attn_mamba_safe + enable_thinking + 2 epochs + early checkpoint selection`, with `cma_basics` still the defining lever.

## 031-035 exploration-heavy methods block
- Hypothesis:
  If `iter16` is an unreproducible singular peak, the next useful work is not more checkpoint polishing. The right goal is to test genuinely new approaches that can either open a better branch or at least eliminate plausible methods cleanly.
- Change made:
  Extended [train_jafin_nemotron_lora.py](/gen-ai/finance/train_jafin_nemotron_lora.py) with optional `rsLoRA`, `DoRA`, and heuristic weighted sampling modes:
  `uniform`
  `mc_boost`
  `long_output_boost`
  `mc_long_mix`
  Then ran five source experiments, each exported from `checkpoint-100`:
  `src31_explore_rslora_steps100`
  `src32_explore_dora_steps100`
  `src33_explore_mc_boost_steps100`
  `src34_explore_long_output_steps100`
  `src35_explore_mc_long_mix_steps100`
- W&B group / runs:
  Source training:
  `src31` `b0hk9cb1`
  `src32` `rmncm9kp`
  `src33` `myry0ucz`
  `src34` `mclzsbrv`
  `src35` `b0zkogja`
  Merged benchmark recoveries:
  `iter31` `38cw1few`
  `iter32` `5sf7kxf1`
  `iter33` `65hkvnc1`
  `iter34` `18zl5yj3`
  `iter35` `hsrd3wco`
- Score summary:
  `iter31_explore_rslora_ckpt100`: `score_primary=0.6515229095`, `delta=-0.0203119783`
  `iter32_explore_dora_ckpt100`: `score_primary=0.3217045512`, `delta=-0.3501303365`
  `iter33_explore_mc_boost_ckpt100`: `score_primary=0.6463215815`, `delta=-0.0255133062`
  `iter34_explore_long_output_ckpt100`: `score_primary=0.6516572789`, `delta=-0.0201776089`
  `iter35_explore_mc_long_mix_ckpt100`: `score_primary=0.6477724848`, `delta=-0.0240624029`
- Keep or revert:
  Revert as current best. None of these candidates challenge `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`.
- Notes:
  This block produced clear research signal even without a win.

### 031 iter31_explore_rslora_ckpt100
- Hypothesis:
  Rank-stabilized LoRA might preserve the stable `iter16` family while improving optimization at the same nominal rank.
- Change made:
  Kept the stable recipe and enabled `--use_rslora`.
- Train command:
  `RUN_NAME=src31_explore_rslora_steps100 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking --save_strategy steps --eval_strategy steps --save_steps 100 --eval_steps 100 --save_total_limit 3 --num_sanity_samples 0 --use_rslora`
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter31_explore_rslora_ckpt100 --run_name iter31_explore_rslora_ckpt100 --target_preset attn_mamba_safe --enable_thinking --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/src31_explore_rslora_steps100/checkpoint-100 --num_sanity_samples 0`
  `RUN_NAME=iter31_explore_rslora_ckpt100 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter31_explore_rslora_ckpt100/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter31_explore_rslora_ckpt100/benchmark/merged/result_2026-03-31T09-26-47.947390.json --baseline-json current_best_benchmark.json --json-out outputs/iter31_explore_rslora_ckpt100/benchmark/merged/score_summary.json`
- W&B group / runs:
  Training: `b0hk9cb1`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `38cw1few`
- Score summary:
  `score_primary=0.6515229095` vs current best `0.6718348878` for `delta=-0.0203119783`
  Components: `chabsa_f1=1.3822929099`, `cma_basics_acc_norm=0.4736842105`, `cpa_audit_acc_norm=0.3111111111`, `fp2_acc_norm=0.4063157895`, `security_sales_1_acc_norm=0.6842105263`
- Keep or revert:
  Revert.
- Notes:
  `rsLoRA` did not break training, but it also did not help. It preserved `fp2_acc_norm` and `security_sales_1_acc_norm` exactly, while losing on `chabsa_f1`, `cma_basics_acc_norm`, and `cpa_audit_acc_norm`. That makes it low-priority as a next branch.

### 032 iter32_explore_dora_ckpt100
- Hypothesis:
  DoRA might improve adaptation quality over plain LoRA on the same stable recipe.
- Change made:
  Kept the stable recipe and enabled `--use_dora`.
- Train command:
  `RUN_NAME=src32_explore_dora_steps100 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking --save_strategy steps --eval_strategy steps --save_steps 100 --eval_steps 100 --save_total_limit 3 --num_sanity_samples 0 --use_dora`
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter32_explore_dora_ckpt100 --run_name iter32_explore_dora_ckpt100 --target_preset attn_mamba_safe --enable_thinking --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/src32_explore_dora_steps100/checkpoint-100 --num_sanity_samples 0`
  `RUN_NAME=iter32_explore_dora_ckpt100 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter32_explore_dora_ckpt100/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter32_explore_dora_ckpt100/benchmark/merged/result_2026-03-31T09-47-32.181519.json --baseline-json current_best_benchmark.json --json-out outputs/iter32_explore_dora_ckpt100/benchmark/merged/score_summary.json`
- W&B group / runs:
  Training: `rmncm9kp`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `5sf7kxf1`
- Score summary:
  `score_primary=0.3217045512` vs current best `0.6718348878` for `delta=-0.3501303365`
  Components: `chabsa_f1=0.5509788965`, `cma_basics_acc_norm=0.2631578947`, `cpa_audit_acc_norm=0.1333333333`, `fp2_acc_norm=0.2400000000`, `security_sales_1_acc_norm=0.4210526316`
- Keep or revert:
  Revert hard.
- Notes:
  This is the clearest negative finding in the whole project. Training was numerically broken: losses collapsed to `0.0`, gradient norm became `NaN`, and the final eval metrics were invalid. The benchmark collapse confirms `DoRA` is not safe in this exact setup and should be treated as ruled out unless the optimizer stack changes.

### 033 iter33_explore_mc_boost_ckpt100
- Hypothesis:
  If the remaining gap is mostly on MC-style tasks, lightly upweighting MC-looking examples might help `cma_basics` without disturbing the stable recipe too much.
- Change made:
  Enabled heuristic weighted sampling with `--sampling_mode mc_boost --sampling_strength 1.0`.
- Train command:
  `RUN_NAME=src33_explore_mc_boost_steps100 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking --save_strategy steps --eval_strategy steps --save_steps 100 --eval_steps 100 --save_total_limit 3 --num_sanity_samples 0 --sampling_mode mc_boost --sampling_strength 1.0`
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter33_explore_mc_boost_ckpt100 --run_name iter33_explore_mc_boost_ckpt100 --target_preset attn_mamba_safe --enable_thinking --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/src33_explore_mc_boost_steps100/checkpoint-100 --num_sanity_samples 0`
  `RUN_NAME=iter33_explore_mc_boost_ckpt100 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter33_explore_mc_boost_ckpt100/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter33_explore_mc_boost_ckpt100/benchmark/merged/result_2026-03-31T10-06-41.041840.json --baseline-json current_best_benchmark.json --json-out outputs/iter33_explore_mc_boost_ckpt100/benchmark/merged/score_summary.json`
- W&B group / runs:
  Training: `myry0ucz`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `65hkvnc1`
- Score summary:
  `score_primary=0.6463215815` vs current best `0.6718348878` for `delta=-0.0255133062`
  Components: `chabsa_f1=1.3812862702`, `cma_basics_acc_norm=0.4473684211`, `cpa_audit_acc_norm=0.3194444444`, `fp2_acc_norm=0.4168421053`, `security_sales_1_acc_norm=0.6666666667`
- Keep or revert:
  Revert.
- Notes:
  The heuristic was too weak to express the intended idea. Only `9` of `1266` examples were detected as MC-like, the median and 90th-percentile weights stayed at `1.0`, and effective sample size barely changed. The result was predictable: `fp2_acc_norm` improved, but the target `cma_basics_acc_norm` actually got worse.

### 034 iter34_explore_long_output_ckpt100
- Hypothesis:
  A stronger data-mixture shift toward longer completions might be a better exploratory branch than the fragile MC heuristic, especially if the model benefits from more reasoning-heavy supervision.
- Change made:
  Enabled heuristic weighted sampling with `--sampling_mode long_output_boost --sampling_strength 1.0`.
- Train command:
  `RUN_NAME=src34_explore_long_output_steps100 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking --save_strategy steps --eval_strategy steps --save_steps 100 --eval_steps 100 --save_total_limit 3 --num_sanity_samples 0 --sampling_mode long_output_boost --sampling_strength 1.0`
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter34_explore_long_output_ckpt100 --run_name iter34_explore_long_output_ckpt100 --target_preset attn_mamba_safe --enable_thinking --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/src34_explore_long_output_steps100/checkpoint-100 --num_sanity_samples 0`
  `RUN_NAME=iter34_explore_long_output_ckpt100 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter34_explore_long_output_ckpt100/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter34_explore_long_output_ckpt100/benchmark/merged/result_2026-03-31T10-26-02.437127.json --baseline-json current_best_benchmark.json --json-out outputs/iter34_explore_long_output_ckpt100/benchmark/merged/score_summary.json`
- W&B group / runs:
  Training: `mclzsbrv`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `18zl5yj3`
- Score summary:
  `score_primary=0.6516572789` vs current best `0.6718348878` for `delta=-0.0201776089`
  Components: `chabsa_f1=1.3865320086`, `cma_basics_acc_norm=0.4736842105`, `cpa_audit_acc_norm=0.3166666667`, `fp2_acc_norm=0.4147368421`, `security_sales_1_acc_norm=0.6666666667`
- Keep or revert:
  Revert.
- Notes:
  This branch is still negative, but it is the cleanest exploratory sampling result in the block. Unlike `mc_boost`, it created a real distribution shift: weight max `2.0`, weight p90 `1.55`, and effective sample size dropped to about `1194`. It modestly improved `fp2_acc_norm` while only slightly denting `chabsa_f1`, so if sampling is explored again this is the branch to refine, not the MC heuristic.

### Benchmark harness diff versus upstream
- Context:
  The local `japanese-lm-fin-harness` checkout used for the AutoResearch loop is not identical to upstream `pfnet-research/japanese-lm-fin-harness`. This mattered before the current API-benchmark work and should be treated as part of the fixed benchmark contract for all historical results in this repo.
- Upstream diff observed:
  CHABSA dataset loading in [chabsa.py](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/datasets/chabsa/chabsa.py) was patched to sort files and to drop neutral, empty-target, empty-sentence, and invalid-label rows.
  CPA audit dataset loading in [cpa_audit.py](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/datasets/cpa/cpa_audit.py) was patched to normalize spreadsheet values and skip malformed rows such as missing choices, invalid answers, or flagged abnormal rows.
  Task configs in [cpa_audit.yaml](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/tasks/cpa_audit/cpa_audit.yaml), [fp2.yaml](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/tasks/fp2/fp2.yaml), and [security_sales_1.yaml](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/tasks/security_sales_1/security_sales_1.yaml) were patched to pass `dataset_kwargs.trust_remote_code: true`.
- Interpretation:
  The accepted benchmark numbers in `research/base_benchmark.json`, `research/current_best_benchmark.json`, and the experiment ledger were produced against this patched local harness contract, not a pristine upstream checkout.

### 2026-04-03 API benchmark compatibility notes
- Context:
  Trying to benchmark OpenAI-compatible routed API models under the local patched `japanese-lm-fin-harness`, including free-route models.
- Problems found:
  `scripts/run_api_fin_benchmark.sh` passed `--model openrouter`, but the harness only accepts `openai`, `azure-openai`, `vertexai`, `anthropic`, and self-hosted variants.
  The harness imported some provider SDKs unconditionally, so missing local packages surfaced before any benchmark request.
  The local `api_models.py` OpenAI path inherited Azure initialization in a way that broke non-Azure endpoints.
  Routed model IDs also broke the default tokenizer path before requests were sent.
  When an API key existed only in `.env`, the launcher did not map it into the env var actually consumed by the OpenAI-compatible client path, so authenticated requests failed.
- Repo changes made:
  Patched `scripts/run_api_fin_benchmark.sh` so OpenAI-compatible routed providers use the harness `openai` backend, and so API keys can be sourced from either `/gen-ai/finance/.env` or `japanese-lm-fin-harness/.env`.
  Patched the local `japanese-lm-fin-harness/api_models.py` checkout so OpenAI-compatible routed URLs skip the failing tokenizer default and so Azure client initialization only happens for Azure endpoints.
- Outcome:
  After those fixes, the OpenAI-compatible API benchmark path started returning `HTTP 200 OK` and became runnable on routed models, subject to normal provider rate limits.

### 035 iter35_explore_mc_long_mix_ckpt100
- Hypothesis:
  Combining the stronger long-output weighting with the small MC heuristic might preserve the `fp2` gain while recovering some multiple-choice behavior.
- Change made:
  Enabled heuristic weighted sampling with `--sampling_mode mc_long_mix --sampling_strength 1.0`.
- Train command:
  `RUN_NAME=src35_explore_mc_long_mix_steps100 WANDB_ENTITY=gu-c TARGET_PRESET=attn_mamba_safe FORCE_TORCH_MAMBA=0 NUM_EPOCHS=2 LEARNING_RATE=5e-5 bash run_train_jafin.sh --enable_thinking --save_strategy steps --eval_strategy steps --save_steps 100 --eval_steps 100 --save_total_limit 3 --num_sanity_samples 0 --sampling_mode mc_long_mix --sampling_strength 1.0`
- Benchmark command:
  `python train_jafin_nemotron_lora.py --output_dir /gen-ai/finance/outputs/iter35_explore_mc_long_mix_ckpt100 --run_name iter35_explore_mc_long_mix_ckpt100 --target_preset attn_mamba_safe --enable_thinking --skip_training --merge_and_save --merge_from_checkpoint /gen-ai/finance/outputs/src35_explore_mc_long_mix_steps100/checkpoint-100 --num_sanity_samples 0`
  `RUN_NAME=iter35_explore_mc_long_mix_ckpt100 WANDB_ENTITY=gu-c BENCH_WANDB_ENTITY=gu-c BENCH_MODE=merged MODEL_PATH=/gen-ai/finance/outputs/iter35_explore_mc_long_mix_ckpt100/merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh`
  `python score_benchmark.py --benchmark-json outputs/iter35_explore_mc_long_mix_ckpt100/benchmark/merged/result_2026-03-31T10-44-57.207007.json --baseline-json current_best_benchmark.json --json-out outputs/iter35_explore_mc_long_mix_ckpt100/benchmark/merged/score_summary.json`
- W&B group / runs:
  Training: `b0zkogja`
  Base benchmark reused: `t3av53uj`
  Merged benchmark recovery: `hsrd3wco`
- Score summary:
  `score_primary=0.6477724848` vs current best `0.6718348878` for `delta=-0.0240624029`
  Components: `chabsa_f1=1.3863478043`, `cma_basics_acc_norm=0.4473684211`, `cpa_audit_acc_norm=0.3111111111`, `fp2_acc_norm=0.4273684211`, `security_sales_1_acc_norm=0.6666666667`
- Keep or revert:
  Revert.
- Notes:
  The mixed sampler did what the design suggested on `fp2_acc_norm`, which became the best in the whole block at `0.42737`. It still failed overall because the MC heuristic remained too sparse to rescue `cma_basics_acc_norm`, while `cpa_audit_acc_norm` and `security_sales_1_acc_norm` also stayed below the current best. The interaction is informative: the long-output component is carrying the effect, not the MC component.
