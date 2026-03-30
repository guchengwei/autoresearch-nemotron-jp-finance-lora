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
