#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PRIMARY_METRIC_BY_PREFIX = {
    "chabsa": ["f1,none", "f1_norm,none", "acc_norm,none", "acc,none"],
    "cma_basics": ["acc_norm,none", "acc,none"],
    "cpa_audit": ["acc_norm,none", "acc,none"],
    "fp2": ["acc_norm,none", "acc,none"],
    "security_sales_1": ["acc_norm,none", "acc,none"],
}

DISPLAY_NAME_BY_PREFIX = {
    "chabsa": "chabsa_f1",
    "cma_basics": "cma_basics_acc_norm",
    "cpa_audit": "cpa_audit_acc_norm",
    "fp2": "fp2_acc_norm",
    "security_sales_1": "security_sales_1_acc_norm",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score Japanese finance benchmark JSON and optionally log to W&B.")
    p.add_argument("--benchmark-json", required=True)
    p.add_argument("--baseline-json", default=None)
    p.add_argument(
        "--task-prefixes",
        nargs="+",
        default=["chabsa", "cma_basics", "cpa_audit", "fp2", "security_sales_1"],
    )
    p.add_argument("--exclude-task-prefixes", nargs="*", default=[])
    p.add_argument("--improve-threshold", type=float, default=0.002)
    p.add_argument("--tie-margin", type=float, default=0.002)
    p.add_argument("--max-regress", type=float, default=0.003)
    p.add_argument("--json-out", default=None)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--wandb-log", action="store_true")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--wandb-group", default=None)
    p.add_argument("--wandb-job-type", default="benchmark")
    p.add_argument("--wandb-tags", nargs="*", default=[])
    p.add_argument("--wandb-mode", default=None)
    p.add_argument("--wandb-notes", default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--bench-mode", default=None)
    p.add_argument("--model-path", default=None)
    return p.parse_args()


def load_json(path: str | Path) -> dict:
    path = resolve_benchmark_json(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_benchmark_json(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    if p.name == "result.json":
        matches = sorted(p.parent.glob("result_*.json"))
        if matches:
            return matches[-1]
    raise FileNotFoundError(f"Benchmark JSON not found: {p}")


def finite_float(value) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if x != x:
        return None
    return x


def find_task_key(results: Dict[str, dict], prefix: str) -> str | None:
    matches = [k for k in results if k == prefix or k.startswith(prefix + "-")]
    if not matches:
        return None

    def pref_rank(k: str) -> Tuple[int, str]:
        prefs = [
            f"{prefix}-1.0-0.2.1",
            f"{prefix}-1.0-0.2",
            f"{prefix}-1.0-default",
            f"{prefix}-1.0-0.1.2",
            prefix,
        ]
        for i, p in enumerate(prefs):
            if k == p:
                return (i, k)
        return (len(prefs), k)

    return sorted(matches, key=pref_rank)[0]


def extract_task_metric(results: Dict[str, dict], prefix: str) -> Tuple[str | None, str | None, float | None]:
    task_key = find_task_key(results, prefix)
    if task_key is None:
        return None, None, None
    payload = results[task_key]
    for metric_name in PRIMARY_METRIC_BY_PREFIX.get(prefix, ["acc_norm,none", "acc,none"]):
        value = finite_float(payload.get(metric_name))
        if value is not None:
            return task_key, metric_name, value
    return task_key, None, None


def score_payload(obj: dict, task_prefixes: List[str]) -> dict:
    results = obj.get("results", {})
    n_samples = obj.get("n-samples", {})
    components = {}
    missing = []

    for prefix in task_prefixes:
        task_key, metric_name, value = extract_task_metric(results, prefix)
        disp = DISPLAY_NAME_BY_PREFIX.get(prefix, prefix)
        sample_payload = n_samples.get(task_key or "", {})
        components[disp] = {
            "task_prefix": prefix,
            "task_key": task_key,
            "metric_name": metric_name,
            "value": value,
            "n_original": sample_payload.get("original"),
            "n_effective": sample_payload.get("effective"),
        }
        if value is None:
            missing.append(prefix)

    usable = [v["value"] for v in components.values() if v["value"] is not None]
    score_primary = sum(usable) / len(usable) if usable else None

    return {
        "score_primary": score_primary,
        "components": components,
        "missing_task_prefixes": missing,
    }


def compare(candidate: dict, baseline: dict, improve_threshold: float, tie_margin: float, max_regress: float) -> dict:
    cand_score = candidate.get("score_primary")
    base_score = baseline.get("score_primary")
    delta_score = None if cand_score is None or base_score is None else cand_score - base_score

    component_deltas = {}
    improved = 0
    bad_regressions = 0

    for name, cand_comp in candidate["components"].items():
        base_comp = baseline["components"].get(name, {})
        c = cand_comp.get("value")
        b = base_comp.get("value")
        d = None if c is None or b is None else c - b
        component_deltas[name] = d
        if d is not None:
            if d > 0:
                improved += 1
            if d < -max_regress:
                bad_regressions += 1

    accepted = False
    reason = ""
    if delta_score is None:
        accepted = False
        reason = "missing_score"
    elif delta_score >= improve_threshold:
        accepted = True
        reason = f"score_primary_improved_by_{delta_score:.6f}"
    elif abs(delta_score) <= tie_margin and improved >= 2 and bad_regressions == 0:
        accepted = True
        reason = (
            f"score_primary_tie_within_{tie_margin:.6f}_and_{improved}_components_improved_no_large_regression"
        )
    else:
        accepted = False
        reason = f"delta_score={delta_score:.6f}, improved_components={improved}, bad_regressions={bad_regressions}"

    return {
        "baseline_score_primary": base_score,
        "candidate_score_primary": cand_score,
        "delta_score_primary": delta_score,
        "component_deltas": component_deltas,
        "improved_components": improved,
        "bad_regressions": bad_regressions,
        "accepted": accepted,
        "reason": reason,
    }


def print_summary(scored: dict, comparison: dict | None) -> None:
    print(f"score_primary\t{scored['score_primary']}")
    for name, payload in scored["components"].items():
        print(
            f"{name}\t{payload['value']}\t{payload['task_key']}\t{payload['metric_name']}\t"
            f"n={payload['n_effective']}"
        )
    if scored["missing_task_prefixes"]:
        print("missing_task_prefixes\t" + ",".join(scored["missing_task_prefixes"]))
    if comparison is not None:
        print(f"baseline_score_primary\t{comparison['baseline_score_primary']}")
        print(f"delta_score_primary\t{comparison['delta_score_primary']}")
        print(f"accepted\t{comparison['accepted']}")
        print(f"reason\t{comparison['reason']}")
        for name, delta in comparison["component_deltas"].items():
            print(f"delta::{name}\t{delta}")


def maybe_log_wandb(args: argparse.Namespace, raw_benchmark: dict, scored: dict, comparison: dict | None, output: dict) -> str | None:
    if not args.wandb_log:
        return None
    try:
        import wandb
    except Exception as e:
        print(f"[score_benchmark] wandb import failed: {e}", file=sys.stderr)
        return None

    bench_path = Path(args.benchmark_json).resolve()
    run_name = args.wandb_run_name or args.run_name or bench_path.parent.parent.name
    group = args.wandb_group or args.run_name or bench_path.parent.parent.name
    tags = list(args.wandb_tags or [])
    if args.bench_mode:
        tags.append(args.bench_mode)

    config = {
        "run_name": args.run_name,
        "bench_mode": args.bench_mode,
        "benchmark_json": str(bench_path),
        "baseline_json": str(Path(args.baseline_json).resolve()) if args.baseline_json else None,
        "model_path": args.model_path,
        "task_prefixes": [p for p in args.task_prefixes if p not in set(args.exclude_task_prefixes)],
        "improve_threshold": args.improve_threshold,
        "tie_margin": args.tie_margin,
        "max_regress": args.max_regress,
    }

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=run_name,
        group=group,
        job_type=args.wandb_job_type,
        tags=tags,
        notes=args.wandb_notes,
        config=config,
        mode=args.wandb_mode,
        reinit=True,
    )

    log_payload = {
        "benchmark/score_primary": scored.get("score_primary"),
        "benchmark/total_evaluation_time_seconds": raw_benchmark.get("total_evaluation_time_seconds"),
        "benchmark/start_time": raw_benchmark.get("start_time"),
        "benchmark/end_time": raw_benchmark.get("end_time"),
    }

    for name, payload in scored["components"].items():
        base = f"benchmark/{name}"
        log_payload[f"{base}/value"] = payload.get("value")
        log_payload[f"{base}/n_effective"] = payload.get("n_effective")
        log_payload[f"{base}/n_original"] = payload.get("n_original")

    if comparison is not None:
        log_payload["benchmark_compare/baseline_score_primary"] = comparison.get("baseline_score_primary")
        log_payload["benchmark_compare/delta_score_primary"] = comparison.get("delta_score_primary")
        log_payload["benchmark_compare/accepted"] = int(bool(comparison.get("accepted")))
        log_payload["benchmark_compare/improved_components"] = comparison.get("improved_components")
        log_payload["benchmark_compare/bad_regressions"] = comparison.get("bad_regressions")
        for name, delta in comparison.get("component_deltas", {}).items():
            log_payload[f"benchmark_compare/{name}_delta"] = delta

    clean_log_payload = {k: v for k, v in log_payload.items() if v is not None}
    if clean_log_payload:
        wandb.log(clean_log_payload)

    if args.json_out:
        summary_path = Path(args.json_out).resolve()
        if summary_path.exists():
            artifact = wandb.Artifact(f"{run_name}-score-summary", type="benchmark-summary")
            artifact.add_file(str(summary_path), name=summary_path.name)
            run.log_artifact(artifact)

    if bench_path.exists():
        artifact = wandb.Artifact(f"{run_name}-benchmark-json", type="benchmark-result")
        artifact.add_file(str(bench_path), name=bench_path.name)
        run.log_artifact(artifact)

    run.summary["score_primary"] = scored.get("score_primary")
    run.summary["missing_task_prefixes"] = scored.get("missing_task_prefixes")
    if comparison is not None:
        run.summary["accepted"] = comparison.get("accepted")
        run.summary["accept_reason"] = comparison.get("reason")
    run.finish()
    return getattr(run, "url", None)


def main() -> int:
    args = parse_args()
    include_prefixes = [p for p in args.task_prefixes if p not in set(args.exclude_task_prefixes)]
    if not include_prefixes:
        print("No task prefixes selected.", file=sys.stderr)
        return 2

    resolved_benchmark_json = resolve_benchmark_json(args.benchmark_json)
    bench = load_json(resolved_benchmark_json)
    scored = score_payload(bench, include_prefixes)
    output = {
        "benchmark_json": str(resolved_benchmark_json.resolve()),
        "task_prefixes": include_prefixes,
        **scored,
    }

    comparison = None
    if args.baseline_json:
        base = load_json(args.baseline_json)
        base_scored = score_payload(base, include_prefixes)
        comparison = compare(
            candidate=scored,
            baseline=base_scored,
            improve_threshold=args.improve_threshold,
            tie_margin=args.tie_margin,
            max_regress=args.max_regress,
        )
        output["baseline_json"] = str(Path(args.baseline_json).resolve())
        output["baseline_scored"] = base_scored
        output["comparison"] = comparison

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

    wandb_url = maybe_log_wandb(args, bench, scored, comparison, output)
    if wandb_url:
        output["wandb_url"] = wandb_url
        if args.json_out:
            out_path = Path(args.json_out)
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(output, f, ensure_ascii=False, indent=2)

    if not args.quiet:
        print_summary(scored, comparison)
        if wandb_url:
            print(f"wandb_url\t{wandb_url}")

    if comparison is not None:
        return 0 if comparison["accepted"] else 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
