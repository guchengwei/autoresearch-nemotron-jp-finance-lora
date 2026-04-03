#!/usr/bin/env python3
"""
Fine-tune nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese on JaFIn with LoRA.

Designed for a single H100 80GB using Hugging Face Transformers + PEFT.

Key features
- Loads JaFIn from Hugging Face Datasets
- Makes an internal train/validation split (default 85/15)
- Estimates token lengths with the model tokenizer
- Applies LoRA to attention and optionally Mamba / MLP modules
- Supports a safe preset that avoids the known Mamba out_proj fast-path trap
- Can optionally force Mamba layers onto the torch path so LoRA on out_proj is active
- Saves adapter weights, tokenizer, run metadata, and a small generation sanity set
- Optionally merges adapters back into the base model for downstream eval

Recommended environment
  pip install "transformers==4.48.3" "peft>=0.13.0" "datasets>=2.18.0" "accelerate>=0.34.0" sentencepiece protobuf

Example
  python train_jafin_nemotron_lora.py \
    --output_dir ./outputs/jafin-nemotron-lora \
    --target_preset attn_mamba_safe \
    --max_length 1024 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --num_train_epochs 3

For a closer translation of NVIDIA's official default target coverage:
  python train_jafin_nemotron_lora.py \
    --output_dir ./outputs/jafin-nemotron-lora-official \
    --target_preset official_hf_names \
    --force_torch_mamba \
    --merge_and_save
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import torch
import datasets
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer import seed_worker
from transformers.utils import is_datasets_available


DEFAULT_MODEL_ID = "nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese"
DEFAULT_DATASET_ID = "Sakaji-Lab/JaFIn"
DEFAULT_SYSTEM_PROMPT = ""
BENCHMARK_TASKS = "auto"

TARGET_PRESETS = {
    # Recommended first pass for HF PEFT on Nemotron H: attention + Mamba in_proj only.
    # This avoids the Mamba out_proj fast-path footgun unless you explicitly force the torch path.
    "attn_mamba_safe": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj"],
    # Extends the safe preset with MLP adapters while still avoiding Mamba out_proj.
    "attn_mamba_mlp_safe": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "up_proj", "down_proj"],
    # Attention + both Mamba projections. Use --force_torch_mamba to make out_proj participate.
    "attn_mamba_in_out": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
    # Exact translation of Bridge's official default target coverage into current HF NemotronH names.
    "official_hf_names": ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "in_proj", "out_proj"],
    "attn_only": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

MC_PATTERN_RULES = [
    re.compile(r"(?:^|\n)\s*[A-DＡ-Ｄ]\s*[\.\):：]"),
    re.compile(r"(?:^|\n)\s*[1-5１-５]\s*[\.\):：]"),
    re.compile(r"[①②③④⑤]"),
]
MC_KEYWORDS = [
    "選択肢",
    "次のうち",
    "正しいもの",
    "誤っているもの",
    "誤り",
    "適切",
    "不適切",
    "組み合わせ",
    "最も",
]


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


class LeftPadCollator:
    def __init__(self, pad_token_id: int, label_pad_id: int = -100):
        self.pad_token_id = pad_token_id
        self.label_pad_id = label_pad_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append([self.pad_token_id] * pad_len + f["input_ids"])
            attention_mask.append([0] * pad_len + f["attention_mask"])
            labels.append([self.label_pad_id] * pad_len + f["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class WeightedSamplingTrainer(Trainer):
    def __init__(self, *args, train_sample_weights: Sequence[float] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_sample_weights = train_sample_weights

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            if self.train_sample_weights is not None:
                generator = torch.Generator()
                generator.manual_seed(int(self.args.seed))
                dataloader_params["sampler"] = WeightedRandomSampler(
                    weights=torch.as_tensor(self.train_sample_weights, dtype=torch.double),
                    num_samples=len(self.train_sample_weights),
                    replacement=True,
                    generator=generator,
                )
            else:
                dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tuning for JaFIn on Nemotron Nano v2 Japanese")
    p.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--dataset_id", type=str, default=DEFAULT_DATASET_ID)
    p.add_argument("--dataset_split", type=str, default="train")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--cache_dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_size", type=float, default=0.15)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument(
        "--max_assistant_tokens",
        type=int,
        default=0,
        help="If > 0, keep at most this many assistant tokens after the prompt during supervised training.",
    )
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_eval_samples", type=int, default=None)
    p.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--disable_thinking", action="store_true", default=True,
                   help="Train with enable_thinking=False in the chat template. Default: on")
    p.add_argument("--enable_thinking", dest="disable_thinking", action="store_false")

    p.add_argument("--target_preset", type=str, default="attn_mamba_safe", choices=sorted(TARGET_PRESETS.keys()))
    p.add_argument("--extra_target_modules", type=str, nargs="*", default=[])
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--use_rslora", action="store_true", help="Enable rank-stabilized LoRA.")
    p.add_argument("--use_dora", action="store_true", help="Enable DoRA magnitude-direction decomposition.")
    p.add_argument("--force_torch_mamba", action="store_true",
                   help="Monkeypatch Nemotron Mamba blocks to use torch_forward instead of fused CUDA path.")
    p.add_argument(
        "--sampling_mode",
        type=str,
        default="uniform",
        choices=["uniform", "mc_boost", "long_output_boost", "mc_long_mix"],
        help="Optional weighted sampling heuristic for exploratory training runs.",
    )
    p.add_argument(
        "--sampling_strength",
        type=float,
        default=1.0,
        help="Strength multiplier for weighted sampling heuristics.",
    )

    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=16)
    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_strategy", type=str, default="epoch", choices=["no", "steps", "epoch"])
    p.add_argument("--save_steps", type=int, default=100)
    p.add_argument("--eval_strategy", type=str, default="epoch", choices=["no", "steps", "epoch"])
    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--early_stopping_patience", type=int, default=2)
    p.add_argument("--optim", type=str, default="adamw_torch_fused")
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    p.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")
    p.add_argument("--report_to", type=str, nargs="*", default=[])
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    p.add_argument(
        "--skip_training",
        action="store_true",
        help="Skip training and only export a merged checkpoint from --merge_from_checkpoint.",
    )
    p.add_argument(
        "--merge_from_checkpoint",
        type=str,
        default=None,
        help="Path to an adapter checkpoint directory to load and merge when --skip_training is set.",
    )

    p.add_argument("--num_sanity_samples", type=int, default=8)
    p.add_argument("--sanity_max_new_tokens", type=int, default=128)
    p.add_argument("--merge_and_save", action="store_true",
                   help="Attempt merge_and_unload and save a standalone checkpoint under output_dir/merged")
    p.add_argument("--estimate_only", action="store_true",
                   help="Only print token-length stats, then exit before training")
    return p.parse_args()


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def normalize_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    s = str(x)
    if s.strip().lower() in {"", "none", "nan", "null"}:
        return ""
    return s.strip()


def build_user_content(example: Dict[str, Any]) -> str:
    instruction = normalize_text(example.get("instruction"))
    extra_input = normalize_text(example.get("input"))
    if extra_input:
        return f"{instruction}\n\n補足情報:\n{extra_input}"
    return instruction


def build_messages(example: Dict[str, Any], system_prompt: str) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    system_prompt = normalize_text(system_prompt)
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": build_user_content(example)})
    assistant = normalize_text(example.get("output"))
    if assistant:
        messages.append({"role": "assistant", "content": assistant})
    return messages


def render_prompt_and_full_text(
    example: Dict[str, Any],
    tokenizer,
    system_prompt: str,
    disable_thinking: bool,
) -> Dict[str, str]:
    prompt_messages = build_messages({k: v for k, v in example.items() if k != "output"}, system_prompt)
    full_messages = build_messages(example, system_prompt)

    kwargs = {
        "tokenize": False,
        "enable_thinking": not disable_thinking,
    }
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        add_generation_prompt=True,
        **kwargs,
    )
    full_text = tokenizer.apply_chat_template(
        full_messages,
        add_generation_prompt=False,
        **kwargs,
    )
    return {"prompt_text": prompt_text, "full_text": full_text}


def tokenize_supervised_example(
    example: Dict[str, Any],
    tokenizer,
    max_length: int,
    max_assistant_tokens: int,
    system_prompt: str,
    disable_thinking: bool,
) -> Dict[str, List[int]]:
    texts = render_prompt_and_full_text(example, tokenizer, system_prompt, disable_thinking)
    prompt_ids = tokenizer(
        texts["prompt_text"],
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )["input_ids"]
    full = tokenizer(
        texts["full_text"],
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    input_ids = full["input_ids"]
    attention_mask = full["attention_mask"]
    labels = input_ids.copy()
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [-100] * prompt_len
    if max_assistant_tokens > 0:
        kept_len = min(len(input_ids), prompt_len + max_assistant_tokens)
        input_ids = input_ids[:kept_len]
        attention_mask = attention_mask[:kept_len]
        labels = labels[:kept_len]
    if all(x == -100 for x in labels):
        raise ValueError("All labels were masked. Increase max_length or inspect prompt formatting.")
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def compute_length_stats(
    dataset: Dataset,
    tokenizer,
    system_prompt: str,
    disable_thinking: bool,
    max_assistant_tokens: int,
) -> Dict[str, Any]:
    lengths: List[int] = []
    for ex in dataset:
        texts = render_prompt_and_full_text(ex, tokenizer, system_prompt, disable_thinking)
        prompt_ids = tokenizer(texts["prompt_text"], add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(texts["full_text"], add_special_tokens=False)["input_ids"]
        if max_assistant_tokens > 0:
            prompt_len = min(len(prompt_ids), len(full_ids))
            kept_len = min(len(full_ids), prompt_len + max_assistant_tokens)
            ids = full_ids[:kept_len]
        else:
            ids = full_ids
        lengths.append(len(ids))
    arr = np.array(lengths, dtype=np.int64)
    stats = {
        "count": int(arr.size),
        "min": int(arr.min()) if arr.size else 0,
        "p50": float(np.percentile(arr, 50)) if arr.size else 0.0,
        "p90": float(np.percentile(arr, 90)) if arr.size else 0.0,
        "p95": float(np.percentile(arr, 95)) if arr.size else 0.0,
        "p99": float(np.percentile(arr, 99)) if arr.size else 0.0,
        "max": int(arr.max()) if arr.size else 0,
    }
    return stats


def resolve_target_modules(args: argparse.Namespace) -> List[str]:
    target_modules = list(TARGET_PRESETS[args.target_preset])
    for x in args.extra_target_modules:
        if x not in target_modules:
            target_modules.append(x)
    return target_modules


def matched_target_modules(model: torch.nn.Module, target_modules: Sequence[str]) -> List[str]:
    found = []
    for name, _ in model.named_modules():
        if any(name.endswith(t) for t in target_modules):
            found.append(name)
    return found


def force_torch_mamba_path(model: torch.nn.Module) -> int:
    patched = 0
    for module in model.modules():
        if hasattr(module, "torch_forward") and hasattr(module, "cuda_kernels_forward"):
            module.forward = module.torch_forward.__get__(module, module.__class__)
            patched += 1
    return patched


def maybe_warn_about_targets(args: argparse.Namespace, target_modules: Sequence[str]) -> None:
    if "out_proj" in target_modules and not args.force_torch_mamba:
        log(
            "WARNING: target_modules includes out_proj, but --force_torch_mamba is off. "
            "In current HF NemotronH code, the fused CUDA Mamba path can bypass self.out_proj(...), "
            "so LoRA on out_proj may not participate during training."
        )


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def multiple_choice_signal(example: Dict[str, Any]) -> float:
    text = "\n".join(
        [
            normalize_text(example.get("instruction")),
            normalize_text(example.get("input")),
        ]
    )
    score = 0.0
    for pattern in MC_PATTERN_RULES:
        if pattern.search(text):
            score += 1.0
    lowered = text.lower()
    for keyword in MC_KEYWORDS:
        if keyword in lowered:
            score += 0.5
    return score


def build_sampling_weights(dataset: Dataset, args: argparse.Namespace) -> tuple[List[float] | None, Dict[str, Any]]:
    summary: Dict[str, Any] = {
        "sampling_mode": args.sampling_mode,
        "sampling_strength": args.sampling_strength,
        "count": len(dataset),
    }
    if args.sampling_mode == "uniform":
        summary["active"] = False
        return None, summary

    weights = np.ones(len(dataset), dtype=np.float64)

    if args.sampling_mode in {"mc_boost", "mc_long_mix"}:
        mc_scores = np.array([multiple_choice_signal(ex) for ex in dataset], dtype=np.float64)
        mc_boost = np.clip(mc_scores, 0.0, 3.0) / 3.0
        weights *= 1.0 + args.sampling_strength * mc_boost
        summary["mc_examples_detected"] = int((mc_scores > 0).sum())
        summary["mc_score_p95"] = float(np.percentile(mc_scores, 95)) if len(mc_scores) else 0.0

    if args.sampling_mode in {"long_output_boost", "mc_long_mix"}:
        output_lengths = np.array([len(normalize_text(ex.get("output"))) for ex in dataset], dtype=np.float64)
        p75 = float(np.percentile(output_lengths, 75)) if len(output_lengths) else 0.0
        p95 = float(np.percentile(output_lengths, 95)) if len(output_lengths) else 1.0
        denom = max(p95 - p75, 1.0)
        long_boost = np.clip((output_lengths - p75) / denom, 0.0, 1.0)
        weights *= 1.0 + args.sampling_strength * long_boost
        summary["output_len_p75"] = p75
        summary["output_len_p95"] = p95

    weights = np.clip(weights, 1e-6, None)
    summary["active"] = True
    summary["weight_min"] = float(weights.min()) if len(weights) else 0.0
    summary["weight_p50"] = float(np.percentile(weights, 50)) if len(weights) else 0.0
    summary["weight_p90"] = float(np.percentile(weights, 90)) if len(weights) else 0.0
    summary["weight_max"] = float(weights.max()) if len(weights) else 0.0
    summary["effective_sample_size"] = float((weights.sum() ** 2) / np.square(weights).sum()) if len(weights) else 0.0
    return weights.tolist(), summary


def generate_sanity_samples(
    model: torch.nn.Module,
    tokenizer,
    raw_eval_dataset: Dataset,
    output_path: Path,
    system_prompt: str,
    disable_thinking: bool,
    max_new_tokens: int,
    num_samples: int,
) -> None:
    if num_samples <= 0 or len(raw_eval_dataset) == 0:
        return

    model.eval()
    rows = []
    sampled = raw_eval_dataset.select(range(min(num_samples, len(raw_eval_dataset))))
    for ex in sampled:
        prompt_messages = build_messages({k: v for k, v in ex.items() if k != "output"}, system_prompt)
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=not disable_thinking,
        )
        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        gen_ids = out[0, enc["input_ids"].shape[1]:]
        pred = tokenizer.decode(gen_ids, skip_special_tokens=False)
        rows.append(
            {
                "instruction": normalize_text(ex.get("instruction")),
                "input": normalize_text(ex.get("input")),
                "reference": normalize_text(ex.get("output")),
                "prediction": pred,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_harness_helper(output_dir: Path, merged_model_dir: Path | None) -> None:
    helper = {
        "tasks": BENCHMARK_TASKS,
        "notes": [
            "The Japanese financial harness expects a plain HF model path.",
            "If you saved only adapter weights, either merge first or load base+adapter yourself.",
            "For merged checkpoints, point MODEL_PATH at output_dir/merged.",
        ],
        "example": (
            'MODEL_PATH="' + (str(merged_model_dir) if merged_model_dir else "<MERGED_MODEL_PATH>") + '"\n'
            'TASKS=auto\n'
            'bash 47_run_fin_benchmark.sh\n'
        ),
    }
    write_json(output_dir / "benchmark_helper.json", helper)


def load_base_model(args: argparse.Namespace):
    log(f"Loading model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
    )
    model.config.use_cache = False

    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if args.force_torch_mamba:
        patched = force_torch_mamba_path(model)
        log(f"Patched {patched} Mamba modules to use torch_forward")

    return model


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.backends.cuda.matmul.allow_tf32 = True
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    log(f"Loading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if args.skip_training:
        if not args.merge_and_save:
            raise ValueError("--skip_training requires --merge_and_save")
        if not args.merge_from_checkpoint:
            raise ValueError("--skip_training requires --merge_from_checkpoint")

        output_dir = Path(args.output_dir)
        checkpoint_path = Path(args.merge_from_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"merge_from_checkpoint does not exist: {checkpoint_path}")

        model = load_base_model(args)
        log(f"Loading adapter checkpoint from {checkpoint_path}")
        peft_model = PeftModel.from_pretrained(model, str(checkpoint_path), is_trainable=False)
        log("Attempting merge_and_unload")
        merged = peft_model.merge_and_unload()
        merged_dir = output_dir / "merged"
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))

        run_manifest = {
            "mode": "merge_only",
            "model_id": args.model_id,
            "merge_from_checkpoint": str(checkpoint_path),
            "merge_and_save": True,
        }
        write_json(output_dir / "run_manifest.json", run_manifest)
        write_json(
            output_dir / "metrics.json",
            {
                "skipped_training": True,
                "merge_from_checkpoint": str(checkpoint_path),
            },
        )
        write_harness_helper(output_dir, merged_dir)
        log(f"Merged model saved to {merged_dir}")
        log("Done")
        return

    log(f"Loading dataset: {args.dataset_id} [{args.dataset_split}]")
    raw = load_dataset(args.dataset_id, split=args.dataset_split, cache_dir=args.cache_dir)
    required_cols = {"instruction", "output"}
    missing = required_cols - set(raw.column_names)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    split = raw.train_test_split(test_size=args.val_size, seed=args.seed, shuffle=True)
    raw_train = split["train"]
    raw_eval = split["test"]

    if args.max_train_samples is not None:
        raw_train = raw_train.select(range(min(args.max_train_samples, len(raw_train))))
    if args.max_eval_samples is not None:
        raw_eval = raw_eval.select(range(min(args.max_eval_samples, len(raw_eval))))

    log("Estimating token lengths with the model tokenizer")
    train_stats = compute_length_stats(
        raw_train,
        tokenizer,
        args.system_prompt,
        args.disable_thinking,
        args.max_assistant_tokens,
    )
    eval_stats = compute_length_stats(
        raw_eval,
        tokenizer,
        args.system_prompt,
        args.disable_thinking,
        args.max_assistant_tokens,
    )
    truncation_summary = {
        "train_over_max_length": int(
            sum(
                tokenizer(render_prompt_and_full_text(ex, tokenizer, args.system_prompt, args.disable_thinking)["full_text"], add_special_tokens=False, truncation=False)["input_ids"].__len__() > args.max_length
                for ex in raw_train
            )
        ),
        "eval_over_max_length": int(
            sum(
                tokenizer(render_prompt_and_full_text(ex, tokenizer, args.system_prompt, args.disable_thinking)["full_text"], add_special_tokens=False, truncation=False)["input_ids"].__len__() > args.max_length
                for ex in raw_eval
            )
        ),
    }
    stats_payload = {
        "train": train_stats,
        "eval": eval_stats,
        "max_length": args.max_length,
        "max_assistant_tokens": args.max_assistant_tokens,
        **truncation_summary,
    }
    write_json(output_dir / "token_length_stats.json", stats_payload)
    log(json.dumps(stats_payload, ensure_ascii=False, indent=2))

    if args.estimate_only:
        log("estimate_only was set. Exiting before training.")
        return

    model = load_base_model(args)

    target_modules = resolve_target_modules(args)
    maybe_warn_about_targets(args, target_modules)

    found = matched_target_modules(model, target_modules)
    if not found:
        raise RuntimeError(
            f"No modules matched target_modules={target_modules}. Inspect model.named_modules() and adjust the preset."
        )
    log(f"Matched {len(found)} modules for LoRA. Example matches: {found[:20]}")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
        use_rslora=args.use_rslora,
        use_dora=args.use_dora,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    log("Tokenizing train/eval datasets")
    tokenize_fn = lambda ex: tokenize_supervised_example(
        ex,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_assistant_tokens=args.max_assistant_tokens,
        system_prompt=args.system_prompt,
        disable_thinking=args.disable_thinking,
    )

    train_dataset = raw_train.map(
        tokenize_fn,
        remove_columns=raw_train.column_names,
        desc="Tokenizing train",
    )
    eval_dataset = raw_eval.map(
        tokenize_fn,
        remove_columns=raw_eval.column_names,
        desc="Tokenizing eval",
    )
    train_sample_weights, sampling_stats = build_sampling_weights(raw_train, args)
    write_json(output_dir / "sampling_stats.json", sampling_stats)
    log(json.dumps(sampling_stats, ensure_ascii=False, indent=2))

    collator = LeftPadCollator(pad_token_id=tokenizer.pad_token_id)

    report_to = args.report_to if args.report_to else []
    if args.run_name is None:
        args.run_name = output_dir.name

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=args.run_name,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        tf32=True,
        logging_steps=args.logging_steps,
        evaluation_strategy=args.eval_strategy,
        eval_steps=args.eval_steps if args.eval_strategy == "steps" else None,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps if args.save_strategy == "steps" else None,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=(args.eval_strategy != "no" and args.save_strategy == args.eval_strategy),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to=report_to,
        optim=args.optim,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    callbacks = []
    if args.eval_strategy != "no" and args.early_stopping_patience > 0 and args.save_strategy == args.eval_strategy:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))

    trainer = WeightedSamplingTrainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if args.eval_strategy != "no" else None,
        data_collator=collator,
        tokenizer=tokenizer,
        callbacks=callbacks,
        train_sample_weights=train_sample_weights,
    )

    run_manifest = {
        "model_id": args.model_id,
        "dataset_id": args.dataset_id,
        "dataset_split": args.dataset_split,
        "seed": args.seed,
        "val_size": args.val_size,
        "max_length": args.max_length,
        "max_assistant_tokens": args.max_assistant_tokens,
        "disable_thinking": args.disable_thinking,
        "system_prompt": args.system_prompt,
        "target_preset": args.target_preset,
        "target_modules": target_modules,
        "matched_target_modules_count": len(found),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "use_rslora": args.use_rslora,
        "use_dora": args.use_dora,
        "force_torch_mamba": args.force_torch_mamba,
        "sampling_mode": args.sampling_mode,
        "sampling_strength": args.sampling_strength,
        "sampling_stats": sampling_stats,
        "training": {
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "per_device_eval_batch_size": args.per_device_eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "num_train_epochs": args.num_train_epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "lr_scheduler_type": args.lr_scheduler_type,
            "optim": args.optim,
        },
        "token_length_stats": stats_payload,
    }
    write_json(output_dir / "run_manifest.json", run_manifest)

    log("Starting training")
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output_dir / "adapter"))
    tokenizer.save_pretrained(str(output_dir / "adapter"))

    metrics = train_result.metrics.copy()
    if args.eval_strategy != "no":
        eval_metrics = trainer.evaluate()
        metrics.update(eval_metrics)
    if "eval_loss" in metrics:
        try:
            metrics["eval_perplexity"] = float(math.exp(metrics["eval_loss"]))
        except OverflowError:
            metrics["eval_perplexity"] = float("inf")
    write_json(output_dir / "metrics.json", metrics)
    log(json.dumps(metrics, ensure_ascii=False, indent=2))

    merged_dir: Path | None = None
    if args.merge_and_save:
        log("Attempting merge_and_unload")
        try:
            if isinstance(trainer.model, PeftModel):
                merged = trainer.model.merge_and_unload()
                merged_dir = output_dir / "merged"
                merged.save_pretrained(str(merged_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(merged_dir))
                log(f"Merged model saved to {merged_dir}")
            else:
                log("merge_and_save requested, but trainer.model is not a PeftModel. Skipping.")
        except Exception as e:
            log(f"Merge failed: {type(e).__name__}: {e}")

    log("Generating sanity samples")
    try:
        gen_model = trainer.model
        gen_model.config.use_cache = True
        generate_sanity_samples(
            model=gen_model,
            tokenizer=tokenizer,
            raw_eval_dataset=raw_eval,
            output_path=output_dir / "sanity_generations.jsonl",
            system_prompt=args.system_prompt,
            disable_thinking=args.disable_thinking,
            max_new_tokens=args.sanity_max_new_tokens,
            num_samples=args.num_sanity_samples,
        )
    finally:
        trainer.model.config.use_cache = False

    write_harness_helper(output_dir, merged_dir)
    log("Done")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Interrupted")
        sys.exit(130)
