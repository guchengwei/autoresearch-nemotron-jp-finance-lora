# AutoResearch Nemotron JP Finance LoRA

[English README](README.md)

このリポジトリは、Andrej Karpathy の [autoresearch](https://github.com/karpathy/autoresearch) に着想を得て作っています。実験のループを短く保ち、処理の流れを追いやすくし、1 台のマシンで最初から最後まで再現できることを重視しています。

このリポジトリでは、次のような AutoResearch 型のワークフローを扱います。

- `nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese` を `Sakaji-Lab/JaFIn` で LoRA 微調整
- 別途 clone した `japanese-lm-fin-harness` にローカルパッチを当てて使う評価
- ローカル merged checkpoint と API 経由の外部 LLM を同一 5 タスク契約で比較

現在の固定ベンチマーク契約:

- `chabsa-1.0-0.2`
- `cma_basics-1.0-0.2.1`
- `cpa_audit-1.0-0.2.1`
- `fp2-1.0-0.2.1`
- `security_sales_1-1.0-0.2.1`

この研究ラインで現在採用しているベスト結果:

- run: `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`
- `score_primary=0.6718348877719228`
- base model: `0.5747012732006603`
- base からの改善幅: `+0.0971336145712625`

## 主な構成

- `program.md`: 研究ルールと運用契約をまとめたルート文書
- `scripts/`: 実装本体のシェルスクリプト
- `src/autoresearch_nemotron_jp/`: 実装本体の Python コード
- `research/`: 保存しているベンチマーク結果と実験ログ
- `run_train_jafin.sh`、`47_run_fin_benchmark.sh`、`48_run_api_fin_benchmark.sh` などのルート直下ファイル: 既存コマンドを壊さないための互換ラッパー
- `japanese-lm-fin-harness/`: ルート直下に置くベンチマーク用 harness

## クイックスタート

1. このリポジトリを clone
2. ベンチマーク用 harness を隣に clone するか、`BENCHMARK_REPO_DIR` を明示指定

```bash
git clone https://github.com/pfnet-research/japanese-lm-fin-harness.git
```

3. この研究で使った評価契約をそのまま再現したい場合は、手元で harness パッチを適用
4. ベンチマーク環境を準備

```bash
bash 46_setup_nemotron9b_jafin_env.sh
```

5. API 評価を使う場合は `.env.example` を `.env` にコピーして鍵を設定

## ローカル学習フロー

学習:

```bash
RUN_NAME=my_run bash run_train_jafin.sh --enable_thinking
```

merged checkpoint の評価:

```bash
RUN_NAME=my_run \
BENCH_MODE=merged \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash 47_run_fin_benchmark.sh
```

## 現在のベスト再現手順

このリポジトリで現在採用しているベストは次のとおりです。

- 学習系統: `attn_mamba_safe + enable_thinking + 2 epochs + lr=5e-5`
- 採用 checkpoint: `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`
- `score_primary=0.6718348877719228`
- base model: `0.5747012732006603`
- base からの改善幅: `+0.0971336145712625`

再現時に重要なのは、学習終了時の checkpoint ではなく、中間の checkpoint `100` を export して評価することです。

まず、安定していた source run を学習します。

```bash
RUN_NAME=scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20 \
WANDB_ENTITY=gu-c \
TARGET_PRESET=attn_mamba_safe \
FORCE_TORCH_MAMBA=0 \
NUM_EPOCHS=2 \
LEARNING_RATE=5e-5 \
bash run_train_jafin.sh \
  --enable_thinking \
  --save_strategy steps \
  --eval_strategy steps \
  --save_steps 20 \
  --eval_steps 20
```

次に checkpoint `100` を merged export します。

```bash
python train_jafin_nemotron_lora.py \
  --output_dir /gen-ai/finance/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
  --run_name iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
  --target_preset attn_mamba_safe \
  --enable_thinking \
  --skip_training \
  --merge_and_save \
  --merge_from_checkpoint /gen-ai/finance/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-100 \
  --num_sanity_samples 0
```

最後に、merged export を評価します。

```bash
RUN_NAME=iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
BENCH_MODE=merged \
MODEL_PATH=/gen-ai/finance/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100/merged \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash 47_run_fin_benchmark.sh
```

補足:

- ベスト値は end-of-training ではなく、中間 checkpoint のピークです
- `research/current_best_benchmark.json` が比較用の canonical な accepted-best snapshot です

## API モデル評価フロー

`japanese-lm-fin-harness` には API アダプタが既に入っています。`48_run_api_fin_benchmark.sh` はその経路を、ローカル評価と同じ出力構成と採点フローで使えるようにしたラッパーです。

OpenAI 例:

```bash
RUN_NAME=api_gpt52 \
API_PROVIDER=openai \
API_MODEL=gpt-5.2 \
bash 48_run_api_fin_benchmark.sh
```

OpenRouter 例:

```bash
RUN_NAME=api_openrouter_sonnet \
API_PROVIDER=openrouter \
API_MODEL=anthropic/claude-sonnet-4 \
OPENROUTER_API_KEY=... \
bash 48_run_api_fin_benchmark.sh
```

Anthropic 例:

```bash
RUN_NAME=api_claude_sonnet4 \
API_PROVIDER=anthropic \
API_MODEL=claude-sonnet-4-20250514 \
bash 48_run_api_fin_benchmark.sh
```

NVIDIA API Catalog / OpenAI 互換 endpoint 例:

```bash
RUN_NAME=api_nemotron_super \
API_PROVIDER=nvidia-openai \
API_MODEL=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 \
SELFHOSTED_API_BASE=https://integrate.api.nvidia.com/v1 \
bash 48_run_api_fin_benchmark.sh
```

よく使う設定:

- `API_MAX_GEN_TOKS=256`
- `API_BASE_URL=...`
- `BASELINE_JSON=/path/to/baseline.json`
- `BENCH_WANDB_LOG=0`

## 重要な注意点

- CHABSA の `f1` は通常の 0〜1 F1 ではありません。ハーネス内で `2class_adjusted_macro_f1_score_for_chabsa` が使われており、macro F1 を `1.5` 倍しています。
- `japanese-lm-fin-harness/api_models.py` の API 評価は真の token loglikelihood ではありません。生成テキストの中から選択肢文字列をマッチさせて multiple-choice を解いています。
- そのため、ローカル HF 評価と API 評価は同じハーネス上で比較できますが、API 側は logprob 評価の厳密な代替ではなく、生成ベースの近似です。

## GitHub 公開向けメモ

`.gitignore` により、生成済みの outputs、logs、wandb、ローカル環境、秘密情報はコミット対象から外れるようにしています。

候補リポジトリ名:

- `autoresearch-nemotron-jp-finance-lora`

大きいベンチマーク成果物は `outputs/` を直接コミットせず、Release や外部ストレージに分けて扱う運用を推奨します。
