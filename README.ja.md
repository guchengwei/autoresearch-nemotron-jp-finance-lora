# AutoResearch Nemotron JP Finance LoRA

[English README](README.md)

このリポジトリは、Andrej Karpathy の [autoresearch](https://github.com/karpathy/autoresearch) に着想を得て作っています。実験のループを短く保ち、処理の流れを追いやすくし、1 台のマシンで最初から最後まで再現できることを重視しています。

このリポジトリでは、次のような AutoResearch 型のワークフローを扱います。

- `nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese` を `Sakaji-Lab/JaFIn` で LoRA 微調整
- fork した `japanese-lm-fin-harness` submodule を固定して使う評価
- 実験ループを再現しやすい形で維持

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

## Leaderboard

固定 5 タスク契約でのスコアです。見やすさのため CHABSA は正規化 F1（÷1.5）で表示しています。`score_primary` では内部的に生の harness 値を使っています。

| Model | CHABSA F1† | CMA Basics acc | CPA Audit acc | FP2 acc | Sec.Sales acc | **score_primary** |
|---|---|---|---|---|---|---|
| GPT-5.2 Chat (API, OpenRouter)‡ | 0.958 | 0.789 | 0.403 | 0.792 | 0.702 | **0.8244** |
| Nemotron-Nano-9B-v2-Japanese + LoRA (iter16, best) | 0.925 | 0.553 | 0.328 | 0.406 | 0.684 | **0.6718** |
| GPT-5 Chat (API, OpenRouter)‡ | 0.942 | 0.737 | 0.133 | 0.427 | 0.632 | 0.6683 |
| Nemotron-Nano-9B-v2-Japanese (base) | 0.918 | 0.368 | 0.328 | 0.326 | 0.474 | 0.5747 |
| Nemotron-3-Super-120B (API, vLLM)‡ | 0.951 | 0.421 | 0.136 | 0.240 | 0.596 | 0.5640 |

† 正規化 macro F1 = harness の `f1` ÷ 1.5。`score_primary` では生の harness 値を使います。  
‡ API 経路のスコアは token loglikelihood ではなく応答テキスト照合ベースです。詳細は caveats を参照してください。

Per-run score snapshots: [`research/runs/`](research/runs/)

## 主な構成

- `program.md`: 研究ルールと運用契約をまとめたルート文書
- `scripts/`: 実装本体のシェルスクリプト
- `src/autoresearch_nemotron_jp/`: 実装本体の Python コード
- `research/`: 保存しているベンチマーク結果と実験ログ
- `japanese-lm-fin-harness/`: ルート直下に固定するベンチマーク用 harness submodule

## クイックスタート

1. submodule 付きでこのリポジトリを clone

```bash
git clone --recurse-submodules https://github.com/guchengwei/autoresearch-nemotron-jp-finance-lora.git
```

2. すでに submodule なしで clone 済みなら、固定された harness checkout を初期化

```bash
git submodule update --init --recursive
```

3. ベンチマーク環境を準備

```bash
bash scripts/setup_env.sh
```

## ローカル学習フロー

学習:

```bash
RUN_NAME=my_run bash scripts/run_train_jafin.sh --enable_thinking
```

merged checkpoint の評価:

```bash
RUN_NAME=my_run \
BENCH_MODE=merged \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash scripts/run_fin_benchmark.sh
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
bash scripts/run_train_jafin.sh \
  --enable_thinking \
  --save_strategy steps \
  --eval_strategy steps \
  --save_steps 20 \
  --eval_steps 20
```

次に checkpoint `100` を merged export します。

```bash
python src/autoresearch_nemotron_jp/train_jafin_nemotron_lora.py \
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
bash scripts/run_fin_benchmark.sh
```

補足:

- ベスト値は end-of-training ではなく、中間 checkpoint のピークです
- `research/current_best_benchmark.json` が比較用の canonical な accepted-best snapshot です

## 重要な注意点

- CHABSA の `f1` は通常の 0〜1 F1 ではありません。ハーネス内で `2class_adjusted_macro_f1_score_for_chabsa` が使われており、macro F1 を `1.5` 倍しています。
- このリポジトリの benchmark contract は upstream の `pfnet-research/japanese-lm-fin-harness` と完全一致ではありません。この repo では harness を fork [`guchengwei/japanese-lm-fin-harness`](https://github.com/guchengwei/japanese-lm-fin-harness) の submodule として固定し、AutoResearch で使ってきた task / dataset patch をそのまま保持しています。
  CHABSA では neutral・空 target・空 sentence・不正 label を [chabsa.py](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/datasets/chabsa/chabsa.py) で除外しています。
  CPA audit では表計算の値を正規化し、選択肢欠損や answer 不正の行を [cpa_audit.py](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/datasets/cpa/cpa_audit.py) で除外しています。
  さらに [cpa_audit.yaml](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/tasks/cpa_audit/cpa_audit.yaml), [fp2.yaml](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/tasks/fp2/fp2.yaml), [security_sales_1.yaml](/gen-ai/finance/japanese-lm-fin-harness/jlm_fin_eval/tasks/security_sales_1/security_sales_1.yaml) で `dataset_kwargs.trust_remote_code: true` を有効にしています。
- 公式の `japanese-lm-fin-harness` リーダーボードは、ローカル HF モデルと API 経由モデルを同じ表で扱っています。このリポジトリでも、外部 API を試すときはその公式運用に合わせます。
- ただし `japanese-lm-fin-harness/api_models.py` の API 経路は、選択肢ごとの真の token loglikelihood を比較していません。いったん回答文を生成させてから、その出力の中にどの選択肢文字列が現れたかで判定しています。
- そのため、API 結果は公式ハーネス準拠の比較値として扱えますが、ローカル HF の likelihood 評価と完全に同一条件の厳密比較ではありません。
- API ベンチマーク経路には、このリポジトリ側で小さな互換修正を入れています。`scripts/run_api_fin_benchmark.sh` は OpenAI 互換 provider をハーネス側の `openai` backend に正しく流し、必要なら `.env` から API key も読めるようにしました。さらに、固定した `japanese-lm-fin-harness/api_models.py` に、OpenAI 互換の routed model ID が tokenizer 選択や非 Azure endpoint の client 初期化で落ちないための互換パッチを入れています。

## API の補助評価

外部 API モデルを公式ハーネス準拠の条件でざっと試したいときは、`scripts/run_api_fin_benchmark.sh` を使えます。

例:

```bash
RUN_NAME=api_openrouter_sonnet \
API_PROVIDER=openrouter \
API_MODEL=anthropic/claude-sonnet-4 \
OPENROUTER_API_KEY=... \
bash scripts/run_api_fin_benchmark.sh
```
