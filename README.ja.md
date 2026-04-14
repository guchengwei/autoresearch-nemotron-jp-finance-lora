# AutoResearch Nemotron JP Finance LoRA

[English README](README.md)

Andrej Karpathy の [autoresearch](https://github.com/karpathy/autoresearch) に着想を得たリポジトリです。実験ループを短く保ち、処理の流れを追いやすくし、1 台のマシンで一通り再現できることを重視しています。

実装しているワークフロー:

- [`nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese) を [`Sakaji-Lab/JaFIn`](https://huggingface.co/datasets/Sakaji-Lab/JaFIn) で LoRA ファインチューニング
- fork した [`japanese-lm-fin-harness`](https://github.com/guchengwei/japanese-lm-fin-harness) を submodule として固定した状態で評価
- 実験ループを再現しやすい形で維持

## このリポジトリの使い方

- **エージェントで使う** — `program.md` をエージェントに渡し、次のイテレーションを実行させる。
- **手動で使う** — 下記の環境構築を済ませてから `program.md` のループ契約を読む。

固定ベンチマーク契約:

- `chabsa-1.0-0.2`
- `cma_basics-1.0-0.2.1`
- `cpa_audit-1.0-0.2.1`
- `fp2-1.0-0.2.1`
- `security_sales_1-1.0-0.2.1`

この研究ラインで現在採用しているベスト結果:

- run: `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`
- `score_primary=0.6718348877719228`
- ベースモデル: `0.5747012732006603`
- ベースからの改善幅: `+0.0971336145712625`

## リーダーボード

固定 5 タスク契約でのスコアです。見やすさのため CHABSA は正規化 F1（÷1.5）で表示しています。`score_primary` では内部的に生の harness 値（×1.5）を使っています。

`score_primary` = (`chabsa_f1` + `cma_basics_acc_norm` + `cpa_audit_acc_norm` + `fp2_acc_norm` + `security_sales_1_acc_norm`) ÷ 5

| Model | CHABSA F1† | CMA Basics acc | CPA Audit acc | FP2 acc | Sec.Sales acc | **score_primary** |
|---|---|---|---|---|---|---|
| GPT-5.2 Chat (API, OpenRouter)‡ | 0.958 | 0.789 | 0.403 | 0.792 | 0.702 | **0.8244** |
| Nemotron-Nano-9B-v2-Japanese + LoRA (iter16, best) | 0.925 | 0.553 | 0.328 | 0.406 | 0.684 | **0.6718** |
| GPT-5 Chat (API, OpenRouter)‡ | 0.942 | 0.737 | 0.133 | 0.427 | 0.632 | 0.6683 |
| Nemotron-Nano-9B-v2-Japanese (base) | 0.918 | 0.368 | 0.328 | 0.326 | 0.474 | 0.5747 |
| Nemotron-3-Super-120B (API, [vLLM](https://github.com/vllm-project/vllm))‡ | 0.951 | 0.421 | 0.136 | 0.240 | 0.596 | 0.5640 |

† 正規化 macro F1 = harness の `f1` ÷ 1.5。`score_primary` では生の harness 値を使います。  
‡ API 経路のスコアはトークン対数尤度ではなく応答テキスト照合ベースです。詳細は注意事項を参照してください。

実行ごとのスコアスナップショット: [`research/runs/`](research/runs/)

## 主な構成

- `program.md`: エージェントが読む研究ループの契約文書
- `scripts/`: 実装本体のシェルスクリプト
- `src/autoresearch_nemotron_jp/`: 実装本体の Python コード
- `research/`: 保存しているベンチマーク結果と実験ログ
- `japanese-lm-fin-harness/`: ルート直下に固定するベンチマーク用 harness submodule

## 環境変数

| 変数 | 必須 | 説明 |
|---|---|---|
| `HF_TOKEN` | はい | モデルが Hugging Face でゲート管理されているため必須 |
| `WANDB_PROJECT` | はい | W&B プロジェクト名 |
| `WANDB_ENTITY` | はい | W&B エンティティ名 |
| `CUDA_VISIBLE_DEVICES` | いいえ | デフォルト: `0` |
| `ROOT_DIR` | いいえ | スクリプト位置から自動検出。リポジトリ外から実行する場合のみ上書き |

`.env.example` を `.env` にコピーして値を設定してから各スクリプトを実行してください。

## クイックスタート

1. submodule 付きでクローン:

```bash
git clone --recurse-submodules https://github.com/guchengwei/autoresearch-nemotron-jp-finance-lora.git
```

2. すでに submodule なしでクローン済みなら:

```bash
git submodule update --init --recursive
```

3. ベンチマーク環境を準備:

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

このリポジトリで採用しているベストは以下の通りです。

- 学習系統: `attn_mamba_safe + enable_thinking + 2 epochs + lr=5e-5`
- 採用 checkpoint: `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`
- `score_primary=0.6718348877719228`
- ベースモデル: `0.5747012732006603`
- 改善幅: `+0.0971336145712625`

まず、安定していた source run を学習します:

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

次に checkpoint `100` を merged export します:

```bash
python src/autoresearch_nemotron_jp/train_jafin_nemotron_lora.py \
  --output_dir $ROOT_DIR/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
  --run_name iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
  --target_preset attn_mamba_safe \
  --enable_thinking \
  --skip_training \
  --merge_and_save \
  --merge_from_checkpoint $ROOT_DIR/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-100 \
  --num_sanity_samples 0
```

最後に merged export を評価します:

```bash
RUN_NAME=iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
BENCH_MODE=merged \
MODEL_PATH=$ROOT_DIR/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100/merged \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash scripts/run_fin_benchmark.sh
```

補足:

- ベスト値は学習終了時ではなく、中間 checkpoint（`checkpoint-100`）のピークです
- `research/current_best_benchmark.json` が比較用の canonical な accepted-best スナップショットです

## 重要な注意事項

- CHABSA の `f1` は通常の 0〜1 の F1 ではありません。harness 内で `2class_adjusted_macro_f1_score_for_chabsa` が使われており、macro F1 を 1.5 倍した値になります。1.0 を超えることがあるため注意してください。
- このリポジトリのベンチマーク契約は upstream の [`pfnet-research/japanese-lm-fin-harness`](https://github.com/pfnet-research/japanese-lm-fin-harness) と完全一致ではありません。この repo では harness を fork [`guchengwei/japanese-lm-fin-harness`](https://github.com/guchengwei/japanese-lm-fin-harness) の submodule として固定し、AutoResearch で使ってきたパッチを保持しています。
  CHABSA では neutral・空 target・空 sentence・不正 label を [chabsa.py](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/datasets/chabsa/chabsa.py) で除外しています。
  CPA audit では表計算の値を正規化し、選択肢欠損や answer 不正の行を [cpa_audit.py](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/datasets/cpa/cpa_audit.py) でスキップしています。
  [cpa_audit.yaml](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/tasks/cpa_audit/cpa_audit.yaml)・[fp2.yaml](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/tasks/fp2/fp2.yaml)・[security_sales_1.yaml](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/tasks/security_sales_1/security_sales_1.yaml) では `dataset_kwargs.trust_remote_code: true` を有効にしています。
- 公式の `japanese-lm-fin-harness` リーダーボードはローカル HF モデルと API 経由モデルを同一テーブルで扱っており、このリポジトリも同じ運用に従います。
- API 経路（`japanese-lm-fin-harness/api_models.py`）はトークンごとの対数尤度を比較する方式ではありません。まず応答テキストを生成し、その中にどの選択肢文字列が現れたかで判定します。そのため API スコアはローカル HF の尤度評価と厳密には同条件ではなく、公式 harness 準拠の参考値として扱ってください。
- API ベンチマーク経路にはこのリポジトリ側で互換修正を加えています。`scripts/run_api_fin_benchmark.sh` は OpenAI 互換 provider を harness 側の `openai` backend に流し、`.env` から API key も読めるようにしました。また固定した `japanese-lm-fin-harness/api_models.py` に、OpenAI 互換の routed model ID が tokenizer 選択や非 Azure endpoint の初期化で落ちないようにするパッチを入れています。
- iter16 のベストは学習終了時ではなく中間の `checkpoint-100` です。将来のランでも checkpoint スキャンが必要になる場合があります。
- harness が `result.json` ではなく `result_TIMESTAMP.json` を書き出すことがあります。`run_fin_benchmark.sh` は glob 検出でこれを処理しています。

## API による補助評価

`scripts/run_api_fin_benchmark.sh` を参照してください。フロンティア API モデルを同じベンチマーク契約で評価できます。
