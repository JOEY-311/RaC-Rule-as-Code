# LexCatala: Chinese Legal Text Formalization via Rules-as-Code

> Converting Chinese law articles into executable [Catala](https://catala-lang.org/) code using a two-stage LLM pipeline (Extractor → Formalizer), trained with SFT and DPO.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Model Weights](#model-weights)
- [Data](#data)
- [Reproduce: Step-by-Step](#reproduce-step-by-step)
- [Evaluation](#evaluation)
- [Results](#results)
- [Demo Server](#demo-server)

---

## Overview

LexCatala implements a two-module pipeline:

```
Chinese Law Article
      │
      ▼
┌─────────────┐   Qwen2.5-7B-Instruct (SFT→DPO)
│  Extractor  │──► Structured JSON (variables, types, rules)
└─────────────┘
      │
      ▼
┌─────────────┐   Qwen2.5-Coder-7B (SFT→DPO)
│  Formalizer │──► Catala source code
└─────────────┘
      │
      ▼
  Catala Compiler (verification)
```

**Dataset**: 1,465 Chinese law articles from 4 statutes (民法典, 个人所得税法, 税收征管法, 劳动合同法), each paired with a human-annotated structured JSON and Catala code.

---

## Repository Structure

```
LexCatala/
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── README.md                      # Data construction docs (read this first)
│   ├── train/
│   │   ├── sft_extractor_train.jsonl  # 1,173 samples, Extractor SFT
│   │   ├── sft_formalizer_train.jsonl # 1,173 samples, Formalizer SFT
│   │   └── sft_e2e_train.jsonl        # 1,173 samples, E2E baseline
│   ├── test/
│   │   ├── sft_extractor_test.jsonl   # 292 samples, held-out
│   │   ├── sft_formalizer_test.jsonl  # 292 samples, held-out
│   │   └── sft_e2e_test.jsonl         # 292 samples, held-out
│   └── dpo/
│       ├── extractor_gold_pref_v2.jsonl  # DPO pairs (Bench score, gap≥0.10)
│       └── formalizer_gold_pref.jsonl    # DPO pairs (compiler-verified, 268 pairs)
│
├── training/
│   ├── step1_data_processing.py       # Raw .md/.json → train/test JSONL
│   ├── step2_build_dpo_data.py        # Build DPO preference pairs
│   ├── step3_train_extractor_sft.py   # Extractor SFT (LoRA)
│   ├── step4_train_extractor_dpo.py   # Extractor DPO (β=0.1)
│   ├── step5_train_formalizer_dpo.py  # Formalizer DPO (β=0.1)
│   ├── step6_inference_pipeline.py    # Run full pipeline inference
│   ├── step7_train_e2e.py             # E2E baseline training
│   └── step8_inference_formalizer.py  # Formalizer-only inference
│
├── eval/
│   ├── extractor_bench.py    # Core Extractor metric functions (VSR/SSR/F1/etc.)
│   ├── eval_extractor.py     # Run Extractor evaluation on a predictions file
│   ├── eval_pipeline.py      # Run E2E pipeline evaluation (ChrF/BERT/TED)
│   └── eval_baselines.py     # Compare all models side-by-side
│
├── results/
│   ├── extractor/
│   │   ├── base_predictions.jsonl     # Base model (no fine-tuning)
│   │   ├── sft_predictions.jsonl      # After SFT
│   │   └── dpo_v4_predictions.jsonl   # After DPO (final)
│   └── baselines/
│       ├── baseline_extractor_gpt4o_mini_results.jsonl
│       ├── baseline_extractor_deepseek_results.jsonl
│       └── baseline_extractor_qwen_results.jsonl
│
├── demo/
│   ├── api_server.py   # FastAPI server (wraps both models)
│   └── runner.py       # Catala compiler subprocess wrapper
│
└── docs/
    └── evaluation_metrics.md   # Full metric definitions and formulas
```

---

## Environment Setup

### Requirements

| Component | Version |
|-----------|---------|
| Python    | 3.10+   |
| CUDA      | 12.1+   |
| PyTorch   | 2.2+    |

### Install

```bash
git clone https://github.com/<your-org>/LexCatala.git
cd LexCatala
pip install -r requirements.txt
```

### GPU Memory Requirements

| Task | Min VRAM | Recommended |
|------|----------|-------------|
| Extractor SFT training | 20 GB | 24 GB (RTX 3090/4090) |
| Formalizer SFT training | 20 GB | 24 GB |
| DPO training (either) | 24 GB | 32 GB (RTX 4080 Super / A100) |
| Inference (pipeline) | 14 GB | 16 GB |

> All training scripts use `bf16 + LoRA + gradient_checkpointing`. If OOM, reduce `per_device_train_batch_size` and increase `gradient_accumulation_steps` to keep effective batch size = 16.

### Training Time Estimates (single A100 80GB)

| Stage | Steps | Approx. Time |
|-------|-------|--------------|
| Extractor SFT | 219 | ~1.5 h |
| Extractor DPO | 360 | ~2.5 h |
| Formalizer SFT | ~300 | ~2 h |
| Formalizer DPO | ~200 | ~1.5 h |

---

## Model Weights

Model weights are **not included** in this repository due to size. To reproduce results, train from scratch using the provided scripts and data (see [Reproduce](#reproduce-step-by-step)).

Base models required (download from HuggingFace):
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) — for Extractor
- [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) — for Formalizer

```bash
# Download base models (requires ~28GB disk space total)
python training/download_models.py
```

This saves models to `models/Qwen2.5-7B-Instruct/` and `models/Qwen2.5-Coder-7B-Instruct/`.

---

## Data

See [data/README.md](data/README.md) for full data construction pipeline.

**Quick stats:**

| Split | Samples | Catala chars | Catala lines |
|-------|---------|-------------|-------------|
| Train | 1,173 | 1,125,851 | 45,266 |
| Test | 292 | 279,515 | 11,283 |
| **Total** | **1,465** | **1,405,366** | **56,549** |

Covered statutes:
- 中华人民共和国民法典 (Civil Code, ~51.5% of dataset)
- 个人所得税法 (Individual Income Tax Law)
- 税收征收管理法 (Tax Administration Law)
- 劳动合同法 (Labor Contract Law)

---

## Reproduce: Step-by-Step

### 0. Prerequisites

```bash
# Download base models
python training/download_models.py

# Verify GPU
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory // 1e9, 'GB')"
```

### 1. Data Preparation (optional — data already in `data/`)

```bash
# Re-generate train/test splits from raw dataset
python training/step1_data_processing.py

# Build DPO preference pairs (requires SFT model from step 3)
python training/step2_build_dpo_data.py
```

### 2. Train Extractor

```bash
# 2a. SFT (~1.5h on A100)
python training/step3_train_extractor_sft.py \
    --model_dir  models/Qwen2.5-7B-Instruct \
    --output_dir models/extractor_sft

# 2b. DPO (~2.5h on A100)
python training/step4_train_extractor_dpo.py \
    --model_dir   models/Qwen2.5-7B-Instruct \
    --adapter_dir models/extractor_sft \
    --output_dir  models/extractor_dpo \
    --data_file   data/dpo/extractor_gold_pref_v2.jsonl
```

### 3. Train Formalizer

```bash
# 3a. SFT
python training/step3_train_extractor_sft.py \
    --model_dir  models/Qwen2.5-Coder-7B-Instruct \
    --data_train data/train/sft_formalizer_train.jsonl \
    --data_test  data/test/sft_formalizer_test.jsonl \
    --output_dir models/formalizer_sft

# 3b. DPO
python training/step5_train_formalizer_dpo.py \
    --model_dir   models/Qwen2.5-Coder-7B-Instruct \
    --adapter_dir models/formalizer_sft \
    --output_dir  models/formalizer_dpo \
    --data_file   data/dpo/formalizer_gold_pref.jsonl
```

### 4. Run Inference

```bash
# Extractor only
python training/step5_inference_extractor.py \
    --model_dir   models/Qwen2.5-7B-Instruct \
    --adapter_dir models/extractor_dpo \
    --test_file   data/test/sft_extractor_test.jsonl \
    --output_file results/extractor/my_predictions.jsonl

# Full pipeline (Extractor → Formalizer)
python training/step6_inference_pipeline.py \
    --extractor_dir models/extractor_dpo \
    --formalizer_dir models/formalizer_dpo \
    --test_file data/test/sft_formalizer_test.jsonl \
    --output_file results/pipeline_predictions.jsonl
```

### 5. Evaluate

```bash
# Extractor metrics (VSR / SSR / IPF1 / OPF1 / TypeAcc / RuleScore / DollarOK)
python eval/eval_extractor.py \
    --pred_file results/extractor/my_predictions.jsonl

# Pipeline metrics (CBR / ChrF / BERTScore / TED)
python eval/eval_pipeline.py \
    --pred_file results/pipeline_predictions.jsonl

# Compare all models side-by-side
python eval/eval_baselines.py

# Run an LLM API baseline on the E2E test set (e.g. DeepSeek, GPT-4o-mini)
export OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
python eval/eval_e2e_baseline.py --model deepseek/deepseek-v4-flash
python eval/eval_e2e_baseline.py --model openai/gpt-4o-mini
python eval/eval_e2e_baseline.py --model qwen/qwen3.5-flash:free --skip_bert
```

---

## Evaluation

Metrics are defined in detail in [docs/evaluation_metrics.md](docs/evaluation_metrics.md).

### Extractor Metrics

| Metric | Definition |
|--------|-----------|
| **VSR** | JSON Syntax Valid Rate — can the output be parsed as valid JSON? |
| **SSR** | Schema Structure Success Rate — does it satisfy the 4-field schema + DEFAULT rule? |
| **IPF1** | Input variable name F1 (exact + fuzzy Jaccard≥0.7 matching) |
| **OPF1** | Output variable name F1 |
| **TypeAcc** | Type annotation accuracy for name-matched variables |
| **RuleScore** | Rule count similarity: min(pred,gold)/max(pred,gold) |
| **DollarOK** | Currency symbol check (¥ not $) |

### Formalizer / Pipeline Metrics

| Metric | Definition |
|--------|-----------|
| **CBR** | Code Block Rate — output contains `declaration scope` and `scope` |
| **ChrF** | Character n-gram F-score (sacrebleu, β=2) |
| **BERTScore-F1** | Semantic similarity (bert-base-chinese) |
| **TED** | Normalized token edit distance (lower is better) |

---

## Results

### Extractor Benchmark

| Model | VSR | SSR | IPF1 | OPF1 | TypeAcc | RuleScore | DollarOK |
|-------|-----|-----|------|------|---------|-----------|---------|
| GPT-4o-mini (zero-shot) | 100% | - | - | - | - | - | - |
| DeepSeek-V4-Flash (zero-shot) | 84.25% | - | - | - | - | - | - |
| Qwen3.5-Flash (zero-shot) | 17.81% | - | - | - | - | - | - |
| **Ours (DPO)** | **100%** | - | - | - | - | - | - |

> Full results table: see `results/` and run `python eval/eval_baselines.py`

### Training Curves

![Extractor SFT](docs/sft_training_curve.png)
![Extractor DPO](docs/dpo_training_curve.png)

---

## Demo Server

Requires the Catala compiler (`catala` CLI) to be installed:

```bash
# Install Catala (via opam)
opam install catala

# Start API server
cd demo
uvicorn api_server:app --host 0.0.0.0 --port 8000

# Open browser
open http://localhost:8000
```

API endpoints:
- `POST /predict` — run full pipeline on a law article
- `POST /compile` — compile Catala code snippet
- `GET /health` — health check

---

## Citation

```bibtex
@misc{lexcatala2025,
  title   = {LexCatala: Chinese Legal Text Formalization via Rules-as-Code},
  year    = {2025},
  note    = {Course project, Natural Language Processing}
}
```

---

## License

Code: MIT License. Dataset annotations: CC BY 4.0.
