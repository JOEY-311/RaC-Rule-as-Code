#!/usr/bin/env python3
"""
Extractor SFT 训练脚本
======================
基座模型: DeepSeek-R1-Distill-Qwen-7B
任务:     法条原文 → Extractor JSON
训练方式: LoRA (全精度 bf16)，4080 32G 可直接运行

用法:
  python step3_train_extractor.py [--output_dir ./output/extractor_sft]

依赖:
  pip install transformers trl accelerate peft datasets bitsandbytes
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from trl import SFTTrainer, SFTConfig

# ── 路径配置 ──────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
MODEL_DIR   = BASE_DIR / "models" / "DeepSeek-R1-Distill-Qwen-7B"
DATA_DIR    = BASE_DIR / "processed"
TRAIN_FILE  = DATA_DIR / "sft_extractor_train.jsonl"
TEST_FILE   = DATA_DIR / "sft_extractor_test.jsonl"

# ── LoRA 超参 ─────────────────────────────────────────────────────────────────
LORA_CONFIG = LoraConfig(
    task_type      = TaskType.CAUSAL_LM,
    r              = 16,
    lora_alpha     = 32,
    lora_dropout   = 0.05,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    bias           = "none",
)

# ── 训练超参 ──────────────────────────────────────────────────────────────────
TRAIN_ARGS = dict(
    num_train_epochs            = 3,
    per_device_train_batch_size = 2,
    per_device_eval_batch_size  = 2,
    gradient_accumulation_steps = 8,
    learning_rate               = 2e-4,
    lr_scheduler_type           = "cosine",
    warmup_steps                = 50,
    bf16                        = True,
    tf32                        = True,
    gradient_checkpointing      = True,
    logging_steps               = 10,
    eval_strategy               = "steps",
    eval_steps                  = 100,
    save_strategy               = "steps",
    save_steps                  = 100,
    save_total_limit            = 3,
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    greater_is_better           = False,
    dataloader_num_workers      = 0,
    report_to                   = "none",
)

MAX_SEQ_LEN = 4096


def load_jsonl(path: Path) -> Dataset:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=str(BASE_DIR / "output" / "extractor_sft"))
    parser.add_argument("--model_dir",  default=str(MODEL_DIR))
    parser.add_argument("--epochs",     type=int, default=3)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 加载 tokenizer ────────────────────────────────────────────────────────
    print(f"[1/4] 加载 tokenizer: {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── 加载模型 ──────────────────────────────────────────────────────────────
    print(f"[2/4] 加载模型（bf16）: {args.model_dir}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype       = torch.bfloat16,
        device_map        = "auto",
        trust_remote_code = True,
    )
    model = get_peft_model(model, LORA_CONFIG)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # ── 加载并预处理数据集 ────────────────────────────────────────────────────
    print("[3/4] 加载数据集")
    train_ds = load_jsonl(TRAIN_FILE)
    test_ds  = load_jsonl(TEST_FILE)
    print(f"  训练集: {len(train_ds)} 条 | 验证集: {len(test_ds)} 条")

    def preprocess(example):
        example["text"] = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return example

    train_ds = train_ds.map(preprocess, remove_columns=train_ds.column_names)
    test_ds  = test_ds.map(preprocess,  remove_columns=test_ds.column_names)

    # ── 训练 ──────────────────────────────────────────────────────────────────
    print("[4/4] 开始训练")
    training_args = SFTConfig(
        **{**TRAIN_ARGS, "num_train_epochs": args.epochs},
        output_dir         = str(output_dir),
        dataset_text_field = "text",
        max_seq_length     = MAX_SEQ_LEN,
    )

    trainer = SFTTrainer(
        model            = model,
        processing_class = tokenizer,
        args             = training_args,
        train_dataset    = train_ds,
        eval_dataset     = test_ds,
    )

    trainer.train()

    # ── 保存 ──────────────────────────────────────────────────────────────────
    print(f"训练完成，保存 LoRA adapter → {output_dir}")
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print("Done.")


if __name__ == "__main__":
    main()
