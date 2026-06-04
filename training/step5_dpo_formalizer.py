#!/usr/bin/env python3
"""
Formalizer DPO 训练脚本
========================
基座模型: SFT 训练后的 LoRA adapter (formalizer_sft)
任务:     在 SFT 基础上用 DPO 进一步对齐，学习「编译通过 vs 编译失败」偏好
数据:     formalizer_gold_pref.jsonl（272 条，真实 Catala 编译器验证）

【数据格式说明】
formalizer_gold_pref.jsonl 的格式已经符合 TRL DPOTrainer 要求：
  - prompt   : 完整的 system+user 字符串（以 <|im_start|>assistant\n 结尾）
  - chosen   : 仅 assistant 的补全文本（编译通过的 Catala 代码）
  - rejected : 仅 assistant 的补全文本（编译失败的 Catala 代码）

因此无需额外的 chat template 处理，直接加载即可。

【与 extractor DPO 的区别】
extractor DPO 数据需要从 chosen_messages/rejected_messages 提取并截取，
formalizer_gold_pref.jsonl 已经预处理好，直接使用 prompt/chosen/rejected 字段。

用法:
  python step5_dpo_formalizer.py \
    --model_dir   /data/rac/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --adapter_dir /data/rac/output/formalizer_sft \
    --output_dir  /data/rac/output/formalizer_dpo

  # 自定义超参：
  python step5_dpo_formalizer.py \
    --model_dir   /data/rac/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --adapter_dir /data/rac/output/formalizer_sft \
    --output_dir  /data/rac/output/formalizer_dpo \
    --beta 0.05 --epochs 1
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig

# ── 路径配置 ──────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
DATA_FILE = BASE_DIR / "processed" / "formalizer_gold_pref.jsonl"

# ── DPO 超参 ──────────────────────────────────────────────────────────────────
# Formalizer 任务比 Extractor 复杂（生成 Catala 代码而非 JSON），
# beta 略高（0.1）以保持对编译规则的严格约束；epoch=1 避免过拟合
DPO_ARGS = dict(
    num_train_epochs            = 1,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 8,
    learning_rate               = 5e-5,
    lr_scheduler_type           = "cosine",
    warmup_steps                = 30,         # 数据量小（272条），warmup 短一些
    bf16                        = True,
    tf32                        = True,
    gradient_checkpointing      = True,
    logging_steps               = 5,
    save_strategy               = "steps",
    save_steps                  = 50,
    save_total_limit            = 2,
    dataloader_num_workers      = 0,
    report_to                   = "none",
    beta                        = 0.1,        # formalizer 保持稍高 beta，强化编译约束
)

# ── LoRA 配置（DPO 专用 adapter） ─────────────────────────────────────────────
LORA_CONFIG = LoraConfig(
    task_type      = TaskType.CAUSAL_LM,
    r              = 8,
    lora_alpha     = 16,
    lora_dropout   = 0.05,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    bias           = "none",
)


def load_jsonl(path: Path) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_dpo_dataset(path: Path) -> Dataset:
    """
    直接加载 formalizer_gold_pref.jsonl。
    数据格式已符合 TRL DPOTrainer 要求，无需额外的 chat template 处理。

    字段说明：
      prompt   : system+user 渲染后的字符串（末尾是 <|im_start|>assistant\\n）
      chosen   : 编译通过的 Catala 代码补全文本
      rejected : 编译失败的 Catala 代码补全文本（rejected_reason 含真实编译错误）
    """
    raw = load_jsonl(path)

    # 只取 DPOTrainer 需要的三个字段
    records = [
        {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in raw
    ]
    dataset = Dataset.from_list(records)

    # ── 快速格式校验（取前 3 条打印）─────────────────────────────────────────
    print("\n  [数据格式校验] 前 3 条样本预览：")
    for i in range(min(3, len(dataset))):
        p = dataset[i]["prompt"]
        c = dataset[i]["chosen"]
        r = dataset[i]["rejected"]
        print(f"  样本 {i+1}:")
        print(f"    prompt  末尾 60 字符: ...{repr(p[-60:])}")
        print(f"    chosen  前 60 字符:  {repr(c[:60])}")
        print(f"    rejected 前 60 字符: {repr(r[:60])}")
        # 校验：prompt 末尾应为 assistant turn 开始标记
        assert "<|im_start|>assistant" in p[-30:], \
            f"样本 {i+1} prompt 末尾未找到 assistant 开始标记，格式可能有误！"
        # 校验：chosen/rejected 不应包含 prompt 的开头
        assert not c.startswith(p[:20]), \
            f"样本 {i+1} chosen 包含 prompt 前缀，格式有误！"
    print("  格式校验通过 ✓\n")

    # 打印被拒绝原因统计
    error_types = {}
    for r in raw:
        reason = r.get("rejected_reason", "")
        if "[ERROR]" in reason:
            # 提取第一行 [ERROR] 关键词
            first_error = reason.split("\n")[0].replace("[ERROR]", "").strip()
            # 按前 40 字符分组
            key = first_error[:40]
            error_types[key] = error_types.get(key, 0) + 1
    print("  Rejected 编译错误类型 Top-5：")
    for k, v in sorted(error_types.items(), key=lambda x: -x[1])[:5]:
        print(f"    {v:3d}x  {k}")
    print()

    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",   required=True,
                        help="基座模型路径（DeepSeek-R1-Distill-Qwen-7B）")
    parser.add_argument("--adapter_dir", required=True,
                        help="formalizer SFT LoRA adapter 路径")
    parser.add_argument("--output_dir",  default=str(BASE_DIR / "output" / "formalizer_dpo"))
    parser.add_argument("--epochs",      type=int,   default=1)
    parser.add_argument("--beta",        type=float, default=0.1)
    parser.add_argument("--data_file",   default=str(DATA_FILE),
                        help="覆盖默认数据路径（可选）")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data_file)
    if not data_path.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {data_path}\n"
            "请从服务器下载 /root/RaC/runs/preferences/formalizer_gold_pref.jsonl"
        )

    # ── 加载 tokenizer ────────────────────────────────────────────────────────
    print(f"[1/4] 加载 tokenizer: {args.adapter_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── 加载基座模型 + SFT adapter ────────────────────────────────────────────
    print(f"[2/4] 加载模型 + Formalizer SFT adapter: {args.model_dir}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype       = torch.bfloat16,
        device_map        = "auto",
        trust_remote_code = True,
    )
    # merge SFT adapter → 在此基础上加 DPO LoRA
    print(f"  Merge SFT adapter: {args.adapter_dir}")
    model = PeftModel.from_pretrained(base_model, args.adapter_dir, is_trainable=False)
    model = model.merge_and_unload()
    model = get_peft_model(model, LORA_CONFIG)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # ── 加载并校验数据集 ──────────────────────────────────────────────────────
    print(f"[3/4] 加载 DPO 数据集: {data_path}")
    dpo_ds = build_dpo_dataset(data_path)
    print(f"  总计: {len(dpo_ds)} 条")

    # 切分训练/验证集（数据量小，验证集 10%≈27条）
    split    = dpo_ds.train_test_split(test_size=0.1, seed=42)
    train_ds = split["train"]
    eval_ds  = split["test"]
    print(f"  训练: {len(train_ds)} 条 | 验证: {len(eval_ds)} 条")

    # ── 训练 ──────────────────────────────────────────────────────────────────
    print("[4/4] 开始 DPO 训练")
    dpo_config = DPOConfig(
        **{**DPO_ARGS,
           "num_train_epochs": args.epochs,
           "beta":             args.beta},
        output_dir = str(output_dir),
    )

    trainer = DPOTrainer(
        model            = model,
        ref_model        = None,   # TRL 自动使用冻结的 pre-DPO 权重作为参考模型
        args             = dpo_config,
        train_dataset    = train_ds,
        eval_dataset     = eval_ds,
        processing_class = tokenizer,
    )

    trainer.train()

    # ── 保存 ──────────────────────────────────────────────────────────────────
    print(f"\nDPO 训练完成，保存 adapter → {output_dir}")
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print("Done.")


if __name__ == "__main__":
    main()
