#!/usr/bin/env python3
"""
Extractor DPO 训练脚本（v4 - Bench Score 版）
=============================================
基座模型: SFT 训练后的 LoRA adapter (extractor_sft)
任务:     在 SFT 基础上用 DPO 进一步对齐
数据:     extractor_gold_pref_v2.jsonl（由 build_extractor_gold_pref.py 生成）

【数据格式】
  - prompt   : apply_chat_template(system+user)，末尾 <|im_start|>assistant\\n
  - chosen   : 仅 assistant 补全（gold JSON）
  - rejected : 仅 assistant 补全（模型真实输出，bench 综合得分低）
  - rejected_reason : [BENCH] 格式的详细错误说明
  - bench_metrics   : 各维度得分字典

【v4 相比 v3 的改变】
- 用 Bench 综合得分（12项，4维度）替代纯 schema validator 选 rejected
- 主要针对变量覆盖度（B 维度，权重 0.45）进行对齐
- rejected 包含更多语义层面的错误（变量遗漏、类型错误等）
- 不依赖 LLM Judge API，服务器可直接运行

用法:
  python step4_dpo_extractor.py \\
    --model_dir   /root/autodl-tmp/models/Qwen/Qwen2.5-7B-Instruct \\
    --adapter_dir /root/autodl-tmp/output/extractor_sft \\
    --output_dir  /root/autodl-tmp/output/extractor_dpo_v4 \\
    --data_file   /root/processed/extractor_gold_pref_v2.jsonl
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
DATA_FILE = BASE_DIR / "processed" / "extractor_gold_pref_v2.jsonl"

# ── DPO 超参 ──────────────────────────────────────────────────────────────────
DPO_ARGS = dict(
    num_train_epochs            = 1,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 8,
    learning_rate               = 2e-5,
    lr_scheduler_type           = "cosine",
    warmup_steps                = 30,
    bf16                        = True,
    tf32                        = True,
    gradient_checkpointing      = True,
    logging_steps               = 5,
    save_strategy               = "steps",
    save_steps                  = 50,
    save_total_limit            = 2,
    dataloader_num_workers      = 0,
    report_to                   = "none",
    beta                        = 0.1,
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
    直接加载 extractor_gold_pref.jsonl。
    格式已与 formalizer_gold_pref.jsonl 对齐，无需额外处理。
    """
    raw = load_jsonl(path)
    records = [
        {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in raw
    ]
    dataset = Dataset.from_list(records)

    # ── 格式校验 ──────────────────────────────────────────────────────────────
    print("\n  [数据格式校验] 前 3 条样本预览：")
    for i in range(min(3, len(dataset))):
        p = dataset[i]["prompt"]
        c = dataset[i]["chosen"]
        r = dataset[i]["rejected"]
        print(f"  样本 {i+1}:")
        print(f"    prompt  末尾 60 字符: ...{repr(p[-60:])}")
        print(f"    chosen  前 60 字符:   {repr(c[:60])}")
        print(f"    rejected 前 60 字符:  {repr(r[:60])}")
        assert "<|im_start|>assistant" in p[-30:], \
            f"样本 {i+1} prompt 末尾未找到 assistant 标记，格式有误！"
        assert not c.startswith(p[:20]), \
            f"样本 {i+1} chosen 包含 prompt 前缀，格式有误！"
    print("  格式校验通过 ✓\n")

    # 错误类型分布（支持 [BENCH] 和 [SCHEMA] 格式）
    import re as _re
    err_types = {}
    for r in raw:
        reason = r.get("rejected_reason", "")
        # [BENCH] 格式：提取第一个问题描述
        m = _re.search(r"\[(?:BENCH|SCHEMA|JUDGE)[^\]]*\]\s*(.{0,50})", reason)
        key = m.group(1).strip() if m else reason[:50]
        # 截断到 "; " 前（只取第一个问题）
        key = key.split(";")[0].strip()[:45]
        err_types[key] = err_types.get(key, 0) + 1
    print("  Rejected 主要问题 Top-8：")
    for k, v in sorted(err_types.items(), key=lambda x: -x[1])[:8]:
        print(f"    {v:3d}x  {k}")
    # rejected 平均得分
    scores = [r.get("score_rejected", r.get("bench_metrics", {}).get("score", 0.0)) for r in raw]
    avg_score = sum(scores) / len(scores) if scores else 0.0
    print(f"  rejected 平均得分: {avg_score:.3f}")
    print()

    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",   required=True)
    parser.add_argument("--adapter_dir", required=True, help="SFT LoRA adapter 路径")
    parser.add_argument("--output_dir",  default=str(BASE_DIR / "output" / "extractor_dpo_v4"))
    parser.add_argument("--data_file",   default=str(DATA_FILE),
                        help="覆盖默认数据路径（可选）")
    parser.add_argument("--epochs",      type=int,   default=1)
    parser.add_argument("--beta",        type=float, default=0.1)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data_file)
    if not data_path.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {data_path}\n"
            "请先运行: python build_extractor_gold_pref.py --model_dir ... --adapter_dir extractor_sft\n"
            "生成 extractor_gold_pref.jsonl 后再运行本脚本"
        )

    # ── 加载 tokenizer ────────────────────────────────────────────────────────
    print(f"[1/4] 加载 tokenizer: {args.adapter_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── 加载基座模型 + SFT adapter ────────────────────────────────────────────
    print(f"[2/4] 加载模型 + SFT adapter: {args.model_dir}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype       = torch.bfloat16,
        device_map        = "auto",
        trust_remote_code = True,
    )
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
        ref_model        = None,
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
