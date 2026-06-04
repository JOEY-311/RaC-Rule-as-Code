#!/usr/bin/env python3
"""
Extractor 推理脚本
==================
用训练好的 LoRA adapter 对测试集进行推理，输出结果到 jsonl 文件。

用法:
  python step5_inference_extractor.py \
    --model_dir /data/rac/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --adapter_dir /data/rac/output/extractor_dpo \
    --input_file /data/rac/processed/sft_extractor_test.jsonl \
    --output_file /data/rac/output/extractor_dpo_predictions.jsonl
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


def load_jsonl(path: Path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",    required=True)
    parser.add_argument("--adapter_dir",  default=None,
                        help="LoRA adapter 路径（不传则使用纯基座模型）")
    parser.add_argument("--sft_adapter_dir", default=None,
                        help="若推理 DPO 模型，需传入 SFT adapter 路径先合并")
    parser.add_argument("--input_file",  required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size",     type=int, default=4)
    args = parser.parse_args()

    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # ── 加载 tokenizer ────────────────────────────────────────────────────────
    tok_dir = args.adapter_dir or args.sft_adapter_dir or args.model_dir
    print(f"[1/3] 加载 tokenizer: {tok_dir}")
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"   # 推理时用 left padding

    # ── 加载模型 + adapter ────────────────────────────────────────────────────
    print(f"[2/3] 加载模型: {args.model_dir}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype       = torch.bfloat16,
        device_map        = "auto",
        trust_remote_code = True,
    )
    # 若是 DPO 模型，先合并 SFT adapter，再加载 DPO adapter
    if args.sft_adapter_dir:
        print(f"  合并 SFT adapter: {args.sft_adapter_dir}")
        base_model = PeftModel.from_pretrained(base_model, args.sft_adapter_dir)
        base_model = base_model.merge_and_unload()
    if args.adapter_dir:
        print(f"  加载 adapter: {args.adapter_dir}")
        base_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
        base_model = base_model.merge_and_unload()
    else:
        print("  无 adapter，使用纯基座模型推理")
    model = base_model
    model.eval()

    # ── 加载测试集 ────────────────────────────────────────────────────────────
    print(f"[3/3] 推理: {args.input_file}")
    records = load_jsonl(Path(args.input_file))
    print(f"  测试集: {len(records)} 条")

    results = []
    for i in tqdm(range(0, len(records), args.batch_size), desc="推理中"):
        batch = records[i : i + args.batch_size]

        # 构建 prompt（去掉 assistant 回复，只保留 system+user）
        prompts = []
        for rec in batch:
            msgs = [m for m in rec["messages"] if m["role"] != "assistant"]
            prompt = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts.append(prompt)

        # tokenize
        inputs = tokenizer(
            prompts,
            return_tensors    = "pt",
            padding           = True,
            truncation        = True,
            max_length        = 3072,
        ).to(model.device)

        # 推理
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens = args.max_new_tokens,
                do_sample      = False,   # greedy decoding，结果稳定
                temperature    = 1.0,
                pad_token_id   = tokenizer.pad_token_id,
                eos_token_id   = tokenizer.eos_token_id,
            )

        # 解码（只取新生成的部分）
        input_len = inputs["input_ids"].shape[1]
        for j, rec in enumerate(batch):
            generated_ids = outputs[j][input_len:]
            prediction = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            results.append({
                "id":         rec["id"],
                "law":        rec.get("law", ""),
                "article":    rec.get("article", ""),
                "meta_type":  rec.get("meta_type", ""),
                "prediction": prediction,
                "reference":  rec["messages"][-1]["content"],  # ground truth
            })

    # ── 保存结果 ──────────────────────────────────────────────────────────────
    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n完成！结果已保存到: {output_file}")
    print(f"共 {len(results)} 条预测结果")


if __name__ == "__main__":
    main()
