#!/usr/bin/env python3
"""
Formalizer 推理脚本
===================
用训练好的 Formalizer LoRA adapter 对 sft_formalizer_test.jsonl 进行推理。
输出格式与 step5 相同（prediction + reference），可直接接入现有评测 notebook。

用法:
  python step8_inference_formalizer.py \
    --model_dir      /data/rac/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --adapter_dir    /data/rac/output/formalizer_sft \
    --input_file     /data/rac/processed/sft_formalizer_test.jsonl \
    --output_file    /data/rac/output/formalizer_sft_predictions.jsonl

  # DPO 模型（先 merge SFT adapter）:
  python step8_inference_formalizer.py \
    --model_dir      /data/rac/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --adapter_dir    /data/rac/output/formalizer_dpo \
    --sft_adapter_dir /data/rac/output/formalizer_sft \
    --input_file     /data/rac/processed/sft_formalizer_test.jsonl \
    --output_file    /data/rac/output/formalizer_dpo_predictions.jsonl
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
    parser.add_argument("--model_dir",      required=True)
    parser.add_argument("--adapter_dir",    required=True)
    parser.add_argument("--sft_adapter_dir", default=None,
                        help="若推理 DPO 模型，需传入 SFT adapter 路径先合并")
    parser.add_argument("--input_file",     required=True)
    parser.add_argument("--output_file",    required=True)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size",     type=int, default=4)
    args = parser.parse_args()

    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] 加载 tokenizer: {args.adapter_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"[2/3] 加载模型 + adapter")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype       = torch.bfloat16,
        device_map        = "auto",
        trust_remote_code = True,
    )
    if args.sft_adapter_dir:
        print(f"  先合并 SFT adapter: {args.sft_adapter_dir}")
        base_model = PeftModel.from_pretrained(base_model, args.sft_adapter_dir)
        base_model = base_model.merge_and_unload()
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model = model.merge_and_unload()
    model.eval()

    print(f"[3/3] 推理: {args.input_file}")
    records = load_jsonl(Path(args.input_file))
    print(f"  测试集: {len(records)} 条")

    results = []
    for i in tqdm(range(0, len(records), args.batch_size), desc="推理中"):
        batch = records[i: i + args.batch_size]

        prompts = []
        for rec in batch:
            msgs = [m for m in rec["messages"] if m["role"] != "assistant"]
            prompt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
            )
            prompt += "<think>\n\n</think>\n\n"
            prompts.append(prompt)

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3072,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens = args.max_new_tokens,
                do_sample      = False,
                temperature    = 1.0,
                pad_token_id   = tokenizer.pad_token_id,
                eos_token_id   = tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        for j, rec in enumerate(batch):
            gen_ids    = outputs[j][input_len:]
            prediction = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            results.append({
                "id":        rec["id"],
                "law":       rec.get("law", ""),
                "article":   rec.get("article", ""),
                "meta_type": rec.get("meta_type", ""),
                "prediction": prediction,
                "reference":  rec["messages"][-1]["content"],
            })

    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n完成！结果已保存到: {output_file}（共 {len(results)} 条）")


if __name__ == "__main__":
    main()
