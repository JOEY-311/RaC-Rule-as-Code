#!/usr/bin/env python3
"""
Pipeline 串联推理脚本
====================
Extractor 模型 → JSON → Formalizer 模型 → Catala 代码
直接在 sft_e2e_test.jsonl 上推理，输出可与 E2E 模型对比。

用法（在服务器上运行）:
  python step6_inference_pipeline.py \
    --ext_model_dir     /root/autodl-tmp/models/Qwen/Qwen2.5-7B-Instruct \
    --ext_adapter_dir   /root/autodl-tmp/output/extractor_dpo_v4 \
    --ext_sft_adapter   /root/autodl-tmp/output/extractor_sft \
    --form_model_dir    /root/autodl-tmp/models/Qwen/Qwen2.5-Coder-7B-Instruct \
    --form_adapter_dir  /root/autodl-tmp/output/formalizer_dpo_metric_relaxed \
    --form_sft_adapter  /root/autodl-tmp/output/formalizer_sft \
    --input_file        /root/autodl-tmp/processed/sft_e2e_test.jsonl \
    --output_file       /root/autodl-tmp/output/pipeline_predictions.jsonl

说明:
  - --ext_model_dir   / --form_model_dir   分别指定 Extractor 和 Formalizer 使用的基座模型
  - --ext_sft_adapter / --form_sft_adapter 若传入则视为 DPO 模型，先 merge SFT adapter 再 load DPO adapter
  - 若只传 ext_adapter_dir 不传 ext_sft_adapter，则直接加载该 adapter（SFT 模型）
  - 两个模型按顺序串联：extractor 输出的纯文本 JSON 直接作为 formalizer 的 user content
"""

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# ── Extractor / Formalizer 的 system prompt（与训练时完全一致）─────────────────
EXT_SYSTEM = (
    "你是精通中国法律逻辑和 Catala 语言的法律形式化专家。"
    "请将用户提供的中文法条原文转化为结构化的 Extractor JSON 格式。"
    "输出必须是合法的 JSON，包含 meta、inputs、outputs、rules 四个顶层字段；"
    "每条 rule 须包含 condition 与 results，且须以 DEFAULT 规则兜底。"
)

FORM_SYSTEM = (
    "你是精通 Catala 编程语言和中国法律逻辑的代码生成专家。"
    "请将用户提供的法律逻辑 JSON（Extractor 格式）转化为可执行的 Catala 代码。"
    "输出须严格遵循 Catala 语法：使用 > 逐段引用原始法条，"
    "包含完整的 declaration scope 声明与 scope 实现，"
    "money 类型须带 ¥ 符号，每个条件规则须补充反向兜底规则。"
)


def load_jsonl(path: Path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_model(model_dir: str, adapter_dir: str, sft_adapter_dir: str = None):
    """加载基座 + (可选) SFT adapter + DPO adapter，返回 merged model + tokenizer"""
    print(f"  加载 tokenizer: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"  加载基座模型: {model_dir}")
    base = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if sft_adapter_dir:
        print(f"  合并 SFT adapter: {sft_adapter_dir}")
        base = PeftModel.from_pretrained(base, sft_adapter_dir)
        base = base.merge_and_unload()

    print(f"  加载 adapter: {adapter_dir}")
    model = PeftModel.from_pretrained(base, adapter_dir)
    model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


def batch_generate(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    """批量生成，返回新生成的文本列表"""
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
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    results = []
    for i in range(len(prompts)):
        gen_ids = outputs[i][input_len:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        results.append(text)
    return results


def make_prompt(tokenizer, system: str, user: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt


def extract_user_content(rec: dict) -> str:
    """从 sft_e2e_test 的 user message 中提取法条原文（去掉 prompt 前缀）"""
    for m in rec["messages"]:
        if m["role"] == "user":
            text = m["content"]
            # e2e test 的 user prompt 前缀
            prefix = "请将以下法条直接转化为 Catala 代码：\n\n"
            return text.replace(prefix, "", 1)
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ext_model_dir",    required=True, help="Extractor 基座模型路径（Qwen2.5-7B-Instruct）")
    parser.add_argument("--form_model_dir",   required=True, help="Formalizer 基座模型路径（Qwen2.5-Coder-7B-Instruct）")
    parser.add_argument("--ext_adapter_dir",  required=True, help="Extractor adapter 路径")
    parser.add_argument("--ext_sft_adapter",  default=None,  help="若 extractor 是 DPO，先 merge 这个 SFT adapter")
    parser.add_argument("--form_adapter_dir", required=True, help="Formalizer adapter 路径")
    parser.add_argument("--form_sft_adapter", default=None,  help="若 formalizer 是 DPO，先 merge 这个 SFT adapter")
    parser.add_argument("--input_file",       required=True, help="sft_e2e_test.jsonl")
    parser.add_argument("--output_file",      required=True)
    parser.add_argument("--batch_size",       type=int, default=4)
    parser.add_argument("--ext_max_tokens",   type=int, default=2048, help="Extractor 最大生成长度")
    parser.add_argument("--form_max_tokens",  type=int, default=2048, help="Formalizer 最大生成长度")
    args = parser.parse_args()

    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # ── 加载测试集 ─────────────────────────────────────────────────────────────
    records = load_jsonl(Path(args.input_file))
    print(f"测试集: {len(records)} 条")

    # ── Step 1: 运行 Extractor ─────────────────────────────────────────────────
    print("\n[Step 1] 加载 Extractor 模型")
    ext_model, ext_tok = build_model(args.ext_model_dir, args.ext_adapter_dir, args.ext_sft_adapter)

    ext_results = []   # 每条记录对应的 extractor 输出（JSON 字符串）
    print("[Step 1] Extractor 推理")
    for i in tqdm(range(0, len(records), args.batch_size), desc="Extractor"):
        batch = records[i: i + args.batch_size]
        prompts = [
            make_prompt(ext_tok, EXT_SYSTEM,
                        f"请将以下法条转化为 Extractor JSON 格式：\n\n{extract_user_content(rec)}")
            for rec in batch
        ]
        generated = batch_generate(ext_model, ext_tok, prompts, args.ext_max_tokens)
        ext_results.extend(generated)

    # 卸载 extractor，释放显存
    del ext_model
    torch.cuda.empty_cache()
    print("[Step 1] Extractor 完成，已卸载模型")

    # ── Step 2: 运行 Formalizer ────────────────────────────────────────────────
    print("\n[Step 2] 加载 Formalizer 模型")
    form_model, form_tok = build_model(args.form_model_dir, args.form_adapter_dir, args.form_sft_adapter)

    final_results = []
    print("[Step 2] Formalizer 推理")
    for i in tqdm(range(0, len(records), args.batch_size), desc="Formalizer"):
        batch_recs  = records[i: i + args.batch_size]
        batch_jsons = ext_results[i: i + args.batch_size]
        prompts = [
            make_prompt(form_tok, FORM_SYSTEM,
                        f"请将以下法律逻辑 JSON 转化为 Catala 代码：\n\n{json_text}")
            for json_text in batch_jsons
        ]
        generated = batch_generate(form_model, form_tok, prompts, args.form_max_tokens)
        for rec, ext_json, catala in zip(batch_recs, batch_jsons, generated):
            final_results.append({
                "id":           rec["id"],
                "law":          rec.get("law", ""),
                "article":      rec.get("article", ""),
                "meta_type":    rec.get("meta_type", ""),
                "ext_output":   ext_json,          # 中间 JSON（便于 debug）
                "prediction":   catala,             # 最终 Catala 代码
                "reference":    rec["messages"][-1]["content"],  # ground truth
            })

    # ── 保存结果 ───────────────────────────────────────────────────────────────
    with open(output_file, "w", encoding="utf-8") as f:
        for r in final_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n完成！共 {len(final_results)} 条，结果已保存到: {output_file}")


if __name__ == "__main__":
    main()
