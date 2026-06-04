#!/usr/bin/env python3
"""
Step 2: DPO Preference Dataset Builder
=======================================
策略：
  - chosen  = Step 1 的金标数据（人工标注 + Catala 编译验证）
  - rejected = 对金标数据施加系统性扰动，模拟 base model 的典型失败模式

扰动策略（Extractor，8 种）：
  E1 missing_default        缺少 DEFAULT 兜底规则
  E2 wrong_output_type      输出变量类型错误（money→integer 等）
  E3 missing_description    缺少所有 description 字段
  E4 wrong_rule_key         rules[].results → rules[].result（字段名错误）
  E5 empty_outputs          outputs 为空数组
  E6 remove_meta            缺少 meta 字段
  E7 flat_conditions        所有 condition 改为 "true"（逻辑平铺错误）
  E8 duplicate_conflicting  重复添加互相矛盾的规则

扰动策略（Formalizer，8 种）：
  F1 missing_declaration    缺少 declaration scope 块
  F2 missing_consequence    rule 中缺少 consequence equals
  F3 wrong_money_literal    money 字面量去掉 ¥（0 ¥ → 0）
  F4 missing_gt_prefix      删除法条引用 "> " 前缀
  F5 wrong_rule_keyword     rule → Rule（大小写错误）
  F6 missing_under_cond     删除 under condition 子句
  F7 missing_scope_impl     删除 scope 实现块，只保留 declaration
  F8 wrong_type_decl        content money → content decimal

按难度生成对数：
  easy   → 1 种扰动/样本
  medium → 2 种扰动/样本
  hard   → 3 种扰动/样本

输出：
  processed/dpo_extractor.jsonl     DPO 对（extractor 任务）
  processed/dpo_formalizer.jsonl    DPO 对（formalizer 任务）
  processed/dpo_stats.txt           统计报告
"""

import copy
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import jsonschema

random.seed(42)

BASE      = Path(r"E:\学习资源\大三下\自然语言处理\大作业")
PROCESSED = BASE / "processed"
OUT       = PROCESSED  # 输出到同一目录

# ── 读取 SFT 训练集（DPO 的 chosen 来源）──────────────────────────────────────
def load_sft_train(task: str) -> list[dict]:
    """task = 'extractor' or 'formalizer'"""
    path = PROCESSED / f"sft_{task}_train.jsonl"
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line.strip()))
    return records


# ══════════════════════════════════════════════════════════════════════════════
# JSON Schema 校验器（用于验证扰动后的 extractor 输出）
# ══════════════════════════════════════════════════════════════════════════════
VALID_TYPES = ["boolean", "money", "integer", "decimal", "enumerate"]

EXTRACTOR_SCHEMA = {
    "type": "object",
    "required": ["meta", "inputs", "outputs", "rules"],
    "properties": {
        "meta": {
            "type": "object",
            "required": ["source", "type"],
            "properties": {
                "source": {"type": "string", "minLength": 1},
                "type":   {"type": "string", "enum": ["easy", "medium", "hard"]},
            },
        },
        "inputs": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "type", "description"],
                "properties": {
                    "name":        {"type": "string", "minLength": 1},
                    "type":        {"type": "string", "enum": VALID_TYPES},
                    "description": {"type": "string", "minLength": 1},
                },
            },
        },
        "outputs": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["name", "type"],
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "type": {"type": "string", "enum": VALID_TYPES},
                },
            },
        },
        "rules": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["condition", "results"],
                "properties": {
                    "condition": {"type": "string", "minLength": 1},
                    "results": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "required": ["target", "value"],
                        },
                    },
                },
            },
        },
    },
}


def validate_extractor(json_str: str) -> tuple[bool, str]:
    """返回 (is_valid, error_msg)"""
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        return False, f"JSON parse error: {e}"

    # 必须有 DEFAULT 兜底规则
    rules = data.get("rules", [])
    has_default = any(r.get("condition") == "DEFAULT" for r in rules)
    if not has_default:
        return False, "缺少 DEFAULT 兜底规则"

    try:
        jsonschema.validate(data, EXTRACTOR_SCHEMA)
    except jsonschema.ValidationError as e:
        return False, f"Schema 验证失败: {e.message}"

    return True, ""


# ══════════════════════════════════════════════════════════════════════════════
# Catala 语法检查器（轻量 regex，无需编译器）
# ══════════════════════════════════════════════════════════════════════════════
def validate_catala(code: str) -> tuple[bool, str]:
    """
    检查 Catala 代码的关键结构（非完整编译，覆盖所有 8 种扰动错误）。
    """
    # F1: 必须有 declaration scope
    if not re.search(r"^\s*declaration\s+scope\s+\S+", code, re.MULTILINE):
        return False, "缺少 declaration scope"

    # F7: 必须有 scope 实现块
    if not re.search(r"^\s*scope\s+\S+\s*:", code, re.MULTILINE):
        return False, "缺少 scope 实现块"

    # F5: 不应存在大写 Rule 关键字
    if re.search(r"\bRule\b", code):
        return False, "Catala 关键字应为小写（Rule → rule）"

    # F4: 必须至少有两条 "> " 法条引用行
    gt_lines = re.findall(r"^>\s+\S", code, re.MULTILINE)
    if len(gt_lines) < 2:
        return False, f"法条引用行不足（仅 {len(gt_lines)} 条，至少需要 2 条）"

    # F2: 每条 rule 行必须有 consequence（在本行或紧随的下一行）
    # 检查：存在 rule 关键字，且 code 中 consequence 出现次数不为 0
    rule_count = len(re.findall(r"\brule\b", code))
    consequence_count = len(re.findall(r"\bconsequence\b", code))
    if rule_count > 0 and consequence_count == 0:
        return False, "所有 rule 均缺少 consequence equals"

    # F3 / F8: money 字面量须带 ¥
    # 检查：consequence equals 后跟纯数字（无 ¥）
    # 同时检测 content decimal 和 ¥ 混用（F8 的结果）
    bare_money = re.search(
        r"consequence\s+equals\s+\d+(?:\.\d+)?(?!\s*¥)(?:\s*\n|\s+(?:--|\w)|\s*$)",
        code, re.MULTILINE
    )
    if bare_money:
        return False, "money 字面量缺少 ¥ 符号"

    # F6: 若存在多条 rule 且都没有 under condition，但原代码有条件分支，报错
    # 宽松检查：若 rule 数 > 1 且无任何 under condition，可能条件被全删了
    # （但单条 rule 不用 under condition 是合法的，故设阈值 rule>=2）
    if rule_count >= 2 and not re.search(r"\bunder\s+condition\b", code):
        return False, "多条 rule 均缺少 under condition（条件逻辑被删除）"

    # F8: declaration 中使用 decimal 但 scope 中用 ¥ 赋值→类型不一致
    # 检查：code 既有 content decimal 又有 ¥ 字面量
    has_decimal_decl = bool(re.search(r"\bcontent\s+decimal\b", code))
    has_yen_literal  = bool(re.search(r"\d+\s*¥", code))
    if has_decimal_decl and has_yen_literal:
        return False, "声明为 decimal 但赋值使用 ¥（money 与 decimal 类型不一致）"

    return True, ""


# ══════════════════════════════════════════════════════════════════════════════
# Extractor 扰动引擎
# ══════════════════════════════════════════════════════════════════════════════
_TYPE_SWAP = {
    "money":     "integer",
    "boolean":   "string",
    "integer":   "decimal",
    "decimal":   "integer",
    "enumerate": "boolean",
}


def _e1_missing_default(data: dict) -> dict:
    """E1: 删除 DEFAULT 兜底规则"""
    d = copy.deepcopy(data)
    d["rules"] = [r for r in d["rules"] if r.get("condition") != "DEFAULT"]
    return d


def _e2_wrong_output_type(data: dict) -> dict:
    """E2: 将第一个输出的类型改成错误类型"""
    d = copy.deepcopy(data)
    outputs = d.get("outputs", [])
    if outputs:
        orig = outputs[0].get("type", "boolean")
        outputs[0]["type"] = _TYPE_SWAP.get(orig, "string")
    return d


def _e3_missing_description(data: dict) -> dict:
    """E3: 删除所有 description 字段"""
    d = copy.deepcopy(data)
    for item in d.get("inputs", []) + d.get("outputs", []):
        item.pop("description", None)
    return d


def _e4_wrong_rule_key(data: dict) -> dict:
    """E4: results → result（字段名拼写错误）"""
    d = copy.deepcopy(data)
    for rule in d.get("rules", []):
        if "results" in rule:
            rule["result"] = rule.pop("results")
    return d


def _e5_empty_outputs(data: dict) -> dict:
    """E5: 清空 outputs"""
    d = copy.deepcopy(data)
    d["outputs"] = []
    return d


def _e6_remove_meta(data: dict) -> dict:
    """E6: 删除 meta 字段"""
    d = copy.deepcopy(data)
    d.pop("meta", None)
    return d


def _e7_flat_conditions(data: dict) -> dict:
    """E7: 删除所有非DEFAULT规则的 condition 键（schema required 报错）"""
    d = copy.deepcopy(data)
    for rule in d.get("rules", []):
        if rule.get("condition") != "DEFAULT":
            rule.pop("condition", None)  # 删除键 → 触发 required["condition"] 校验失败
    return d


def _e8_duplicate_conflicting(data: dict) -> dict:
    """E8: 用 condition="" 添加两条空条件规则（触发 minLength:1 失败）"""
    d = copy.deepcopy(data)
    rules = d.get("rules", [])
    if rules:
        bad_rule = {
            "condition": "",   # 空字符串 → 触发 minLength:1 schema 失败
            "results": [{"target": "错误结果", "value": "false"}]
        }
        d["rules"].append(bad_rule)
    return d


EXTRACTOR_PERTURBATIONS: list[tuple[str, callable]] = [
    ("E1_missing_default",       _e1_missing_default),
    ("E2_wrong_output_type",     _e2_wrong_output_type),
    ("E3_missing_description",   _e3_missing_description),
    ("E4_wrong_rule_key",        _e4_wrong_rule_key),
    ("E5_empty_outputs",         _e5_empty_outputs),
    ("E6_remove_meta",           _e6_remove_meta),
    ("E7_flat_conditions",       _e7_flat_conditions),
    ("E8_duplicate_conflicting", _e8_duplicate_conflicting),
]


def apply_extractor_perturbation(gold_json_str: str, ptype: str) -> str | None:
    """
    对 extractor JSON 字符串施加指定扰动。
    返回扰动后的 JSON 字符串，若扰动后意外通过验证（无法作为 rejected）则返回 None。
    """
    try:
        data = json.loads(gold_json_str)
    except Exception:
        return None

    fn = {name: fn for name, fn in EXTRACTOR_PERTURBATIONS}[ptype]
    perturbed = fn(data)
    perturbed_str = json.dumps(perturbed, ensure_ascii=False, indent=2)

    # 确认扰动后确实不通过验证
    valid, _ = validate_extractor(perturbed_str)
    if valid:
        return None  # 意外通过，跳过
    return perturbed_str


# ══════════════════════════════════════════════════════════════════════════════
# Formalizer 扰动引擎
# ══════════════════════════════════════════════════════════════════════════════

def _f1_missing_declaration(code: str) -> str:
    """F1: 删除所有 declaration 行（scope 和 enumeration 声明）"""
    lines = code.split("\n")
    result, skip = [], False
    for line in lines:
        s = line.strip()
        if s.startswith("declaration "):
            skip = True
        if skip:
            # declaration 块结束条件：遇到非缩进的非空行（且不是declaration）
            if s and not s.startswith("declaration") and not line.startswith(" ") and not line.startswith("\t"):
                skip = False
                result.append(line)
        else:
            result.append(line)
    return "\n".join(result)


def _f2_missing_consequence(code: str) -> str:
    """F2: 删除所有 rule 行中的 consequence equals 子句（全量删除）"""
    # 删除整行中 consequence equals 及其后的值（可能跨行，取行内部分）
    result = re.sub(r"\s+consequence\s+equals\b", "", code)
    # 同时删除紧跟在 equals 后面的值行（缩进行）
    # 先处理单行情形，再处理下一行是值的情形
    return result


def _f3_wrong_money_literal(code: str) -> str:
    """F3: 去掉所有 money 字面量的 ¥ 符号"""
    # 匹配数字后跟 ¥（含空格）
    return re.sub(r"(\d+(?:\.\d+)?)\s*¥", r"\1", code)


def _f4_missing_gt_prefix(code: str) -> str:
    """F4: 删除所有法条引用行的 '> ' 前缀（全量删除）"""
    lines = code.split("\n")
    result = []
    for line in lines:
        if line.strip().startswith("> "):
            result.append(line.strip()[2:])  # 去掉 "> "
        else:
            result.append(line)
    return "\n".join(result)


def _f5_wrong_rule_keyword(code: str) -> str:
    """F5: rule → Rule（大小写错误）"""
    return re.sub(r"\brule\b", "Rule", code)


def _f6_missing_under_condition(code: str) -> str:
    """F6: 删除所有 'under condition X' 子句（全量删除，含 not）"""
    return re.sub(
        r"\s+under\s+condition\s+(?:not\s+)?\S+",
        "",
        code   # 全量，不限 count
    )


def _f7_missing_scope_impl(code: str) -> str:
    """F7: 删除 scope 实现块，只保留 declaration"""
    lines = code.split("\n")
    result = []
    in_scope_impl = False
    for line in lines:
        s = line.strip()
        # scope 实现块以 "scope Name:" 开始（非 declaration scope）
        if re.match(r"^scope\s+\S+\s*:", s) and not s.startswith("declaration"):
            in_scope_impl = True
        if not in_scope_impl:
            result.append(line)
    return "\n".join(result)


def _f8_wrong_type_decl(code: str) -> str:
    """F8: 将所有 'content money' 改为 'content decimal'，触发类型冲突"""
    return re.sub(r"\bcontent\s+money\b", "content decimal", code)  # 全量替换


FORMALIZER_PERTURBATIONS: list[tuple[str, callable]] = [
    ("F1_missing_declaration",    _f1_missing_declaration),
    ("F2_missing_consequence",    _f2_missing_consequence),
    ("F3_wrong_money_literal",    _f3_wrong_money_literal),
    ("F4_missing_gt_prefix",      _f4_missing_gt_prefix),
    ("F5_wrong_rule_keyword",     _f5_wrong_rule_keyword),
    ("F6_missing_under_condition",_f6_missing_under_condition),
    ("F7_missing_scope_impl",     _f7_missing_scope_impl),
    ("F8_wrong_type_decl",        _f8_wrong_type_decl),
]


def apply_formalizer_perturbation(gold_catala: str, ptype: str) -> str | None:
    """
    对 formalizer Catala 代码施加指定扰动。
    返回扰动后的代码字符串，若意外通过验证则返回 None。
    """
    fn = {name: fn for name, fn in FORMALIZER_PERTURBATIONS}[ptype]
    perturbed = fn(gold_catala)

    # 确认扰动后不通过验证
    valid, _ = validate_catala(perturbed)
    if valid:
        return None  # 意外通过，跳过
    return perturbed


# ══════════════════════════════════════════════════════════════════════════════
# DPO 对生成器
# ══════════════════════════════════════════════════════════════════════════════
# 按 meta_type 决定使用多少种扰动
PERTURB_COUNT = {"easy": 1, "medium": 2, "hard": 3}


def _select_perturbations(meta_type: str, all_ptypes: list[str], used_seed: int) -> list[str]:
    """为该样本随机选取 k 种扰动类型（不重复）"""
    k   = PERTURB_COUNT.get(meta_type, 1)
    rng = random.Random(used_seed)
    return rng.sample(all_ptypes, min(k, len(all_ptypes)))


def build_extractor_dpo(records: list[dict]) -> list[dict]:
    """为 extractor SFT 训练集构建 DPO 对"""
    ptypes = [name for name, _ in EXTRACTOR_PERTURBATIONS]
    dpo_pairs: list[dict] = []
    skip_cnt = 0

    for i, rec in enumerate(records):
        msgs      = rec["messages"]
        system    = msgs[0]["content"]
        user_msg  = msgs[1]["content"]
        gold      = msgs[2]["content"]  # 金标 JSON 字符串
        meta_type = rec["meta_type"]

        selected_ptypes = _select_perturbations(meta_type, ptypes, i * 31 + 7)

        for ptype in selected_ptypes:
            rejected = apply_extractor_perturbation(gold, ptype)
            if rejected is None:
                skip_cnt += 1
                continue

            dpo_pairs.append({
                "id":               f"{rec['id']}__{ptype}",
                "law":              rec["law"],
                "article":          rec["article"],
                "meta_type":        meta_type,
                "perturbation":     ptype,
                # TRL-compatible 字段
                "prompt":           f"[SYSTEM]{system}[/SYSTEM]\n{user_msg}",
                "chosen":           gold,
                "rejected":         rejected,
                # 完整 messages 格式（备用）
                "chosen_messages":  msgs[:2] + [{"role": "assistant", "content": gold}],
                "rejected_messages":msgs[:2] + [{"role": "assistant", "content": rejected}],
            })

    return dpo_pairs, skip_cnt


def build_formalizer_dpo(records: list[dict]) -> list[dict]:
    """为 formalizer SFT 训练集构建 DPO 对"""
    ptypes = [name for name, _ in FORMALIZER_PERTURBATIONS]
    dpo_pairs: list[dict] = []
    skip_cnt = 0

    for i, rec in enumerate(records):
        msgs      = rec["messages"]
        system    = msgs[0]["content"]
        user_msg  = msgs[1]["content"]
        gold      = msgs[2]["content"]  # 金标 Catala 代码
        meta_type = rec["meta_type"]

        selected_ptypes = _select_perturbations(meta_type, ptypes, i * 17 + 3)

        for ptype in selected_ptypes:
            rejected = apply_formalizer_perturbation(gold, ptype)
            if rejected is None:
                skip_cnt += 1
                continue

            dpo_pairs.append({
                "id":               f"{rec['id']}__{ptype}",
                "law":              rec["law"],
                "article":          rec["article"],
                "meta_type":        meta_type,
                "perturbation":     ptype,
                "prompt":           f"[SYSTEM]{system}[/SYSTEM]\n{user_msg}",
                "chosen":           gold,
                "rejected":         rejected,
                "chosen_messages":  msgs[:2] + [{"role": "assistant", "content": gold}],
                "rejected_messages":msgs[:2] + [{"role": "assistant", "content": rejected}],
            })

    return dpo_pairs, skip_cnt


# ══════════════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════════════
def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    # ── 1. 加载 SFT 训练集 ──────────────────────────────────────────────────
    ext_train   = load_sft_train("extractor")
    form_train  = load_sft_train("formalizer")
    print(f"[加载] extractor SFT train: {len(ext_train)} 条")
    print(f"[加载] formalizer SFT train: {len(form_train)} 条")

    # ── 2. 构建 DPO 对 ─────────────────────────────────────────────────────
    print("\n[构建] Extractor DPO 对 ...")
    ext_dpo, ext_skip = build_extractor_dpo(ext_train)
    print(f"       生成: {len(ext_dpo)} 对，跳过（扰动后意外通过验证）: {ext_skip}")

    print("[构建] Formalizer DPO 对 ...")
    form_dpo, form_skip = build_formalizer_dpo(form_train)
    print(f"       生成: {len(form_dpo)} 对，跳过: {form_skip}")

    # ── 3. 写出 ─────────────────────────────────────────────────────────────
    write_jsonl(OUT / "dpo_extractor.jsonl",  ext_dpo)
    write_jsonl(OUT / "dpo_formalizer.jsonl", form_dpo)
    print(f"\n[输出] dpo_extractor.jsonl  → {len(ext_dpo)} 对")
    print(f"[输出] dpo_formalizer.jsonl → {len(form_dpo)} 对")

    # ── 4. 统计报告 ─────────────────────────────────────────────────────────
    def ptype_counter(pairs):
        return Counter(p["perturbation"] for p in pairs)

    def type_counter(pairs):
        return Counter(p["meta_type"] for p in pairs)

    report_lines = [
        "=" * 60,
        "Step 2 DPO 偏好数据集构建报告",
        "=" * 60,
        "",
        "── Extractor DPO ──",
        f"  总对数:      {len(ext_dpo)}",
        f"  跳过:        {ext_skip}",
        "  扰动类型分布:",
    ]
    for k, v in sorted(ptype_counter(ext_dpo).items()):
        report_lines.append(f"    {k:<35} {v:>5}")
    report_lines += [
        "  难度分布:",
    ]
    for k, v in sorted(type_counter(ext_dpo).items()):
        report_lines.append(f"    {k:<10} {v:>5}")

    report_lines += [
        "",
        "── Formalizer DPO ──",
        f"  总对数:      {len(form_dpo)}",
        f"  跳过:        {form_skip}",
        "  扰动类型分布:",
    ]
    for k, v in sorted(ptype_counter(form_dpo).items()):
        report_lines.append(f"    {k:<35} {v:>5}")
    report_lines += [
        "  难度分布:",
    ]
    for k, v in sorted(type_counter(form_dpo).items()):
        report_lines.append(f"    {k:<10} {v:>5}")

    report_lines += [
        "",
        "── 输出文件 ──",
        f"  dpo_extractor.jsonl    {len(ext_dpo):>5} 对",
        f"  dpo_formalizer.jsonl   {len(form_dpo):>5} 对",
        "",
        "── 扰动策略说明 ──",
        "  Extractor 扰动（模拟 JSON 生成失败）：",
        "    E1 缺少 DEFAULT 兜底规则（最常见 LLM 遗漏）",
        "    E2 输出变量类型错误（money→integer 等）",
        "    E3 缺少 description（理解不完整）",
        "    E4 字段名拼写错误（results→result）",
        "    E5 outputs 为空（遗漏输出定义）",
        "    E6 缺少 meta 字段（格式不完整）",
        "    E7 条件平铺为 true（逻辑丢失）",
        "    E8 冲突重复规则（逻辑矛盾）",
        "",
        "  Formalizer 扰动（模拟 Catala 生成失败）：",
        "    F1 缺少 declaration scope（不了解 Catala 语法）",
        "    F2 rule 缺少 consequence equals（语法不完整）",
        "    F3 money 字面量缺 ¥（类型错误）",
        "    F4 缺少 > 法条引用前缀（literate 语法不熟）",
        "    F5 rule → Rule（大小写错误）",
        "    F6 缺少 under condition 子句（条件逻辑丢失）",
        "    F7 缺少 scope 实现块（只有声明无实现）",
        "    F8 content money → content decimal（类型声明错误）",
        "",
        "完成。",
    ]

    report = "\n".join(report_lines)
    (OUT / "dpo_stats.txt").write_text(report, encoding="utf-8")
    print(f"[报告] dpo_stats.txt 已写出")


if __name__ == "__main__":
    main()
