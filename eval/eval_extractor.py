#!/usr/bin/env python3
"""
Extractor 语义评测脚本
======================
对比模型预测的 JSON 与 gold 标注，计算语义层面的指标：

  1. Schema 通过率       - 结构是否完整合法
  2. Input  变量名 F1    - 预测的输入变量名与 gold 的重叠程度
  3. Output 变量名 F1    - 预测的输出变量名与 gold 的重叠程度
  4. 类型准确率          - 对于命中的变量，类型是否正确
  5. Rule 覆盖率         - DEFAULT 规则是否存在，规则数量接近程度
  6. 货币规范            - money 类型变量中有没有 $ 污染

用法:
  python evaluate_extractor.py \
    --pred_file  ../output/sft_predictions.jsonl \
    --label SFT

  python evaluate_extractor.py \
    --pred_file  ../output/dpo_predictions.jsonl \
    --label "DPO v3"

  # 同时对比两个模型
  python evaluate_extractor.py \
    --pred_file  ../output/sft_predictions.jsonl \
    --pred_file2 ../output/dpo_predictions.jsonl \
    --label SFT --label2 "DPO v3"
"""

import argparse
import json
import re
from pathlib import Path


VALID_TYPES = {"boolean", "money", "integer", "string", "enumerate",
               "date", "duration", "decimal"}


# ══════════════════════════════════════════════════════════════════════════════
# JSON 提取 & Schema 验证
# ══════════════════════════════════════════════════════════════════════════════

def extract_json(text: str) -> str:
    m = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if m:
        return m.group(1).strip()
    s = text.find("{")
    if s == -1:
        return text.strip()
    depth = 0
    for i, ch in enumerate(text[s:], s):
        if ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[s:i+1]
    return text[s:].strip()


def schema_validate(text: str) -> tuple[bool, str, dict | None]:
    try:
        pred = json.loads(extract_json(text))
    except Exception as e:
        return False, f"JSON解析失败: {e}", None
    for k in ["meta", "inputs", "outputs", "rules"]:
        if k not in pred:
            return False, f"缺少顶层字段: {k}", pred
    inputs  = pred.get("inputs", [])
    outputs = pred.get("outputs", [])
    rules   = pred.get("rules", [])
    if not isinstance(inputs, list) or not inputs:
        return False, "inputs为空", pred
    if not isinstance(outputs, list) or not outputs:
        return False, "outputs为空", pred
    if not isinstance(rules, list) or not rules:
        return False, "rules为空", pred
    for i, r in enumerate(rules):
        if "condition" not in r:
            return False, f"rules[{i}]缺少condition", pred
        if "results" not in r:
            if "result" in r:
                return False, f"rules[{i}]字段名用了result而非results", pred
            return False, f"rules[{i}]缺少results", pred
    if not any(r.get("condition") == "DEFAULT" for r in rules):
        return False, "缺少DEFAULT规则", pred
    out_names = {o["name"] for o in outputs}
    for i, r in enumerate(rules):
        for j, res in enumerate(r.get("results", [])):
            if res.get("target", "") not in out_names:
                return False, f"rules[{i}]target '{res.get('target')}' 未声明", pred
    return True, "", pred


# ══════════════════════════════════════════════════════════════════════════════
# 语义指标计算
# ══════════════════════════════════════════════════════════════════════════════

def char_similarity(a: str, b: str) -> float:
    """字符级 Jaccard 相似度，用于模糊匹配中文变量名"""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def name_f1(pred_names: list[str], gold_names: list[str],
            threshold: float = 0.7) -> dict:
    """
    计算变量名 F1。
    先尝试精确匹配，再用字符相似度做模糊匹配（阈值 0.7）。
    """
    if not gold_names:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "matched": 0, "total_gold": 0}

    matched_pred = set()
    matched_gold = set()

    # 精确匹配
    for p in pred_names:
        for g in gold_names:
            if p == g and g not in matched_gold:
                matched_pred.add(p)
                matched_gold.add(g)
                break

    # 模糊匹配（未匹配的）
    unmatched_p = [p for p in pred_names if p not in matched_pred]
    unmatched_g = [g for g in gold_names if g not in matched_gold]
    for p in unmatched_p:
        best_sim, best_g = 0.0, None
        for g in unmatched_g:
            sim = char_similarity(p, g)
            if sim > best_sim:
                best_sim, best_g = sim, g
        if best_sim >= threshold and best_g is not None:
            matched_pred.add(p)
            matched_gold.add(best_g)
            unmatched_g.remove(best_g)

    n_match = len(matched_gold)
    precision = n_match / len(pred_names) if pred_names else 0.0
    recall    = n_match / len(gold_names)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1,
            "matched": n_match, "total_gold": len(gold_names)}


def type_accuracy(pred_vars: list[dict], gold_vars: list[dict],
                  threshold: float = 0.7) -> float:
    """
    对于名称匹配的变量对，计算类型正确率。
    """
    gold_map = {v["name"]: v.get("type", "") for v in gold_vars}
    correct, total = 0, 0
    for pv in pred_vars:
        pname = pv.get("name", "")
        ptype = pv.get("type", "")
        # 找匹配的 gold 变量
        gtype = gold_map.get(pname)
        if gtype is None:
            # 模糊匹配
            best_sim, best_gt = 0.0, None
            for gname, gt in gold_map.items():
                sim = char_similarity(pname, gname)
                if sim > best_sim:
                    best_sim, best_gt = sim, gt
            if best_sim >= threshold:
                gtype = best_gt
        if gtype is not None:
            total += 1
            if ptype == gtype:
                correct += 1
    return correct / total if total > 0 else 1.0


def dollar_contamination(pred: dict) -> bool:
    """检测货币值中是否有 $ 符号（应使用 ¥）"""
    text = json.dumps(pred, ensure_ascii=False)
    return bool(re.search(r'\$\s*\d', text))


def rule_count_score(pred_rules: list, gold_rules: list) -> float:
    """规则数量接近程度，用 min/max 比值表示"""
    np, ng = len(pred_rules), len(gold_rules)
    if ng == 0:
        return 1.0
    return min(np, ng) / max(np, ng)


# ══════════════════════════════════════════════════════════════════════════════
# 汇总评测
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(pred_file: str, label: str) -> dict:
    records = []
    with open(pred_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total = len(records)
    results_by_type = {"easy": [], "medium": [], "hard": []}

    for rec in records:
        prediction = rec["prediction"]
        reference  = rec["reference"]    # gold JSON string
        mt         = rec.get("meta_type", "?")

        # ── Schema 验证 ──────────────────────────────────────────────────────
        schema_ok, schema_err, pred_parsed = schema_validate(prediction)
        _, _, gold_parsed = schema_validate(reference)

        if not schema_ok or pred_parsed is None or gold_parsed is None:
            r = {
                "schema_ok":    schema_ok,
                "input_f1":     0.0,
                "output_f1":    0.0,
                "type_acc":     0.0,
                "rule_score":   0.0,
                "dollar_ok":    True,
                "schema_err":   schema_err,
            }
        else:
            pred_inputs  = pred_parsed.get("inputs", [])
            pred_outputs = pred_parsed.get("outputs", [])
            pred_rules   = pred_parsed.get("rules", [])
            gold_inputs  = gold_parsed.get("inputs", [])
            gold_outputs = gold_parsed.get("outputs", [])
            gold_rules   = gold_parsed.get("rules", [])

            inp_f1  = name_f1([v["name"] for v in pred_inputs],
                               [v["name"] for v in gold_inputs])["f1"]
            out_f1  = name_f1([v["name"] for v in pred_outputs],
                               [v["name"] for v in gold_outputs])["f1"]
            t_acc   = type_accuracy(pred_inputs + pred_outputs,
                                    gold_inputs + gold_outputs)
            r_score = rule_count_score(pred_rules, gold_rules)
            dollar  = not dollar_contamination(pred_parsed)

            r = {
                "schema_ok":    True,
                "input_f1":     inp_f1,
                "output_f1":    out_f1,
                "type_acc":     t_acc,
                "rule_score":   r_score,
                "dollar_ok":    dollar,
                "schema_err":   "",
            }

        if mt in results_by_type:
            results_by_type[mt].append(r)
        else:
            results_by_type.setdefault("other", []).append(r)

    # ── 汇总 ─────────────────────────────────────────────────────────────────
    all_results = []
    for v in results_by_type.values():
        all_results.extend(v)

    def avg(lst, key):
        vals = [x[key] for x in lst if isinstance(x[key], (int, float))]
        return sum(vals) / len(vals) if vals else 0.0

    def pct(lst, key):
        return sum(1 for x in lst if x[key]) / len(lst) * 100 if lst else 0.0

    summary = {
        "label":        label,
        "total":        total,
        "schema_pct":   pct(all_results, "schema_ok"),
        "input_f1":     avg(all_results, "input_f1"),
        "output_f1":    avg(all_results, "output_f1"),
        "type_acc":     avg(all_results, "type_acc"),
        "rule_score":   avg(all_results, "rule_score"),
        "dollar_pct":   pct(all_results, "dollar_ok"),
        "by_type":      {}
    }

    for mt, lst in results_by_type.items():
        if lst:
            summary["by_type"][mt] = {
                "n":          len(lst),
                "schema_pct": pct(lst, "schema_ok"),
                "input_f1":   avg(lst, "input_f1"),
                "output_f1":  avg(lst, "output_f1"),
                "type_acc":   avg(lst, "type_acc"),
            }

    return summary


def print_summary(s: dict):
    print(f"\n{'='*55}")
    print(f"  模型: {s['label']}   总计: {s['total']} 条")
    print(f"{'='*55}")
    print(f"  {'指标':<20} {'全部':>8}")
    print(f"  {'-'*30}")
    print(f"  {'Schema 通过率':<20} {s['schema_pct']:>7.1f}%")
    print(f"  {'Input  变量名 F1':<20} {s['input_f1']:>7.3f}")
    print(f"  {'Output 变量名 F1':<20} {s['output_f1']:>7.3f}")
    print(f"  {'类型准确率':<20} {s['type_acc']:>7.3f}")
    print(f"  {'Rule 数量得分':<20} {s['rule_score']:>7.3f}")
    print(f"  {'货币规范（无$）':<20} {s['dollar_pct']:>7.1f}%")

    print(f"\n  按难度细分:")
    print(f"  {'难度':<8} {'N':>4} {'Schema':>8} {'Input F1':>9} {'Output F1':>10} {'Type Acc':>9}")
    print(f"  {'-'*52}")
    for mt in ["easy", "medium", "hard"]:
        if mt in s["by_type"]:
            bt = s["by_type"][mt]
            print(f"  {mt:<8} {bt['n']:>4} {bt['schema_pct']:>7.1f}%"
                  f" {bt['input_f1']:>9.3f} {bt['output_f1']:>10.3f}"
                  f" {bt['type_acc']:>9.3f}")


def compare(s1: dict, s2: dict):
    print(f"\n{'='*65}")
    print(f"  对比: {s1['label']}  vs  {s2['label']}")
    print(f"{'='*65}")
    metrics = [
        ("Schema 通过率",   "schema_pct",  "%"),
        ("Input  变量名 F1", "input_f1",   ""),
        ("Output 变量名 F1", "output_f1",  ""),
        ("类型准确率",       "type_acc",   ""),
        ("Rule 数量得分",    "rule_score", ""),
        ("货币规范（无$）",  "dollar_pct", "%"),
    ]
    print(f"  {'指标':<20} {s1['label']:>10} {s2['label']:>10} {'变化':>8}")
    print(f"  {'-'*52}")
    for name, key, unit in metrics:
        v1, v2 = s1[key], s2[key]
        delta = v2 - v1
        arrow = "↑" if delta > 0.001 else ("↓" if delta < -0.001 else "→")
        fmt = ".1f" if unit == "%" else ".3f"
        print(f"  {name:<20} {v1:>9{fmt}}{unit} {v2:>9{fmt}}{unit} {arrow}{abs(delta):>5{fmt}}{unit}")

    print(f"\n  按难度细分 ({s1['label']} / {s2['label']}):")
    print(f"  {'难度':<8} {'Input F1':>14} {'Output F1':>14} {'Type Acc':>14}")
    print(f"  {'-'*54}")
    for mt in ["easy", "medium", "hard"]:
        bt1 = s1["by_type"].get(mt, {})
        bt2 = s2["by_type"].get(mt, {})
        if bt1 and bt2:
            print(f"  {mt:<8} "
                  f"{bt1['input_f1']:.3f}/{bt2['input_f1']:.3f}   "
                  f"{bt1['output_f1']:.3f}/{bt2['output_f1']:.3f}   "
                  f"{bt1['type_acc']:.3f}/{bt2['type_acc']:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_file",  required=True)
    parser.add_argument("--pred_file2", default=None)
    parser.add_argument("--label",  default="Model1")
    parser.add_argument("--label2", default="Model2")
    args = parser.parse_args()

    s1 = evaluate(args.pred_file, args.label)
    print_summary(s1)

    if args.pred_file2:
        s2 = evaluate(args.pred_file2, args.label2)
        print_summary(s2)
        compare(s1, s2)


if __name__ == "__main__":
    main()
