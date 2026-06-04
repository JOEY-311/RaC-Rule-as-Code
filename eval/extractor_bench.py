#!/usr/bin/env python3
"""
Extractor 综合评测 Benchmark
=============================
指标体系（共 12 项，分 4 个维度）：

  【维度 A：格式合法性】
  A1. VSR      - JSON 语法合法率（能被 json.loads 解析）
  A2. SSR      - Schema 结构通过率（含四顶层字段、DEFAULT、target 合法）

  【维度 B：变量覆盖度】（针对主要错误：变量遗漏）
  B1. Input  Recall    - 预测 inputs 覆盖 gold inputs 的比例（字符模糊匹配）
  B2. Input  Precision - 预测 inputs 中有多少是 gold 中的（减少幻觉变量）
  B3. Input  F1        - B1/B2 的调和平均
  B4. Output Recall    - 预测 outputs 覆盖 gold outputs 的比例
  B5. Output Precision - 预测 outputs 中有多少是 gold 中的
  B6. Output F1        - B4/B5 的调和平均

  【维度 C：类型与规则正确性】
  C1. TypeAcc    - 命中变量的类型准确率（boolean/money/enumerate 等）
  C2. RuleRatio  - 预测规则数 / gold 规则数（接近 1.0 为好）
  C3. OutCover   - 每个 output 是否都有正向+反向（DEFAULT）两条规则

  【维度 D：规范化】
  D1. YuanNorm  - 是否全部使用 ¥ 而非 $（money 类型规范化）
  D2. ChnName   - 变量名是否全为中文（无英文变量名）

  【综合得分】
  Score = A(0.15) + B(0.45) + C(0.25) + D(0.15)
  权重说明：变量覆盖度最重要（主要错误），类型/规则其次

用于构建偏好对：
  对同一法条的多个候选输出打分，选 score 最高的（或 gold）为 chosen，
  score 最低且低于阈值的为 rejected。

用法:
  # 评测单个预测文件
  python extractor_bench.py \\
    --pred  ../output/sft_predictions.jsonl \\
    --label SFT

  # 对比两个模型
  python extractor_bench.py \\
    --pred  ../output/sft_predictions.jsonl \\
    --pred2 ../output/dpo_predictions.jsonl \\
    --label SFT --label2 "DPO v3"

  # 构建偏好对（需要同一法条有多个候选）
  python extractor_bench.py \\
    --pref_mode \\
    --samples_file ../processed/extractor_candidates.jsonl \\
    --output_file  ../processed/extractor_gold_pref_v2.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

# Windows 终端强制 UTF-8 输出，避免 ¥ 等字符 GBK 编码错误
if sys.stdout.encoding and sys.stdout.encoding.lower() in ("gbk", "gb2312", "cp936"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 可选依赖：zss(TED) / sacrebleu(ChrF) / bert_score
try:
    from zss import Node, simple_distance as zss_distance
    HAS_ZSS = True
except ImportError:
    HAS_ZSS = False

try:
    import sacrebleu
    HAS_SACREBLEU = True
except ImportError:
    HAS_SACREBLEU = False

try:
    from bert_score import score as bert_score_fn
    HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False


VALID_TYPES = {"boolean", "money", "integer", "string", "enumerate",
               "date", "duration", "decimal"}
CHAR_MATCH_THRESHOLD = 0.65   # 字符 Jaccard 匹配阈值（略宽松）


# ══════════════════════════════════════════════════════════════════════════════
# 工具函数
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


def char_jaccard(a: str, b: str) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def fuzzy_match_names(pred_names: list, gold_names: list,
                      threshold: float = CHAR_MATCH_THRESHOLD):
    """
    模糊匹配两组变量名，返回 (matched_pairs, unmatched_pred, unmatched_gold)
    """
    matched = []
    used_gold = set()
    used_pred = set()

    # 先精确匹配
    for p in pred_names:
        for g in gold_names:
            if p == g and g not in used_gold and p not in used_pred:
                matched.append((p, g))
                used_gold.add(g)
                used_pred.add(p)
                break

    # 再模糊匹配
    for p in pred_names:
        if p in used_pred:
            continue
        best_sim, best_g = 0.0, None
        for g in gold_names:
            if g in used_gold:
                continue
            sim = char_jaccard(p, g)
            if sim > best_sim:
                best_sim, best_g = sim, g
        if best_sim >= threshold and best_g is not None:
            matched.append((p, best_g))
            used_gold.add(best_g)
            used_pred.add(p)

    unmatched_pred = [p for p in pred_names if p not in used_pred]
    unmatched_gold = [g for g in gold_names if g not in used_gold]
    return matched, unmatched_pred, unmatched_gold


def is_chinese(name: str) -> bool:
    """判断变量名是否全为中文（允许数字和符号）"""
    for ch in name:
        if "一" <= ch <= "鿿":
            continue   # 中文字符
        if ch in "0123456789（）()_- ·%/":
            continue   # 允许的辅助字符
        if "A" <= ch <= "Z" or "a" <= ch <= "z":
            return False
    return True


# ══════════════════════════════════════════════════════════════════════════════
# 维度 A：格式合法性
# ══════════════════════════════════════════════════════════════════════════════

def dim_a(text: str) -> tuple[dict, dict | None]:
    """返回 (scores_A, parsed_dict)"""
    # A1: VSR
    try:
        pred = json.loads(extract_json(text))
        if not isinstance(pred, dict):
            raise ValueError("not a dict")
        vsr = 1.0
    except Exception:
        return {"A1_vsr": 0.0, "A2_ssr": 0.0}, None

    # A2: SSR
    issues = []
    for k in ["meta", "inputs", "outputs", "rules"]:
        if k not in pred:
            issues.append(f"缺少{k}")

    if not issues:
        rules   = _as_list(pred.get("rules", []))
        outputs = _as_list(pred.get("outputs", []))
        out_names = {o.get("name", "") for o in outputs if isinstance(o, dict)}

        for i, r in enumerate(rules):
            if not isinstance(r, dict):
                issues.append(f"rules[{i}]非dict")
                continue
            if "condition" not in r:
                issues.append(f"rules[{i}]缺condition")
            if "results" not in r:
                issues.append(f"rules[{i}]缺results" + (" (用了result)" if "result" in r else ""))
                continue
            for j, res in enumerate(_as_list(r.get("results", []))):
                if not isinstance(res, dict):
                    issues.append(f"rules[{i}]results[{j}]非dict")
                    break
                if res.get("target", "") not in out_names:
                    issues.append(f"rules[{i}]target未声明")
                    break

        if not any((r.get("condition") == "DEFAULT" if isinstance(r, dict) else False)
                   for r in rules):
            issues.append("缺DEFAULT规则")

    ssr = 1.0 if not issues else 0.0
    return {"A1_vsr": vsr, "A2_ssr": ssr, "_issues_A": issues}, pred


# ══════════════════════════════════════════════════════════════════════════════
# 维度 B：变量覆盖度
# ══════════════════════════════════════════════════════════════════════════════

def prf(matched: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = matched / n_pred if n_pred > 0 else 0.0
    r = matched / n_gold if n_gold > 0 else 1.0
    f = 2*p*r / (p+r) if (p+r) > 0 else 0.0
    return p, r, f


def _as_list(val):
    return val if isinstance(val, list) else []

def dim_b(pred: dict, gold: dict) -> dict:
    pred_in  = [v.get("name","") for v in _as_list(pred.get("inputs"))  if isinstance(v, dict)]
    gold_in  = [v.get("name","") for v in _as_list(gold.get("inputs"))  if isinstance(v, dict)]
    pred_out = [v.get("name","") for v in _as_list(pred.get("outputs")) if isinstance(v, dict)]
    gold_out = [v.get("name","") for v in _as_list(gold.get("outputs")) if isinstance(v, dict)]

    m_in, _, _  = fuzzy_match_names(pred_in, gold_in)
    m_out, _, _ = fuzzy_match_names(pred_out, gold_out)

    in_p, in_r, in_f   = prf(len(m_in),  len(pred_in),  len(gold_in))
    out_p, out_r, out_f = prf(len(m_out), len(pred_out), len(gold_out))

    return {
        "B1_in_recall":  in_r,
        "B2_in_prec":    in_p,
        "B3_in_f1":      in_f,
        "B4_out_recall": out_r,
        "B5_out_prec":   out_p,
        "B6_out_f1":     out_f,
        "_n_pred_in":    len(pred_in),
        "_n_gold_in":    len(gold_in),
        "_n_pred_out":   len(pred_out),
        "_n_gold_out":   len(gold_out),
        "_in_matched":   len(m_in),
        "_out_matched":  len(m_out),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 维度 C：类型与规则正确性
# ══════════════════════════════════════════════════════════════════════════════

def dim_c(pred: dict, gold: dict) -> dict:
    # C1: 类型准确率（对匹配的变量检查类型）
    gold_type_map = {}
    for v in _as_list(gold.get("inputs")) + _as_list(gold.get("outputs")):
        if isinstance(v, dict):
            gold_type_map[v.get("name","")] = v.get("type","")

    pred_vars = [v for v in _as_list(pred.get("inputs"))  + _as_list(pred.get("outputs"))  if isinstance(v, dict)]
    gold_vars = [v for v in _as_list(gold.get("inputs"))  + _as_list(gold.get("outputs"))  if isinstance(v, dict)]
    pred_names = [v.get("name","") for v in pred_vars]
    gold_names = list(gold_type_map.keys())

    matched_pairs, _, _ = fuzzy_match_names(pred_names, gold_names)
    gold_name_map = {g: g for g in gold_names}  # identity

    correct_type, total_type = 0, 0
    for p_name, g_name in matched_pairs:
        p_type = next((v.get("type","") for v in pred_vars if v.get("name","") == p_name), "")
        g_type = gold_type_map.get(g_name, "")
        if g_type:
            total_type += 1
            if p_type == g_type:
                correct_type += 1
    type_acc = correct_type / total_type if total_type > 0 else 1.0

    # C2: 规则数量比值
    n_pred_rules = len(pred.get("rules", []))
    n_gold_rules = len(gold.get("rules", []))
    rule_ratio = (min(n_pred_rules, n_gold_rules) / max(n_pred_rules, n_gold_rules)
                  if max(n_pred_rules, n_gold_rules) > 0 else 1.0)

    # C3: 输出完整覆盖（每个 output 在 rules 中既有正向条件也有 DEFAULT 或反向条件）
    pred_rules = _as_list(pred.get("rules", []))
    pred_out_names = {o.get("name","") for o in _as_list(pred.get("outputs", [])) if isinstance(o, dict)}
    has_default = any((r.get("condition","") == "DEFAULT" if isinstance(r, dict) else False) for r in pred_rules)

    covered_targets = set()
    for r in pred_rules:
        if not isinstance(r, dict):
            continue
        for res in _as_list(r.get("results", [])):
            if isinstance(res, dict):
                covered_targets.add(res.get("target", ""))

    out_cover = len(covered_targets & pred_out_names) / len(pred_out_names) \
        if pred_out_names else 1.0

    return {
        "C1_type_acc":  type_acc,
        "C2_rule_ratio": rule_ratio,
        "C3_out_cover":  out_cover,
        "_has_default":  has_default,
        "_n_pred_rules": n_pred_rules,
        "_n_gold_rules": n_gold_rules,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 维度 D：规范化
# ══════════════════════════════════════════════════════════════════════════════

def dim_d(pred: dict) -> dict:
    text = json.dumps(pred, ensure_ascii=False)

    # D1: 货币规范（无 $）
    has_dollar = bool(re.search(r"\$\s*\d|\d\s*\$", text))
    yuan_norm  = 0.0 if has_dollar else 1.0

    # D2: 变量名全中文
    all_names = [
        v.get("name","")
        for v in _as_list(pred.get("inputs")) + _as_list(pred.get("outputs"))
        if isinstance(v, dict)
    ]
    non_chn = [n for n in all_names if not is_chinese(n)]
    chn_name = 1.0 if not non_chn else max(0.0, 1 - len(non_chn)/len(all_names))

    return {
        "D1_yuan_norm": yuan_norm,
        "D2_chn_name":  chn_name,
        "_dollar_vars": has_dollar,
        "_non_chn_names": non_chn,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 维度 E：文本 & 结构相似度（TED + ChrF + 可选 BERTScore）
# ══════════════════════════════════════════════════════════════════════════════

def _json_to_tree(obj, name="root"):
    """将 JSON 对象递归转换为 zss.Node 树（用于 TED 计算）"""
    node = Node(str(name))
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            node.addkid(_json_to_tree(obj[k], str(k)))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            node.addkid(_json_to_tree(item, f"[{i}]"))
    else:
        node.addkid(Node(str(obj)))
    return node


def dim_e_text(pred_text: str, gold_text: str) -> dict:
    """
    计算 TED 相似度 和 ChrF（不含 BERTScore，BERTScore 在批量评测时单独计算）。
    返回 E1_ted_sim, E2_chrf
    """
    result = {"E1_ted_sim": None, "E2_chrf": None, "_ted_raw": None}

    # E1: TED 相似度
    if HAS_ZSS:
        try:
            pred_parsed = json.loads(extract_json(pred_text))
            gold_parsed = json.loads(extract_json(gold_text))
            pred_tree = _json_to_tree(pred_parsed)
            gold_tree = _json_to_tree(gold_parsed)
            ted = zss_distance(pred_tree, gold_tree)
            result["_ted_raw"] = float(ted)
            # 归一化：基准 TED=100（GPT-4o-mini baseline 为 87）
            result["E1_ted_sim"] = float(100.0 / (100.0 + ted))
        except Exception:
            result["E1_ted_sim"] = 0.0
            result["_ted_raw"] = -1.0

    # E2: ChrF（sacrebleu，0-100 归一化为 0-1）
    if HAS_SACREBLEU:
        try:
            chrf = sacrebleu.sentence_chrf(pred_text, [gold_text]).score
            result["E2_chrf"] = float(chrf / 100.0)
        except Exception:
            result["E2_chrf"] = 0.0

    return result


# ══════════════════════════════════════════════════════════════════════════════
# 综合评分
# ══════════════════════════════════════════════════════════════════════════════

def composite_score(a: dict, b: dict, c: dict, d: dict,
                    e: dict | None = None) -> float:
    """
    综合得分（0-1）：
      无 E 维度时（e=None 或 E 指标缺失）：
        A 0.15, B 0.45, C 0.25, D 0.15
      有 E 维度时（TED+ChrF，可选 BERTScore）：
        A 0.10, B 0.35, C 0.20, D 0.10, E 0.25
    """
    score_A = (a.get("A1_vsr", 0) + a.get("A2_ssr", 0)) / 2
    score_B = (b.get("B1_in_recall", 0)  * 0.20 +
               b.get("B2_in_prec", 0)    * 0.10 +
               b.get("B4_out_recall", 0) * 0.20 +
               b.get("B5_out_prec", 0)   * 0.10 +
               b.get("B3_in_f1", 0)      * 0.20 +
               b.get("B6_out_f1", 0)     * 0.20)
    score_C = (c.get("C1_type_acc", 0)  * 0.40 +
               c.get("C2_rule_ratio", 0) * 0.30 +
               c.get("C3_out_cover", 0)  * 0.30)
    score_D = (d.get("D1_yuan_norm", 0) * 0.60 +
               d.get("D2_chn_name", 0)  * 0.40)

    # 判断 E 维度是否可用
    e_vals = []
    if e:
        if e.get("E1_ted_sim") is not None:
            e_vals.append(e["E1_ted_sim"])
        if e.get("E2_chrf") is not None:
            e_vals.append(e["E2_chrf"])
        if e.get("E3_bertscore") is not None:
            e_vals.append(e["E3_bertscore"])

    if not e_vals:
        # 没有 E 维度：沿用原权重
        return 0.15 * score_A + 0.45 * score_B + 0.25 * score_C + 0.15 * score_D
    else:
        score_E = sum(e_vals) / len(e_vals)
        return (0.10 * score_A + 0.35 * score_B +
                0.20 * score_C + 0.10 * score_D + 0.25 * score_E)


# ══════════════════════════════════════════════════════════════════════════════
# 评测单条记录
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_single(pred_text: str, gold_text: str,
                    use_dim_e: bool = False) -> dict:
    """
    评测单条预测，返回所有指标 + 综合分。
    use_dim_e=True 时计算 TED 和 ChrF（需要 zss/sacrebleu）；
    BERTScore 因需批量计算，在 evaluate_file() 中统一处理。
    """
    a_scores, pred_parsed = dim_a(pred_text)

    if pred_parsed is None:
        base = {
            **a_scores,
            "B1_in_recall": 0.0, "B2_in_prec": 0.0, "B3_in_f1": 0.0,
            "B4_out_recall": 0.0, "B5_out_prec": 0.0, "B6_out_f1": 0.0,
            "_n_pred_in": 0, "_n_gold_in": 0,
            "_n_pred_out": 0, "_n_gold_out": 0,
            "C1_type_acc": 0.0, "C2_rule_ratio": 0.0, "C3_out_cover": 0.0,
            "D1_yuan_norm": 1.0, "D2_chn_name": 1.0,
        }
        if use_dim_e:
            base.update({"E1_ted_sim": 0.0, "E2_chrf": 0.0, "_ted_raw": -1.0})
        base["score"] = 0.0
        return base

    _, gold_parsed = dim_a(gold_text)
    if gold_parsed is None:
        gold_parsed = {}

    b_scores = dim_b(pred_parsed, gold_parsed)
    c_scores = dim_c(pred_parsed, gold_parsed)
    d_scores = dim_d(pred_parsed)

    e_scores = {}
    if use_dim_e:
        e_scores = dim_e_text(pred_text, gold_text)

    score = composite_score(a_scores, b_scores, c_scores, d_scores,
                            e_scores if use_dim_e else None)

    return {**a_scores, **b_scores, **c_scores, **d_scores,
            **e_scores, "score": score}


# ══════════════════════════════════════════════════════════════════════════════
# 批量评测 & 报告
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_file(pred_file: str, label: str,
                  use_dim_e: bool = False,
                  use_bertscore: bool = False) -> list[dict]:
    records = []
    with open(pred_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    results = []
    for rec in records:
        metrics = evaluate_single(rec["prediction"], rec["reference"],
                                  use_dim_e=use_dim_e)
        metrics["id"]        = rec.get("id", "")
        metrics["law"]       = rec.get("law", "")
        metrics["article"]   = rec.get("article", "")
        metrics["meta_type"] = rec.get("meta_type", "?")
        results.append(metrics)

    # BERTScore：批量计算（需要 bert_score 库 + bert-base-chinese）
    if use_bertscore and use_dim_e:
        if not HAS_BERTSCORE:
            print("  [警告] bert_score 未安装，跳过 BERTScore 计算")
        else:
            print("  计算 BERTScore（bert-base-chinese）...")
            preds = [r["prediction"] for r in records]
            refs  = [r["reference"]  for r in records]
            _, _, F1 = bert_score_fn(preds, refs, lang="zh", verbose=False)
            for i, result in enumerate(results):
                result["E3_bertscore"] = float(F1[i])
                # 重新计算综合分（含 E3）
                a = {k: result[k] for k in ["A1_vsr","A2_ssr"] if k in result}
                b = {k: result[k] for k in result if k.startswith("B")}
                c = {k: result[k] for k in result if k.startswith("C")}
                d = {k: result[k] for k in result if k.startswith("D")}
                e = {k: result[k] for k in result if k.startswith("E")}
                result["score"] = composite_score(a, b, c, d, e)

    return results


def print_report(results: list[dict], label: str):
    def avg(key):
        vals = [r[key] for r in results if isinstance(r.get(key), float)]
        return sum(vals)/len(vals) if vals else 0.0

    def pct(key):
        return avg(key) * 100

    by_type = {"easy": [], "medium": [], "hard": []}
    for r in results:
        mt = r.get("meta_type", "?")
        if mt in by_type:
            by_type[mt].append(r)

    print(f"\n{'═'*60}")
    print(f"  {label}   N={len(results)}")
    print(f"{'═'*60}")
    print(f"  {'指标':<28} {'全部':>7}  {'easy':>7}  {'medium':>7}  {'hard':>7}")
    print(f"  {'-'*60}")

    has_e1 = any(r.get("E1_ted_sim") is not None for r in results)
    has_e2 = any(r.get("E2_chrf")    is not None for r in results)
    has_e3 = any(r.get("E3_bertscore") is not None for r in results)

    rows = [
        ("A1 VSR (JSON合法率)",      "A1_vsr",       True),
        ("A2 SSR (Schema通过率)",    "A2_ssr",       True),
        ("B1 Input  Recall",          "B1_in_recall", False),
        ("B2 Input  Precision",       "B2_in_prec",   False),
        ("B3 Input  F1",              "B3_in_f1",     False),
        ("B4 Output Recall",          "B4_out_recall",False),
        ("B5 Output Precision",       "B5_out_prec",  False),
        ("B6 Output F1",              "B6_out_f1",    False),
        ("C1 类型准确率",              "C1_type_acc",  False),
        ("C2 规则数量比",              "C2_rule_ratio",False),
        ("C3 输出完整覆盖",            "C3_out_cover", False),
        ("D1 货币规范（¥）",           "D1_yuan_norm", True),
        ("D2 变量名全中文",            "D2_chn_name",  True),
    ]
    if has_e1:
        rows.append(("E1 TED 相似度",     "E1_ted_sim",   False))
    if has_e2:
        rows.append(("E2 ChrF",           "E2_chrf",      False))
    if has_e3:
        rows.append(("E3 BERTScore",      "E3_bertscore", False))
    rows.append(("── 综合得分 ──",        "score",        False))

    def sub_avg(lst, key):
        vals = [r[key] for r in lst if isinstance(r.get(key), float)]
        return sum(vals)/len(vals) if vals else 0.0

    for name, key, is_pct in rows:
        all_val    = avg(key)
        easy_val   = sub_avg(by_type["easy"],   key)
        medium_val = sub_avg(by_type["medium"],  key)
        hard_val   = sub_avg(by_type["hard"],    key)
        if is_pct:
            all_val    *= 100
            easy_val   *= 100
            medium_val *= 100
            hard_val   *= 100
        suffix = "%" if is_pct else ""
        print(f"  {name:<28} {all_val:>6.1f}{suffix}  {easy_val:>6.1f}{suffix}  "
              f"{medium_val:>6.1f}{suffix}  {hard_val:>6.1f}{suffix}")

    print(f"\n  低分样本（score < 0.3，共 "
          f"{sum(1 for r in results if r.get('score',1)<0.3)} 条）：")
    low = sorted([r for r in results if r.get("score",1)<0.3],
                 key=lambda x: x.get("score",0))[:5]
    for r in low:
        print(f"    [{r['meta_type']}] {r['law']} {r['article']}  "
              f"score={r['score']:.3f}  "
              f"inR={r['B1_in_recall']:.2f} outR={r['B4_out_recall']:.2f}")


def compare_reports(r1: list[dict], r2: list[dict], l1: str, l2: str):
    def avg(results, key):
        vals = [r[key] for r in results if isinstance(r.get(key), float)]
        return sum(vals)/len(vals) if vals else 0.0

    keys = ["A1_vsr","A2_ssr","B1_in_recall","B2_in_prec","B3_in_f1",
            "B4_out_recall","B5_out_prec","B6_out_f1",
            "C1_type_acc","C2_rule_ratio","C3_out_cover",
            "D1_yuan_norm","D2_chn_name",
            "E1_ted_sim","E2_chrf","E3_bertscore",
            "score"]
    names = ["A1 VSR","A2 SSR","B1 In Recall","B2 In Prec","B3 In F1",
             "B4 Out Recall","B5 Out Prec","B6 Out F1",
             "C1 TypeAcc","C2 RuleRatio","C3 OutCover",
             "D1 YuanNorm","D2 ChnName",
             "E1 TED Sim","E2 ChrF","E3 BERTScore",
             "综合得分"]
    pct_keys = {"A1_vsr","A2_ssr","D1_yuan_norm","D2_chn_name"}

    print(f"\n{'═'*58}")
    print(f"  对比: {l1}  vs  {l2}")
    print(f"{'═'*58}")
    print(f"  {'指标':<22} {l1:>9} {l2:>9} {'变化':>8}")
    print(f"  {'-'*52}")
    for key, name in zip(keys, names):
        v1 = avg(r1, key) * (100 if key in pct_keys else 1)
        v2 = avg(r2, key) * (100 if key in pct_keys else 1)
        # 跳过两边都为 0 的 E 指标（未计算）
        if key.startswith("E") and v1 == 0.0 and v2 == 0.0:
            continue
        delta = v2 - v1
        arrow = "↑" if delta > 0.001 else ("↓" if delta < -0.001 else "→")
        suf = "%" if key in pct_keys else ""
        if key == "score":
            print(f"  {'-'*52}")
        print(f"  {name:<22} {v1:>8.3f}{suf} {v2:>8.3f}{suf} "
              f"{arrow}{abs(delta):>5.3f}{suf}")


# ══════════════════════════════════════════════════════════════════════════════
# 偏好对构建模式
# ══════════════════════════════════════════════════════════════════════════════

def build_pref_from_candidates(samples_file: str, output_file: str,
                                tokenizer_path: str | None = None,
                                score_gap: float = 0.10):
    """
    从候选文件构建偏好对。
    候选文件格式：每条记录有 prompt / gold / candidates (list of texts)
    chosen  = gold（或得分最高的候选）
    rejected = 得分最低且与 gold 得分差 >= score_gap 的候选
    """
    records = []
    with open(samples_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    pairs = []
    for rec in records:
        gold     = rec["gold"]
        cands    = rec["candidates"]    # list of str
        prompt   = rec["prompt"]

        gold_metrics = evaluate_single(gold, gold)  # gold vs itself = 1.0
        scored_cands = []
        for c in cands:
            m = evaluate_single(c, gold)
            scored_cands.append((c, m["score"], m))

        # 找得分最低的 rejected（与 gold 分差够大）
        scored_cands.sort(key=lambda x: x[1])
        worst_text, worst_score, worst_metrics = scored_cands[0]

        if worst_score >= (1.0 - score_gap):
            continue  # 候选都很好，不生成偏好对

        # rejected_reason：列出主要问题
        issues = []
        if worst_metrics.get("A1_vsr", 1) < 1:
            issues.append("JSON解析失败")
        if worst_metrics.get("A2_ssr", 1) < 1:
            issues.extend(worst_metrics.get("_issues_A", []))
        if worst_metrics.get("B1_in_recall", 1) < 0.6:
            issues.append(f"输入变量遗漏（召回={worst_metrics['B1_in_recall']:.2f}，"
                          f"pred={worst_metrics.get('_n_pred_in','?')}个 vs gold={worst_metrics.get('_n_gold_in','?')}个）")
        if worst_metrics.get("B4_out_recall", 1) < 0.6:
            issues.append(f"输出变量遗漏（召回={worst_metrics['B4_out_recall']:.2f}，"
                          f"pred={worst_metrics.get('_n_pred_out','?')}个 vs gold={worst_metrics.get('_n_gold_out','?')}个）")
        if worst_metrics.get("C1_type_acc", 1) < 0.8:
            issues.append(f"类型错误（准确率={worst_metrics['C1_type_acc']:.2f}）")
        if worst_metrics.get("D1_yuan_norm", 1) < 1:
            issues.append("货币符号使用了$而非¥")
        if worst_metrics.get("D2_chn_name", 1) < 1:
            issues.append(f"变量名含英文: {worst_metrics.get('_non_chn_names', [])}")

        pairs.append({
            "prompt":              prompt,
            "chosen":              gold,
            "rejected":            worst_text,
            "law":                 rec.get("law", ""),
            "article":             rec.get("article", ""),
            "meta_type":           rec.get("meta_type", ""),
            "sample_id":           rec.get("id", ""),
            "score_chosen":        1.0,
            "score_rejected":      round(worst_score, 4),
            "rejected_compile_ok": False,
            "rejected_reason":     "[BENCH] " + "; ".join(issues) if issues else "[BENCH] 综合得分低",
            "bench_metrics":       {k: round(v, 4) for k, v in worst_metrics.items()
                                    if isinstance(v, float)},
        })

    with open(output_file, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"偏好对构建完成：{len(pairs)} 条 → {output_file}")
    if pairs:
        avg_score = sum(p["score_rejected"] for p in pairs) / len(pairs)
        print(f"  rejected 平均得分: {avg_score:.3f}")
        issue_types = {}
        for p in pairs:
            for issue in p["rejected_reason"].replace("[BENCH] ","").split("; "):
                k = issue[:30]
                issue_types[k] = issue_types.get(k, 0) + 1
        print("  主要问题类型 Top-5:")
        for k, v in sorted(issue_types.items(), key=lambda x: -x[1])[:5]:
            print(f"    {v:3d}x  {k}")


# ══════════════════════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred",         default=None)
    parser.add_argument("--pred2",        default=None)
    parser.add_argument("--label",        default="Model1")
    parser.add_argument("--label2",       default="Model2")
    parser.add_argument("--use_dim_e",    action="store_true",
                        help="启用维度 E（TED+ChrF），需要 zss 和 sacrebleu")
    parser.add_argument("--use_bertscore", action="store_true",
                        help="启用 BERTScore（需要 bert_score + bert-base-chinese，较慢）")
    parser.add_argument("--pref_mode",    action="store_true",
                        help="偏好对构建模式（需要 --samples_file）")
    parser.add_argument("--samples_file", default=None)
    parser.add_argument("--output_file",  default="extractor_gold_pref_v2.jsonl")
    parser.add_argument("--score_gap",    type=float, default=0.10,
                        help="chosen/rejected 分差阈值（默认0.10）")
    args = parser.parse_args()

    # 检查可选库
    if args.use_dim_e:
        if not HAS_ZSS:
            print("  [警告] zss 未安装（pip install zss），跳过 TED 计算")
        if not HAS_SACREBLEU:
            print("  [警告] sacrebleu 未安装（pip install sacrebleu），跳过 ChrF 计算")

    use_e = args.use_dim_e and (HAS_ZSS or HAS_SACREBLEU)

    if args.pref_mode:
        build_pref_from_candidates(
            args.samples_file, args.output_file, score_gap=args.score_gap
        )
        return

    if args.pred:
        r1 = evaluate_file(args.pred,  args.label,
                           use_dim_e=use_e, use_bertscore=args.use_bertscore)
        print_report(r1, args.label)

        if args.pred2:
            r2 = evaluate_file(args.pred2, args.label2,
                               use_dim_e=use_e, use_bertscore=args.use_bertscore)
            print_report(r2, args.label2)
            compare_reports(r1, r2, args.label, args.label2)


if __name__ == "__main__":
    main()
