#!/usr/bin/env python3
"""
E2E Pipeline 评测脚本
=====================
指标：
  - Code block rate : 是否生成了合法 Catala 代码（含 declaration scope + scope）
  - ChrF            : 字符 n-gram F-score（sacrebleu）
  - BERTScore-F1    : 语义相似度（bert_score，中文 BERT）
  - TED proxy       : 归一化字符级编辑距离（无 Catala 编译器时的替代指标）

用法:
  python eval_pipeline.py [--pred_file ...]
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
import argparse
from pathlib import Path

ROOT_DIR     = Path(__file__).resolve().parent.parent
DEFAULT_PRED = ROOT_DIR / "results" / "pipeline_predictions.jsonl"


# ── 工具函数 ──────────────────────────────────────────────────────────────────
def load_jsonl(path):
    records = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def strip_code_block(text: str) -> str:
    """剥掉 ```catala ... ``` 包裹，还原裸代码"""
    import re
    text = text.strip()
    m = re.search(r'```(?:catala)?\s*\n(.*?)(?:```.*)?$', text, re.DOTALL)
    return m.group(1).strip() if m else text


def normalize_dialect(text: str) -> str:
    """把 Formalizer 的非标准方言统一为 Reference 使用的标准 Catala 写法"""
    import re
    # 类型声明：X : boolean → X content boolean
    text = re.sub(r'(\S+)\s+:\s+boolean\b', r'\1 content boolean', text)
    text = re.sub(r'(\S+)\s+:\s+money\b',   r'\1 content money',   text)
    text = re.sub(r'(\S+)\s+:\s+integer\b', r'\1 content integer', text)
    text = re.sub(r'(\S+)\s+:\s+decimal\b', r'\1 content decimal', text)
    text = re.sub(r'(\S+)\s+:\s+date\b',    r'\1 content date',    text)
    text = re.sub(r'(\S+)\s+:\s+duration\b',r'\1 content duration',text)
    text = re.sub(r'(\S+)\s+:\s+string\b',  r'\1 content string',  text)
    # rule 条件：when → under condition
    text = re.sub(r'\bwhen\b', 'under condition', text)
    # scope 语法：scope X implementation → scope X:
    text = re.sub(r'(scope\s+\S+)\s+implementation\b', r'\1:', text)
    # 中间变量：local → internal
    text = re.sub(r'^\s*local\s+', lambda m: m.group(0).replace('local', 'internal'), text,
                  flags=re.MULTILINE)
    return text


def is_valid_catala(text: str) -> bool:
    """判断是否包含合法 Catala 代码结构"""
    text = text.strip()
    has_decl  = 'declaration scope' in text
    has_scope = ('scope ' in text)
    return has_decl and has_scope


# ── TED proxy：归一化字符级编辑距离 ──────────────────────────────────────────
def _ned(s1: str, s2: str, max_len: int = 3000) -> float:
    """Normalized Edit Distance（字符级），截断超长字符串"""
    s1 = s1[:max_len]
    s2 = s2[:max_len]
    m, n = len(s1), len(s2)
    if m == 0 and n == 0:
        return 0.0
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if s1[i-1] == s2[j-1] else 1 + min(prev, dp[j], dp[j-1])
            prev = temp
    return dp[n] / max(m, n)


# ── ChrF ─────────────────────────────────────────────────────────────────────
def compute_chrf(preds, refs):
    try:
        from sacrebleu.metrics import CHRF
    except ImportError:
        print("  [!] sacrebleu 未安装，运行: pip install sacrebleu")
        return None
    chrf = CHRF()
    scores = [chrf.sentence_score(p, [r]).score / 100.0 for p, r in zip(preds, refs)]
    return sum(scores) / len(scores)


# ── BERTScore ─────────────────────────────────────────────────────────────────
def compute_bertscore(preds, refs):
    try:
        from bert_score import score as bs_score
    except ImportError:
        print("  [!] bert_score 未安装，运行: pip install bert-score")
        return None
    print("  [BERTScore] 计算中（首次运行会下载模型，约 400MB）...")
    _, _, F = bs_score(preds, refs, lang='zh', verbose=False,
                       model_type='bert-base-chinese')
    return F.mean().item()


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred_file', default=DEFAULT_PRED)
    args = parser.parse_args()

    records = load_jsonl(args.pred_file)
    print(f"共 {len(records)} 条预测\n")

    preds_raw = [r['prediction'] for r in records]
    preds     = [strip_code_block(p) for p in preds_raw]
    preds_norm= [normalize_dialect(p) for p in preds]
    refs      = [r['reference'] for r in records]

    stripped = sum(1 for raw, p in zip(preds_raw, preds) if raw != p)
    normed   = sum(1 for a, b in zip(preds, preds_norm) if a != b)
    print(f"剥除代码块  : {stripped}/{len(preds)} 条")
    print(f"方言规范化  : {normed}/{len(preds)} 条有改动\n")

    def run_metrics(tag, pred_list):
        valid  = [p for p in pred_list if is_valid_catala(p)]
        cbr    = len(valid) / len(pred_list)
        ted    = sum(_ned(p, r) for p, r in zip(pred_list, refs)) / len(pred_list)
        chrf   = compute_chrf(pred_list, refs)
        bs     = compute_bertscore(pred_list, refs)
        print(f"\n{'─'*50}")
        print(f"【{tag}】")
        print(f"  Code block rate : {len(valid)}/{len(pred_list)} = {cbr:.3f}")
        print(f"  TED proxy (NED) : {ted:.4f}")
        if chrf is not None: print(f"  ChrF            : {chrf:.4f}")
        if bs   is not None: print(f"  BERTScore-F1    : {bs:.4f}")
        return dict(cbr=cbr, ted=ted, chrf=chrf, bs=bs)

    r1 = run_metrics("原始输出（剥代码块）", preds)
    r2 = run_metrics("方言规范化后",         preds_norm)

    # ── 对比汇总 ──────────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print("【对比】")
    print(f"  {'指标':<16} {'原始':>8}  {'规范化后':>8}  {'变化':>8}")
    print(f"  {'-'*44}")
    for key, label in [('cbr','Code block rate'),('ted','TED proxy'),
                        ('chrf','ChrF'),('bs','BERTScore-F1')]:
        v1, v2 = r1[key], r2[key]
        if v1 is None: continue
        arrow = '↑' if (key!='ted' and v2>v1) or (key=='ted' and v2<v1) else ('↓' if v2!=v1 else '→')
        print(f"  {label:<16} {v1:>8.4f}  {v2:>8.4f}  {arrow}{abs(v2-v1):.4f}")

    # ── 几条样例 ──────────────────────────────────────────────────────────────
    print("\n── 前 2 条样例（ext_output + prediction 前 300 字）──")
    for i, r in enumerate(records[:2]):
        print(f"\n[{i+1}] {r.get('id','')}")
        ext = r.get('ext_output', '')
        print(f"  Extractor JSON (前150字): {ext[:150].strip()} ...")
        pred = r['prediction']
        print(f"  Catala 输出 (前300字):\n{pred[:300].strip()} ...")


if __name__ == '__main__':
    main()
