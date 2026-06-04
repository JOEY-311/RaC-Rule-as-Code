#!/usr/bin/env python3
"""对 results/baselines/ 目录中三个 baseline 结果文件跑 Extractor Bench 指标，
并与微调模型结果（results/extractor/）做横向对比。

用法:
  python eval/eval_baselines.py
  python eval/eval_baselines.py --results_dir results/extractor
"""
import sys, json, argparse
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

# 把 eval/ 目录加入 sys.path，使 extractor_bench 可以直接 import
EVAL_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))
from extractor_bench import evaluate_single

BENCH_DIR = ROOT_DIR / "results" / "baselines"

FILES = [
    ('GPT-4o-mini',  'baseline_extractor_gpt4o_mini_results.jsonl', 'gpt4o_mini_prediction'),
    ('DeepSeek',     'baseline_extractor_deepseek_results.jsonl',    'deepseek_prediction'),
    ('Qwen (zero)',  'baseline_extractor_qwen_results.jsonl',         'qwen_prediction'),
]

# 同时也加载已有的微调模型结果做对比
FINETUNED = [
    ('Base',   ROOT_DIR / 'results' / 'extractor' / 'base_predictions.jsonl',   'prediction'),
    ('SFT',    ROOT_DIR / 'results' / 'extractor' / 'sft_predictions.jsonl',    'prediction'),
    ('DPO-v4', ROOT_DIR / 'results' / 'extractor' / 'dpo_v4_predictions.jsonl', 'prediction'),
]

def load_and_eval(path, pred_key, ref_key='messages'):
    records = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    results = []
    for rec in records:
        pred = rec.get(pred_key, '')
        if ref_key == 'messages':
            ref = rec['messages'][-1]['content']
        else:
            ref = rec.get(ref_key, '')
        m = evaluate_single(str(pred), str(ref))
        m['id'] = rec.get('id', '')
        m['meta_type'] = rec.get('meta_type', '?')
        results.append(m)
    return results

def summarize(label, results):
    def avg(k):
        vals = [r[k] for r in results if isinstance(r.get(k), float)]
        return sum(vals)/len(vals) if vals else 0.0
    return {
        'label':      label,
        'n':          len(results),
        'VSR':        avg('A1_vsr'),
        'SSR':        avg('A2_ssr'),
        'Input F1':   avg('B3_in_f1'),
        'Output F1':  avg('B6_out_f1'),
        'TypeAcc':    avg('C1_type_acc'),
        'RuleR':      avg('C2_rule_ratio'),
        'Score':      avg('score'),
    }

all_summaries = []

print('评测 Baseline 模型...')
for label, fname, pred_key in FILES:
    path = BENCH_DIR / fname
    results = load_and_eval(path, pred_key, ref_key='messages')
    all_summaries.append(summarize(label, results))
    print(f'  {label}: {len(results)} 条完成')

print('评测微调模型...')
for label, path, pred_key in FINETUNED:
    path = Path(path)
    try:
        results = load_and_eval(path, pred_key, ref_key='reference')
        all_summaries.append(summarize(label, results))
        print(f'  {label}: {len(results)} 条完成')
    except FileNotFoundError:
        print(f'  {label}: 文件不存在，跳过')

# ── 打印对比表 ─────────────────────────────────────────────────────────────────
COLS = ['VSR', 'SSR', 'Input F1', 'Output F1', 'TypeAcc', 'RuleR', 'Score']
sep  = '─' * 82

print(f'\n{sep}')
print(f'  {"模型":<14}  {"N":>4}  ' +
      '  '.join(f'{c:>9}' for c in COLS))
print(sep)

for s in all_summaries:
    vals = '  '.join(f'{s[c]:>9.3f}' for c in COLS)
    print(f'  {s["label"]:<14}  {s["n"]:>4}  {vals}')

print(sep)
