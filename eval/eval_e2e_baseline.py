#!/usr/bin/env python3
"""
E2E Baseline 评测脚本
=====================
功能：调用任意 OpenRouter 兼容的 LLM API，在 E2E 测试集上做推理，
      然后计算 CBR / ChrF / BERTScore-F1 / TED 四项指标。

替代原 deepseek_dtod.ipynb（功能等价，去除 API key 硬编码）。

用法（必须提供 API key）:
  # 使用环境变量（推荐）
  export OPENROUTER_API_KEY=sk-or-v1-xxxxxxxx
  python eval/eval_e2e_baseline.py --model deepseek/deepseek-v4-flash

  # 或通过参数传入
  python eval/eval_e2e_baseline.py \
      --model  deepseek/deepseek-v4-flash \
      --api_key sk-or-v1-xxxxxxxx

  # 指定其他模型
  python eval/eval_e2e_baseline.py --model openai/gpt-4o-mini
  python eval/eval_e2e_baseline.py --model qwen/qwen3.5-flash:free

支持断点续传：已生成的预测自动跳过，重跑可继续。
"""

import os
import sys
import json
import re
import time
import argparse
import csv
from pathlib import Path
from collections import Counter

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# ── 路径 ──────────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).resolve().parent.parent
TEST_DATA_PATH = ROOT_DIR / "data" / "test" / "sft_e2e_test.jsonl"
RESULTS_DIR   = ROOT_DIR / "results" / "e2e_baselines"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="E2E LLM baseline evaluation")
    p.add_argument("--model",        default="deepseek/deepseek-v4-flash",
                   help="OpenRouter model identifier (default: deepseek/deepseek-v4-flash)")
    p.add_argument("--api_key",      default=None,
                   help="OpenRouter API key (default: $OPENROUTER_API_KEY)")
    p.add_argument("--base_url",     default="https://openrouter.ai/api/v1",
                   help="API base URL (default: OpenRouter)")
    p.add_argument("--test_file",    default=str(TEST_DATA_PATH),
                   help="Path to E2E test JSONL")
    p.add_argument("--output_dir",   default=str(RESULTS_DIR),
                   help="Directory to save predictions and metrics")
    p.add_argument("--timeout",      type=int, default=120, help="API timeout (s)")
    p.add_argument("--retries",      type=int, default=3,   help="Retries on failure")
    p.add_argument("--interval",     type=float, default=1.0,
                   help="Seconds between API requests")
    p.add_argument("--skip_bert",    action="store_true",
                   help="Skip BERTScore (saves time, needs ~400MB model download)")
    return p.parse_args()


# ── 工具函数 ──────────────────────────────────────────────────────────────────
def clean_code(raw: str) -> str:
    """剥除 ```catala ... ``` 标记，保留裸代码"""
    raw = re.sub(r"```\s*(catala|Catala|CATALA)?\s*\n?", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\n?\s*```", "", raw)
    raw = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", raw)
    return raw.strip()


def is_valid_catala(text: str) -> bool:
    return "declaration scope" in text and "scope " in text


def calculate_chrf(pred: str, ref: str, beta: float = 2.0) -> float:
    if not pred or not ref:
        return 0.0
    def ngrams(text, n):
        return Counter(text[i:i+n] for i in range(len(text) - n + 1))
    prec_sum = rec_sum = 0.0
    for n in range(1, 7):
        pn, rn = ngrams(pred, n), ngrams(ref, n)
        c = sum((pn & rn).values())
        p_cnt, r_cnt = sum(pn.values()), sum(rn.values())
        prec_sum += c / p_cnt if p_cnt else 0.0
        rec_sum  += c / r_cnt if r_cnt else 0.0
    avg_p, avg_r = prec_sum / 6, rec_sum / 6
    if avg_p + avg_r == 0:
        return 0.0
    return (1 + beta**2) * avg_p * avg_r / (beta**2 * avg_p + avg_r)


def calculate_ted(pred: str, ref: str) -> float:
    """归一化 token 编辑距离（越低越好）"""
    if not pred or not ref:
        return 1.0
    def tokenize(s):
        s = re.sub(r"([:;,.(){}[\]=<>+\-*/])", r" \1 ", s)
        return [t for t in s.lower().split() if t]
    pt, rt = tokenize(pred), tokenize(ref)
    m, n = len(pt), len(rt)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            tmp = dp[j]
            dp[j] = prev if pt[i-1] == rt[j-1] else 1 + min(prev, dp[j], dp[j-1])
            prev = tmp
    return dp[n] / max(m, n, 1)


# ── 数据加载 ──────────────────────────────────────────────────────────────────
def load_dataset(path: str) -> list:
    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            ref_code = ""
            for msg in item["messages"]:
                if msg["role"] == "assistant":
                    ref_code = msg["content"]
                    break
            data.append({
                "id":         item["id"],
                "law":        item.get("law", ""),
                "article":    item.get("article", ""),
                "meta_type":  item.get("meta_type", ""),
                "messages":   item["messages"],
                "ref_clean":  clean_code(ref_code),
            })
    print(f"  加载完成：{len(data)} 条样本  ({path})")
    return data


# ── API 调用 ──────────────────────────────────────────────────────────────────
def call_api(client, model: str, messages: list,
             timeout: int, retries: int) -> str:
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                timeout=timeout,
                extra_headers={
                    "HTTP-Referer": "https://github.com",
                    "X-Title":      "LexCatala-Evaluation",
                },
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            print(f"    [Retry {attempt+1}/{retries}] {str(e)[:120]}")
            time.sleep(2)
    return ""


def load_finished_ids(pred_path: Path) -> set:
    done = set()
    if not pred_path.exists():
        return done
    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                if d.get("prediction", "").strip():
                    done.add(d["id"])
    return done


def run_inference(client, model: str, data: list,
                  pred_path: Path, timeout: int,
                  retries: int, interval: float):
    done = load_finished_ids(pred_path)
    todo = [x for x in data if x["id"] not in done]

    if not todo:
        print("  所有样本已完成，跳过推理阶段")
        return

    print(f"  待推理：{len(todo)} 条（已完成 {len(done)} 条）")
    with open(pred_path, "a", encoding="utf-8") as f:
        for i, item in enumerate(todo):
            sid = item["id"]
            print(f"  [{len(done)+i+1}/{len(data)}] {sid}", end=" ... ", flush=True)
            pred = call_api(client, model, item["messages"], timeout, retries)
            if pred:
                json.dump({"id": sid, "prediction": pred}, f, ensure_ascii=False)
                f.write("\n")
                print(f"OK ({len(pred)} chars)")
            else:
                print("EMPTY — will retry next run")
            time.sleep(interval)

    print("  推理完成")


# ── 评测 ──────────────────────────────────────────────────────────────────────
def run_evaluation(data: list, pred_path: Path,
                   out_dir: Path, skip_bert: bool):
    pred_map = {}
    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line.strip())
            pred_map[d["id"]] = d["prediction"]

    # BERTScore（可选）
    bert_fn = None
    if not skip_bert:
        try:
            from bert_score import score as bs_score
            def bert_fn(preds, refs):
                print("  [BERTScore] 计算中（首次运行下载 ~400MB 模型）...")
                _, _, F = bs_score(preds, refs, lang="zh", verbose=False,
                                   model_type="bert-base-chinese")
                return F.tolist()
        except ImportError:
            print("  [!] bert_score 未安装，跳过。运行: pip install bert-score")

    rows = []
    for item in data:
        sid  = item["id"]
        raw  = pred_map.get(sid, "")
        pred = clean_code(raw)
        ref  = item["ref_clean"]

        rows.append({
            "id":         sid,
            "law":        item["law"],
            "article":    item["article"],
            "meta_type":  item["meta_type"],
            "cbr":        int(is_valid_catala(pred)),
            "chrf":       round(calculate_chrf(pred, ref), 4),
            "ted":        round(calculate_ted(pred, ref), 4),
            "bert":       None,
            "pred_clean": pred,
            "ref_clean":  ref,
        })

    # BERTScore（批量）
    if bert_fn:
        preds_all = [r["pred_clean"] for r in rows]
        refs_all  = [r["ref_clean"]  for r in rows]
        scores    = bert_fn(preds_all, refs_all)
        for r, s in zip(rows, scores):
            r["bert"] = round(s, 4)

    # 汇总
    n      = len(rows)
    cbr    = sum(r["cbr"]  for r in rows) / n
    chrf   = np.mean([r["chrf"] for r in rows])
    ted    = np.mean([r["ted"]  for r in rows])
    bert   = np.mean([r["bert"] for r in rows if r["bert"] is not None]) \
             if any(r["bert"] is not None for r in rows) else None

    print(f"\n{'='*60}")
    print(f"  样本总数   : {n}")
    print(f"  CBR        : {cbr:.4f}  ({int(cbr*n)}/{n})")
    print(f"  ChrF       : {chrf:.4f}")
    print(f"  TED        : {ted:.4f}  (越低越好)")
    if bert is not None:
        print(f"  BERTScore  : {bert:.4f}")
    print(f"{'='*60}")

    # 分难度
    for level in ["easy", "medium", "hard"]:
        sub = [r for r in rows if r["meta_type"] == level]
        if not sub:
            continue
        print(f"  [{level:6}]  CBR={np.mean([r['cbr'] for r in sub]):.3f}"
              f"  ChrF={np.mean([r['chrf'] for r in sub]):.3f}"
              f"  TED={np.mean([r['ted'] for r in sub]):.3f}")

    # 保存明细 CSV
    csv_path = out_dir / "metrics_detail.csv"
    fieldnames = ["id","law","article","meta_type","cbr","chrf","ted","bert"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})
    print(f"\n  明细已保存：{csv_path}")

    # 保存汇总 JSON
    summary = {"model": str(out_dir.name), "n": n,
               "cbr": cbr, "chrf": float(chrf), "ted": float(ted)}
    if bert is not None:
        summary["bert"] = float(bert)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # API key 优先级：--api_key > 环境变量
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        print("[ERROR] 未提供 API key。\n"
              "  方法1: export OPENROUTER_API_KEY=sk-or-v1-...\n"
              "  方法2: python eval_e2e_baseline.py --api_key sk-or-v1-...")
        sys.exit(1)

    try:
        from openai import OpenAI
    except ImportError:
        print("[ERROR] 未安装 openai 库: pip install openai")
        sys.exit(1)

    # 以模型名生成安全的目录名
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", args.model)
    out_dir   = Path(args.output_dir) / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    client = OpenAI(api_key=api_key, base_url=args.base_url)

    print(f"\n{'='*60}")
    print(f"  模型  : {args.model}")
    print(f"  输出  : {out_dir}")
    print(f"{'='*60}\n")

    print("── 阶段 1：加载数据 ──")
    data = load_dataset(args.test_file)

    print("\n── 阶段 2：LLM 推理（断点续传）──")
    run_inference(client, args.model, data, pred_path,
                  args.timeout, args.retries, args.interval)

    print("\n── 阶段 3：计算指标 ──")
    run_evaluation(data, pred_path, out_dir, args.skip_bert)

    print("\n完成。")


if __name__ == "__main__":
    main()
