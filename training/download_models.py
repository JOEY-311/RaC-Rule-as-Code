#!/usr/bin/env python3
"""
模型下载脚本
============
下载 DPO/SFT 训练所需的两个基座模型到本地：
  - DeepSeek-R1-Distill-Qwen-7B   → Extractor (法条 → JSON)
  - Qwen2.5-Coder-7B-Instruct     → Formalizer (JSON → Catala)

用法：
  python download_models.py [--mirror hf|modelscope]

  --mirror hf           使用 HuggingFace 镜像 (hf-mirror.com，推荐国内)
  --mirror modelscope   使用 ModelScope (阿里云，速度最快)
  --mirror official     使用 HuggingFace 官方 (国际网络)

环境要求：
  pip install huggingface_hub modelscope   # 二选一
"""

import argparse
import os
import sys
from pathlib import Path

BASE       = Path(r"E:\学习资源\大三下\自然语言处理\大作业")
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODELS = {
    "extractor": {
        "hf_id":         "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "ms_id":         "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "local_dir":     MODELS_DIR / "DeepSeek-R1-Distill-Qwen-7B",
        "desc":          "Extractor 基座模型（法条→JSON）",
        "approx_size":   "~14 GB",
    },
    "formalizer": {
        "hf_id":         "Qwen/Qwen2.5-Coder-7B-Instruct",
        "ms_id":         "Qwen/Qwen2.5-Coder-7B-Instruct",
        "local_dir":     MODELS_DIR / "Qwen2.5-Coder-7B-Instruct",
        "desc":          "Formalizer 基座模型（JSON→Catala）",
        "approx_size":   "~15 GB",
    },
}

# 下载时忽略的非必要文件（节省空间）
IGNORE_PATTERNS = [
    "*.msgpack", "*.h5", "flax_model*",
    "tf_model*", "rust_model*",
    "onnx/*", "*.ot",
]


def download_hf(model_key: str, mirror: str) -> None:
    """使用 huggingface_hub 下载（支持镜像）"""
    from huggingface_hub import snapshot_download

    m = MODELS[model_key]
    endpoint = {
        "hf":       "https://hf-mirror.com",
        "official": "https://huggingface.co",
    }.get(mirror, "https://hf-mirror.com")

    print(f"\n[{model_key}] 下载 {m['desc']}")
    print(f"  来源: {endpoint}/{m['hf_id']}")
    print(f"  目标: {m['local_dir']}")
    print(f"  大小: {m['approx_size']}")

    if m["local_dir"].exists() and any(m["local_dir"].iterdir()):
        print(f"  [跳过] 目录已存在且非空，如需重下请手动删除")
        return

    snapshot_download(
        repo_id         = m["hf_id"],
        local_dir       = str(m["local_dir"]),
        endpoint        = endpoint,
        ignore_patterns = IGNORE_PATTERNS,
        # resume_download 在 huggingface_hub ≥1.0 中已弃用，默认开启断点续传
    )
    print(f"  [完成] {model_key} 下载成功")


def download_modelscope(model_key: str) -> None:
    """使用 ModelScope 下载（阿里云，国内最快）"""
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError:
        print("请先安装: pip install modelscope")
        sys.exit(1)

    m = MODELS[model_key]
    print(f"\n[{model_key}] 下载 {m['desc']} via ModelScope")
    print(f"  来源: {m['ms_id']}")
    print(f"  目标: {m['local_dir']}")
    print(f"  大小: {m['approx_size']}")

    if m["local_dir"].exists() and any(m["local_dir"].iterdir()):
        print(f"  [跳过] 目录已存在且非空")
        return

    snapshot_download(
        model_id   = m["ms_id"],
        cache_dir  = str(MODELS_DIR),
    )
    print(f"  [完成] {model_key} 下载成功")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 RaC 项目基座模型")
    parser.add_argument(
        "--mirror",
        choices=["hf", "modelscope", "official"],
        default="hf",
        help="下载镜像源（默认: hf = hf-mirror.com）",
    )
    parser.add_argument(
        "--model",
        choices=["extractor", "formalizer", "all"],
        default="all",
        help="下载哪个模型（默认: all）",
    )
    args = parser.parse_args()

    keys = list(MODELS.keys()) if args.model == "all" else [args.model]

    print("=" * 60)
    print("RaC 项目模型下载器")
    print(f"  镜像: {args.mirror}")
    print(f"  目标目录: {MODELS_DIR}")
    print(f"  预计总大小: ~30 GB")
    print("=" * 60)

    for key in keys:
        try:
            if args.mirror == "modelscope":
                download_modelscope(key)
            else:
                download_hf(key, args.mirror)
        except KeyboardInterrupt:
            print("\n[中断] 用户中断下载，已下载部分会在下次自动续传")
            break
        except Exception as e:
            print(f"\n[错误] {key} 下载失败: {e}")
            print("  请检查网络连接或更换镜像源（--mirror modelscope）")

    print("\n下载完成。")
    print(f"模型目录: {MODELS_DIR}")
    for key, m in MODELS.items():
        status = "✓ 已下载" if m["local_dir"].exists() else "✗ 未下载"
        print(f"  {status}  {m['local_dir'].name}")


if __name__ == "__main__":
    main()
