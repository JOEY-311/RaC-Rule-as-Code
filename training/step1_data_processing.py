#!/usr/bin/env python3
"""
Step 1: Data Cleaning and Train/Test Split
==========================================
- 排除 .err 标记的 Catala 编译失败条目
- 修复 extractor.json 中嵌入未转义双引号的问题（36 个文件）
- 合并 税收征管法_全文 与 税收征管法 独有条目，去重
- 从 catala_cn 文件的 > 行提取原始法条文本
- 按 meta.type 分层抽样，80% train / 20% test
- 输出 sft_extractor_train/test.jsonl 和 sft_formalizer_train/test.jsonl
"""

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

random.seed(42)

# ── 路径配置 ────────────────────────────────────────────────────────────────
BASE    = Path(r"E:\学习资源\大三下\自然语言处理\大作业")
DATASET = BASE / "dataset"
OUT     = BASE / "processed"
OUT.mkdir(exist_ok=True)

# 主要来源文件夹（优先从这里读）
PRIMARY_SOURCES = [
    "个人所得税法",
    "劳动合同法",
    "民法典",
    "税收征管法_全文",   # 税收征管法的完整版
]

# 仅从旧版 税收征管法 补充这两条（税收征管法_全文 中没有）
EXTRA_FROM_OLD_TAXLAW = {"第52条第1款", "第52条第2款"}

# ── 收集所有 .err 标记（Catala 编译失败）────────────────────────────────────
ERR_STEMS: set[str] = set()
for root, _, files in os.walk(DATASET):
    for f in files:
        if f.endswith(".err"):
            # stem = 完整路径（不含 .err 后缀）
            ERR_STEMS.add(os.path.join(root, f[:-4]))


# ── JSON 自动修复：处理 description/condition 中嵌套未转义 " ───────────────
def _fix_embedded_quotes(text: str) -> str:
    """
    状态机：扫描 JSON 文本，对 string 值内部的非转义 " 自动添加反斜杠转义。
    判断依据：当前 " 是结构性关闭引号，当且仅当其后（跳过空白）为 : , } ]。
    """
    result: list[str] = []
    i = 0
    in_string = False

    while i < len(text):
        c = text[i]

        # 已转义字符：直接透传
        if c == "\\" and in_string:
            result.append(c)
            if i + 1 < len(text):
                result.append(text[i + 1])
                i += 2
            else:
                i += 1
            continue

        if c == '"':
            if not in_string:
                in_string = True
                result.append(c)
            else:
                # 判断是关闭引号还是嵌入引号
                j = i + 1
                while j < len(text) and text[j] in " \t\r\n":
                    j += 1
                if j >= len(text) or text[j] in ":,}]":
                    # 结构性关闭引号
                    in_string = False
                    result.append(c)
                else:
                    # 嵌入引号：转义
                    result.append('\\"')
        else:
            result.append(c)

        i += 1

    return "".join(result)


def load_json_robust(path: Path):
    """
    尝试解析 JSON 文件，失败时自动修复嵌入引号后重试。
    返回 (data_dict, was_fixed: bool) 或 (None, None) 表示无法修复。
    """
    raw = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw), False
    except json.JSONDecodeError:
        pass

    fixed = _fix_embedded_quotes(raw)
    try:
        return json.loads(fixed), True
    except json.JSONDecodeError:
        return None, None


# ── 从 Catala 文件提取原始法条文本 ──────────────────────────────────────────
# 这些前缀是 Formalizer 添加的结构注释，不是法条原文
_ANNOTATION_PREFIXES = (
    "声明", "定义", "Formalizer", "formalizer",
    "注：", "注意", "本条", "以下", "补充：",
    "由于", "备注", "说明",
)


def extract_law_text(catala_path: Path) -> str:
    """
    提取 Catala 文件中 > 行（Catala 的 literate programming 法条原文注释），
    过滤掉 Formalizer 添加的结构性注释行，拼接为完整法条文本。
    """
    content = catala_path.read_text(encoding="utf-8")
    fragments: list[str] = []

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped.startswith("> "):
            continue
        text = stripped[2:].strip()
        if not text:
            continue
        # 跳过结构注释行
        if any(text.startswith(p) for p in _ANNOTATION_PREFIXES):
            continue
        # 跳过过短的行（极可能是注释词组而非法条文本）
        if len(text) < 4:
            continue
        fragments.append(text)

    return "\n".join(fragments)


# ── 收集文章 ────────────────────────────────────────────────────────────────
articles: list[dict] = []

_fix_log: list[str] = []
_skip_log: list[str] = []


def collect_folder(folder_name: str, article_filter: set[str] | None = None) -> None:
    folder = DATASET / folder_name
    if not folder.exists():
        _skip_log.append(f"文件夹不存在: {folder_name}")
        return

    for json_path in sorted(folder.glob("*_extractor.json")):
        stem = json_path.name.replace("_extractor.json", "")

        # 仅收集指定条目（用于旧版税收征管法补丁）
        if article_filter is not None and stem not in article_filter:
            continue

        # 跳过有编译错误标记的条目
        full_stem = str(folder / stem)
        if full_stem in ERR_STEMS:
            _skip_log.append(f"[.err 排除] {folder_name}/{stem}")
            continue

        catala_path = folder / (stem + "_formalizer.catala_cn")
        if not catala_path.exists():
            _skip_log.append(f"[缺 catala] {folder_name}/{stem}")
            continue

        # 加载并（如有必要）修复 JSON
        data, was_fixed = load_json_robust(json_path)
        if data is None:
            _skip_log.append(f"[JSON 无法解析] {folder_name}/{stem}")
            continue
        if was_fixed:
            _fix_log.append(f"{folder_name}/{stem}")

        catala_code = catala_path.read_text(encoding="utf-8").strip()
        law_text    = extract_law_text(catala_path)

        meta        = data.get("meta", {})
        meta_type   = meta.get("type", "easy")
        source      = meta.get("source", "") or data.get("source", "")

        # 重新序列化 JSON（统一缩进格式，去除嵌入引号导致的格式混乱）
        extractor_json = json.dumps(data, ensure_ascii=False, indent=2)

        articles.append(
            {
                "id":             f"{folder_name}_{stem}",
                "law":            folder_name,
                "article":        stem,
                "source":         source,
                "meta_type":      meta_type,
                "law_text":       law_text,
                "extractor_json": extractor_json,
                "catala_code":    catala_code,
                "json_was_fixed": was_fixed,
            }
        )


# 主要来源
for src in PRIMARY_SOURCES:
    collect_folder(src)

# 从旧版税收征管法补充两条独有文章
collect_folder("税收征管法", article_filter=EXTRA_FROM_OLD_TAXLAW)


# ── 去重（以 source 字段为键，优先保留先收集的版本） ─────────────────────────
seen_sources: dict[str, str] = {}
deduped: list[dict] = []
dupe_log: list[str] = []

for art in articles:
    key = art["source"]
    if key in seen_sources:
        dupe_log.append(
            f"[去重跳过] {art['id']}  (已有: {seen_sources[key]})"
        )
    else:
        seen_sources[key] = art["id"]
        deduped.append(art)


# ── 分层抽样：按 meta.type 80% train / 20% test ──────────────────────────────
by_type: dict[str, list[dict]] = defaultdict(list)
for art in deduped:
    by_type[art["meta_type"]].append(art)

train_set: list[dict] = []
test_set:  list[dict] = []

for mtype, arts in sorted(by_type.items()):
    random.shuffle(arts)
    n_test = max(1, round(len(arts) * 0.2))  # 至少 1 条 test
    test_set.extend(arts[:n_test])
    train_set.extend(arts[n_test:])

# 打乱顺序（去除法律分类的局部性偏差）
random.shuffle(train_set)
random.shuffle(test_set)


# ── SFT 数据集写出 ───────────────────────────────────────────────────────────
EXTRACTOR_SYS = (
    "你是精通中国法律逻辑和 Catala 语言的法律形式化专家。"
    "请将用户提供的中文法条原文转化为结构化的 Extractor JSON 格式。"
    "输出必须是合法的 JSON，包含 meta、inputs、outputs、rules 四个顶层字段；"
    "每条 rule 须包含 condition 与 results，且须以 DEFAULT 规则兜底。"
)

FORMALIZER_SYS = (
    "你是精通 Catala 编程语言和中国法律逻辑的代码生成专家。"
    "请将用户提供的法律逻辑 JSON（Extractor 格式）转化为可执行的 Catala 代码。"
    "输出须严格遵循 Catala 语法：使用 > 逐段引用原始法条，包含完整的 "
    "declaration scope 声明与 scope 实现，money 类型须带 ¥ 符号，"
    "每个条件规则须补充反向兜底规则。"
)


def build_extractor_record(art: dict, split: str) -> dict:
    return {
        "id":        art["id"],
        "law":       art["law"],
        "article":   art["article"],
        "meta_type": art["meta_type"],
        "split":     split,
        "messages": [
            {"role": "system",    "content": EXTRACTOR_SYS},
            {"role": "user",      "content": f"请将以下法条转化为 Extractor JSON 格式：\n\n{art['law_text']}"},
            {"role": "assistant", "content": art["extractor_json"]},
        ],
    }


def build_formalizer_record(art: dict, split: str) -> dict:
    return {
        "id":        art["id"],
        "law":       art["law"],
        "article":   art["article"],
        "meta_type": art["meta_type"],
        "split":     split,
        "messages": [
            {"role": "system",    "content": FORMALIZER_SYS},
            {"role": "user",      "content": f"请将以下法律逻辑 JSON 转化为 Catala 代码：\n\n{art['extractor_json']}"},
            {"role": "assistant", "content": art["catala_code"]},
        ],
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


write_jsonl(OUT / "sft_extractor_train.jsonl",
            [build_extractor_record(a, "train") for a in train_set])
write_jsonl(OUT / "sft_extractor_test.jsonl",
            [build_extractor_record(a, "test") for a in test_set])
write_jsonl(OUT / "sft_formalizer_train.jsonl",
            [build_formalizer_record(a, "train") for a in train_set])
write_jsonl(OUT / "sft_formalizer_test.jsonl",
            [build_formalizer_record(a, "test") for a in test_set])


# ── 生成统计报告 ─────────────────────────────────────────────────────────────
train_type_cnt = Counter(a["meta_type"] for a in train_set)
test_type_cnt  = Counter(a["meta_type"] for a in test_set)
law_cnt        = Counter(a["law"] for a in deduped)
fixed_cnt      = sum(1 for a in deduped if a["json_was_fixed"])

report_lines = [
    "=" * 60,
    "Step 1 数据处理统计报告",
    "=" * 60,
    "",
    "── 原始收集 ──",
    f"  扫描文章总数:         {len(articles)}",
    f"  .err 排除:            {sum(1 for l in _skip_log if '.err' in l)}",
    f"  JSON 无法解析排除:    {sum(1 for l in _skip_log if 'JSON 无法解析' in l)}",
    f"  去重跳过:             {len(dupe_log)}",
    f"  最终有效文章数:       {len(deduped)}",
    "",
    "── JSON 自动修复 ──",
    f"  修复文件数:           {fixed_cnt}",
]

if _fix_log:
    report_lines.append("  修复列表:")
    for line in _fix_log:
        report_lines.append(f"    - {line}")

report_lines += [
    "",
    "── 排除详情 ──",
]
for line in _skip_log:
    report_lines.append(f"  {line}")

report_lines += [
    "",
    "── 去重详情 ──",
]
for line in dupe_log:
    report_lines.append(f"  {line}")

report_lines += [
    "",
    "── 来源分布 ──",
]
for law, cnt in sorted(law_cnt.items()):
    report_lines.append(f"  {law:<20} {cnt:>5} 条")

report_lines += [
    "",
    "── meta.type 分布（全量）──",
]
for t, cnt in sorted(Counter(a["meta_type"] for a in deduped).items()):
    pct = cnt / len(deduped) * 100
    report_lines.append(f"  {t:<10} {cnt:>5} ({pct:.1f}%)")

report_lines += [
    "",
    f"── Train/Test 分割 (总计 {len(deduped)} 条) ──",
    f"  Train: {len(train_set)} 条",
]
for t in sorted(train_type_cnt):
    report_lines.append(f"    {t:<10} {train_type_cnt[t]:>5}")

report_lines += [
    f"  Test:  {len(test_set)} 条",
]
for t in sorted(test_type_cnt):
    report_lines.append(f"    {t:<10} {test_type_cnt[t]:>5}")

report_lines += [
    "",
    "── 输出文件 ──",
    f"  sft_extractor_train.jsonl   {len(train_set):>5} 条",
    f"  sft_extractor_test.jsonl    {len(test_set):>5} 条",
    f"  sft_formalizer_train.jsonl  {len(train_set):>5} 条",
    f"  sft_formalizer_test.jsonl   {len(test_set):>5} 条",
    "",
    "完成。",
]

report = "\n".join(report_lines)
(OUT / "stats.txt").write_text(report, encoding="utf-8")

# 打印摘要（避免 GBK 编码问题，写到文件后展示路径）
print(f"[OK] 处理完成")
print(f"     有效文章: {len(deduped)}")
print(f"     Train={len(train_set)}, Test={len(test_set)}")
print(f"     JSON 自动修复: {fixed_cnt} 个文件")
print(f"     输出目录: {OUT}")
print(f"     详细报告: {OUT / 'stats.txt'}")
