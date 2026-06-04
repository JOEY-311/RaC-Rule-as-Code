# Data Construction

This document describes how the LexCatala dataset was built from raw Chinese law documents to fine-tuning-ready JSONL files.

---

## Directory Layout

```
data/
├── train/
│   ├── sft_extractor_train.jsonl   # 1,173 samples — Extractor SFT input
│   ├── sft_formalizer_train.jsonl  # 1,173 samples — Formalizer SFT input
│   └── sft_e2e_train.jsonl         # 1,173 samples — E2E baseline SFT input
├── test/
│   ├── sft_extractor_test.jsonl    # 292 samples — Extractor held-out test
│   ├── sft_formalizer_test.jsonl   # 292 samples — Formalizer held-out test
│   └── sft_e2e_test.jsonl          # 292 samples — E2E held-out test
└── dpo/
    ├── extractor_gold_pref_v2.jsonl  # Extractor DPO preference pairs
    └── formalizer_gold_pref.jsonl    # Formalizer DPO preference pairs
```

---

## Source Corpus

Human experts annotated articles from four Chinese statutes:

| 法律 | Statute | Articles |
|------|---------|---------|
| 中华人民共和国民法典 | Civil Code | majority (~51.5%) |
| 中华人民共和国个人所得税法 | Individual Income Tax Law | ~16% |
| 中华人民共和国税收征收管理法 | Tax Administration Law | ~17% |
| 中华人民共和国劳动合同法 | Labor Contract Law | ~15.5% |

Each article was annotated with:
1. An `_extractor.json` file: structured metadata (inputs, outputs, rules)
2. A `_formalizer.catala_cn` file: the corresponding Catala source code

Articles that failed Catala compilation are marked with a `.err` file and excluded.

---

## Step 1: Raw Data Cleaning (`step1_data_processing.py`)

**Input**: `dataset/` directory tree with `*.md`, `*_extractor.json`, `*_formalizer.catala_cn`, `*.err`

**Operations**:

1. **Error filtering** — articles with `.err` markers are excluded (compilation failures)
2. **JSON repair** — 36 files had unescaped `"` inside string values; repaired with a state-machine parser
3. **Deduplication** — `税收征管法_全文/` supersedes the older `税收征管法/`; only two articles (`第52条第1款`, `第52条第2款`) are kept from the old version
4. **Text extraction** — the original law article text is extracted from the `> ` quote lines in the `.catala_cn` files
5. **Stratified split** — articles are stratified by `meta.type` (`easy` / `medium` / `hard`), then split 80% train / 20% test with `random.seed(42)`

**Output**:
- `processed/sft_extractor_train.jsonl` / `test.jsonl`
- `processed/sft_formalizer_train.jsonl` / `test.jsonl`
- `processed/sft_e2e_train.jsonl` / `test.jsonl`

---

## Data Format

### Extractor SFT Format

Each line is a JSON object:

```jsonc
{
  "id":        "民法典_第107条",
  "law":       "民法典",
  "article":   "第107条",
  "meta_type": "easy",          // easy / medium / hard
  "messages": [
    {
      "role": "system",
      "content": "你是一名法律信息提取专家..."
    },
    {
      "role": "user",
      "content": "请将以下法条转换为结构化 JSON：\n\n[法条原文]"
    },
    {
      "role": "assistant",
      "content": "{\"meta\": {...}, \"inputs\": [...], \"outputs\": [...], \"rules\": [...]}"
    }
  ]
}
```

### Formalizer SFT Format

Same outer structure. The `user` message contains the structured JSON, and the `assistant` message contains Catala code wrapped in a code block:

```jsonc
{
  "messages": [
    { "role": "system",    "content": "你是一名 Catala 代码生成专家..." },
    { "role": "user",      "content": "请将以下结构化 JSON 转换为 Catala 代码：\n\n{...}" },
    { "role": "assistant", "content": "```catala\ndeclaration scope ...\n```" }
  ]
}
```

### E2E Format

`user` message contains the raw law article directly; `assistant` produces Catala code.

---

## Dataset Difficulty Distribution

Articles are classified by `meta_type`:

| Difficulty | Variable count | Rule count | % of dataset |
|-----------|---------------|-----------|-------------|
| **easy** | 2–3 | 2–3 | ~33% |
| **medium** | 3–4 | 3–5 | ~34% |
| **hard** | 4+ | 5+ | ~33% |

The test split maintains this distribution via stratified sampling.

---

## Step 2: DPO Data Construction (`step2_build_dpo_data.py`)

### Extractor DPO (`extractor_gold_pref_v2.jsonl`)

**Method**: Bench-score-driven preference pair selection

1. The SFT model is run on every training article to generate two candidate outputs
2. Each candidate is scored with the 7-dimension Bench score:

   ```
   BenchScore = 0.10×VSR + 0.10×SSR + 0.15×IPF1 + 0.15×OPF1
              + 0.20×TypeAcc + 0.15×RuleScore + 0.15×DollarOK
   ```

3. If `score_high − score_low ≥ 0.10`, the pair is kept as `(chosen, rejected)`
4. The gold reference always serves as `chosen` when available

**Format**:
```jsonc
{
  "prompt":          "<|im_start|>system\n...<|im_start|>user\n...<|im_start|>assistant\n",
  "chosen":          "{ ... gold JSON ... }",
  "rejected":        "{ ... model output with lower bench score ... }",
  "rejected_reason": "[BENCH] TypeAcc=0.5, IPF1=0.6 ...",
  "bench_metrics":   { "vsr": 1.0, "ssr": 1.0, "ipf1": 0.6, ... }
}
```

### Formalizer DPO (`formalizer_gold_pref.jsonl`)

**Method**: Catala compiler-verified preference pairs

1. The Formalizer SFT model samples 6 candidates per training article (3 temperatures × 2 samples): `T ∈ {0.2, 0.6, 0.9}`
2. Each candidate is compiled with the Catala compiler:
   - **Compile pass** → potential `chosen`
   - **Compile fail** → potential `rejected`
3. Multi-dimensional rubric scoring (syntax + semantic) produces a composite score
4. Only pairs where `score_gap ≥ 10` are retained
5. **Law balancing**: 民法典 articles are downsampled from 79% → 51.5% to prevent single-law dominance

**Final counts**: 196 train pairs / 72 val pairs (strictly disjoint from test split)

**Format** (TRL DPOTrainer-compatible):
```jsonc
{
  "prompt":   "<|im_start|>system\n...<|im_start|>assistant\n",
  "chosen":   "```catala\n... compilable code ...\n```",
  "rejected": "```catala\n... code with syntax error ...\n```"
}
```

---

## Reproducibility

The train/test split uses `random.seed(42)` throughout. Running `step1_data_processing.py` on the same raw `dataset/` directory will reproduce identical splits.

The DPO data requires a trained SFT model and (for Formalizer DPO) a running Catala compiler. The pre-built preference files in `data/dpo/` allow skipping this step.
