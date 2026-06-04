# 评测指标计算公式

## 一、Extractor 模块（JSON 结构化提取）

### 1. JSON 解析通过率 (VSR - JSON Syntax Valid Rate)

**定义**：预测的文本能否被成功解析为有效的 JSON

**检查方式**：
- ✓ 能成功 `json.loads()` 解析
- ✓ 不会因为语法错误抛出异常

**计算方式**：
```
VSR = (JSON 能成功解析的样本数) / (总样本数)
```

---

### 2. Schema 结构通过率 (SSR - Schema Structure Success Rate)

**定义**：解析后的 JSON 是否满足完整的 Schema 结构约束

**验证项**（必须全部满足）：
- ✓ 包含四个顶层字段：`meta`, `inputs`, `outputs`, `rules`
- ✓ `inputs` 非空列表，每项包含 `name`, `type`
- ✓ `outputs` 非空列表，每项包含 `name`, `type`
- ✓ `rules` 非空列表，每项包含 `condition`, `results`
- ✓ `rules` 中必须存在至少一条 `condition == "DEFAULT"` 的默认规则
- ✓ `results` 中的 `target` 字段必须在已声明的 `outputs` 名称列表中

**计算方式**：
```
SSR = (Schema 结构正确的样本数) / (总样本数)

注意：仅在 VSR=True 的样本中计算 SSR
```

**关系**：
```
SSR ≤ VSR（Schema 通过必须先通过 JSON 解析）
```

---

### 3. 输入/输出变量名 F1 分数

#### 3.1 Input Variable F1 (IPF1)
#### 3.2 Output Variable F1 (OPF1)

**定义**：预测的变量名与 gold 标注变量名的重叠程度

**匹配策略**（两阶段）：

**第一阶段：精确匹配**
```
对每对 (pred_name, gold_name)：
  if pred_name == gold_name:
    标记为已匹配
```

**第二阶段：模糊匹配**
- 对于未匹配的变量，计算字符级 Jaccard 相似度
- 相似度公式：
  ```
  Jaccard(A, B) = |A ∩ B| / |A ∪ B|
  其中 A, B 为字符集合
  ```
- 阈值：0.7（即相似度 ≥ 0.7 时认为匹配）
- 每个 gold 变量最多匹配一个 pred 变量（贪心）

**性能指标计算**：
```
精准率 (Precision) = (匹配的变量数) / len(pred_names)
召回率 (Recall)    = (匹配的变量数) / len(gold_names)
F1                = 2 × Precision × Recall / (Precision + Recall)
```

**特殊情况**：
- 若 gold_names 为空列表，则 F1 = 1.0（完美）
- 若分母为 0，则 F1 = 0.0

---

### 4. 类型准确率 (TypeAcc)

**定义**：对于名称成功匹配的变量对，类型标注是否正确

**计算方式**：
```
TypeAcc = (类型正确的变量数) / (名称匹配的总变量数)

其中"名称匹配"包含精确匹配和模糊匹配（阈值 0.7）
```

**评估范围**：
- 仅对 Inputs + Outputs 中名称与 gold 对齐的变量计算
- 支持的类型：`boolean`, `money`, `integer`, `string`, `enumerate`, `date`, `duration`, `decimal`

**特殊情况**：
- 若 gold_vars 为空，则 TypeAcc = 1.0
- 若名称匹配数为 0，则 TypeAcc = 1.0

---

### 5. 规则数量接近度 (RuleScore)

**定义**：预测的规则数量与 gold 规则数量的相似度

**计算公式**：
```
RuleScore = min(len(pred_rules), len(gold_rules)) / max(len(pred_rules), len(gold_rules))

范围：[0, 1]
```

**解释**：
- 1.0：规则数完全一致
- 0.5：一个是另一个的两倍
- 0.0：一方为空，另一方非空

**特殊情况**：
- 若 gold_rules 为空，则 RuleScore = 1.0

---

### 6. 货币规范检查 (DollarOK)

**定义**：金钱类型的值中是否使用了正确的符号

**规则**：
- ✓ 应使用 `¥` (人民币符号)
- ✗ 不应使用 `$` (美元符号)

**检测方式**：
```
将整个 pred JSON 转换为字符串，使用正则检查是否存在：
  pattern = r'\$\s*\d'  (即 $ 后跟可选空格和数字)
  
DollarOK = not (检查到污染)
```

**计算方式**：
```
DollarOK_Rate = (未检测到 $ 污染的样本数) / (总样本数)
```

---

### 7. Extractor 综合评分 (Extractor Benchmark Score)

**加权组合**（Bench A-D 框架）：

```
ExtractorScore = w_vsr × VSR 
               + w_ssr × SSR 
               + w_ipf1 × IPF1 
               + w_opf1 × OPF1 
               + w_type × TypeAcc 
               + w_rule × RuleScore 
               + w_dollar × DollarOK_Rate

权重设置：
  选项A（等权）：每项 1/7 ≈ 0.143
  
  选项B（两阶段权重）：
    w_vsr = 0.10  （第1阶段：JSON 解析）
    w_ssr = 0.10  （第1阶段：Schema 结构）
    w_ipf1 = 0.15 （第2阶段：Input 变量）
    w_opf1 = 0.15 （第2阶段：Output 变量）
    w_type = 0.20 （第3阶段：类型正确）
    w_rule = 0.15 （第3阶段：规则覆盖）
    w_dollar = 0.15（质量检查）
```

---

## 二、Formalizer 模块（Catala 代码生成）

### 1. 代码块生成率 (Code Block Rate, CBR)

**定义**：生成的预测中有多少包含有效的 Catala 代码结构

**有效代码的必要条件**：
- ✓ 包含 `declaration scope` 关键词
- ✓ 包含 `scope` 关键词（scope 实现块）

**计算方式**：
```
CBR = (包含有效 Catala 结构的预测数) / (总预测数)

范围：[0, 1]
```

**处理步骤**：
1. 剥除 ```catala ... ``` 代码块标记
2. 检查剥除后的代码是否包含两个关键词

---

### 2. 字符 n-gram F-score (ChrF)

**定义**：基于字符级 n-gram 的精准率-召回率加权调和平均

**使用库**：sacrebleu

**计算方式**：
```
ChrF = (F-score of character-level n-grams)
范围：[0, 1]

对每条预测：
  chrf_sent = CHRF().sentence_score(pred, [ref]) / 100.0
  
平均：ChrF = mean(chrf_sent for all predictions)
```

**特点**：
- 对字符级拼写和格式敏感
- 适合评估代码的字面相似度
- 不理解代码语义

---

### 3. 语义相似度 (BERTScore-F1)

**定义**：使用预训练 BERT 计算的语义相似度

**使用库**：bert_score（中文 BERT-base）

**计算方式**：
```
BERTScore-F1 = mean(F1 score across all predictions)

对每条预测：
  P, R, F = bert_score(pred, [ref], lang='zh', 
                       model_type='bert-base-chinese')
  使用 F 作为该样本的分数

平均：BERTScore = mean(F values)
```

**特点**：
- 理解语义含义，不关心字面形式
- 对中文 NLP 友好（使用中文 BERT）
- 计算量较大（首次运行会下载 ~400MB 模型）

---

### 4. 归一化编辑距离 (Normalized Edit Distance, TED)

**定义**：字符级编辑距离的归一化形式，用于没有编译器时的代理指标

**编辑距离计算**（动态规划）：
```
dp[i][j] = min(
    dp[i-1][j] + 1,           # 删除
    dp[i][j-1] + 1,           # 插入
    dp[i-1][j-1] + cost       # 替换（cost = 0 if 相同，1 if 不同）
)

初始化：dp[0][j] = j, dp[i][0] = i
```

**归一化**：
```
NED = EditDistance(pred, ref) / max(len(pred), len(ref))

范围：[0, 1]
```

**特点**：
- 0.0：完全相同
- 1.0：完全不同
- 截断超长字符串（max_len=3000）避免性能问题

---

### 5. Formalizer 综合评分 (Formalizer Benchmark Score)

**加权组合**：

```
FormalizerScore = w_cbr × CBR 
                + w_chrf × ChrF 
                + w_bert × BERTScore 
                + w_ted × (1 - TED)        # 编辑距离取反（距离越小越好）

权重（等权）：
  w_cbr = 0.25, w_chrf = 0.25
  w_bert = 0.25, w_ted = 0.25
```

---

## 三、端到端管道 (E2E Pipeline)

### 综合性能评估

**两阶段指标计算**：

**阶段 1：原始输出**（剥除代码块标记后）
- CBR, ChrF, BERTScore, TED

**阶段 2：方言规范化后**（应用 normalize_dialect 变换）
- CBR, ChrF, BERTScore, TED

**规范化变换**（normalize_dialect）：
```
1. 类型声明标准化：
   X : boolean  →  X content boolean
   X : money    →  X content money
   (对所有类型应用)

2. 条件语法：
   when X  →  under condition X

3. Scope 语法：
   scope X implementation  →  scope X:

4. 变量修饰：
   local VAR  →  internal VAR
```

**性能对比**：
- 观察规范化前后是否提升（通常 ChrF 会提升）
- 说明方言规范化对代码质量的贡献

---

## 四、指标评估权衡

| 指标 | 关注点 | 敏感性 | 备注 |
|------|--------|--------|------|
| **VSR** | JSON 解析成功 | 高（0/1） | 必要条件 |
| **SSR** | Schema 结构完整 | 高（0/1） | 依赖 VSR |
| **IPF1/OPF1** | 变量提取准确度 | 中 | 支持模糊匹配 |
| **TypeAcc** | 类型标注正确性 | 中 | 仅统计名称匹配变量 |
| **RuleScore** | 规则数量接近度 | 低 | 粗略指标 |
| **CBR** | 代码结构生成 | 高（0/1） | 必要条件 |
| **ChrF** | 字符级相似 | 高 | 对空格敏感 |
| **BERTScore** | 语义相似 | 中 | 更贴近人类判断 |
| **TED** | 编辑距离 | 低 | 编译器不可用时备选 |

---

## 六、DPO 训练方法论

### Direct Preference Optimization (DPO) 概述

**定义**：DPO 是一种基于偏好对的模型对齐技术，直接优化语言模型以符合人类偏好，无需显式的奖励模型

---

### 1. DPO 损失函数

**Bradley-Terry 模型基础**：

```
L_DPO = -log σ(β log(π_θ(y_w|x)/π_ref(y_w|x)) - β log(π_θ(y_l|x)/π_ref(y_l|x)))
```

**公式解释**：

| 符号 | 含义 |
|------|------|
| `β` | 温度参数（preference weight），用于控制模型对偏好的敏感度 |
| `π_θ(y\|x)` | 待训练模型对回复 y 的概率（条件概率） |
| `π_ref(y\|x)` | 参考模型对回复 y 的概率（通常为 SFT 模型） |
| `y_w` | 优选回复（chosen/winning response）|
| `y_l` | 劣选回复（rejected/losing response）|
| `σ` | Sigmoid 函数：`σ(x) = 1/(1+exp(-x))` |
| `log(·)` | 对数似然，由 HF transformers 自动计算 |

**推导逻辑**：
- Bradley-Terry 模型假设：给定两个选项，一个被选中的概率正比于其"强度"的指数
- DPO 通过最大化优选回复相对于劣选回复的对数概率比来优化
- 系数 `β` 控制对偏好信号的依赖程度：
  - `β` 较小（如 0.1）：模型更保守，不会偏离参考模型太远
  - `β` 较大：模型更激进，更强地追求偏好对齐

---

### 2. 偏好对的构造方法

**数据来源**：基于 Bench 综合评分的自动化选择

**选择策略**（Bench 分数阈值法）：

```
对每个提示 x 进行两次 SFT 推理，得到两个输出 y1, y2

计算 Bench 评分：
  score1 = w_vsr×VSR + w_ssr×SSR + w_ipf1×IPF1 + ... (Extractor)
  或
  score1 = w_cbr×CBR + w_chrf×ChrF + w_bert×BERTScore + ... (Formalizer)

评分差阈值 threshold_gap = 0.10

if score1 > score2:
    if score1 - score2 >= threshold_gap:
        y_w = y1  (优选)
        y_l = y2  (劣选)
        构造训练对 (x, y_w, y_l, score1, score2)
else:
    if score2 - score1 >= threshold_gap:
        y_w = y2
        y_l = y1
        构造训练对 (x, y_w, y_l, score2, score1)
```

**数据质量保证**：
- ✓ 仅保留评分差 ≥ 0.10 的偏好对，确保区分度
- ✓ 过滤掉评分接近的样本，避免歧义
- ✓ 记录 chosen/rejected 两端的 Bench 指标，便于分析

---

### 3. Extractor DPO 训练配置

**模型与数据**：
```
基础模型：Qwen2.5-7B-Instruct (SFT 版本)
参考模型：step3_sft_extractor.pt (SFT 检查点)
训练数据：step4_dpo_extractor_data.json (偏好对)
输出模型：step4_dpo_extractor.pt
```

**超参数设置**：
```python
# DPO 核心参数
beta = 0.1                 # 温度参数，控制偏好敏感度

# 优化器参数
learning_rate = 2e-5       # 学习率
warmup_steps = 30          # 热身步数
max_steps = 200            # 最大训练步数
save_steps = 20            # 保存频率

# Batch 和梯度累积
per_device_train_batch_size = 4
gradient_accumulation_steps = 4
effective_batch_size = 16

# LoRA 参数（参数高效微调）
lora_r = 8                 # LoRA 秩
lora_alpha = 16            # LoRA alpha (缩放系数)
lora_dropout = 0.05        # LoRA dropout
target_modules = [
    "q_proj",              # Query projection
    "v_proj",              # Value projection  
    "k_proj",              # Key projection (某些配置)
    "gate_proj",           # Gate (MLP)
    "up_proj",             # Up projection (MLP)
    "down_proj"            # Down projection (MLP)
]
```

**训练流程**：
```
1. 加载 SFT 模型作为策略模型 (π_θ)
2. 加载同一 SFT 模型作为参考模型 (π_ref)
3. 对每个偏好对计算 DPO 损失
4. 反向传播与梯度累积
5. 优化器更新 (AdamW)
6. 定期保存 LoRA 权重
```

---

### 4. Formalizer DPO 训练配置

**模型与数据**：
```
基础模型：Qwen2.5-Coder-7B-Instruct (SFT 版本)
参考模型：step3_sft_formalizer.pt (SFT 检查点)
训练数据：step5_dpo_formalizer_data.json (偏好对)
输出模型：step5_dpo_formalizer.pt
```

**超参数设置**：
```python
# DPO 核心参数
beta = 0.1                 # 同 Extractor

# 优化器参数
learning_rate = 2e-5
warmup_steps = 30
max_steps = 200
save_steps = 20

# Batch 配置（与 Extractor 一致）
per_device_train_batch_size = 4
gradient_accumulation_steps = 4

# LoRA 参数
lora_r = 8
lora_alpha = 16
lora_dropout = 0.05
target_modules = ["q_proj", "v_proj", "k_proj", "gate_proj", "up_proj", "down_proj"]
```

**特殊考虑**：
- Coder 模型针对代码优化，对 Catala 语法敏感性更高
- 使用代码特定的评分权重（更重视 CBR 和 ChrF）

---

### 5. SFT vs DPO 的目标对比

| 目标 | SFT (Supervised Fine-Tuning) | DPO (Direct Preference Optimization) |
|------|-----|-----|
| **训练数据** | 单一高质量回复 (x, y*) | 偏好对 (x, y_w, y_l) |
| **损失函数** | Cross-Entropy Loss: `-log π_θ(y*\|x)` | Bradley-Terry Preference Loss |
| **学习对象** | 绝对正确性 | 相对偏好排序 |
| **参考模型** | 无 | 需要 (通常为 SFT 模型) |
| **温度控制** | 无 | 有 (β 参数) |
| **计算成本** | 低 | 中等（需要两倍推理） |
| **适用场景** | 初始模型对齐 | 细粒度偏好优化 |

**两阶段训练流程**：
```
阶段 1：SFT 训练
  - 目标：学习基础行为，覆盖所有可能回复
  - 数据：高质量标注对 (x, y*)
  - 输出：参考模型 π_ref

阶段 2：DPO 训练
  - 目标：优化相对偏好，改进 Bench 分数
  - 数据：SFT 模型采样的两个回复 + Bench 评分
  - 参考模型：SFT 检查点
  - 输出：最终对齐模型 π_θ
```

---

### 6. DPO 训练的收敛指标

**监测指标**：

```
每个 step 追踪以下指标：

1. 训练损失 (Training Loss)
   - DPO Loss 在验证集上的值
   - 理想趋势：单调递减
   - 目标范围：[0.1 - 0.5]（样本依赖）

2. 奖励模型分数 (Rewards)
   - chosen_rewards: 优选样本的 log prob
   - rejected_rewards: 劣选样本的 log prob
   - 理想差距：chosen_rewards > rejected_rewards

3. 精度指标 (Accuracy)
   - 优选回复的对数概率 > 劣选回复的对数概率的比例
   - 理想值：70%+ (表示模型学会了偏好)
```

**收敛判断**：
```
- 损失稳定在目标范围内
- Accuracy 达到 65%+
- Chosen vs Rejected reward gap 逐步扩大
- 无明显的梯度爆炸 / 梯度消失
```

**不收敛的原因及解决**：

| 问题 | 原因 | 解决方案 |
|------|------|--------|
| 损失震荡 | β 过大或学习率过高 | 降低 β (如 0.05) 或 lr |
| 收敛缓慢 | β 过小或数据不足 | 增加 β 或增加数据 |
| Accuracy 不升 | 偏好对质量差 | 提高 threshold_gap 至 0.15 |
| 梯度爆炸 | 学习率或梯度累积过大 | 启用 gradient clipping |

---

## 五、数据集难度分层

| 难度 | 法条复杂度 | 变量数 | 规则数 | 比例 |
|------|----------|--------|--------|------|
| **Easy** | 低 | 2-3 | 2-3 | ~33% |
| **Medium** | 中 | 3-4 | 3-5 | ~34% |
| **Hard** | 高 | 4+ | 5+ | ~33% |

**评测**：分别统计各难度等级的指标，观察模型在不同复杂度上的性能。
