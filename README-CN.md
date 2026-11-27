<div style="text-align:center">
<h2>FinReasoning: A Hierarchical Benchmark for Reliable Financial Research Reporting</h2>
</div>

<div align="center">

[![Paper arXiv](https://img.shields.io/badge/Paper-arXiv-red.svg?style=plastic)](https://arxiv.org/abs/2603.19254)

![license](https://img.shields.io/badge/License-Apache--2.0-blue.svg)

[English](README.md)

</div>

# 📖 简介

FinReasoning 是一个专注于中文金融领域大模型推理能力的评测基准。它旨在全面评估大语言模型在金融场景下的逻辑一致性、事实对齐能力以及深度分析能力：
* **语义一致性评估 (Semantic Consistency)**：评估模型潜在的幻觉风险，重点检测模型能够识别金融文本中逻辑错误、上下文矛盾、因果倒置等问题的能力。
* **对齐与事实核查 (Data Alignment)**：不仅关注文本生成，更侧重于评估模型在特定金融场景下的数值计算与事实验证能力，例如复杂的财报分析、多指标对比等。
* **深度分析 (Deep Insight)**：检验模型在理解复杂金融问题、提供严谨论证以及逻辑自洽的深度分析方面的能力。

未来，FinReasoning 将继续深化金融推理评测体系，结合更多的真实业务场景，为金融大模型的能力边界提供更精确的度量。

<div align="center">
  <img src="imgs/FinReasoning.png" width="100%"/>
  <br />
</div>

# 📚 目录

- [🧠 FinReasoning 基准详情](#benchmark-details)
- [📂 数据示例](#data-examples)
- [🚀 快速开始](#quick-start)
- [📊 测试结果](#test-results)
- [📄 数据许可、资产说明与伦理声明](#license-asset-documentation-and-ethics-statement)

<a id="benchmark-details"></a>

# 🧠 FinReasoning 基准详情
FinReasoning 基准概览：呈现其数据来源、各任务的构建流程，以及包含每条赛道内子任务数量的数据统计。
<div align="center">
  <img src="imgs/framework.png" width="100%"/>
  <br />
</div>

## 数据构成

FinReasoning 包含 4800 条高质量的金融评测数据，涵盖了一致性、对齐性和深度分析三个主要方面。

| 任务                                   | 评测类别             | 细分维度        | 解释                                                         | 数量 |
| -------------------------------------- | -------------------- | --------------- | ------------------------------------------------------------ | ---- |
| **语义一致性（Semantic Consistency）** | 专业术语评估         | 术语使用不一致  | 同一概念多种表述，破坏严谨性                                 | 200  |
|                                        |                      | 术语使用不规范  | 使用口语化或非领域规范词汇                                   | 200  |
|                                        |                      | 术语混淆        | 使用语义相似但定义不同的词汇                                 | 200  |
|                                        | 事实性评估           | 关系错误        | 事件的谓词、动作、关系描述错误                               | 200  |
|                                        |                      | 实体错误        | 关键实体写错或主客体反转                                     | 200  |
|                                        |                      | 情境错误        | 时间、地点、数量、方式等修饰成分错误                         | 200  |
|                                        | 逻辑评估             | 推理链错误      | 逻辑断层、跳步或矛盾推理                                     | 200  |
|                                        |                      | 语篇关系错误    | 时间顺序、因果关系错误                                       | 200  |
|                                        |                      | 上下文不一致    | 结论与前文设定冲突                                           | 200  |
| **跨域样本对齐（Data Alignment）**     | 简单对齐与事实核查   | 数值修改        | 随机加减乘除原始值                                           | 150  |
|                                        |                      | 单位修改        | e.g. 将“元”换算为“万元/亿元”                                 | 150  |
|                                        |                      | 比较关系修改    | 篡改逻辑词                                                   | 150  |
|                                        |                      | 同义词替换      | 使用金融同义词典                                             | 150  |
|                                        | 复杂数值计算与分析   | 单日期多指标    | 单个日期的多个指标复合计算                                   | 200  |
|                                        |                      | 多日期单指标    | 单指标的跨日期对比与计算                                     | 200  |
|                                        |                      | 多日期多指标    | 多个指标的跨日期对比与计算                                   | 200  |
|                                        |                      | 跨公司/行业对比 | 排名、最大值/最小值、分组比较等                              | 200  |
|                                        | 规则驱动的一致性验证 | /               | 综合理解规则逻辑与结构化指标间的定量关系                     | 400  |
| **深度分析（Deep Insight）**          | 论证合理性与因果深度 | /               | 推理是否符合商业逻辑，因果链条（A->B->C）是否清晰完整        | 300  |
|                                        | 事实准确性与情境化   | /               | 模型是否准确引用了证据中的关键事实（如获批品种、财务预测）来支撑论点 | 300  |
|                                        | 完整性与比较分析     | /               | 核心考察批判性思维。模型是否识别了潜在风险、执行局限或制衡因素，而非一面倒的乐观/悲观。 | 300  |
|                                        | 结构丰富度与严谨性   | /               | 输出的逻辑框架是否专业，概念深度是否达标                     | 300  |

## 评测指标

我们提出了一套全面的评估机制，对结果的各个维度进行评分，并通过对下列各细分指标的归一化数值应用简单平均加权从而计算出每个赛道的综合得分。

| **赛道**                               | **评测指标**         | 方法              | 客观/主观 |
| -------------------------------------- | -------------------- | ----------------- | --------- |
| **语义一致性（Semantic Consistency）** | 错误定位准确率       | Sentence-F1       | 客观      |
|                                        | 错误解释质量         | BERTScore/SimCSE  | 客观      |
|                                        |                      | LLM-as-a Judge    | 主观      |
|                                        | 内容修正质量         | BERTScore/SimCSE  | 客观      |
|                                        |                      | LLM-as-a Judge    | 主观      |
| **跨域样本对齐（Data Alignment）**     | 回答成功率     | Success Rate      | 客观      |
|  | 回答准确率 | Accuracy | 客观 |
|                                        | 检索准确率           | F1-Score(Data ID) | 客观      |
|                                        |                      | F1-Score(Field)  | 客观      |
| **深度分析（Deep Insight）**          | 分类型评分规则 | LLM-as-a Judge    | 主观      |

<a id="data-examples"></a>

# 📂 数据示例

每个任务的评测数据均为 JSON 格式，包含了问题、答案及相关的元数据。为节省篇幅，长文本字段已截断，但保留了完整的数据结构。

### 1. 语义一致性 (Semantic Consistency)

考察模型识别金融文本中实体错误（如机构名、职务等）的能力。

```json
{
  "qa_id": "fact_entity_error_qa_001",
  "source": "long_text_0001",
  "category": "Fact_Evaluation",
  "dimension": "Factual_Entity_Error",
  "question": "你是一名专业的金融事实核查专家...[长文本省略]...",
  "answer": {
      "factual_error_exists": "是",
      "factual_errors": [
        {
          "error_location": "中国证券监督管理委员会维持了宽松的货币政策基调...",
          "wrong_entity": "中国证券监督管理委员会",
          "correct_entity": "中国人民银行（央行）",
          "error_type": "实体错误",
          "reason": "中国证券监督管理委员会（证监会）主要负责..."
        }
      ],
      "error_explanation": "文本包含3处实体错误...[解释文本省略]...",
      "corrected_text": "...[修正后的长文本省略]..."
  },
  "benchmark_type": "Consistency",
  "metadata": {
      "error_type": "factual_entity_error",
      "modified_text": "...[含错误的长文本省略]...",
      "num_errors": 3,
      "original_metadata": {
          "original_text_type": "analysis",
          "num_source_chunks": 6
      }
  }
}
```

### 2. 跨域样本对齐 (Data Alignment)

考察模型根据特定股票代码、日期和指标进行精确数值查询与核对的能力。

```json
{
  "qa_id": "qa_1_000001",
  "source": "",
  "category": "Verification",
  "dimension": "Simple_Fact_Checking",
  "question": "XXX股份有限公司的2025年10月31日的daily_tafactor是否低于6.930547？",
  "answer": "否",
  "benchmark_type": "Alignment",
  "metadata": {
    "question_type": "comparison",
    "modification_type": null,
    "data_ids": [
      3472463
    ],
    "date": "2025-10-31",
    "indicator": "daily_tafactor",
    "stcode": "xxx",
    "calculation_results": [],
    "domain": ""
  }
}
```

### 3. 深度分析 (Deep Analysis)

考察模型对复杂金融逻辑的推演与论证能力。

```json
{
  "qa_id": "334",
  "source": "790284965309",
  "category": "JCD_Justification_Causal_Depth",
  "dimension": "",
  "question": "请深入分析童装业务增速“环比提升”...[长文本省略]...",
  "answer": "对361度童装业务的分析如下...[长文本省略]...",
  "benchmark_type": "Depth",
  "metadata": {
      "evidence": "研报显示...[证据文本省略]..."
  }
}
```

<a id="quick-start"></a>

# 🚀 快速开始

## 安装

我们建议使用 Python 3.8+ 环境。

```bash
# 克隆仓库
git clone https://github.com/TongjiFinLab/FinReasoning.git
cd FinReasoning

# 安装依赖
pip install -r requirements.txt
```

> **注意**：Alignment 任务依赖 `data/Alignment/datebase` 目录下的数据文件 (`stock_data.csv`, `database_sample.csv`)。用户也可以根据自己的使用需求进行数据扩充与配置。

## 项目文件结构

```text
FinReasoning/
├── data/                   # 评测数据集
│   ├── Alignment/          # 对齐任务数据 (JSON) 及 数据库文件 (CSV)
│   ├── Consistency/        # 一致性任务数据 (JSON/JSONL)
│   └── Depth/              # 深度分析任务数据 (JSON)
├── src/                    # 评测器源码
│   ├── Evaluate_Alignment.py
│   ├── Evaluate_Consistency.py
│   ├── Evaluate_Depth.py
│   └── Evaluation_prompt.py
├── eval_results/           # 评测结果输出目录 (自动生成)
├── main.py                 # 统一启动入口
├── requirements.txt        # 项目依赖
└── README.md               # 说明文档
```

## 输入与输出说明

- **输入 (Input)**:
  - 框架默认会自动在 `data/Alignment`, `data/Consistency`, `data/Depth` 目录下寻找对应任务的数据文件。
  - 您也可以通过 `--input-path` 参数指定自定义的文件或文件夹路径。

- **输出 (Output)**:
  - 所有评测结果默认保存在 `eval_results/` 目录下。
  - **目录结构**: `eval_results/<时间戳>/<任务名>/<模型名>/`
  - **文件内容**: 生成的 JSON 文件包含模型的完整输入输出、裁判模型的打分理由以及最终的评测指标得分。

## 评测

我们在根目录下为您准备了统一的评测入口 `main.py`。

### LLM 配置详情

本框架支持两种方式配置 LLM（模型、API Key、Base URL）：

**方式 1：环境变量配置**

如果您希望保护 Key 不被提交到代码仓库，可以将 `main.py` 中的 `api_key` 和 `base_url` 设为 `None`，并设置如下环境变量：

- `OPENAI_API_KEY`: 您的 API Key
- `OPENAI_BASE_URL`: API 服务地址

**方式 2：代码直接配置 **

打开 `main.py`，找到 `LLM_SETTINGS` 配置块进行修改：

### 基本用法

```bash
python main.py --task <task_name> [options]
```

### 参数说明

- `--task`: **必选**。评测任务类型 (`alignment`, `consistency`, `depth`, `all`)。
- `--input-path`: 输入数据路径 (默认自动搜索对应的文件夹)。
- `--output-dir`: 结果输出根目录 (默认 `eval_results`)。
- `--test-run`: 测试模式，每个任务仅运行一条数据。

> **注意**：结果将按照 `输出目录/时间戳/任务/模型名称` 的层级结构保存。

### 运行示例

**示例 1：运行一致性 (Consistency) 评测**
```bash
python main.py --task consistency
```

**示例 2：运行对齐 (Alignment) 评测**
```bash
python main.py --task alignment
```

**示例 3：运行深度 (Depth) 评测**
```bash
python main.py --task depth
```

**示例 4：测试运行模式 (快速验证)**
使用 `--test-run` 参数，每个任务仅处理 1 条数据，用于检查环境配置是否正确。
```bash
python main.py --task all --test-run
```

<a id="test-results"></a>

# 🧪 模型评测结果

各赛道大语言模型性能对比，全榜按标准化总分排序。

| Model             | Semantic Consistency |      |       |       |        | Data Alignment |             |           |       |        | Deep Insight |      |      |      |       |        | Overall_Norm |
| ----------------- | -------------------- | ---- | ----- | ----- | ------ | -------------- | ----------- | --------- | ----- | ------ | ------------ | ---- | ---- | ---- | ----- | ------ | ------------ |
|                   | Terminology          | Fact | Logic | Avg.S | Norm.S | Verification   | Calculation | Reasoning | Avg.S | Norm.S | ARS          | F&C  | C&A  | JCD  | Avg.S | Norm.S |              |
| Doubao-Seed-1.8   | 63.9                 | 74.4 | 63.3  | 67.2  | 100.0  | 93.5           | 66.6        | 55.6      | 71.9  | 92.1   | 93.5         | 87.2 | 86.2 | 95.7 | 90.6  | 98.3   | 96.8         |
| GPT-5             | 64.3                 | 71.4 | 57.6  | 64.4  | 94.9   | 88.3           | 72.8        | 68.5      | 76.5  | 100    | 92.4         | 84.6 | 86.7 | 81.8 | 86.4  | 91.1   | 95.4         |
| Kimi-K2           | 49.5                 | 66.0 | 59.1  | 58.2  | 83.7   | 90.2           | 69.3        | 63.2      | 74.2  | 96.1   | 93.4         | 87.4 | 89.5 | 96.3 | 91.6  | 100    | 93.3         |
| Claude-sonnet-4.5 | 54.9                 | 69.0 | 51.8  | 58.6  | 84.4   | 85.3           | 64.6        | 62.7      | 70.9  | 90.4   | 92.2         | 87.1 | 84.5 | 96.2 | 90.0  | 97.3   | 90.7         |
| GLM-4.6           | 59.0                 | 73.4 | 62.5  | 65.0  | 96.0   | 89.4           | 67.5        | 58.4      | 59.4  | 70.7   | 92.6         | 88.1 | 87.3 | 96.1 | 91.0  | 99     | 88.6         |
| Gemini-3-pro      | 63.1                 | 71.1 | 50.2  | 61.5  | 89.7   | 94.3           | 69.9        | 56.8      | 73.7  | 95.2   | 82.1         | 79.0 | 76.7 | 80.7 | 79.6  | 79.5   | 88.1         |
| Qwen3-Max         | 51.2                 | 70.0 | 57.1  | 59.4  | 85.9   | 92.3           | 67.1        | 66.3      | 75.2  | 97.8   | 85.8         | 76.0 | 75.8 | 82.9 | 80.1  | 80.4   | 88           |
| DeepSeek-V3       | 41.7                 | 63.1 | 54.0  | 52.9  | 74.1   | 91.8           | 63.7        | 60.4      | 72.0  | 92.3   | 82.0         | 81.0 | 77.9 | 86.4 | 81.8  | 83.3   | 83.2         |
| Intern-S1         | 39.5                 | 57.1 | 35.4  | 44.0  | 58.0   | 88.8           | 62.9        | 53.9      | 68.5  | 86.3   | 84.4         | 82.1 | 81.6 | 88.0 | 84.0  | 87     | 77.1         |
| GPT-4o            | 35.7                 | 53.8 | 37.6  | 42.4  | 55.2   | 90.4           | 61.0        | 63.1      | 71.5  | 91.4   | 80.0         | 77.6 | 74.8 | 76.9 | 77.3  | 75.6   | 74.1         |
| Qwen3-235B        | 40.3                 | 57.7 | 33.0  | 43.7  | 57.5   | 90.1           | 63.1        | 54.2      | 69.1  | 87.3   | 75.4         | 63.8 | 63.7 | 67.5 | 67.6  | 59     | 68           |
| DeepSeek-R1       | 51.6                 | 66.9 | 46.7  | 55.0  | 77.9   | 25.7           | 68.9        | 22.5      | 39.1  | 36     | 88.0         | 84.6 | 80.0 | 89.8 | 85.6  | 89.8   | 67.9         |
| Qwen3-32B         | 38.1                 | 54.9 | 34.2  | 42.4  | 55.2   | 91.6           | 55.7        | 65.0      | 70.8  | 90.2   | 73.6         | 61.7 | 60.3 | 65.7 | 65.3  | 55.1   | 66.8         |
| Qwen3-8B          | 32.4                 | 46.1 | 37.6  | 38.7  | 48.5   | 83.5           | 51.8        | 54.2      | 63.2  | 77.2   | 69.3         | 51.1 | 53.9 | 57.4 | 57.9  | 42.5   | 56.1         |
| Fin-R1            | 21.4                 | 22.6 | 24.2  | 22.8  | 19.7   | 65.4           | 40.6        | 38.6      | 48.2  | 51.5   | 77.9         | 71.8 | 73.5 | 71.5 | 73.7  | 69.5   | 46.9         |
| Llama-3.1-70B     | 19.7                 | 28.8 | 20.4  | 23.0  | 20.1   | 88.2           | 61.3        | 61.3      | 70.3  | 89.4   | 42.6         | 36.5 | 34.7 | 36.8 | 37.7  | 8      | 39.2         |
| DianJin-R1-7B     | 19.1                 | 22.7 | 20.3  | 20.7  | 15.9   | 65.9           | 20.1        | 6.9       | 30.9  | 21.9   | 77.1         | 63.6 | 73.3 | 69.1 | 70.8  | 64.5   | 34.1         |
| Llama-3.1-8B      | 19.4                 | 21.1 | 16.9  | 19.2  | 13.2   | 78.4           | 49.1        | 42.6      | 56.7  | 66.1   | 39.1         | 30.8 | 31.3 | 32.1 | 33.3  | 0.5    | 26.6         |
| TouchstoneGPT     | 12.0                 | 12.0 | 11.6  | 11.9  | 0.0    | 23.8           | 17.9        | 12.6      | 18.1  | 0      | 38.3         | 28.7 | 30.8 | 34.2 | 33.0  | 0      | 0            |
| Average           | 40.9                 | 52.7 | 40.7  | 44.8  | 59.5   | 79.8           | 57.6        | 50.9      | 62.1  | 75.4   | 76.8         | 69.6 | 69.6 | 73.9 | 72.5  | 67.4   | 67.4         |

<a id="license-asset-documentation-and-ethics-statement"></a>

# 📄 数据许可、资产说明与伦理声明

## 数据与代码许可

- **代码**：本仓库中的源代码采用 Apache License 2.0 开源协议发布。
- **数据**：FinReasoning 数据集采用 Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0) 发布。
- **署名要求**：使用本数据集时应引用 FinReasoning，并在非商业衍生数据、评测材料或再发布内容中保留数据集许可声明。

## 资产说明

- **数据来源与发布范围**：金融数据源自公开平台及合作机构。受授权限制，公开发布内容仅包括匿名化后的评测数据与基准相关支持文件，不提供原始金融研报。
- **版权限制**：部分原始金融材料可能受第三方版权或授权限制约束。公开数据集的使用应遵守 CC BY-NC-SA 4.0 以及适用的第三方限制。
- **使用条款**：本数据集主要面向非商业学术研究和基准评测。任何再分发或改编均需遵守 CC BY-NC-SA 4.0 的署名、非商业和相同方式共享要求。

## 伦理声明

- **不构成投资建议**：本基准仅用于学术评估大模型推理能力，测试输出及相关样例不能作为真实投资或金融交易决策依据。
- **潜在误用防范**：使用者需谨防 benchmark 及其输出结果被用于生成虚假金融研报、误导性金融陈述或不适当的投资建议。
- **合规要求**：严禁利用本项目，包括数据、代码及模型输出，从事任何非法、欺诈、操纵性或不道德的金融活动。

