<div align="center">

# 🔍 OpenSearch-VL-RL

### *面向单卡 24GB 显卡的多模态 Agentic RL 轻量化复现与工程优化框架（基于 OpenSearch-VL & PyTRIO）*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RL](https://img.shields.io/badge/Algorithm-Fatal--Aware%20RLOO%20%7C%20Dual--Clip%20PPO-orange?style=flat-square)](src/opensearch_infer/rl_loss.py)
[![Tests](https://img.shields.io/badge/Tests-8%2F8%20Passed-2ea44f?style=flat-square)](tests/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

[快速开始](#-快速开始) · [架构与流程](#-架构与训练流程) · [核心工程优化](#-核心工程优化借鉴-pytrio-opensearch-vl) · [云端实测成果](#-云端实测成果autodl-rtx-4090d-24gb) · [目录结构](#-目录结构)

</div>

---

> **OpenSearch-VL-RL = 真实多模态图库加载 + 均衡去重防泄露审计 + SFT 冷启动 + Fatal-Aware RLOO & Dual-Clip PPO + 缓存/预算账本工具运行时**

| 🧠 **单卡 24GB 可跑通** | 🛡️ **Fatal-Aware 容错优化** | 💰 **缓存与预算防跑飞** |
| :---: | :---: | :---: |
| 监督切片 `CrossEntropy` + 融合 `log_probs` 压降显存，告别 `24GB OOM` | 连续 `K=3` 工具报错触发前缀截断与单边优势归零（`RLOO` + `Dual-Clip 3.0`） | SHA256 磁盘缓存 + 持久调用账本 + SSRF 防护 + `.pending.json` 断点锁 |

---

## 📖 项目背景与动机

原始论文 [OpenSearch-VL (arXiv:2605.05185)](https://arxiv.org/abs/2605.05185) 提出了非常直观的多模态 Deep Research 闭环（看图 → `crop` / `sharpen` / `image_search` / `text_search` → `<response>`），但官方仓库的 RL 训练栈依赖 **8 机 × 8 卡 H100/H800 + Megatron-LM + SGLang**，个人与中小实验室难以直接运行。

本项目参考 [shawn0728/OpenSearch-VL](https://github.com/shawn0728/OpenSearch-VL) 的算法设计与 [YYHDBL/PyTRIO-OpenSearch-VL](https://github.com/YYHDBL/PyTRIO-OpenSearch-VL) 的单机工程实践，重构为**不依赖 Megatron/SGLang 集群、支持单张 24GB 显卡（RTX 4090D）端到端训练与评测、且支持无 GPU `--mock` 离线回归测试**的完整多模态 Agentic RL 项目。

---

## 💡 架构与训练流程

### 系统架构

![OpenSearch-VL-RL 中文系统架构图](assets/architecture_pipeline_zh.jpg)

```mermaid
flowchart LR
    Q["🖼️ 真实图像 + 多跳问题"] --> R["🤖 VLM 多轮推理 (Qwen2.5-VL-3B + LoRA)"]
    R --> T["🛠️ ToolRuntime (crop/sharpen + 缓存/账本 + 检索)"]
    T -->|"裁剪/增强新图像回灌 VLM"| R
    R --> E["📜 多轮轨迹 (含 fatal_step_index 检测)"]
    E --> V["🏆 复合奖励 r_fmt * (0.8*r_acc + 0.2*r_query)"]
    V --> A["🧮 RLOO 留一优势 + Fatal 单边截断 (>=0)"]
    A --> L["📐 Dual-Clip PPO (0.8..1.28, dual=3.0, seq-mean-token-sum)"]
    L --> U["💾 融合 CrossEntropy 梯度更新 & 视觉案例报告"]
```

### 三阶段流水线

```mermaid
sequenceDiagram
    participant Data as Search-VL-SFT-36K / RL-8K (真实图像)
    participant Audit as data_audit (去重防泄露+8域均衡)
    participant SFT as Stage 1: train_sft_single_gpu
    participant RL as Stage 2: train_rl_single_gpu
    participant Report as generate_visual_report

    Data->>Audit: 过滤 1,160 条重叠题，8 域均衡抽样
    Audit->>SFT: 真实 wiki_en 图文轨迹 (Assistant-only Mask)
    SFT->>RL: 初始化 trainable LoRA 权重
    RL->>RL: Vanilla RLOO vs Fatal-Aware RLOO + Dual-Clip PPO
    RL->>Report: 导出 visual_cases/*.png 与 results_report.md
```

---

## ✨ 核心工程优化（借鉴 PyTRIO-OpenSearch-VL）

| 模块 | 文件 | 核心优化点 |
|---|---|---|
| **Fatal-Aware 检测与掩码** | [fatal_aware.py](src/opensearch_infer/fatal_aware.py) | 连续 $K=3$ 次工具错误触发截断；`apply_fatal_step_mask` 屏蔽错误后所有 Assistant token，单次报错后恢复则重置计数器 |
| **RLOO + Dual-Clip PPO** | [rl_loss.py](src/opensearch_infer/rl_loss.py) | 实现与作者源码一致的 **RLOO 留一优势** $(G\cdot r_i - \sum r)/(G-1)$ + `fatal` 负优势归零；非对称裁剪 `[0.8, 1.28]` + 负优势双裁剪 `3.0` + `seq-mean-token-sum` 归一化；多轮拆分严格校验上下文前缀一致性 |
| **工具运行时与防跑飞** | [tool_runtime.py](src/opensearch_infer/tool_runtime.py) | 参数 SHA256 磁盘缓存（命中不扣费）、`requests.jsonl` 持久预算账本、SSRF 公网校验、`.pending.json` 断点防重提交、CPU 本地 `crop` / `sharpen` |
| **数据去重与诊断** | [data_audit.py](src/opensearch_infer/data_audit.py) | 发现并剔除 `Search-VL-RL-8K` 中 `demo_1k` 与其他子集的 **1,160 条重复问题**；跨 8 域均衡轮询采样；组内零方差（`equal_rewards`）监控 |
| **统一答案抽取** | [answer_extraction.py](src/opensearch_infer/answer_extraction.py) | 平衡括号 `\boxed{...}` 提取 + `<answer>` / `<response>` + `</think>` 后缀剥离 |
| **24GB 单卡显存压降** | [train_sft_single_gpu.py](scripts/train_sft_single_gpu.py) / [train_rl_single_gpu.py](scripts/train_rl_single_gpu.py) | SFT 仅在监督位置切片计算 `cross_entropy`；RL 使用融合 `F.cross_entropy` 算 `logprobs` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

---

## 🔍 全流程输入与输出展示

### 1. 多模态视觉工具处理前后对比（`Input → crop → sharpen → <response>`）

![视觉工具处理前后对比](assets/visual_tool_comparison.png)

### 2. 数据准备与均衡去重阶段（Input → Output）

- **输入**：`OpenSearch-VL/Search-VL-RL-8K/rl_data.parquet`（`7,992` 条原始记录，含 `question`、`answer`、`images`、`dataset`）
- **输出**：
```json
{
  "total_input": 7992,
  "selected_count": 32,
  "per_dataset": {
    "WebQA": 4, "demo_1k": 4, "new_fvqa": 4, "new_livevqa": 4,
    "palace": 4, "wiki_en": 4, "wiki_zh": 4, "wikiart": 4
  },
  "rejected": { "duplicate_question": 1160 }
}
```

### 3. 多轮多模态工具调用与 Fatal-Aware RLOO 完整轨迹示例

<details>
<summary><b>点击展开：完整多模态输入 → 多轮工具交互（crop / text_search）→ Fatal-Aware RLOO 奖励与梯度输出</b></summary>

**阶段 A：多模态输入（Image + Prompt）**
```text
[System] You are an autonomous Visual Investigation Agent...
[User]   <image: img_1 (640x480)> Question: In what year did this bridge open?
```

**阶段 B：多轮交互轨迹（含裁剪图像回灌 VLM）**
```text
[Turn 1 - Assistant | loss_mask=1]
<think>The roadside sign in the upper-left holds the landmark name. Let's crop it first.</think>
<tool_call>{"name": "crop", "arguments": {"image": "img_1", "x": 40, "y": 60, "width": 220, "height": 120}}</tool_call>

[Turn 1 - Tool Observation | loss_mask=0]
<tool_response>
<image: img_2 (220x120)> Image cropped successfully. New image ID: img_2.
</tool_response>

[Turn 2 - Assistant | loss_mask=1]
<think>Now the sign reads "Kessock Bridge". Let's search its opening year.</think>
<tool_call>{"name": "text_search", "arguments": {"q": "Kessock Bridge opening year"}}</tool_call>

[Turn 2 - Tool Observation | loss_mask=0]
<tool_response>
[Passage 1] Title: Kessock Bridge - Wikipedia | Summary: The Kessock Bridge opened in 1982...
</tool_response>

[Turn 3 - Assistant | loss_mask=1]
<think>Verified opening year from retrieved evidence.</think>
<response>The bridge opened in \boxed{1982}.</response>
```

**阶段 C：复合奖励与 Fatal-Aware RLOO + Dual-Clip PPO 对比输出**
```json
{
  "extracted_answer": "1982",
  "group_rollouts": [
    {"id": 0, "type": "Clean Multi-Turn Success", "kept_tokens": "12/12", "R": 0.980, "vanilla_RLOO": "+0.923", "fatal_RLOO": "+0.923"},
    {"id": 1, "type": "Valid Prefix + K=3 Fatal Cascade", "kept_tokens": "8/20 (fatal_idx=2)", "R": 0.130, "vanilla_RLOO": "-0.210", "fatal_RLOO": "+0.000 (clamped)"},
    {"id": 2, "type": "Step-0 Fatal Cascade (Hard Mask)", "kept_tokens": "0/12 (fatal_idx=0)", "R": 0.000, "vanilla_RLOO": "-0.383", "fatal_RLOO": "-0.383"},
    {"id": 3, "type": "Single Error Recovery + Wrong Ans", "kept_tokens": "12/12", "R": 0.040, "vanilla_RLOO": "-0.330", "fatal_RLOO": "-0.330"}
  ],
  "ppo_loss": 0.0490,
  "traj1_prefix_grad_vanilla": 0.0487,
  "traj1_prefix_grad_fatal_aware": 0.0000
}
```

</details>

### 4. 云端 AutoDL 真实图片实测输出（`WebQA` 验证样例）

- **输入**：真实图片 `images/001631.png`（`287×384`）+ 问题 *“The sign for Johnny's Creole Kitchen features a fish wearing what on its head?”*
- **模型输出**：
```text
<think> To determine what the fish is wearing on its head, I'll need to inspect the sign closely. </think>
<response> The fish on the sign for Johnny's Creole Kitchen is wearing a top hat. </response>
```
- **评测指标输出**（`summary_fatal_aware.json` / `results_report.md`）：`accuracy = 1.00`，`format = 1.00`，并将输入图持久化保存至 `visual_cases/after_fatal_aware_00_input.png`。

---

## 📊 云端实测成果（AutoDL RTX 4090D 24GB）

在 AutoDL `RTX 4090D (24GB)` 上基于 `Qwen/Qwen2.5-VL-3B-Instruct`（LoRA `r=16`，`G=4`，16 steps）与 **100% 真实图片**（`Search-VL-SFT-36K/wiki_en` + `Search-VL-RL-8K/images.zip`）完成实测（完整记录见 [results/autodl_4090d_report.md](results/autodl_4090d_report.md)）：

| 阶段 | 真实图片占比 | `avg_accuracy` | `avg_format` | `fatal_rate` | `zero_variance_ratio` |
|---|---:|---:|---:|---:|---:|
| **Base (Zero-Shot)** | `16/16 (100%)` | `0.1517` | `0.125` | `0.375` | — |
| **SFT + Vanilla RLOO** | `16/16 (100%)` | **`0.1886`（+24.3%）** | **`0.250`（×2）** | `0.375` | `0.312` |
| **SFT + Fatal-Aware RLOO** | `16/16 (100%)` | **`0.1830`（+20.6%）** | **`0.250`（×2）** | **`0.312`（最低）** | `0.562` |

### 训练曲线与验证对比

![AutoDL 4090D 训练曲线与验证对比](assets/training_curves.png)

### 真实图片实测案例（AutoDL 持有集抽样）

![AutoDL 真实图片实测案例](assets/real_eval_cases.png)

> 完整实验产物已归档至 [`results/`](results/)：`results_report.md`、`summary_sft.json`、`summary_vanilla.json`、`summary_fatal_aware.json`、`metrics_sft.jsonl`、`metrics_vanilla.jsonl`、`metrics_fatal_aware.jsonl`、`eval_trajectories_after_fatal_aware.json`（全部 48 张真实图片评测可视化已保存在本地 `outputs/autodl_full/visual_cases/`）。

---

## 🚀 快速开始

### 1. 安装依赖与运行单元测试（无需 GPU）

```bash
pip install -r requirements.txt
pytest -v
```

### 2. 本地 Mock 全流程验证（SFT → RL → 报告）

```bash
python scripts/train_sft_single_gpu.py --mock --max-steps 4 --output-dir outputs/mock_demo
python scripts/train_rl_single_gpu.py --mock --mode fatal_aware --max-steps 4 --output-dir outputs/mock_demo
python scripts/generate_visual_report.py --output-dir outputs/mock_demo
```

### 3. 云端 AutoDL 24GB GPU 一键训练

详见 [docs/AUTODL_RUN_GUIDE.md](docs/AUTODL_RUN_GUIDE.md)，或直接在 Linux GPU 环境运行：

```bash
bash scripts/run_autodl_rl.sh
```

---

## 📁 目录结构

```text
opensearch-vl-rl/
├── src/opensearch_infer/
│   ├── fatal_aware.py         # 连续错误级联检测与 Token 级掩码
│   ├── rl_loss.py             # RLOO 留一优势 + 单边截断 + Dual-Clip PPO
│   ├── tool_runtime.py        # SHA256 缓存、预算账本、SSRF 防护、Pending 锁、CPU crop/sharpen
│   ├── data_audit.py          # 去重防泄露、8 域均衡采样、零方差诊断
│   ├── answer_extraction.py   # 平衡 \boxed{} 与标签抽取
│   ├── tools.py               # 工具 schema 与解析器
│   └── image_engines.py       # PIL / OpenCV 图像处理引擎
├── scripts/
│   ├── train_sft_single_gpu.py
│   ├── train_rl_single_gpu.py
│   ├── generate_visual_report.py
│   └── run_autodl_rl.sh
├── tests/
│   └── test_opensearch_vl_rl.py
├── docs/
│   └── AUTODL_RUN_GUIDE.md
├── results/
│   └── autodl_4090d_report.md
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## 🙏 致谢
- [OpenSearch-VL (arXiv:2605.05185)](https://github.com/shawn0728/OpenSearch-VL)
- [PyTRIO-OpenSearch-VL](https://github.com/YYHDBL/PyTRIO-OpenSearch-VL)
