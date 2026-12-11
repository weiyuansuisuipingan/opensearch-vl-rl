# AutoDL RTX 4090D (24GB) 云端实测报告

> **硬件环境**：AutoDL 重庆 A 区 · `NVIDIA GeForce RTX 4090 D (24GB)` × 1  
> **基座模型**：`Qwen/Qwen2.5-VL-3B-Instruct`（LoRA `r=16`，`bf16`，`expandable_segments:True`）  
> **数据集**：`OpenSearch-VL/Search-VL-SFT-36K`（`wiki_en`） + `OpenSearch-VL/Search-VL-RL-8K`（`7,992` 条 → 去重 `1,160` 条 → 8 域均衡抽取 `16` 训练 / `16` 验证，100% 真实图片）

## 1. 三阶段验证集对比（16 道 8 域均衡真实图片题）

| 阶段 | 真实图片占比 | `avg_accuracy` | `avg_format` | `avg_tool_calls` | `fatal_rate` | `zero_variance_ratio` |
|---|---:|---:|---:|---:|---:|---:|
| **Base (Zero-Shot)** | `16/16 (100%)` | `0.1517` | `0.125` | `0.00` | `0.375` | — |
| **SFT Cold-Start** | `16/16 (100%)` | `0.1517` | `0.125` | `0.00` | `0.375` | — |
| **SFT + Vanilla RLOO** | `16/16 (100%)` | **`0.1886`（+24.3%）** | **`0.250`（×2）** | `0.00` | `0.375` | `0.312` |
| **SFT + Fatal-Aware RLOO** | `16/16 (100%)` | **`0.1830`（+20.6%）** | **`0.250`（×2）** | `0.00` | **`0.312`（最低）** | `0.562` |

## 2. 真实多模态案例摘录

- **案例 1（`WebQA` · `images/001631.png` `287×384` · `accuracy=1.00`）**
  - **问题**：*The sign for Johnny's Creole Kitchen features a fish wearing what on its head?*
  - **模型输出**：`<think> To determine what the fish is wearing on its head, I'll need to inspect the sign closely. </think> <response> The fish on the sign for Johnny's Creole Kitchen is wearing a top hat. </response>`
- **案例 2（`palace` · `images/002709.png` `384×287` · `accuracy=0.70`）**
  - **问题**：*这件藏品叫什么名字？*
  - **模型输出**：正确识别为书法作品（参考答案：明代陈垒《陈垒致凤洲先生尺牍》）。
- **案例 3（`wiki_en` · `images/001171.jpg` `300×225` · `accuracy=0.23`）**
  - **问题**：*What animals are shown in the image?*
  - **模型输出**：`<response>There is a horse standing and a horse lying down in the image.</response>`
