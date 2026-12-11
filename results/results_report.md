# OpenSearch-VL + PyTRIO 完整多模态实验报告

## 1. SFT 冷启动阶段
- 训练样本数：`1` 步（跳过超长/无监督 `59`）
- Loss 变化：前 10 步均值 `1.4296875` → 后 10 步均值 `1.4296875`

## 2. 三阶段多模态验证集对比（Base vs SFT vs SFT+Vanilla RLOO vs SFT+Fatal-Aware RLOO）

| 阶段 | 真实图片占比 | `avg_accuracy` | `avg_format` | `avg_tool_calls` | `fatal_rate` | `zero_variance_ratio` |
|---|---:|---:|---:|---:|---:|---:|
| Base (Zero-Shot) | 16/16 (100%) | 0.1517 | 0.125 | 0.00 | 0.375 | — |
| SFT Cold-Start | 16/16 (100%) | 0.1517 | 0.125 | 0.00 | 0.375 | — |
| SFT + Vanilla RLOO | 16/16 (100%) | 0.1886 | 0.250 | 0.00 | 0.375 | 0.312 |
| SFT + Fatal-Aware RLOO | 16/16 (100%) | 0.1830 | 0.250 | 0.00 | 0.312 | 0.562 |

## 3. 多模态视觉工具调用实测案例（真实图片 + `crop`/`sharpen` + 推理链）

### 案例 1（数据集：`WebQA`｜准确率：`1.00`｜工具调用：`0` 次）
- **问题**：The sign for Johnny's Creole Kitchen features a fish wearing what on its head?
- **输入图片**：`images/001631.png`（`287x384`，真实图片：`True`）
  - Turn 1 (`tool=final`): `<think> To determine what the fish is wearing on its head, I'll need to inspect the sign closely. </think> <response> The fish on the sign for Johnny's Creole Kitchen is wearing a top hat. </response>`
- **模型最终输出**：`<think> To determine what the fish is wearing on its head, I'll need to inspect the sign closely. </think> <response> The fish on the sign for Johnny's Creole Kitchen is wearing a `
- **参考答案**：`Looking at the neon sign for Johnny's Creole Kitchen in the image, I can clearly see that the fish (which appears to be a catfish) is wearing a **top hat** on its head. The fish al`

### 案例 2（数据集：`palace`｜准确率：`0.70`｜工具调用：`0` 次）
- **问题**：这件藏品叫什么名字？
- **输入图片**：`images/002709.png`（`384x287`，真实图片：`True`）
  - Turn 1 (`tool=final`): `<response>这件藏品是一张书法作品，但没有提供足够的信息来确定其具体名称。通常，书法作品的名称会根据作者、创作时间或内容来命名。</response>`
- **模型最终输出**：`<response>这件藏品是一张书法作品，但没有提供足够的信息来确定其具体名称。通常，书法作品的名称会根据作者、创作时间或内容来命名。</response>`
- **参考答案**：`根据图像分析和文献检索，这件藏品的名称是：  ## **《陈垒致凤洲先生尺牍》**  ### 作品信息： - **作者**：陈垒（字白泉），明代书法家 - **收信人**：凤洲先生，即**王世贞**（1526-1590），明代著名文学家、史学家，号"凤洲" - **形式**：尺牍（书信） - **年代**：明代  从图中可见： - 左侧落款处有"**白泉 陈`

### 案例 3（数据集：`new_livevqa`｜准确率：`0.25`｜工具调用：`0` 次）
- **问题**：Who is the reporter whose photo appears in the lower left of the image above the Tamil text?
- **输入图片**：`images/005753.jpg`（`358x254`，真实图片：`True`）
  - Turn 1 (`tool=final`): `<response>The reporter's name is not visible in the provided image.</response>`
- **模型最终输出**：`<response>The reporter's name is not visible in the provided image.</response>`
- **参考答案**：`The reporter whose photo appears in the lower left of the image above the Tamil text is **Gunasekaran** (குணசேகரன்).  The Tamil text below his photo reads: - **குணசேகரன்** (Gunasek`

### 案例 4（数据集：`wiki_en`｜准确率：`0.23`｜工具调用：`0` 次）
- **问题**：What animals are shown in the image?
- **输入图片**：`images/001171.jpg`（`300x225`，真实图片：`True`）
  - Turn 1 (`tool=final`): `<response>There is a horse standing and a horse lying down in the image.</response>`
- **模型最终输出**：`<response>There is a horse standing and a horse lying down in the image.</response>`
- **参考答案**：`The image shows **horses** (specifically two horses):  1. **A standing horse** - appears to be a bay or dark-colored horse with a lighter/gray coat, standing alert in the field 2. `
