# OpenSearch-VL (arXiv:2605.05185) 本地复现与在线云端训练指南

> **项目仓库**：[shawn0728/OpenSearch-VL](https://github.com/shawn0728/OpenSearch-VL)  
> **本地目录**：`f:\antigrivity\agent学习\OpenSearch-VL`  
> **开源资产**：`OpenSearch-VL/Search-VL-SFT-36K`、`OpenSearch-VL/Search-VL-RL-8K`、`OpenSearch-VL/OpenSearch-VL-{8B,30B-A3B,32B}`

---

## 一、本机已完成的可运行复现（Windows / RTX 4060 8GB）

1. **真实数据集与官方代码就绪**：
   - 已克隆官方仓库至 `f:\antigrivity\agent学习\OpenSearch-VL`；
   - 已下载真实 RL 数据集 `data/Search-VL-RL-8K/rl_data.parquet`（**7,992 条多模态样本**，涵盖 `wikiart`、`new_fvqa`、`new_livevqa`、`WebQA`、`palace`、`wiki_en`、`wiki_zh`、`demo_1k`）。
2. **本地核心模块与 Fatal-Aware GRPO 消融验证**：
   - 直接调用官方 `opensearch_infer`（`ImageToolEngine.crop`、`extract_tool_call`、`has_response_tag`）与官方 `RL/rllm`（`_find_fatal_step_index`、`_apply_fatal_step_mask`、`_format_reward_for_step`、`One-Sided Advantage Clamping`）：
   ```powershell
   D:\conda\envs\py311\python.exe scripts/reproduce_local.py
   D:\conda\envs\py311\python.exe -m pytest -v tests/test_opensearch_vl_reproduction.py
   ```

---

## 二、哪些环节需要“在线云端 GPU 与 API”（随时可上云）

### 1. 算力需求对比
| 阶段 | 官方原版集群配置 | 个人/AutoDL 建议折中配置 |
|---|---|---|
| **模型推理与评测（`opensearch_vl/`）** | 1×24GB–80GB GPU | **1×RTX 4090D (24GB)** 即可跑 `OpenSearch-VL-8B` |
| **SFT 微调（`SFT/`）** | 16 机 × 8 卡（或单机 8 卡）全参 | **1×A100 80GB / 4×4090D** 改 LoRA（原版全参需多卡） |
| **RL 后训练（`RL/`）** | **8 机 × 8 卡 H100/H800**（Megatron + SGLang，70K 上下文） | 若要在 AutoDL 跑真实在线 RL，建议改用 **LoRA + `max_response_length=8192~16384`**（约 **1–4×RTX 4090 / A100**） |

### 2. 在线外部 API 依赖（真实网页搜图/搜文与 Judge 必需）
如需跑通在线网页搜索与评估，需在 `opensearch_vl/.env` / `RL/rllm/.env` 中配置：
- `SERPER_API_KEY`（Google Text / Images / Lens 搜索）
- `JINA_API_KEY`（或按 README 自建 Enhanced Reader）
- **公网图床**（官方用腾讯云 COS `cos_upload.py`，让 `crop` 裁剪后的局部图能被 `image_search` 反搜）
- **OpenAI 兼容 Judge API**（供 `eval_with_gpt4o.py` 及 RL 阶段 `r_query` 评分使用）

---

## 三、AutoDL 云端单卡快速推理与评测步骤（RTX 4090D 24GB）

```bash
# 1. 拉取代码并安装推理依赖
git clone https://github.com/shawn0728/OpenSearch-VL.git && cd OpenSearch-VL
pip install torch transformers accelerate pillow opencv-python pyarrow requests tqdm modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 从 ModelScope / HF 镜像下载 8B 权重与 RL/评测数据
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download OpenSearch-VL/OpenSearch-VL-8B --local-dir ./models/OpenSearch-VL-8B
huggingface-cli download OpenSearch-VL/Search-VL-RL-8K --repo-type dataset --local-dir ./data/Search-VL-RL-8K

# 3. 填写外部搜索/图床/Judge 密钥
cp opensearch_vl/.env.example ~/.opensearch-vl.env
# 编辑 ~/.opensearch-vl.env 后加载：
source ~/.opensearch-vl.env

# 4. 单卡运行 OpenSearch-VL-8B 多轮工具推理
python opensearch_vl/run_infer.py --model 8b --gpus 0 \
    --checkpoint ./models/OpenSearch-VL-8B \
    --data-path  ./data/Search-VL-RL-8K/rl_data.parquet \
    --output-dir ./outputs/opensearch_vl_8b \
    --start 0 --end 100

# 5. 使用 GPT-4o 协议评测
python opensearch_vl/eval_with_gpt4o.py \
    --traj_dir ./outputs/opensearch_vl_8b \
    --benchmark vdr \
    --answer_file ./data/Search-VL-RL-8K/rl_data.parquet \
    --max_workers 10
```
