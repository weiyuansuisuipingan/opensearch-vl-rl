#!/usr/bin/env bash
set -euo pipefail

# Complete AutoDL RTX 4090D (24GB) Multimodal Pipeline:
# Real Images (SFT + RL) -> SFT Cold-Start -> Vanilla vs Fatal-Aware RLOO -> Visual Report
export USE_HUB_KERNELS=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_DISABLE_XET=1

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

MODEL_DIR=${MODEL_DIR:-/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct}
OUT_DIR=${OUT_DIR:-/root/autodl-tmp/outputs/opensearch_vl_full}
mkdir -p "$OUT_DIR"

echo "=== [1/6] Checking Dependencies & Model ==="
pip install -q peft pyarrow datasets pytest modelscope accelerate pillow -i https://pypi.tuna.tsinghua.edu.cn/simple
if [ ! -f "$MODEL_DIR/model-00002-of-00002.safetensors" ]; then
  python3 -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='$MODEL_DIR')"
fi

echo "=== [2/6] Downloading Real Multimodal Images (SFT wiki_en + RL images) ==="
mkdir -p data/Search-VL-SFT-36K/wiki_en data/Search-VL-RL-8K
python3 - << 'PY'
import os, urllib.request, zipfile
from pathlib import Path

def download_file(url, dst: Path):
    if dst.is_file() and dst.stat().st_size > 1000000:
        print(f"[Skip] {dst} ({dst.stat().st_size} bytes)")
        return
    print(f"[Download] {url} -> {dst}")
    from concurrent.futures import ThreadPoolExecutor
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(head_req, timeout=30) as r:
            total = int(r.headers.get("Content-Length", "0"))
            accept_ranges = r.headers.get("Accept-Ranges", "")
    except Exception:
        total, accept_ranges = 0, ""

    if total > 4 * 1024 * 1024 and "bytes" in accept_ranges.lower():
        part = dst.with_suffix(dst.suffix + ".part")
        with open(part, "wb") as f:
            f.truncate(total)
        chunk_sz = 16 * 1024 * 1024
        ranges = [(s, min(total - 1, s + chunk_sz - 1)) for s in range(0, total, chunk_sz)]
        def fetch(rng):
            s, e = rng
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={s}-{e}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            with open(part, "r+b") as f:
                f.seek(s)
                f.write(data)
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(fetch, ranges))
        part.replace(dst)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)

base = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
sft_dir = Path("data/Search-VL-SFT-36K/wiki_en")
download_file(f"{base}/datasets/OpenSearch-VL/Search-VL-SFT-36K/resolve/main/wiki_en/wiki_en_llama_factory_filtered.json", sft_dir / "wiki_en_llama_factory_filtered.json")
download_file(f"{base}/datasets/OpenSearch-VL/Search-VL-SFT-36K/resolve/main/wiki_en/images.zip", sft_dir / "images.zip")
if not (sft_dir / "images").is_dir():
    print("[Extract] SFT wiki_en images.zip")
    with zipfile.ZipFile(sft_dir / "images.zip") as zf:
        zf.extractall(sft_dir)

rl_dir = Path("data/Search-VL-RL-8K")
download_file(f"{base}/datasets/OpenSearch-VL/Search-VL-RL-8K/resolve/main/images.zip", rl_dir / "images.zip")
if not (rl_dir / "images").is_dir():
    print("[Extract] RL images.zip")
    with zipfile.ZipFile(rl_dir / "images.zip") as zf:
        zf.extractall(rl_dir)
PY

echo "=== [3/6] Running Pytest Regression Suite ==="
pytest -v tests/test_opensearch_vl_reproduction.py tests/test_pytrio_optimizations.py

echo "=== [4/6] Stage 1: Multimodal SFT Cold-Start (60 steps on real wiki_en) ==="
python3 scripts/train_sft_single_gpu.py \
  --model-path "$MODEL_DIR" \
  --output-dir "$OUT_DIR" \
  --max-samples 80 \
  --max-steps 60 \
  --grad-accum 4 \
  --lr 1e-4

echo "=== [5/6] Stage 2a: SFT + Vanilla RLOO (16 steps, real RL images) ==="
python3 scripts/train_rl_single_gpu.py \
  --model-path "$MODEL_DIR" \
  --init-adapter "$OUT_DIR/checkpoint_sft" \
  --output-dir "$OUT_DIR" \
  --mode vanilla \
  --train-samples 16 \
  --eval-samples 16 \
  --max-steps 16 \
  --group-size 4 \
  --inject-error-rate 0.20

echo "=== [6/6] Stage 2b: SFT + Fatal-Aware RLOO + Dual-Clip PPO (16 steps, real RL images) ==="
python3 scripts/train_rl_single_gpu.py \
  --model-path "$MODEL_DIR" \
  --init-adapter "$OUT_DIR/checkpoint_sft" \
  --output-dir "$OUT_DIR" \
  --mode fatal_aware \
  --train-samples 16 \
  --eval-samples 16 \
  --max-steps 16 \
  --group-size 4 \
  --inject-error-rate 0.20

echo "=== Generating Final Multimodal Visual Report ==="
python3 scripts/generate_visual_report.py --output-dir "$OUT_DIR"
