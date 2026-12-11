"""Single-GPU (24GB RTX 4090D) Multimodal SFT Cold-Start Trainer for OpenSearch-VL.

Trains `Qwen2.5-VL-3B-Instruct` with LoRA on real multi-turn multimodal
trajectories from `OpenSearch-VL/Search-VL-SFT-36K` (e.g. `wiki_en`), using
assistant-only loss masking (`labels = -100` for system/user/observation/image
tokens) so the model learns `<think>...</think><tool_call>...</tool_call>` and
`<response>...</response>` before RL.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
INFER_PKG_ROOT = REPO_ROOT / "src"
for p in (SCRIPTS_DIR, INFER_PKG_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_rl_single_gpu import SYSTEM_PROMPT  # noqa: E402


def _load_sft_image(path: Path, max_side: int = 384) -> Image.Image:
    if path.is_file():
        img = Image.open(path).convert("RGB")
    else:
        img = Image.new("RGB", (384, 288), color=(230, 238, 245))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 50, 220, 150], fill=(40, 95, 165))
    if max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        img = img.resize((max(32, int(img.width * scale)), max(32, int(img.height * scale))))
    return img


def select_sft_trajectories(
    sft_json_path: Path,
    image_root: Path,
    max_samples: int = 128,
    max_turns: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select clean, multi-turn single/multi-image SFT trajectories whose images exist."""
    data = json.loads(sft_json_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(data))

    selected: List[Dict[str, Any]] = []
    for idx in indices:
        row = data[int(idx)]
        convs = row.get("conversations", [])
        imgs = row.get("images", [])
        if not convs or not imgs or len(convs) > max_turns:
            continue
        # Ensure all referenced images exist on disk and match <image> count
        n_markers = sum(str(t.get("value", "")).count("<image>") for t in convs)
        if n_markers != len(imgs):
            continue
        if not all((image_root / rel).is_file() for rel in imgs):
            continue
        # Prefer trajectories with tool calls + final answer
        has_tool = any("<tool_call>" in str(t.get("value", "")) for t in convs if t.get("from") == "gpt")
        has_resp = any(("<response>" in str(t.get("value", "")) or "<answer>" in str(t.get("value", ""))) for t in convs if t.get("from") == "gpt")
        if not (has_tool and has_resp):
            continue
        selected.append(row)
        if len(selected) >= max_samples:
            break
    return selected


def build_multiturn_example(
    row: Dict[str, Any],
    image_root: Path,
    max_side: int = 384,
) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    """Convert ShareGPT SFT row into Qwen2.5-VL chat messages + PIL images."""
    img_iter = iter(row.get("images", []))
    pil_images: List[Image.Image] = []
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}
    ]

    for turn in row["conversations"]:
        src = turn["from"]
        val = str(turn["value"])
        if src == "gpt":
            # Normalize <answer> to <response> for consistent RL protocol
            val = val.replace("<answer>", "<response>").replace("</answer>", "</response>")
            messages.append({"role": "assistant", "content": [{"type": "text", "text": val}]})
        else:
            # human or observation -> user role
            if src == "observation":
                val = val.replace("<observation>", "<tool_response>").replace("</observation>", "</tool_response>")
            parts = val.split("<image>")
            content: List[Dict[str, Any]] = []
            for p_idx, part in enumerate(parts):
                if p_idx > 0:
                    rel = next(img_iter)
                    pil = _load_sft_image(image_root / rel, max_side=max_side)
                    pil_images.append(pil)
                    content.append({"type": "image", "image": pil})
                if part:
                    content.append({"type": "text", "text": part})
            messages.append({"role": "user", "content": content or [{"type": "text", "text": ""}]})

    return messages, pil_images


def compute_assistant_labels(input_ids: torch.Tensor, tokenizer: Any) -> torch.Tensor:
    """Mask all non-assistant tokens (`-100`) for Qwen ChatML (`<|im_start|>assistant\n ... <|im_end|>`)."""
    ids = input_ids[0].tolist()
    labels = [-100] * len(ids)

    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant_ids = tokenizer.encode("assistant\n", add_special_tokens=False)

    i = 0
    while i < len(ids):
        if ids[i] == im_start_id and ids[i + 1 : i + 1 + len(assistant_ids)] == assistant_ids:
            start = i + 1 + len(assistant_ids)
            j = start
            while j < len(ids) and ids[j] != im_end_id:
                labels[j] = ids[j]
                j += 1
            if j < len(ids) and ids[j] == im_end_id:
                labels[j] = ids[j]
            i = j + 1
        else:
            i += 1

    return torch.tensor([labels], dtype=torch.long, device=input_ids.device)


def run_mock_sft(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    losses = [round(1.85 - 0.12 * i, 4) for i in range(args.max_steps)]
    summary = {
        "stage": "sft",
        "mock": True,
        "steps": args.max_steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
    }
    (out_dir / "summary_sft.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_gpu_sft(args: argparse.Namespace) -> Dict[str, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required when --mock is not set.")

    rows = select_sft_trajectories(
        args.sft_json,
        args.image_root,
        max_samples=args.max_samples,
        max_turns=8,
        seed=args.seed,
    )
    if not rows:
        raise RuntimeError(f"No valid SFT trajectories found in {args.sft_json} with images in {args.image_root}.")

    print(f"[SFT] Selected {len(rows)} multimodal trajectories from {args.sft_json}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics_sft.jsonl"

    losses: List[float] = []
    skipped = 0
    optimizer.zero_grad()

    for step_idx in range(min(args.max_steps, len(rows))):
        t0 = time.time()
        row = rows[step_idx]
        messages, pil_images = build_multiturn_example(row, args.image_root, max_side=280)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = processor(text=[text], images=pil_images, return_tensors="pt", padding=True).to(model.device)

        if inputs["input_ids"].shape[1] > args.max_seq_len:
            skipped += 1
            continue

        labels = compute_assistant_labels(inputs["input_ids"], processor.tokenizer)
        shift_labels = labels[:, 1:].contiguous()
        sup_mask = shift_labels.view(-1) != -100
        if sup_mask.sum().item() == 0:
            skipped += 1
            continue

        out = model(**inputs)
        shift_logits = out.logits[:, :-1, :].contiguous().view(-1, out.logits.size(-1))
        raw_loss = torch.nn.functional.cross_entropy(shift_logits[sup_mask], shift_labels.view(-1)[sup_mask])
        loss = raw_loss / float(args.grad_accum)
        loss.backward()

        if (step_idx + 1) % args.grad_accum == 0 or step_idx == min(args.max_steps, len(rows)) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        seq_len = int(inputs["input_ids"].shape[1])
        sup_tokens = int(sup_mask.sum().item())
        loss_val = float(raw_loss.detach().item())
        losses.append(loss_val)
        del out, shift_logits, raw_loss, loss, inputs, labels
        if (step_idx + 1) % 8 == 0:
            torch.cuda.empty_cache()
        rec = {
            "step": step_idx + 1,
            "loss": loss_val,
            "seq_len": seq_len,
            "supervised_tokens": sup_tokens,
            "n_images": len(pil_images),
            "elapsed_s": round(time.time() - t0, 2),
        }
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if (step_idx + 1) % 10 == 0 or step_idx == 0:
            print(f"[SFT Step {step_idx + 1}] {json.dumps(rec)}", flush=True)

    ckpt_dir = out_dir / "checkpoint_sft"
    model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)

    summary = {
        "stage": "sft",
        "mock": False,
        "model_path": args.model_path,
        "checkpoint_dir": str(ckpt_dir),
        "num_selected": len(rows),
        "trained_steps": len(losses),
        "skipped": skipped,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "avg_loss_first10": float(np.mean(losses[:10])) if losses else None,
        "avg_loss_last10": float(np.mean(losses[-10:])) if losses else None,
    }
    (out_dir / "summary_sft.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-json", type=Path, default=REPO_ROOT / "data" / "Search-VL-SFT-36K" / "wiki_en" / "wiki_en_llama_factory_filtered.json")
    parser.add_argument("--image-root", type=Path, default=REPO_ROOT / "data" / "Search-VL-SFT-36K" / "wiki_en")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "opensearch_vl_full")
    parser.add_argument("--max-samples", type=int, default=96)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    summary = run_mock_sft(args) if args.mock else run_gpu_sft(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
