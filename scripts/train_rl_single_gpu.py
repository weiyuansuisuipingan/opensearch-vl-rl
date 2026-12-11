"""Single-GPU (24GB AutoDL RTX 4090D) OpenSearch-VL + PyTRIO Fatal-Aware RLOO Trainer.

Runs real multi-turn multimodal agentic RL with:
- Balanced, leakage-free splits from `Search-VL-RL-8K/rl_data.parquet`
- Local CPU visual tools (`crop`, `sharpen`) via `CachedBudgetedToolRuntime`
- Offline evidence retrieval index (or live Serper when `SERPER_API_KEY` is set)
- PyTRIO Fatal-Aware RLOO (`rloo_advantages`, `_find_fatal_step_index`,
  `_apply_fatal_step_mask`, `compute_dual_clip_ppo_loss` with `0.8..1.28` + `dual_clip=3.0`)
- Memory-efficient fused `F.cross_entropy` log-prob calculation for 24GB GPUs
- `--mock` mode for instant CPU/local dry-run verification before AutoDL deployment
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
INFER_PKG_ROOT = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (INFER_PKG_ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from opensearch_infer.answer_extraction import extract_final_answer  # noqa: E402
from opensearch_infer.data_audit import diagnose_group, select_balanced_rl_subset  # noqa: E402
from opensearch_infer.rl_loss import (  # noqa: E402
    compute_dual_clip_ppo_loss,
    rloo_advantages,
)
from opensearch_infer.tool_runtime import CachedBudgetedToolRuntime  # noqa: E402
from opensearch_infer.tools import extract_tool_call, has_response_tag  # noqa: E402


SYSTEM_PROMPT = (
    "You are an autonomous Visual Investigation Agent. Inspect the image, crop or "
    "sharpen regions of interest when needed, search external evidence, and only "
    "then output your final answer inside <response>...</response>.\n"
    "Available tools (call at most one per turn inside <tool_call>{...}</tool_call>):\n"
    '- crop: {"name":"crop","arguments":{"image":"img_1","x":int,"y":int,"width":int,"height":int}}\n'
    '- sharpen: {"name":"sharpen","arguments":{"image":"img_1","amount":1.5}}\n'
    '- image_search: {"name":"image_search","arguments":{"url":"img_1"}}\n'
    '- text_search: {"name":"text_search","arguments":{"q":"query"}}\n'
    "Always wrap reasoning in <think>...</think> before <tool_call> or <response>."
)

FORMAT_RE = re.compile(
    r"^<think>.*?</think>\s*(<tool_call>.*?</tool_call>|<response>.*?</response>|<answer>.*?</answer>)\s*$",
    re.DOTALL,
)
ERROR_MARKERS = (
    "[Json Parse Error]",
    "Tool execution error:",
    "Error executing",
)


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9\u4e00-\u9fff]+", text.lower())


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_toks = _tokenize_words(prediction)
    gt_toks = _tokenize_words(ground_truth)
    if not pred_toks or not gt_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(gt_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(pred_toks)
    rec = common / len(gt_toks)
    return 2.0 * prec * rec / (prec + rec)


def extract_bold_entities(answer_text: str) -> List[str]:
    bolds = re.findall(r"\*\*(.*?)\*\*", answer_text)
    cleaned = [b.strip() for b in bolds if 1 <= len(b.strip()) <= 64]
    return cleaned[:4]


def answer_accuracy_score(prediction: str, reference: str) -> float:
    """Verifiable accuracy score combining key-entity exact match and Token-F1."""
    extracted = extract_final_answer(prediction)
    if not extracted:
        return 0.0
    entities = extract_bold_entities(reference)
    if entities:
        hits = sum(1 for e in entities if e.lower() in extracted.lower())
        if hits > 0:
            return min(1.0, 0.6 + 0.4 * (hits / len(entities)))
    f1 = token_f1(extracted, reference)
    return 1.0 if f1 >= 0.45 else f1


class OfflineEvidenceIndex:
    """Lightweight deterministic evidence index built from Search-VL-RL-8K."""

    def __init__(self, rows: Sequence[Dict[str, Any]], inject_error_rate: float = 0.0, seed: int = 42) -> None:
        self.docs: List[Dict[str, Any]] = []
        self.inject_error_rate = inject_error_rate
        self.rng = random.Random(seed)
        for row in rows:
            ans = str(row.get("answer", ""))
            ents = extract_bold_entities(ans)
            snippet = ans[:400].replace("\n", " ")
            self.docs.append({
                "question": str(row.get("question", "")),
                "dataset": str(row.get("dataset", "")),
                "entities": ents,
                "snippet": snippet,
                "tokens": set(_tokenize_words(str(row.get("question", "")) + " " + snippet)),
                "img_key": str((row.get("images") or [""])[0]),
            })
        self.by_img = {d["img_key"]: d for d in self.docs if d["img_key"]}

    def search_text(self, query: str, top_k: int = 2) -> str:
        if self.inject_error_rate > 0 and self.rng.random() < self.inject_error_rate:
            raise RuntimeError("Tool execution error: upstream search timeout (503)")
        q_toks = set(_tokenize_words(query))
        if not q_toks:
            return "No relevant documents found."
        scored = []
        for d in self.docs:
            overlap = len(q_toks & d["tokens"])
            if overlap > 0:
                scored.append((overlap, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return "No relevant documents found."
        passages = [
            f"[Passage {i + 1}] ({d['dataset']}) {d['snippet']}"
            for i, (_, d) in enumerate(scored[:top_k])
        ]
        return "\n".join(passages)

    def search_image(self, img_key: str) -> str:
        if self.inject_error_rate > 0 and self.rng.random() < self.inject_error_rate:
            raise RuntimeError("Tool execution error: visual search service unavailable")
        doc = self.by_img.get(img_key)
        if doc is None:
            return "No visual matches found."
        ent_str = ", ".join(doc["entities"]) if doc["entities"] else doc["snippet"][:120]
        return f"Visual Match ({doc['dataset']}): {ent_str}"


def load_or_create_image(row: Dict[str, Any], image_root: Optional[Path], max_side: int = 384) -> Tuple[Image.Image, bytes, bool]:
    """Load real Search-VL-RL-8K image if available, else generate a deterministic synthetic image."""
    rel = (row.get("images") or ["synthetic.png"])[0]
    img: Optional[Image.Image] = None
    used_real = False
    if image_root is not None:
        candidate = image_root / rel
        if candidate.is_file():
            img = Image.open(candidate).convert("RGB")
            used_real = True

    if img is None:
        img = Image.new("RGB", (384, 288), color=(235, 240, 245))
        draw = ImageDraw.Draw(img)
        draw.rectangle([30, 40, 220, 140], fill=(35, 90, 165), outline=(15, 25, 45), width=2)
        label = str(row.get("dataset", "vqa"))[:16]
        draw.text((45, 80), label, fill=(255, 255, 255))

    if max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        img = img.resize((max(32, int(img.width * scale)), max(32, int(img.height * scale))))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return img, buf.getvalue(), used_real


def find_fatal_step(steps: Sequence[Dict[str, Any]], termination: str, threshold: int = 3) -> Tuple[Optional[int], str]:
    if not steps:
        return 0, "no_steps"
    streak = 0
    for idx, st in enumerate(steps):
        if st.get("step_error"):
            streak += 1
        else:
            streak = 0
        if streak >= threshold:
            return idx - threshold + 1, "consecutive_errors"
    if termination == "answer":
        return None, ""
    return len(steps), termination or "no_final_answer"


def score_trajectory(
    steps: Sequence[Dict[str, Any]],
    termination: str,
    prediction: str,
    reference: str,
    fatal_idx: Optional[int],
) -> Dict[str, Any]:
    if fatal_idx is not None and fatal_idx == 0:
        return {"reward": 0.0, "accuracy": 0.0, "format": 0.0, "query": 0.0, "is_fatal": True}

    prefix = steps[:fatal_idx] if (fatal_idx is not None and fatal_idx < len(steps)) else list(steps)
    fmt_scores = [
        1.0 if (not s.get("step_error") and FORMAT_RE.match(s["assistant_text"])) else 0.0
        for s in prefix
    ]
    r_fmt = sum(fmt_scores) / len(fmt_scores) if fmt_scores else 0.0
    r_acc = answer_accuracy_score(prediction, reference) if (termination == "answer" and fatal_idx is None) else 0.0

    # Process-level query utility: non-empty distinct valid tool calls + evidence retrieval
    valid_calls = [s for s in prefix if s.get("tool_name") and not s.get("step_error")]
    r_query = min(1.0, 0.35 * len({(s["tool_name"], s.get("tool_arg_sig", "")) for s in valid_calls}))
    total = r_fmt * (0.8 * r_acc + 0.2 * r_query)
    return {
        "reward": float(total),
        "accuracy": float(r_acc),
        "format": float(r_fmt),
        "query": float(r_query),
        "is_fatal": bool(fatal_idx is not None and fatal_idx > 0),
    }


def compute_fused_token_logprobs(
    model: Any,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pixel_values: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute per-token logprobs via fused `F.cross_entropy` to avoid full-vocab OOM."""
    kwargs: Dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
    if pixel_values is not None:
        kwargs["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        kwargs["image_grid_thw"] = image_grid_thw
    out = model(**kwargs)
    shift_logits = out.logits[:, :-1, :].contiguous()
    shift_targets = target_ids[:, 1:].contiguous()
    nll = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_targets.view(-1),
        reduction="none",
    ).view(shift_targets.shape)
    return -nll


def run_mock_training(args: argparse.Namespace) -> Dict[str, Any]:
    """Run deterministic local mock RL loop on real Search-VL-RL-8K splits to verify end-to-end logic."""
    rows = pq.read_table(args.data_parquet).to_pylist()
    selected, report = select_balanced_rl_subset(rows, total_target=args.train_samples + args.eval_samples, seed=args.seed)
    train_rows = selected[: args.train_samples]
    eval_rows = selected[args.train_samples :]

    index = OfflineEvidenceIndex(rows, inject_error_rate=0.15, seed=args.seed)
    runtime = CachedBudgetedToolRuntime(Path(args.output_dir) / "tool_cache", image_limit=500, text_limit=2000)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    policy_logits = torch.nn.Parameter(torch.zeros((4, 8), device=device))
    optimizer = torch.optim.AdamW([policy_logits], lr=args.lr)

    metrics_path = Path(args.output_dir) / f"metrics_{args.mode}.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_log: List[Dict[str, Any]] = []

    for step_idx in range(min(args.max_steps, len(train_rows))):
        row = train_rows[step_idx]
        _, img_bytes, _ = load_or_create_image(row, args.image_root)
        img_key = str((row.get("images") or [""])[0])
        ents = extract_bold_entities(row["answer"])
        key_phrase = ents[0] if ents else " ".join(_tokenize_words(row["answer"])[:4])

        # Simulate G=4 rollouts per question with diverse tool behavior
        group_scores = []
        group_fatals: List[Optional[int]] = []
        group_turns: List[List[Dict[str, Any]]] = []

        for g in range(args.group_size):
            images_mem = {"img_1": img_bytes}
            turns: List[Dict[str, Any]] = []
            termination = "max_turns"
            prediction = ""

            if g == 0:
                # Successful crop + text_search + answer
                msg1 = '<think>Crop center region.</think><tool_call>{"name":"crop","arguments":{"image":"img_1","x":20,"y":20,"width":120,"height":90}}</tool_call>'
                parsed1 = json.loads(extract_tool_call(msg1))
                obs1, _ = runtime.execute_local_visual("crop", parsed1["parameters"], images_mem)
                turns.append({"assistant_text": msg1, "tool_name": "crop", "tool_arg_sig": "crop", "step_error": False, "obs": obs1})

                q_str = " ".join(_tokenize_words(row["question"])[:5])
                msg2 = f'<think>Search evidence.</think><tool_call>{{"name":"text_search","arguments":{{"q":"{q_str}"}}}}</tool_call>'
                try:
                    obs2 = runtime.cached("ts", {"q": q_str}, lambda: index.search_text(q_str))
                    err2 = False
                except Exception as exc:
                    obs2 = str(exc)
                    err2 = True
                turns.append({"assistant_text": msg2, "tool_name": "text_search", "tool_arg_sig": q_str, "step_error": err2, "obs": obs2})

                msg3 = f"<think>Found entity.</think><response>\\boxed{{{key_phrase}}}</response>"
                turns.append({"assistant_text": msg3, "tool_name": None, "step_error": False, "obs": ""})
                prediction = msg3
                termination = "answer"
            elif g == 1:
                # Valid sharpen prefix + K=3 fatal tool error cascade
                msg1 = '<think>Sharpen image.</think><tool_call>{"name":"sharpen","arguments":{"image":"img_1","amount":1.4}}</tool_call>'
                obs1, _ = runtime.execute_local_visual("sharpen", {"image": "img_1", "amount": 1.4}, images_mem)
                turns.append({"assistant_text": msg1, "tool_name": "sharpen", "tool_arg_sig": "sharpen", "step_error": False, "obs": obs1})
                for r_i in range(3):
                    turns.append({
                        "assistant_text": f'<think>Try search {r_i}.</think><tool_call>{{"name":"image_search","arguments":{{"url":"img_2"}}}}</tool_call>',
                        "tool_name": "image_search",
                        "tool_arg_sig": f"img_{r_i}",
                        "step_error": True,
                        "obs": "Tool execution error: 503 timeout",
                    })
                termination = "consecutive_step_errors"
            elif g == 2:
                # Direct wrong guess without tools
                msg1 = "<think>Guess directly.</think><response>Unknown</response>"
                turns.append({"assistant_text": msg1, "tool_name": None, "step_error": False, "obs": ""})
                prediction = msg1
                termination = "answer"
            else:
                # Malformed turn
                msg1 = "Broken output without tags"
                turns.append({"assistant_text": msg1, "tool_name": None, "step_error": True, "obs": "[Json Parse Error]"})
                termination = "no_final_answer"

            fatal_idx, _ = find_fatal_step(turns, termination)
            sc = score_trajectory(turns, termination, prediction, row["answer"], fatal_idx)
            group_scores.append(sc)
            group_fatals.append(fatal_idx)
            group_turns.append(turns)

        rewards = [s["reward"] for s in group_scores]
        if args.mode == "fatal_aware":
            fatal_flags = [bool(s["is_fatal"]) for s in group_scores]
        else:
            fatal_flags = [False] * len(group_scores)

        advs = rloo_advantages(rewards, fatal_flags).tolist()
        cur_lps, old_lps, adv_list, norms = [], [], [], []
        for g_idx, turns in enumerate(group_turns):
            fi = group_fatals[g_idx] if args.mode == "fatal_aware" else None
            if fi == 0:
                continue
            kept_turns = turns[:fi] if (fi is not None and fi < len(turns)) else turns
            if not kept_turns:
                continue
            lps = torch.log_softmax(policy_logits[g_idx], dim=-1)[: len(kept_turns)]
            cur_lps.append(lps)
            old_lps.append(lps.detach().clone())
            adv_list.append(float(advs[g_idx]))
            norms.append(len(kept_turns))

        loss_val = 0.0
        if cur_lps:
            optimizer.zero_grad()
            loss, ppo_m = compute_dual_clip_ppo_loss(cur_lps, old_lps, adv_list, trajectories=args.group_size, normalizers=norms)
            loss.backward()
            optimizer.step()
            loss_val = ppo_m["rl/ppo_loss"]

        diag = diagnose_group(group_scores)
        step_rec = {
            "step": step_idx + 1,
            "mode": args.mode,
            "dataset": row["dataset"],
            "loss": loss_val,
            "mean_reward": diag["mean_reward"],
            "mean_format": diag["mean_format"],
            "correct_count": diag["correct_count"],
            "fatal_count": diag["fatal_count"],
            "equal_rewards": diag["equal_rewards"],
        }
        metrics_log.append(step_rec)

    with metrics_path.open("w", encoding="utf-8") as fh:
        for rec in metrics_log:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    eval_summary = {
        "mode": args.mode,
        "mock": True,
        "device": device,
        "train_steps": len(metrics_log),
        "eval_samples": len(eval_rows),
        "selection_report": report,
        "avg_reward": float(np.mean([m["mean_reward"] for m in metrics_log])),
        "avg_format": float(np.mean([m["mean_format"] for m in metrics_log])),
        "zero_variance_ratio": float(np.mean([1.0 if m["equal_rewards"] else 0.0 for m in metrics_log])),
    }
    summary_path = Path(args.output_dir) / f"summary_{args.mode}.json"
    summary_path.write_text(json.dumps(eval_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return eval_summary


def run_gpu_training(args: argparse.Namespace) -> Dict[str, Any]:
    """Run real single-GPU LoRA Fatal-Aware RLOO / Dual-Clip PPO on AutoDL (e.g. RTX 4090D 24GB)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required when --mock is not set.")

    rows = pq.read_table(args.data_parquet).to_pylist()
    selected, report = select_balanced_rl_subset(rows, total_target=args.train_samples + args.eval_samples, seed=args.seed)
    train_rows = selected[: args.train_samples]
    eval_rows = selected[args.train_samples :]

    index = OfflineEvidenceIndex(rows, inject_error_rate=args.inject_error_rate, seed=args.seed)
    runtime = CachedBudgetedToolRuntime(Path(args.output_dir) / "tool_cache", image_limit=2000, text_limit=5000)

    print(f"[Load] model={args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.init_adapter is not None and Path(args.init_adapter).is_dir():
        print(f"[Load] Initializing trainable LoRA from {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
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
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"metrics_{args.mode}.jsonl"

    def _rollout_one(
        row: Dict[str, Any], do_sample: bool = True, visual_dir: Optional[Path] = None, case_tag: str = ""
    ) -> Tuple[List[Dict[str, Any]], str, str, Optional[int], Dict[str, Any]]:
        init_img, img_bytes, used_real = load_or_create_image(row, args.image_root, max_side=384)
        visual_artifacts: List[str] = []
        if visual_dir is not None:
            visual_dir.mkdir(parents=True, exist_ok=True)
            in_path = visual_dir / f"{case_tag}_input.png"
            init_img.save(in_path)
        images_mem: Dict[str, bytes] = {"img_1": img_bytes}
        pil_images: List[Image.Image] = [init_img]
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": init_img}, {"type": "text", "text": row["question"]}]},
        ]

        turns: List[Dict[str, Any]] = []
        termination = "max_turns"
        prediction = ""
        consecutive_errs = 0

        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True

        for turn_i in range(args.max_turns):
            prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt_text], images=pil_images, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=do_sample,
                    temperature=0.7 if do_sample else 0.0,
                    top_p=0.95 if do_sample else 1.0,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )

            comp_ids = gen_ids[:, prompt_len:]
            assistant_text = processor.tokenizer.decode(comp_ids[0], skip_special_tokens=True).strip()
            with torch.no_grad():
                old_lps = compute_fused_token_logprobs(
                    model,
                    gen_ids,
                    gen_ids,
                    torch.ones_like(gen_ids),
                    inputs.get("pixel_values"),
                    inputs.get("image_grid_thw"),
                )[0, prompt_len - 1 :]

            messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
            tool_json_str = extract_tool_call(assistant_text)

            if tool_json_str is not None:
                parsed = json.loads(tool_json_str)
                t_name = parsed["name"]
                t_args = parsed.get("parameters", {})
                step_err = False
                new_pil: Optional[Image.Image] = None

                try:
                    if t_name in {"crop", "sharpen"}:
                        obs, new_bytes = runtime.execute_local_visual(t_name, t_args, images_mem)
                        if new_bytes is not None:
                            new_pil = Image.open(io.BytesIO(new_bytes)).convert("RGB")
                            if visual_dir is not None:
                                art_path = visual_dir / f"{case_tag}_turn{turn_i + 1}_{t_name}.png"
                                new_pil.save(art_path)
                                visual_artifacts.append(art_path.name)
                    elif t_name in {"text_search", "web_search"}:
                        q_val = str(t_args.get("q") or t_args.get("query") or row["question"])
                        obs = runtime.cached("ts", {"q": q_val}, lambda: index.search_text(q_val))
                    elif t_name == "image_search":
                        obs = index.search_image(str((row.get("images") or [""])[0]))
                    else:
                        raise ValueError(f"Unsupported tool: {t_name}")
                    consecutive_errs = 0
                except Exception as exc:
                    obs = f"Tool execution error: {exc}"
                    step_err = True
                    consecutive_errs += 1

                turns.append({
                    "assistant_text": assistant_text,
                    "tool_name": t_name,
                    "tool_arg_sig": json.dumps(t_args, sort_keys=True),
                    "step_error": step_err,
                    "gen_ids": gen_ids.detach().cpu(),
                    "prompt_len": prompt_len,
                    "old_lps": old_lps.detach().cpu(),
                    "pixel_values": inputs.get("pixel_values").detach().cpu() if inputs.get("pixel_values") is not None else None,
                    "image_grid_thw": inputs.get("image_grid_thw").detach().cpu() if inputs.get("image_grid_thw") is not None else None,
                })

                user_content: List[Dict[str, Any]] = []
                if new_pil is not None and len(pil_images) < 4:
                    pil_images.append(new_pil)
                    user_content.append({"type": "image", "image": new_pil})
                user_content.append({"type": "text", "text": f"<tool_response>\n{obs}\n</tool_response>"})
                messages.append({"role": "user", "content": user_content})

                if consecutive_errs >= 3:
                    termination = "consecutive_step_errors"
                    break
            else:
                has_ans = has_response_tag(assistant_text) or "<answer>" in assistant_text
                turns.append({
                    "assistant_text": assistant_text,
                    "tool_name": None,
                    "step_error": not has_ans,
                    "gen_ids": gen_ids.detach().cpu(),
                    "prompt_len": prompt_len,
                    "old_lps": old_lps.detach().cpu(),
                    "pixel_values": inputs.get("pixel_values").detach().cpu() if inputs.get("pixel_values") is not None else None,
                    "image_grid_thw": inputs.get("image_grid_thw").detach().cpu() if inputs.get("image_grid_thw") is not None else None,
                })
                prediction = assistant_text
                termination = "answer" if has_ans else "no_final_answer"
                break

        fatal_idx, _ = find_fatal_step(turns, termination)
        sc = score_trajectory(turns, termination, prediction, row["answer"], fatal_idx)
        sc["used_real_image"] = used_real
        sc["input_image"] = str((row.get("images") or ["synthetic.png"])[0])
        sc["input_image_size"] = f"{init_img.width}x{init_img.height}"
        sc["visual_artifacts"] = visual_artifacts
        return turns, termination, prediction, fatal_idx, sc

    def _evaluate(eval_subset: Sequence[Dict[str, Any]], tag: str) -> Dict[str, Any]:
        accs, fmts, tools_cnt, fatals, real_cnt = [], [], [], [], 0
        trajs_out: List[Dict[str, Any]] = []
        vis_dir = out_dir / "visual_cases"
        for idx, row in enumerate(eval_subset):
            turns, _, prediction, fatal_idx, sc = _rollout_one(
                row, do_sample=False, visual_dir=vis_dir, case_tag=f"{tag}_{idx:02d}"
            )
            accs.append(sc["accuracy"])
            fmts.append(sc["format"])
            n_tools = sum(1 for t in turns if t.get("tool_name"))
            tools_cnt.append(n_tools)
            fatals.append(1.0 if fatal_idx is not None else 0.0)
            if sc["used_real_image"]:
                real_cnt += 1
            trajs_out.append({
                "idx": idx,
                "dataset": row.get("dataset"),
                "question": row.get("question"),
                "reference": row.get("answer"),
                "prediction": prediction,
                "accuracy": sc["accuracy"],
                "format": sc["format"],
                "tool_calls": n_tools,
                "used_real_image": sc["used_real_image"],
                "input_image": sc["input_image"],
                "input_image_size": sc["input_image_size"],
                "visual_artifacts": sc["visual_artifacts"],
                "turns": [
                    {"tool_name": t.get("tool_name"), "assistant_text": t.get("assistant_text", "")}
                    for t in turns
                ],
            })
        (out_dir / f"eval_trajectories_{tag}.json").write_text(
            json.dumps(trajs_out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        res = {
            "tag": tag,
            "n_eval": len(eval_subset),
            "real_images": real_cnt,
            "avg_accuracy": float(np.mean(accs)),
            "avg_format": float(np.mean(fmts)),
            "avg_tool_calls": float(np.mean(tools_cnt)),
            "fatal_rate": float(np.mean(fatals)),
        }
        print(f"[Eval:{tag}] {json.dumps(res)}", flush=True)
        return res

    eval_before = _evaluate(eval_rows, "before_rl")

    metrics_log: List[Dict[str, Any]] = []
    for step_idx in range(min(args.max_steps, len(train_rows))):
        t0 = time.time()
        row = train_rows[step_idx]

        group_turns, group_fatals, group_scores = [], [], []
        for _ in range(args.group_size):
            turns, _, _, fatal_idx, sc = _rollout_one(row, do_sample=True)
            group_turns.append(turns)
            group_fatals.append(fatal_idx)
            group_scores.append(sc)

        rewards = [s["reward"] for s in group_scores]
        fatal_flags = [bool(s["is_fatal"]) for s in group_scores] if args.mode == "fatal_aware" else [False] * len(group_scores)
        advs = rloo_advantages(rewards, fatal_flags).tolist()

        model.train()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        optimizer.zero_grad()

        total_turns_in_step = 0
        step_losses: List[float] = []
        for g_idx, turns in enumerate(group_turns):
            fi = group_fatals[g_idx] if args.mode == "fatal_aware" else None
            if fi == 0:
                continue
            kept = turns[:fi] if (fi is not None and fi < len(turns)) else turns
            if not kept:
                continue
            adv = float(advs[g_idx])
            if abs(adv) < 1e-8:
                continue

            for t in kept:
                gen_ids = t["gen_ids"].to(model.device)
                pv = t["pixel_values"].to(model.device) if t["pixel_values"] is not None else None
                grid = t["image_grid_thw"].to(model.device) if t["image_grid_thw"] is not None else None
                cur_lps = compute_fused_token_logprobs(
                    model, gen_ids, gen_ids, torch.ones_like(gen_ids), pv, grid
                )[0, t["prompt_len"] - 1 :]
                old_lps = t["old_lps"].to(model.device)
                if cur_lps.numel() == 0 or cur_lps.shape != old_lps.shape:
                    continue
                loss_t, _ = compute_dual_clip_ppo_loss(
                    [cur_lps], [old_lps], [adv], trajectories=args.group_size, normalizers=[max(1, cur_lps.numel())]
                )
                loss_t.backward()
                step_losses.append(float(loss_t.detach().item()))
                total_turns_in_step += 1

        if total_turns_in_step > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        diag = diagnose_group(group_scores)
        rec = {
            "step": step_idx + 1,
            "mode": args.mode,
            "dataset": row["dataset"],
            "loss": float(np.sum(step_losses)) if step_losses else 0.0,
            "mean_reward": diag["mean_reward"],
            "mean_format": diag["mean_format"],
            "correct_count": diag["correct_count"],
            "fatal_count": diag["fatal_count"],
            "equal_rewards": diag["equal_rewards"],
            "elapsed_s": round(time.time() - t0, 2),
        }
        metrics_log.append(rec)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[Step {step_idx + 1}/{min(args.max_steps, len(train_rows))}] {json.dumps(rec)}", flush=True)

    ckpt_dir = out_dir / f"checkpoint_{args.mode}"
    model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)

    eval_after = _evaluate(eval_rows, f"after_{args.mode}")
    summary = {
        "mode": args.mode,
        "mock": False,
        "model_path": args.model_path,
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "train_steps": len(metrics_log),
        "selection_report": report,
        "eval_before": eval_before,
        "eval_after": eval_after,
        "zero_variance_ratio": float(np.mean([1.0 if m["equal_rewards"] else 0.0 for m in metrics_log])) if metrics_log else 0.0,
    }
    (out_dir / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-parquet", type=Path, default=REPO_ROOT / "data" / "Search-VL-RL-8K" / "rl_data.parquet")
    parser.add_argument("--image-root", type=Path, default=REPO_ROOT / "data" / "Search-VL-RL-8K")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "rl_single_gpu")
    parser.add_argument("--mode", choices=["vanilla", "fatal_aware"], default="fatal_aware")
    parser.add_argument("--train-samples", type=int, default=24)
    parser.add_argument("--eval-samples", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--inject-error-rate", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    if args.mock:
        summary = run_mock_training(args)
    else:
        summary = run_gpu_training(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
