"""Unit and integration tests for OpenSearch-VL-RL."""

import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for p in (SRC_ROOT, SCRIPTS_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from opensearch_infer.answer_extraction import evaluation_response, extract_final_answer  # noqa: E402
from opensearch_infer.data_audit import diagnose_group, select_balanced_rl_subset  # noqa: E402
from opensearch_infer.fatal_aware import (  # noqa: E402
    apply_fatal_step_mask,
    find_fatal_step_index,
    format_reward_for_step,
)
from opensearch_infer.image_engines import ImageToolEngine  # noqa: E402
from opensearch_infer.rl_loss import (  # noqa: E402
    compute_dual_clip_ppo_loss,
    rloo_advantages,
    split_trajectory_turns,
)
from opensearch_infer.tool_runtime import (  # noqa: E402
    BudgetExhausted,
    CachedBudgetedToolRuntime,
    PendingRequestGuard,
    ToolRuntimeError,
    validate_public_url,
)
from opensearch_infer.tools import extract_tool_call, has_response_tag  # noqa: E402


def test_visual_tool_and_parser():
    img = Image.new("RGB", (640, 480), color=(235, 240, 245))
    call_txt = (
        "<think>Crop sign.</think>\n"
        '<tool_call>{"name": "crop", "arguments": {"image": "img_1", "x": 40, "y": 60, "width": 220, "height": 120}}</tool_call>'
    )
    parsed = json.loads(extract_tool_call(call_txt))
    assert parsed["name"] == "crop"

    cropped = ImageToolEngine().load_image(img).crop(40, 60, 220, 120)
    assert cropped.size == (220, 120)
    assert has_response_tag("<think>done</think><response>1982</response>")


def test_fatal_step_detection_and_token_mask():
    # Single transient error followed by recovery resets consecutive counter
    recovered = [
        {"assistant_text": '<think>s0</think><tool_call>{"name":"crop"}</tool_call>', "step_error": True},
        {"assistant_text": '<think>s1</think><tool_call>{"name":"crop"}</tool_call>', "step_error": False},
        {"assistant_text": "<think>s2</think><response>42</response>", "step_error": False},
    ]
    assert find_fatal_step_index(recovered, "answer")[0] is None

    # K=3 consecutive errors triggers fatal at first error in cascade
    cascaded = [
        {"assistant_text": '<think>s0</think><tool_call>{"name":"crop"}</tool_call>', "step_error": False},
        {"assistant_text": '<think>s1</think><tool_call>{"name":"text_search"}</tool_call>', "step_error": True},
        {"assistant_text": '<think>s2</think><tool_call>{"name":"text_search"}</tool_call>', "step_error": True},
        {"assistant_text": '<think>s3</think><tool_call>{"name":"web_search"}</tool_call>', "step_error": True},
    ]
    fatal_idx, reason = find_fatal_step_index(cascaded, "consecutive_step_errors")
    assert fatal_idx == 1 and reason == "consecutive_errors"
    assert format_reward_for_step(cascaded[0]) == 1.0

    raw_mask = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1], dtype=torch.float32)
    masked = apply_fatal_step_mask(raw_mask, fatal_step_index=2)
    assert masked.tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def test_rloo_advantages_and_fatal_clamp():
    adv_clean = rloo_advantages([1.0, 0.2, 0.0, 0.0], [False, False, False, False])
    assert adv_clean.sum() == pytest.approx(0.0, abs=1e-8)
    assert adv_clean[1] < 0.0

    adv_fatal = rloo_advantages([1.0, 0.2, 0.0, 0.0], [False, True, False, False])
    assert adv_fatal[1] == 0.0
    assert adv_fatal[0] > 0.0


def test_split_trajectory_turns_prefix_and_truncation():
    steps = [
        {"prompt_units": [1, 2], "tokens": [10, 11], "old_logprobs": [-0.3, -0.4]},
        {"prompt_units": [1, 2, 10, 11, 99], "tokens": [20, 21], "old_logprobs": [-0.2, -0.5]},
        {"prompt_units": [1, 2, 10, 11, 99, 20, 21, 98], "tokens": [30], "old_logprobs": [-0.6]},
    ]
    datums = split_trajectory_turns(steps, advantage=0.5, fatal_start=2)
    assert len(datums) == 2
    assert [d.step_index for d in datums] == [0, 1]


def test_dual_clip_ppo_loss():
    cur = [torch.tensor([2.0, 2.0], requires_grad=True)]
    old = [torch.tensor([0.0, 0.0])]
    loss, metrics = compute_dual_clip_ppo_loss(cur, old, advantages=[-1.0], trajectories=1, normalizers=[2])
    assert loss.item() == pytest.approx(3.0, rel=1e-5)
    assert metrics["rl/trajectory_denominator"] == 1.0


def test_cached_budgeted_tool_runtime(tmp_path: Path):
    rt = CachedBudgetedToolRuntime(tmp_path, image_limit=1, text_limit=1)
    validate_public_url("https://example.com/page")
    with pytest.raises(ValueError):
        validate_public_url("http://127.0.0.1/admin")

    calls = {"n": 0}

    def prod():
        rt.charge("text_search")
        calls["n"] += 1
        return {"ok": True}

    assert rt.cached("ts", {"q": "hello"}, prod) == {"ok": True}
    assert rt.cached("ts", {"q": "hello"}, prod) == {"ok": True}
    assert calls["n"] == 1 and rt.stats["cache_hit"] == 1
    with pytest.raises(BudgetExhausted):
        rt.cached("ts", {"q": "second"}, prod)

    guard = PendingRequestGuard(tmp_path / "req.pending.json")
    guard.acquire({"turn": 0})
    with pytest.raises(ToolRuntimeError):
        guard.acquire({"turn": 0})
    guard.release()

    img = Image.new("RGB", (64, 64), color=(120, 140, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    imgs = {"img_1": buf.getvalue()}
    msg_c, _ = rt.execute_local_visual("crop", {"image": "img_1", "x": 4, "y": 4, "width": 32, "height": 32}, imgs)
    msg_s, _ = rt.execute_local_visual("sharpen", {"image": "img_2", "amount": 1.2}, imgs)
    assert "img_2" in msg_c and "img_3" in msg_s


def test_balanced_selection_and_group_diagnostic():
    rows = [
        {"question": f"Q{i}", "answer": f"A{i}", "images": [f"images/{i}.png"], "dataset": ds}
        for i, ds in enumerate(["WebQA", "wiki_en", "wiki_zh", "palace"] * 4)
    ]
    rows.append({"question": "Q0", "answer": "dup", "images": ["images/0.png"], "dataset": "demo_1k"})
    subset, report = select_balanced_rl_subset(rows, total_target=8, seed=42, blocked_questions={"Q1"})
    assert len(subset) == 8
    assert report["rejected"]["duplicate_question"] == 1
    assert report["rejected"]["blocked_or_empty_question"] == 1

    diag = diagnose_group([
        {"reward": 0.98, "accuracy": 1.0, "format": 1.0, "is_fatal": False},
        {"reward": 0.13, "accuracy": 0.0, "format": 1.0, "is_fatal": True},
        {"reward": 0.0, "accuracy": 0.0, "format": 0.0, "is_fatal": False},
        {"reward": 0.04, "accuracy": 0.0, "format": 0.67, "is_fatal": False},
    ])
    assert diag["fatal_count"] == 1 and diag["correct_count"] == 1


def test_answer_extraction_and_mock_pipeline(tmp_path: Path):
    assert extract_final_answer("<think>x</think><response>Answer is \\boxed{\\text{1982}\\%}</response>") == "1982%"
    assert evaluation_response({"trace": [{"assistant": "<think>a</think><answer>Paris</answer>"}]}) == "Paris"

    # End-to-end mock run on a temp parquet
    pq_path = tmp_path / "rl_data.parquet"
    table = pa.table({
        "question": [f"What is item {i}?" for i in range(8)],
        "answer": [f"The item is **Entity{i}**." for i in range(8)],
        "images": [[f"images/{i}.png"] for i in range(8)],
        "dataset": ["WebQA", "wiki_en", "wiki_zh", "palace"] * 2,
    })
    pq.write_table(table, pq_path)

    import argparse
    import train_rl_single_gpu
    import train_sft_single_gpu

    sft_res = train_sft_single_gpu.run_mock_sft(
        argparse.Namespace(output_dir=tmp_path / "out", max_steps=3)
    )
    assert sft_res["final_loss"] < sft_res["initial_loss"]

    rl_res = train_rl_single_gpu.run_mock_training(
        argparse.Namespace(
            data_parquet=pq_path,
            image_root=None,
            output_dir=tmp_path / "out",
            mode="fatal_aware",
            train_samples=4,
            eval_samples=4,
            max_steps=2,
            group_size=4,
            lr=1e-5,
            seed=42,
        )
    )
    assert rl_res["train_steps"] == 2
