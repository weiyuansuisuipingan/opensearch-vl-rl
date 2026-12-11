"""Standalone Fatal-Aware step detection & token-level masking for multi-turn RL.

Implements the core Fatal-Aware GRPO/RLOO mechanism from OpenSearch-VL
(`arXiv:2605.05185`):
- Detects consecutive tool-error cascades (`K = 3` consecutive errors).
- Truncates/masks assistant tokens from `fatal_step_index` onward while
  preserving valid pre-fatal visual grounding and reasoning prefixes.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

CONSECUTIVE_ERROR_THRESHOLD = 3

VALID_FORMAT_RE = re.compile(
    r"^<think>.*?</think>\s*(<tool_call>.*?</tool_call>|<response>.*?</response>|<answer>.*?</answer>)\s*$",
    re.DOTALL,
)

ERROR_MARKERS = (
    "[Json Parse Error]",
    "[Python Interpreter Error]",
    "Python execution error:",
    "Tool execution error:",
    "Error executing",
    "Error: Image reference",
)


def has_tool_error_observation(observation: Any) -> bool:
    if not isinstance(observation, str):
        return False
    return any(marker in observation for marker in ERROR_MARKERS)


def is_valid_format(content: str) -> bool:
    if not isinstance(content, str) or not content:
        return False
    return VALID_FORMAT_RE.match(content) is not None


def format_reward_for_step(step: Dict[str, Any]) -> float:
    if step.get("step_error") or has_tool_error_observation(step.get("observation", "")):
        return 0.0
    content = step.get("assistant_text", step.get("model_response", ""))
    return 1.0 if is_valid_format(content) else 0.0


def find_fatal_step_index(
    steps: Sequence[Dict[str, Any]],
    termination: str,
    threshold: int = CONSECUTIVE_ERROR_THRESHOLD,
) -> Tuple[Optional[int], str]:
    """Detect the first fatal step index from a consecutive-error cascade."""
    if not steps:
        return 0, "no_steps"

    consecutive = 0
    for idx, step in enumerate(steps):
        if step.get("step_error") or has_tool_error_observation(step.get("observation", "")):
            consecutive += 1
        else:
            consecutive = 0
        if consecutive >= threshold:
            return idx - threshold + 1, "consecutive_errors"

    if termination == "answer":
        return None, ""
    return len(steps), termination or "no_final_answer"


def apply_fatal_step_mask(response_mask: torch.Tensor, fatal_step_index: int) -> torch.Tensor:
    """Zero out assistant tokens for steps >= `fatal_step_index` in a cumulative mask."""
    mask = response_mask.clone()
    step = 0
    prev_val = 0
    for t in range(len(mask)):
        val = int(mask[t].item())
        if val == 1 and prev_val == 0 and step >= fatal_step_index:
            mask[t:] = 0
            return mask
        if val == 0 and prev_val == 1:
            step += 1
        prev_val = val
    return mask
