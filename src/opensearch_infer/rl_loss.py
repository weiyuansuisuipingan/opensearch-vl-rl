"""PyTRIO-aligned Fatal-Aware RLOO advantage & Dual-Clip PPO loss module.

Adapted from YYHDBL/PyTRIO-OpenSearch-VL (`rl_loss.py` & `rl_prepare.py`) to
match OpenSearch-VL's production RL objective (`adv_estimator=rloo`,
`clip_ratio_high=0.28`, `dual_clip=3.0`, `loss_agg_mode=seq-mean-token-sum`)
without requiring an 8-node Megatron/SGLang cluster.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def rloo_advantages(rewards: Sequence[float], fatal: Sequence[bool]) -> np.ndarray:
    """Compute RLOO leave-one-out group advantages with one-sided fatal clamping.

    For a group of size G >= 2:
        A_i = (G * r_i - sum(r)) / (G - 1)
    Trajectories flagged as `fatal` (i.e. with a recoverable prefix before a
    tool-error cascade) have negative advantages clamped to 0.0 so valid early
    reasoning is never penalized.
    """
    scores = np.asarray(rewards, dtype=np.float64)
    if scores.ndim != 1 or scores.size < 2 or len(fatal) != scores.size:
        raise ValueError("RLOO requires at least 2 rewards and matching fatal flags.")
    if not np.isfinite(scores).all():
        raise ValueError("All group rewards must be finite.")
    if any(type(flag) is not bool for flag in fatal):
        raise ValueError("All fatal flags must be strict booleans.")

    g = float(scores.size)
    advantages = (g * scores - scores.sum()) / (g - 1.0)
    return np.where(np.asarray(fatal, dtype=bool), np.maximum(advantages, 0.0), advantages)


@dataclass
class TurnDatum:
    """Single-turn training sample produced by Fatal-Aware multi-turn splitting."""

    step_index: int
    prompt_units: Tuple[Any, ...]
    tokens: Tuple[int, ...]
    old_logprobs: Tuple[float, ...]
    advantage: float


def split_trajectory_turns(
    steps: Sequence[Dict[str, Any]],
    advantage: float,
    fatal_start: Optional[int] = None,
    max_seq_len: int = 32768,
) -> List[TurnDatum]:
    """Split a multi-turn trajectory into per-turn Datums with Fatal-Aware truncation.

    Enforces strict prefix-consistency across turns (`step_k.prompt` must extend
    `step_{k-1}.prompt + step_{k-1}.tokens`) and drops turns at or after
    `fatal_start`.
    """
    if not steps:
        raise ValueError("Trajectory steps cannot be empty.")
    if fatal_start is not None and not (0 <= fatal_start <= len(steps)):
        raise ValueError(f"fatal_start={fatal_start} out of range [0, {len(steps)}].")
    if not math.isfinite(advantage):
        raise ValueError("Advantage must be finite.")

    datums: List[TurnDatum] = []
    previous_prefix: Optional[Tuple[Any, ...]] = None

    for idx, step in enumerate(steps):
        prompt_units = tuple(step["prompt_units"])
        tokens = tuple(int(t) for t in step["tokens"])
        old_logprobs = tuple(float(lp) for lp in step["old_logprobs"])

        if not tokens or len(tokens) != len(old_logprobs):
            raise ValueError(f"Step {idx}: tokens and old_logprobs must be non-empty and equal length.")
        if not np.isfinite(old_logprobs).all():
            raise ValueError(f"Step {idx}: old_logprobs must be finite.")
        if len(prompt_units) < 1 or len(prompt_units) + len(tokens) - 1 > max_seq_len:
            raise ValueError(f"Step {idx}: sequence length exceeds max_seq_len={max_seq_len}.")

        if previous_prefix is not None and prompt_units[: len(previous_prefix)] != previous_prefix:
            raise ValueError(f"Step {idx}: multi-turn context broke token prefix consistency.")

        if fatal_start is None or idx < fatal_start:
            datums.append(
                TurnDatum(
                    step_index=idx,
                    prompt_units=prompt_units,
                    tokens=tokens,
                    old_logprobs=old_logprobs,
                    advantage=float(advantage),
                )
            )
        previous_prefix = prompt_units + tokens

    return datums


def compute_dual_clip_ppo_loss(
    current_logprobs: Sequence[torch.Tensor],
    old_logprobs: Sequence[torch.Tensor],
    advantages: Sequence[float],
    trajectories: int,
    normalizers: Sequence[int],
    clip_low: float = 0.8,
    clip_high: float = 1.28,
    dual_clip: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute PyTRIO-style asymmetric Dual-Clip PPO loss with `seq-mean-token-sum`.

    Matches `clip_ratio_high=0.28`, `clip_low=0.8`, `dual_clip=3.0` (applied when
    `advantage < 0`), and normalizes each turn by `trajectories * normalizer`.
    """
    if trajectories < 1 or not current_logprobs:
        raise ValueError("Loss requires trajectories >= 1 and non-empty batch.")
    if not (len(current_logprobs) == len(old_logprobs) == len(advantages) == len(normalizers)):
        raise ValueError("Mismatched lengths across logprobs, advantages, and normalizers.")

    losses: List[torch.Tensor] = []
    ratios_mean: List[float] = []

    for cur, old, adv, norm in zip(current_logprobs, old_logprobs, advantages, normalizers):
        if norm < 1 or not math.isfinite(adv):
            raise ValueError(f"Invalid normalizer={norm} or advantage={adv}.")
        if cur.numel() == 0 or cur.shape != old.shape:
            raise ValueError("Logprob tensors must be non-empty and match shapes.")
        if not torch.isfinite(cur).all() or not torch.isfinite(old).all():
            raise ValueError("Logprob tensors contain NaN/Inf.")

        ratio = (cur - old).clamp(-20.0, 20.0).exp()
        ratios_mean.append(float(ratio.detach().mean().item()))

        clipped = ratio.clamp(clip_low, clip_high)
        objective = torch.maximum(-adv * ratio, -adv * clipped)
        if adv < 0.0:
            objective = torch.minimum(objective, torch.full_like(objective, -adv * dual_clip))

        losses.append(objective.sum() / (float(trajectories) * float(norm)))

    total_loss = torch.stack(losses).sum()
    if not torch.isfinite(total_loss):
        raise ValueError("Computed PPO loss is non-finite.")

    metrics = {
        "rl/ppo_loss": float(total_loss.detach().item()),
        "rl/trajectory_denominator": float(trajectories),
        "rl/mean_ratio": float(sum(ratios_mean) / len(ratios_mean)),
    }
    return total_loss, metrics
