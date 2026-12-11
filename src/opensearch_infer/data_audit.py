"""Stratified dataset selection, leakage guard & RL group diagnostics.

Adapted from YYHDBL/PyTRIO-OpenSearch-VL (`select_balanced_sft.py` & `rl_diagnostic.py`)
to eliminate train/eval question+image leakage, balance across benchmarks, and detect
zero-variance rollout groups during RL.
"""

from __future__ import annotations

import hashlib
import random
import re
import statistics
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_question(text: str) -> str:
    """Normalize question text for deduplication and train/eval leakage filtering."""
    cleaned = text.replace("<image>", " ").strip().lower()
    return _WHITESPACE_RE.sub(" ", cleaned)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def select_balanced_rl_subset(
    rows: Sequence[Dict[str, Any]],
    total_target: int,
    seed: int = 42,
    blocked_questions: Optional[Set[str]] = None,
    blocked_image_refs: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select a leakage-free, domain-balanced subset from `Search-VL-RL-8K` rows."""
    blocked_q = {normalize_question(q) for q in (blocked_questions or set())}
    blocked_img = set(blocked_image_refs or set())

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_q: Set[str] = set()
    rejected: Counter = Counter()

    for idx, row in enumerate(rows):
        q_norm = normalize_question(str(row.get("question", "")))
        if not q_norm or q_norm in blocked_q:
            rejected["blocked_or_empty_question"] += 1
            continue
        if q_norm in seen_q:
            rejected["duplicate_question"] += 1
            continue
        img_refs = set(str(x) for x in (row.get("images") or []))
        if img_refs & blocked_img:
            rejected["blocked_image_ref"] += 1
            continue
        seen_q.add(q_norm)
        ds = str(row.get("dataset", "unknown"))
        buckets[ds].append({**row, "source_row": idx})

    rng = random.Random(seed)
    for ds_rows in buckets.values():
        rng.shuffle(ds_rows)

    selected: List[Dict[str, Any]] = []
    ds_names = sorted(buckets.keys())
    cursors = {ds: 0 for ds in ds_names}

    # Round-robin stratified selection across datasets until total_target is met.
    while len(selected) < total_target:
        progressed = False
        for ds in ds_names:
            if len(selected) >= total_target:
                break
            pos = cursors[ds]
            if pos < len(buckets[ds]):
                selected.append(buckets[ds][pos])
                cursors[ds] = pos + 1
                progressed = True
        if not progressed:
            break

    report = {
        "total_input": len(rows),
        "selected_count": len(selected),
        "per_dataset": dict(Counter(r.get("dataset", "unknown") for r in selected)),
        "rejected": dict(rejected),
    }
    return selected, report


def diagnose_group(scores: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """Summarize a rollout group (e.g. G=4) to flag zero-variance collapse & fatal rate."""
    rewards = [float(s["reward"]) for s in scores]
    accs = [float(s.get("accuracy", 0.0)) for s in scores]
    fmts = [float(s.get("format", 0.0)) for s in scores]
    fatals = [bool(s.get("is_fatal", False)) for s in scores]
    return {
        "group_size": len(scores),
        "correct_count": int(sum(1 for a in accs if a >= 1.0)),
        "fatal_count": int(sum(fatals)),
        "equal_rewards": len(rewards) > 1 and len(set(round(r, 8) for r in rewards)) == 1,
        "mean_reward": statistics.mean(rewards) if rewards else 0.0,
        "mean_format": statistics.mean(fmts) if fmts else 0.0,
        "rewards": rewards,
    }
