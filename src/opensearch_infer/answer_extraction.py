"""Unified final-answer extraction adapted from PyTRIO-OpenSearch-VL & eval_with_gpt4o.py."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional


def extract_boxed_content(text: str) -> Optional[str]:
    """Extract content inside balanced `\\boxed{...}` with basic LaTeX cleanup."""
    idx = text.find("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    content = text[start : i - 1].strip()
    content = re.sub(r"\\text\{([^}]*)\}", r"\1", content)
    return content.replace("\\#", "#").replace("\\%", "%")


def extract_final_answer(text: str) -> str:
    """Extract final answer by priority: `\\boxed{}` -> `<answer>` -> `<response>` -> post-`</think>`."""
    if not text:
        return ""
    boxed = extract_boxed_content(text)
    if boxed:
        return boxed
    answer_tag = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer_tag:
        return answer_tag.group(1).strip()
    response_tag = re.search(r"<response>(.*?)</response>", text, re.DOTALL)
    if response_tag:
        return response_tag.group(1).strip()
    parts = text.split("</think>")
    if len(parts) > 1:
        last_part = re.sub(r"<tool_call>.*?</tool_call>", "", parts[-1].strip(), flags=re.DOTALL).strip()
        if last_part:
            return last_part[:2000]
    return text[-2000:] if len(text) > 2000 else text


def evaluation_response(record: Dict[str, Any]) -> str:
    """Extract final answer across a multi-turn `trace` record or flat `answer` record."""
    text = (
        "\n\n".join(turn["assistant"] for turn in record["trace"])
        if "trace" in record
        else record.get("answer", "")
    )
    return extract_final_answer(text)
