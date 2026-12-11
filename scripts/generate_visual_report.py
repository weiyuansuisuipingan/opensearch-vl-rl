"""Generate a 3-stage comparison & multimodal visual case-study report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def build_report(out_dir: Path) -> str:
    sft_path = out_dir / "summary_sft.json"
    van_path = out_dir / "summary_vanilla.json"
    fat_path = out_dir / "summary_fatal_aware.json"

    sft = json.loads(sft_path.read_text(encoding="utf-8")) if sft_path.exists() else {}
    van = json.loads(van_path.read_text(encoding="utf-8")) if van_path.exists() else {}
    fat = json.loads(fat_path.read_text(encoding="utf-8")) if fat_path.exists() else {}

    lines: List[str] = []
    lines.append("# OpenSearch-VL + PyTRIO 完整多模态实验报告\n")

    if sft:
        lines.append("## 1. SFT 冷启动阶段")
        lines.append(
            f"- 训练样本数：`{sft.get('trained_steps')}` 步（跳过超长/无监督 `{sft.get('skipped', 0)}`）"
        )
        lines.append(
            f"- Loss 变化：前 10 步均值 `{sft.get('avg_loss_first10')}` → 后 10 步均值 `{sft.get('avg_loss_last10')}`\n"
        )

    lines.append("## 2. 三阶段多模态验证集对比（Base vs SFT vs SFT+Vanilla RLOO vs SFT+Fatal-Aware RLOO）\n")
    lines.append("| 阶段 | 真实图片占比 | `avg_accuracy` | `avg_format` | `avg_tool_calls` | `fatal_rate` | `zero_variance_ratio` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    rows_meta = [
        ("Base (Zero-Shot)", van.get("eval_before") or fat.get("eval_before"), None),
        ("SFT Cold-Start", fat.get("eval_before") if fat.get("init_adapter") else van.get("eval_before"), None),
        ("SFT + Vanilla RLOO", van.get("eval_after"), van.get("zero_variance_ratio")),
        ("SFT + Fatal-Aware RLOO", fat.get("eval_after"), fat.get("zero_variance_ratio")),
    ]
    for label, ev, zv in rows_meta:
        if not ev:
            continue
        real_cnt = ev.get("real_images", 0)
        n_ev = max(1, ev.get("n_eval", 1))
        real_pct = f"{real_cnt}/{n_ev} ({100.0 * real_cnt / n_ev:.0f}%)"
        zv_str = f"{zv:.3f}" if zv is not None else "—"
        lines.append(
            f"| {label} | {real_pct} | {ev.get('avg_accuracy', 0.0):.4f} | "
            f"{ev.get('avg_format', 0.0):.3f} | {ev.get('avg_tool_calls', 0.0):.2f} | "
            f"{ev.get('fatal_rate', 0.0):.3f} | {zv_str} |"
        )

    # Visual case studies from after_fatal_aware
    traj_file = out_dir / "eval_trajectories_after_fatal_aware.json"
    if traj_file.exists():
        trajs = json.loads(traj_file.read_text(encoding="utf-8"))
        lines.append("\n## 3. 多模态视觉工具调用实测案例（真实图片 + `crop`/`sharpen` + 推理链）\n")
        # Prefer cases with tool calls or high accuracy
        sorted_trajs = sorted(
            trajs,
            key=lambda x: (len(x.get("visual_artifacts", [])), x.get("tool_calls", 0), x.get("accuracy", 0.0)),
            reverse=True,
        )
        for idx, case in enumerate(sorted_trajs[:4], 1):
            lines.append(f"### 案例 {idx}（数据集：`{case.get('dataset')}`｜准确率：`{case.get('accuracy'):.2f}`｜工具调用：`{case.get('tool_calls')}` 次）")
            lines.append(f"- **问题**：{case.get('question')}")
            lines.append(f"- **输入图片**：`{case.get('input_image')}`（`{case.get('input_image_size')}`，真实图片：`{case.get('used_real_image')}`）")
            if case.get("visual_artifacts"):
                lines.append(f"- **视觉工具产物**：`{', '.join(case['visual_artifacts'])}`")
            for t_i, step in enumerate(case.get("turns", []), 1):
                lines.append(f"  - Turn {t_i} (`tool={step.get('tool_name') or 'final'}`): `{step.get('assistant_text', '').replace(chr(10), ' ')[:220]}`")
            lines.append(f"- **模型最终输出**：`{case.get('prediction', '').replace(chr(10), ' ')[:180]}`")
            lines.append(f"- **参考答案**：`{case.get('reference', '').replace(chr(10), ' ')[:180]}`\n")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report_text = build_report(args.output_dir)
    out_file = args.output_dir / "results_report.md"
    out_file.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
