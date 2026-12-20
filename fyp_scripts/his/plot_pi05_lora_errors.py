#!/usr/bin/env python3
"""Plot per-chunk action errors for the checkpoints in an evaluation log."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    repo_dir = Path(__file__).resolve().parents[1]
    logs = sorted((repo_dir / "outputs/eval").glob("lora_checkpoints_*.log"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, default=logs[-1] if logs else None)
    parser.add_argument("--vmax", type=float, help="色标上限；用于与其他实验统一颜色范围")
    args = parser.parse_args()
    if args.log is None:
        parser.error("没有找到 checkpoint 评估日志，请指定日志路径")

    results = []
    checkpoint = None
    for line in args.log.read_text().splitlines():
        if line.startswith("正在测试："):
            if checkpoint is not None:
                raise ValueError(f"上一个 checkpoint 没有完成：{checkpoint}")
            adapter_dir = Path(line.removeprefix("正在测试："))
            checkpoint = adapter_dir.parent.name
            rank = json.loads((adapter_dir / "adapter_config.json").read_text())["r"]
        elif line.startswith("Evaluation complete. Results: "):
            if checkpoint is None:
                raise ValueError("结果目录没有对应的 checkpoint")
            result_dir = Path(line.removeprefix("Evaluation complete. Results: "))
            files = sorted(result_dir.glob("cuda_*/action_comparison.jsonl"))
            if not files:
                raise ValueError(f"没有找到动作记录：{result_dir}")
            rows = [json.loads(line) for path in files for line in path.read_text().splitlines()]
            results.append((checkpoint, rank, rows))
            checkpoint = None
    if checkpoint is not None or not results:
        raise ValueError("日志中没有完整的 checkpoint 评估结果")

    reference = None
    max_error = 0.0
    for step, rank, rows in results:
        actions = {(r["task"], r["episode"], r["chunk_id"]): r["full_actions"] for r in rows}
        if len(actions) != len(rows):
            raise ValueError(f"checkpoint {step} 存在重复动作段")
        if reference is None:
            reference = actions
        elif actions != reference:
            print(f"注意：checkpoint {step} 的完整路径动作与首个 checkpoint 不完全一致")
        max_error = max(max_error, max(r["mse"] for r in rows))

    if args.vmax is not None:
        if not np.isfinite(args.vmax) or args.vmax < max_error:
            raise ValueError(f"色标上限必须不小于最大误差 {max_error}")
        max_error = args.vmax

    output_dir = args.log.parent / f"{args.log.stem}_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    cmap = plt.colormaps["YlOrRd"].copy()
    cmap.set_bad("#eeeeee")

    for step, rank, rows in results:
        tasks = {row["task"] for row in rows}
        if len(tasks) != 1:
            raise ValueError(f"checkpoint {step} 包含多个任务，无法画在同一张图中")
        episodes = sorted({row["episode"] for row in rows})
        chunks = max(row["chunk_id"] for row in rows) + 1
        errors = np.full((chunks, len(episodes)), np.nan)
        for row in rows:
            errors[row["chunk_id"], episodes.index(row["episode"])] = row["mse"]

        fig, ax = plt.subplots(figsize=(6.5, max(5, chunks * 0.42)))
        heatmap = ax.imshow(errors, cmap=cmap, vmin=0, vmax=max_error or 1, aspect="auto")
        ax.set_title(f"LoRA r={rank}，{int(step)} 步：动作误差")
        ax.set_xlabel("回合")
        ax.set_ylabel("动作段")
        ax.set_xticks(range(len(episodes)), [str(episode + 1) for episode in episodes])
        ax.set_yticks(range(chunks), [str(chunk + 1) for chunk in range(chunks)])
        for chunk in range(chunks):
            for column in range(len(episodes)):
                value = errors[chunk, column]
                if np.isfinite(value):
                    color = "white" if value > max_error * 0.6 else "black"
                    ax.text(column, chunk, f"{value:.3f}", ha="center", va="center", color=color, fontsize=8)
        fig.colorbar(heatmap, ax=ax, label="归一化动作 MSE", pad=0.03)
        fig.tight_layout()
        output = output_dir / f"lora_{step}.png"
        fig.savefig(output, dpi=180)
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    main()
