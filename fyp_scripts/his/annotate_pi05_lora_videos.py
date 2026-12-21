#!/usr/bin/env python3
"""Add action chunk numbers to the first episode video for each checkpoint."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lerobot.utils.io_utils import write_video


def annotate_video(video_path, rows, output_path):
    rows = sorted(rows, key=lambda row: row["chunk_id"])
    if [row["chunk_id"] for row in rows] != list(range(len(rows))):
        raise ValueError(f"动作段编号不连续：{video_path}")

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise ValueError(f"无法打开视频：{video_path}")
    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    expected_steps = sum(row["executed_steps"] for row in rows)
    if frame_count != expected_steps:
        raise ValueError(f"视频帧数与执行步数不一致：{video_path}")
    fps = video.get(cv2.CAP_PROP_FPS)
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 20)
    chunk = 0
    previous_steps = 0
    frames = []
    try:
        for frame_index in range(frame_count):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"视频读取失败，第 {frame_index} 帧：{video_path}")
            if frame_index == 0:
                text = "初始观测"
            else:
                while frame_index > previous_steps + rows[chunk]["executed_steps"]:
                    previous_steps += rows[chunk]["executed_steps"]
                    chunk += 1
                row = rows[chunk]
                within_chunk = frame_index - previous_steps
                text = (f"动作段 {chunk + 1}/{len(rows)}  步数 {within_chunk}/{row['executed_steps']}\n"
                        f"动作 MSE {row['mse']:.3f}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, size[0], 62), fill=(0, 0, 0))
            draw.multiline_text((8, 4), text, font=font, fill="white", spacing=2)
            frames.append(np.asarray(image))
    finally:
        video.release()
    temporary_path = output_path.with_suffix(".tmp.mp4")
    write_video(temporary_path, frames, fps=int(fps))
    temporary_path.replace(output_path)


def main():
    repo_dir = Path(__file__).resolve().parents[2]
    logs = sorted((repo_dir / "outputs/eval").glob("lora_checkpoints_*.log"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, default=logs[-1] if logs else None)
    args = parser.parse_args()
    if args.log is None:
        parser.error("没有找到 checkpoint 评估日志，请指定日志路径")

    output_dir = args.log.parent / f"{args.log.stem}_plots" / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = None
    for line in args.log.read_text().splitlines():
        if line.startswith("正在测试："):
            adapter, denoise_steps = line.removeprefix("正在测试：").rsplit("，去噪步数：", 1)
            checkpoint = Path(adapter).parent.name
            denoise_steps = int(denoise_steps)
        elif line.startswith("Evaluation complete. Results: "):
            if checkpoint is None:
                raise ValueError("结果目录没有对应的 checkpoint")
            result_dir = Path(line.removeprefix("Evaluation complete. Results: "))
            videos = list(result_dir.glob("cuda_*/videos/libero_object_9/eval_episode_0.mp4"))
            if len(videos) != 1:
                raise ValueError(f"需要一条回合 1 的视频：{result_dir}")
            video = videos[0]
            records = video.parents[2] / "action_comparison.jsonl"
            rows = [json.loads(line) for line in records.read_text().splitlines()]
            rows = [row for row in rows if row["task"] == "libero_object/9" and row["episode"] == 0]
            if not rows or any(row["shallow_inference_steps"] != denoise_steps for row in rows):
                raise ValueError(f"动作记录缺失或去噪步数不一致：{records}")
            output = output_dir / f"lora_{checkpoint}_denoise_{denoise_steps}_chunks.mp4"
            annotate_video(video, rows, output)
            print(output)
            checkpoint = None
    if checkpoint is not None:
        raise ValueError(f"checkpoint 评估未完成：{checkpoint}")


if __name__ == "__main__":
    main()
