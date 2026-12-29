#!/usr/bin/env python3
"""Render a recorded SUMO trajectory/control log into a compact MP4 demo."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import av
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
HDV_RED = (220, 45, 45)
ICV_GREEN = (45, 190, 85)
CONTROLLED_YELLOW = (245, 190, 35)
BACKGROUND = (18, 24, 32)
ROAD = (48, 58, 70)
TEXT = (235, 240, 245)


def _read_trajectory(path: Path) -> dict[float, list[dict[str, str]]]:
    frames: dict[float, list[dict[str, str]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                time = round(float(row["simulation_time"]), 1)
                float(row["x"])
                float(row["y"])
            except (KeyError, TypeError, ValueError):
                continue
            frames[time].append(row)
    if not frames:
        raise ValueError(f"No finite trajectory rows found in {path}.")
    return dict(frames)


def _read_control_modes(path: Path | None) -> dict[tuple[float, str], str]:
    if path is None or not path.is_file():
        return {}
    values: dict[tuple[float, str], str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                key = (round(float(row["simulation_time"]), 1), row["vehicle_id"])
            except (KeyError, TypeError, ValueError):
                continue
            values[key] = " ".join(
                str(row.get(field, ""))
                for field in ("control_mode", "transition_reason", "motion_action")
            ).upper()
    return values


def _color(row: dict[str, str], control: str) -> tuple[int, int, int]:
    if str(row.get("vehicle_type", "")).upper() == "HDV":
        return HDV_RED
    controlled = any(
        token in control for token in ("DREAMER", "TRACK_SLOT", "V39", "MODEL", "JOINT")
    )
    return CONTROLLED_YELLOW if controlled else ICV_GREEN


def render(
    trajectory_path: Path,
    output_path: Path,
    *,
    control_modes_path: Path | None = None,
    fps: int = 10,
    stride: int = 2,
    width: int = 1280,
    height: int = 720,
) -> dict[str, object]:
    if fps <= 0 or stride <= 0 or width < 320 or height < 240:
        raise ValueError("Invalid video rendering parameters.")
    frames = _read_trajectory(trajectory_path)
    controls = _read_control_modes(control_modes_path)
    rows = [row for values in frames.values() for row in values]
    xs = [float(row["x"]) for row in rows]
    ys = [float(row["y"]) for row in rows]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    margin_x = max((xmax - xmin) * 0.08, 10.0)
    margin_y = max((ymax - ymin) * 0.08, 10.0)
    xmin -= margin_x
    xmax += margin_x
    ymin -= margin_y
    ymax += margin_y

    def point(x: float, y: float) -> tuple[int, int]:
        px = int((x - xmin) / max(xmax - xmin, 1.0) * (width - 80) + 40)
        py = int((ymax - y) / max(ymax - ymin, 1.0) * (height - 100) + 55)
        return px, py

    output_path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(output_path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    ordered_times = sorted(frames)
    encoded_frames = 0
    try:
        for index in range(0, len(ordered_times), stride):
            time = ordered_times[index]
            image = Image.new("RGB", (width, height), BACKGROUND)
            draw = ImageDraw.Draw(image)
            draw.rectangle((30, 45, width - 30, height - 35), outline=ROAD, width=2)
            draw.line((width // 2, 45, width // 2, height - 35), fill=ROAD, width=1)
            draw.line((30, height // 2, width - 30, height // 2), fill=ROAD, width=1)
            draw.text(
                (42, 12), f"SUMO unsignalized junction | t={time:.1f}s", fill=TEXT
            )
            current = frames[time]
            icv_count = sum(
                row.get("vehicle_type", "").upper() == "ICV" for row in current
            )
            hdv_count = sum(
                row.get("vehicle_type", "").upper() == "HDV" for row in current
            )
            draw.text(
                (42, height - 28), f"ICV {icv_count}   HDV {hdv_count}", fill=TEXT
            )
            legend_x = width - 300
            for offset, (label, color) in enumerate(
                (
                    ("ICV native", ICV_GREEN),
                    ("ICV controlled", CONTROLLED_YELLOW),
                    ("HDV", HDV_RED),
                )
            ):
                y = 16 + offset * 18
                draw.ellipse((legend_x, y, legend_x + 10, y + 10), fill=color)
                draw.text((legend_x + 16, y - 2), label, fill=TEXT)
            for row in current:
                px, py = point(float(row["x"]), float(row["y"]))
                color = _color(row, controls.get((time, row["vehicle_id"]), ""))
                radius = 5 if row.get("vehicle_type", "").upper() == "HDV" else 6
                draw.ellipse(
                    (px - radius, py - radius, px + radius, py + radius), fill=color
                )
            video_frame = av.VideoFrame.from_image(image)
            for packet in stream.encode(video_frame):
                container.mux(packet)
            encoded_frames += 1
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return {
        "schema_version": "trajectory_mp4_visual_evidence_v1",
        "source_trajectory": str(trajectory_path.resolve()),
        "source_control_modes": str(control_modes_path.resolve())
        if control_modes_path
        else None,
        "output": str(output_path.resolve()),
        "frame_count": encoded_frames,
        "fps": fps,
        "stride": stride,
        "color_legend": {
            "icv_native_green": list(ICV_GREEN),
            "icv_controlled_yellow": list(CONTROLLED_YELLOW),
            "hdv_red": list(HDV_RED),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control-modes", type=Path)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    result = render(
        args.trajectory.resolve(),
        args.output.resolve(),
        control_modes_path=args.control_modes.resolve() if args.control_modes else None,
        fps=args.fps,
        stride=args.stride,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
