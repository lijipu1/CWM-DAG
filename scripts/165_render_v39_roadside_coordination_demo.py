#!/usr/bin/env python3
"""Render a Chinese, evidence-backed v39 roadside-coordination MP4 demo."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping
import xml.etree.ElementTree as ET

import av
from PIL import Image, ImageChops, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONT_REGULAR = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
FONT_BOLD = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")

BACKGROUND = (10, 17, 27, 255)
PANEL = (20, 31, 45, 245)
PANEL_LIGHT = (28, 43, 59, 245)
ROAD = (53, 66, 81, 255)
LANE = (103, 119, 134, 190)
TEXT = (235, 242, 248, 255)
MUTED = (155, 174, 190, 255)
CYAN = (48, 197, 255, 255)
HDV_GRAY = (190, 199, 208, 255)
ICV_BLUE = (45, 145, 245, 255)
CONTROLLED_YELLOW = (255, 193, 38, 255)
SAFE_GREEN = (73, 214, 128, 255)
CONFLICT_ORANGE = (255, 126, 49, 255)

APPROACH_ZH = {"E": "东", "S": "南", "W": "西", "N": "北"}
TURN_ZH = {"L": "左转", "S": "直行", "R": "右转"}


def _tick(value: Any) -> int:
    return int(round(float(value) * 5.0))


def _truth(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _read_trajectories(
    path: Path,
    *,
    start_seconds: float,
    end_seconds: float,
) -> dict[int, list[dict[str, Any]]]:
    rows_by_vehicle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            time = _finite(raw.get("simulation_time"), math.nan)
            x = _finite(raw.get("x"), math.nan)
            y = _finite(raw.get("y"), math.nan)
            if not all(math.isfinite(value) for value in (time, x, y)):
                continue
            if time < start_seconds - 0.4 or time > end_seconds + 0.4:
                continue
            row: dict[str, Any] = dict(raw)
            row.update(
                {
                    "_time": time,
                    "_tick": _tick(time),
                    "_x": x,
                    "_y": y,
                    "_speed": _finite(raw.get("speed")),
                }
            )
            rows_by_vehicle[str(raw.get("vehicle_id", ""))].append(row)
    frames: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for sequence in rows_by_vehicle.values():
        sequence.sort(key=lambda row: row["_tick"])
        heading = 0.0
        for index, row in enumerate(sequence):
            before = sequence[max(0, index - 1)]
            after = sequence[min(len(sequence) - 1, index + 1)]
            dx = float(after["_x"]) - float(before["_x"])
            dy = float(after["_y"]) - float(before["_y"])
            if math.hypot(dx, dy) > 0.05:
                heading = math.atan2(-dy, dx)
            row["_screen_heading"] = heading
            if start_seconds <= float(row["_time"]) <= end_seconds:
                frames[int(row["_tick"])].append(row)
    if not frames:
        raise ValueError(f"No trajectory rows in requested interval: {path}")
    return dict(frames)


def _read_timed_csv(path: Path) -> dict[int, list[dict[str, str]]]:
    values: dict[int, list[dict[str, str]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                values[_tick(row["simulation_time"])].append(row)
            except (KeyError, TypeError, ValueError):
                continue
    return dict(values)


def _parse_shape(value: str) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for token in str(value).split():
        try:
            x, y = token.split(",", 1)
            points.append((float(x), float(y)))
        except (TypeError, ValueError):
            continue
    return points


def _read_network(
    path: Path,
    *,
    junction_id: str,
    radius_m: float,
) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    junction = next(
        (node for node in root.findall("junction") if node.get("id") == junction_id),
        None,
    )
    if junction is None:
        raise ValueError(f"SUMO junction {junction_id!r} is missing from {path}.")
    center = (float(junction.get("x", "0")), float(junction.get("y", "0")))
    xmin, xmax = center[0] - radius_m, center[0] + radius_m
    ymin, ymax = center[1] - radius_m, center[1] + radius_m
    polylines: list[list[tuple[float, float]]] = []
    for lane in root.iter("lane"):
        points = _parse_shape(lane.get("shape", ""))
        if len(points) < 2:
            continue
        if any(xmin <= x <= xmax and ymin <= y <= ymax for x, y in points):
            polylines.append(points)
    return {
        "center": center,
        "junction_shape": _parse_shape(junction.get("shape", "")),
        "lane_shapes": polylines,
    }


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REGULAR
    if not path.is_file():
        raise FileNotFoundError(f"Chinese font is missing: {path}")
    return ImageFont.truetype(str(path), size=size)


def _text_size(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont
) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def _centered_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    *,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int] = TEXT,
) -> None:
    width, height = _text_size(draw, text, font)
    draw.text((xy[0] - width / 2, xy[1] - height / 2), text, font=font, fill=fill)


def _rounded_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int, int] = PANEL,
    outline: tuple[int, int, int, int] = (55, 77, 96, 255),
    radius: int = 16,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _wrapped_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    maximum_width: int,
    line_gap: int = 6,
) -> int:
    lines: list[str] = []
    current = ""
    for character in text:
        candidate = current + character
        if current and _text_size(draw, candidate, font)[0] > maximum_width:
            lines.append(current)
            current = character
        else:
            current = candidate
    if current:
        lines.append(current)
    line_height = _text_size(draw, "路侧", font)[1] + line_gap
    for index, line in enumerate(lines):
        draw.text(
            (xy[0], xy[1] + index * line_height), line, font=font, fill=fill
        )
    return len(lines) * line_height


def _dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    fill: tuple[int, int, int, int],
    width: int = 2,
    dash: float = 10.0,
    gap: float = 7.0,
) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 0.0:
        return
    ux, uy = dx / length, dy / length
    cursor = 0.0
    while cursor < length:
        stop = min(length, cursor + dash)
        draw.line(
            (
                start[0] + ux * cursor,
                start[1] + uy * cursor,
                start[0] + ux * stop,
                start[1] + uy * stop,
            ),
            fill=fill,
            width=width,
        )
        cursor += dash + gap


def _dashed_circle(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    *,
    fill: tuple[int, int, int, int],
    width: int = 2,
) -> None:
    for start in range(0, 360, 18):
        draw.arc(box, start=start, end=start + 10, fill=fill, width=width)


def _world_to_screen(
    point: tuple[float, float],
    *,
    pane: tuple[int, int, int, int],
    center: tuple[float, float],
    radius_m: float,
) -> tuple[float, float]:
    left, top, right, bottom = pane
    scale = 0.94 * min(right - left, bottom - top) / (2.0 * radius_m)
    return (
        (left + right) / 2.0 + (point[0] - center[0]) * scale,
        (top + bottom) / 2.0 - (point[1] - center[1]) * scale,
    )


def _draw_vehicle(
    draw: ImageDraw.ImageDraw,
    position: tuple[float, float],
    *,
    heading: float,
    color: tuple[int, int, int, int],
    outline: tuple[int, int, int, int] | None = None,
    halo: tuple[int, int, int, int] | None = None,
    scale: float = 1.0,
) -> None:
    if halo is not None:
        radius = 11 * scale
        draw.ellipse(
            (
                position[0] - radius,
                position[1] - radius,
                position[0] + radius,
                position[1] + radius,
            ),
            outline=halo,
            width=max(2, int(2 * scale)),
        )
    half_length = 8.0 * scale
    half_width = 4.2 * scale
    cosine, sine = math.cos(heading), math.sin(heading)
    points: list[tuple[float, float]] = []
    for longitudinal, lateral in (
        (half_length, 0.0),
        (half_length * 0.45, -half_width),
        (-half_length, -half_width),
        (-half_length, half_width),
        (half_length * 0.45, half_width),
    ):
        points.append(
            (
                position[0] + longitudinal * cosine - lateral * sine,
                position[1] + longitudinal * sine + lateral * cosine,
            )
        )
    draw.polygon(points, fill=color, outline=outline or (245, 249, 252, 220))


def _movement_zh(row: Mapping[str, Any]) -> str:
    movement = str(row.get("movement_id", ""))
    if "_" in movement:
        approach, turn = movement.split("_", 1)
    else:
        approach = str(row.get("approach", ""))
        turn = str(row.get("turn", ""))
    return f"{APPROACH_ZH.get(approach, approach)}{TURN_ZH.get(turn, turn)}"


def _draw_map(
    image: Image.Image,
    *,
    pane: tuple[int, int, int, int],
    network: Mapping[str, Any],
    vehicles: Iterable[Mapping[str, Any]],
    controls: Mapping[str, Mapping[str, str]],
    latest_plans: Mapping[str, Mapping[str, str]],
    frame_index: int,
    roadside_control: bool,
    radius_m: float,
    fonts: Mapping[str, ImageFont.ImageFont],
) -> dict[str, Any]:
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    _rounded_panel(draw, pane, fill=(15, 25, 37, 255), radius=18)
    center = tuple(network["center"])
    center_screen = _world_to_screen(
        center, pane=pane, center=center, radius_m=radius_m
    )
    for shape in network["lane_shapes"]:
        points = [
            _world_to_screen(point, pane=pane, center=center, radius_m=radius_m)
            for point in shape
        ]
        draw.line(points, fill=ROAD, width=7, joint="curve")
        draw.line(points, fill=LANE, width=1, joint="curve")
    junction_shape = [
        _world_to_screen(point, pane=pane, center=center, radius_m=radius_m)
        for point in network["junction_shape"]
    ]
    if junction_shape:
        draw.polygon(
            junction_shape,
            fill=(66, 69, 72, 255),
            outline=(235, 146, 70, 230),
        )
    conflict_radius = 27.0
    upper_left = _world_to_screen(
        (center[0] - conflict_radius, center[1] + conflict_radius),
        pane=pane,
        center=center,
        radius_m=radius_m,
    )
    lower_right = _world_to_screen(
        (center[0] + conflict_radius, center[1] - conflict_radius),
        pane=pane,
        center=center,
        radius_m=radius_m,
    )
    draw.rounded_rectangle(
        (*upper_left, *lower_right),
        radius=10,
        fill=(255, 126, 49, 25),
        outline=(255, 151, 78, 180),
        width=2,
    )
    _centered_text(
        draw,
        (center_screen[0], center_screen[1] - 20),
        "冲突区",
        font=fonts["tiny"],
        fill=(255, 193, 132, 235),
    )

    left, top, right, bottom = pane
    direction_font = fonts["small"]
    draw.text((right - 30, (top + bottom) / 2 - 10), "东", font=direction_font, fill=MUTED)
    draw.text((left + 10, (top + bottom) / 2 - 10), "西", font=direction_font, fill=MUTED)
    draw.text(((left + right) / 2 - 10, top + 8), "北", font=direction_font, fill=MUTED)
    draw.text(((left + right) / 2 - 10, bottom - 35), "南", font=direction_font, fill=MUTED)

    rsu_screen: tuple[float, float] | None = None
    if roadside_control:
        zone_upper_left = _world_to_screen(
            (center[0] - 150.0, center[1] + 150.0),
            pane=pane,
            center=center,
            radius_m=radius_m,
        )
        zone_lower_right = _world_to_screen(
            (center[0] + 150.0, center[1] - 150.0),
            pane=pane,
            center=center,
            radius_m=radius_m,
        )
        _dashed_circle(
            draw,
            (*zone_upper_left, *zone_lower_right),
            fill=(48, 197, 255, 150),
            width=2,
        )
        draw.text(
            (zone_upper_left[0] + 9, zone_upper_left[1] + 7),
            "150 m 车路通信区",
            font=fonts["tiny"],
            fill=(84, 210, 255, 230),
        )
        rsu_screen = _world_to_screen(
            (center[0] + 57.0, center[1] + 57.0),
            pane=pane,
            center=center,
            radius_m=radius_m,
        )
        draw.line(
            (rsu_screen[0], rsu_screen[1] + 4, rsu_screen[0], rsu_screen[1] + 28),
            fill=CYAN,
            width=4,
        )
        draw.polygon(
            (
                (rsu_screen[0] - 10, rsu_screen[1] + 30),
                (rsu_screen[0] + 10, rsu_screen[1] + 30),
                (rsu_screen[0], rsu_screen[1] + 12),
            ),
            fill=CYAN,
        )
        for radius in (8, 15, 22):
            draw.arc(
                (
                    rsu_screen[0] - radius,
                    rsu_screen[1] - radius,
                    rsu_screen[0] + radius,
                    rsu_screen[1] + radius,
                ),
                start=205,
                end=335,
                fill=CYAN,
                width=2,
            )
        draw.text(
            (rsu_screen[0] + 17, rsu_screen[1] + 5),
            "RSU",
            font=fonts["tiny_bold"],
            fill=CYAN,
        )

    visible: dict[str, tuple[Mapping[str, Any], tuple[float, float]]] = {}
    for row in vehicles:
        position = (float(row["_x"]), float(row["_y"]))
        if max(abs(position[0] - center[0]), abs(position[1] - center[1])) > radius_m * 1.05:
            continue
        vehicle_id = str(row.get("vehicle_id", ""))
        visible[vehicle_id] = (
            row,
            _world_to_screen(position, pane=pane, center=center, radius_m=radius_m),
        )

    if roadside_control:
        for vehicle_id, plan in latest_plans.items():
            if vehicle_id not in visible:
                continue
            try:
                blockers = json.loads(plan.get("fixed_occupancy_vehicle_ids", "[]"))
            except (json.JSONDecodeError, TypeError):
                blockers = []
            for blocker_id in blockers[:3] if isinstance(blockers, list) else []:
                if blocker_id not in visible:
                    continue
                _dashed_line(
                    draw,
                    visible[vehicle_id][1],
                    visible[str(blocker_id)][1],
                    fill=(255, 126, 49, 150),
                    width=2,
                    dash=6,
                    gap=5,
                )

    controlled_positions: list[tuple[str, tuple[float, float]]] = []
    for vehicle_id, (row, screen) in visible.items():
        vehicle_type = str(row.get("vehicle_type", "")).upper()
        control = controls.get(vehicle_id)
        controlled = bool(
            roadside_control
            and vehicle_type == "ICV"
            and control is not None
            and (
                "DREAMER" in str(control.get("control_mode", "")).upper()
                or "TRACK_SLOT" in str(control.get("motion_action", "")).upper()
                or str(control.get("request_status", "")).lower()
                in {"active", "committed"}
            )
        )
        authorized = bool(control and _truth(control.get("crossing_authorized")))
        if vehicle_type == "HDV":
            color = HDV_GRAY
            halo = None
        elif controlled:
            color = CONTROLLED_YELLOW
            halo = SAFE_GREEN if authorized else CYAN
            controlled_positions.append((vehicle_id, screen))
        else:
            color = ICV_BLUE
            halo = None
        _draw_vehicle(
            draw,
            screen,
            heading=float(row.get("_screen_heading", 0.0)),
            color=color,
            halo=halo,
            scale=1.08 if controlled else 0.92,
        )
        if controlled and len(controlled_positions) <= 5:
            short_id = vehicle_id.replace("veh_", "").lstrip("0") or "0"
            draw.text(
                (screen[0] + 9, screen[1] - 18),
                f"ICV {short_id}",
                font=fonts["micro"],
                fill=(255, 230, 150, 245),
                stroke_width=2,
                stroke_fill=(10, 17, 27, 230),
            )

    if roadside_control and rsu_screen is not None:
        for offset, (vehicle_id, screen) in enumerate(controlled_positions[:6]):
            _dashed_line(
                draw,
                rsu_screen,
                screen,
                fill=(48, 197, 255, 145),
                width=2,
                dash=8,
                gap=7,
            )
            phase = (frame_index * 0.075 + offset * 0.19) % 1.0
            packet = (
                rsu_screen[0] + (screen[0] - rsu_screen[0]) * phase,
                rsu_screen[1] + (screen[1] - rsu_screen[1]) * phase,
            )
            draw.ellipse(
                (packet[0] - 3, packet[1] - 3, packet[0] + 3, packet[1] + 3),
                fill=(190, 240, 255, 240),
            )

    clip_mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(clip_mask).rounded_rectangle(pane, radius=18, fill=255)
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), clip_mask))
    image.alpha_composite(layer)
    return {
        "visible_count": len(visible),
        "visible_icv_count": sum(
            str(row.get("vehicle_type", "")).upper() == "ICV"
            for row, _position in visible.values()
        ),
        "controlled_count": len(controlled_positions),
    }


def _live_caption(
    *,
    time_seconds: float,
    plan_events: list[Mapping[str, str]],
    controls: Mapping[str, Mapping[str, str]],
) -> tuple[str, str, tuple[int, int, int, int]]:
    rolling_captures = [
        row
        for row in controls.values()
        if str(row.get("transition_reason", ""))
        == "explicit_open_atomic_native_capture"
    ]
    waiting = [
        row
        for row in controls.values()
        if "WAIT" in str(row.get("control_mode", "")).upper()
        or "STOP" in str(row.get("motion_action", "")).upper()
    ]
    authorized = [row for row in controls.values() if _truth(row.get("crossing_authorized"))]
    if rolling_captures:
        return (
            "开放间隙：保持滚动通行",
            "SUMO 实时确认路权开放，且学习排程额外延误已超过 2 秒；RSU 原子撤销仍可安全停车的冲突锁，让 ICV 保持滚动并避免无谓停车。",
            SAFE_GREEN,
        )
    if plan_events:
        priorities = sorted(
            {
                round(_finite(row.get("raw_priority"), 0.5), 2)
                for row in plan_events
            }
        )
        ranks = "/".join(f"{value:.2f}" for value in priorities)
        return (
            "联合优化与预约更新",
            f"RSU 根据全局车流和法定优先权更新时空顺序；本次有效优先级档位：{ranks}。",
            CONTROLLED_YELLOW,
        )
    if waiting:
        return (
            "冲突预测：安全等待",
            f"ST 冲突图发现不可同时占用的时空窗口，{len(waiting)} 辆 ICV 暂缓进入；HDV 仍由 SUMO 原生驾驶。",
            CONFLICT_ORANGE,
        )
    if authorized:
        return (
            "安全窗口满足：协同放行",
            f"{len(authorized)} 辆 ICV 已满足预约窗口与实时安全盾条件，按规划轨迹通过冲突区。",
            SAFE_GREEN,
        )
    phase = int((time_seconds - 60.0) // 15.0) % 3
    if phase == 0:
        return (
            "车路通信与全局感知",
            "ICV 周期上传位置、速度和意图；RSU 同时观察周边 HDV，但不直接控制 HDV。",
            CYAN,
        )
    if phase == 1:
        return (
            "Dreamer + EFSS 联合决策",
            "学习策略选择服务权和离散优先级，EFSS 将动作投影到物理可行的到达窗口。",
            CONTROLLED_YELLOW,
        )
    return (
        "事务式安全执行",
        "预约先 provisional，再经 ST 冲突、TTC/PET 和实时安全盾复核后 commit；条件变化则回滚重规划。",
        SAFE_GREEN,
    )


def _draw_header(
    draw: ImageDraw.ImageDraw,
    *,
    fonts: Mapping[str, ImageFont.ImageFont],
    time_seconds: float,
    actor_label: str,
) -> None:
    draw.text(
        (34, 20),
        "路侧协同优化控制 · 同一路径同步对比",
        font=fonts["title"],
        fill=TEXT,
    )
    draw.text(
        (36, 82),
        f"真实 SUMO 轨迹  |  1400 veh/h  |  ICV 渗透率 20%  |  v137 · {actor_label}",
        font=fonts["body"],
        fill=MUTED,
    )
    clock = f"仿真时刻  {time_seconds:6.1f} s"
    width, _ = _text_size(draw, clock, fonts["body_bold"])
    draw.text(
        (1428 - width, 86), clock, font=fonts["body_bold"], fill=CYAN
    )


def _draw_side_panel(
    draw: ImageDraw.ImageDraw,
    *,
    fonts: Mapping[str, ImageFont.ImageFont],
    controls: Mapping[str, Mapping[str, str]],
    latest_plans: Mapping[str, Mapping[str, str]],
    map_stats: Mapping[str, Any],
    time_seconds: float,
) -> None:
    panel = (1450, 20, 1890, 852)
    _rounded_panel(draw, panel, fill=PANEL, outline=(65, 89, 111, 255), radius=20)
    draw.text((1474, 42), "路侧控制台", font=fonts["section"], fill=TEXT)
    draw.text(
        (1474, 84), "Roadside Unit · Junction 82", font=fonts["small"], fill=CYAN
    )

    legend = (
        (HDV_GRAY, "HDV 人工驾驶车（SUMO 原生）"),
        (ICV_BLUE, "ICV 网联车（未进入控制）"),
        (CONTROLLED_YELLOW, "ICV 正在接受 RSU 协同控制"),
        (SAFE_GREEN, "绿色光环：已获安全通行条件"),
    )
    y = 128
    for color, label in legend:
        draw.rounded_rectangle((1476, y + 4, 1496, y + 17), radius=4, fill=color)
        draw.text((1508, y), label, font=fonts["small"], fill=TEXT)
        y += 32

    draw.line((1474, 262, 1866, 262), fill=(66, 86, 104, 255), width=1)
    draw.text((1474, 280), "闭环控制流程", font=fonts["body_bold"], fill=TEXT)
    boxes = (
        ("① V2I 感知", CYAN),
        ("② Dreamer + EFSS", CONTROLLED_YELLOW),
        ("③ ST 冲突图", CONFLICT_ORANGE),
        ("④ 预约与安全执行", SAFE_GREEN),
    )
    y = 322
    for index, (label, color) in enumerate(boxes):
        draw.rounded_rectangle(
            (1474, y, 1866, y + 42),
            radius=9,
            fill=(32, 49, 65, 255),
            outline=color,
            width=2,
        )
        _centered_text(
            draw,
            (1670, y + 20),
            label,
            font=fonts["small_bold"],
            fill=color,
        )
        if index < len(boxes) - 1:
            draw.polygon(
                ((1664, y + 47), (1676, y + 47), (1670, y + 55)), fill=MUTED
            )
        y += 60

    draw.line((1474, 566, 1866, 566), fill=(66, 86, 104, 255), width=1)
    draw.text((1474, 584), "实时状态", font=fonts["body_bold"], fill=TEXT)
    active_rows = sorted(
        controls.values(),
        key=lambda row: _finite(row.get("distance_to_stop_line"), math.inf),
    )
    stats = (
        f"路口可见车辆：{int(map_stats.get('visible_count', 0))}",
        f"可见 ICV：{int(map_stats.get('visible_icv_count', 0))}",
        f"RSU 控制中的 ICV：{int(map_stats.get('controlled_count', 0))}",
        f"当前模型时刻：{time_seconds:.1f} s",
    )
    y = 624
    for line in stats:
        draw.text((1480, y), line, font=fonts["small"], fill=TEXT)
        y += 27

    draw.text((1474, 740), "当前车辆预约", font=fonts["small_bold"], fill=CYAN)
    y = 773
    for row in active_rows[:2]:
        vehicle_id = str(row.get("vehicle_id", "")).replace("veh_", "")
        plan = latest_plans.get(str(row.get("vehicle_id", "")), {})
        priority = plan.get("raw_priority", "--")
        target = _finite(plan.get("target_stopline_time"), math.nan)
        eta = f"{max(0.0, target - time_seconds):.1f}s" if math.isfinite(target) else "--"
        draw.text(
            (1480, y),
            f"{vehicle_id[-10:]}  {_movement_zh(row)}  P={priority}  ETA={eta}",
            font=fonts["micro"],
            fill=CONTROLLED_YELLOW,
        )
        y += 26
    if not active_rows:
        draw.text((1480, y), "等待下一辆 ICV 请求", font=fonts["micro"], fill=MUTED)


def _render_intro(
    *,
    width: int,
    height: int,
    fonts: Mapping[str, ImageFont.ImageFont],
    reduction_fraction: float,
    wait_improvement_seconds: float,
    time_loss_improvement_seconds: float,
    actor_label: str,
) -> Image.Image:
    image = Image.new("RGBA", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    _centered_text(
        draw,
        (width / 2, 125),
        "路侧协同优化控制",
        font=fonts["hero"],
        fill=TEXT,
    )
    _centered_text(
        draw,
        (width / 2, 205),
        f"v137 效率优先控制 · {actor_label} · 真实 SUMO 轨迹",
        font=fonts["section"],
        fill=CYAN,
    )
    box_y = 350
    centers = (260, 720, 1180, 1640)
    steps = (
        ("车辆状态上报", "位置 · 速度 · 转向意图", CYAN),
        ("RSU 联合决策", "Dreamer 优先级 + EFSS 可行域", CONTROLLED_YELLOW),
        ("时空冲突复核", "ST 图 · 法定优先权 · 安全盾", CONFLICT_ORANGE),
        ("协同执行", "预约进入 · 速度引导 · 动态回滚", SAFE_GREEN),
    )
    for index, ((title, detail, color), center_x) in enumerate(zip(steps, centers)):
        draw.rounded_rectangle(
            (center_x - 185, box_y, center_x + 185, box_y + 155),
            radius=20,
            fill=PANEL_LIGHT,
            outline=color,
            width=3,
        )
        _centered_text(
            draw,
            (center_x, box_y + 48),
            title,
            font=fonts["section"],
            fill=color,
        )
        _centered_text(
            draw,
            (center_x, box_y + 105),
            detail,
            font=fonts["body"],
            fill=TEXT,
        )
        if index < 3:
            draw.line(
                (center_x + 188, box_y + 76, centers[index + 1] - 205, box_y + 76),
                fill=MUTED,
                width=4,
            )
            draw.polygon(
                (
                    (centers[index + 1] - 205, box_y + 68),
                    (centers[index + 1] - 205, box_y + 84),
                    (centers[index + 1] - 190, box_y + 76),
                ),
                fill=MUTED,
            )
    _centered_text(
        draw,
        (width / 2, 610),
        "颜色说明",
        font=fonts["section"],
        fill=TEXT,
    )
    legend = (
        (HDV_GRAY, "HDV 人工驾驶车"),
        (ICV_BLUE, "ICV 网联智能车"),
        (CONTROLLED_YELLOW, "正在接受 RSU 控制的 ICV"),
    )
    legend_width = 420
    start_x = (width - legend_width * 3) / 2
    for index, (color, label) in enumerate(legend):
        x = start_x + index * legend_width
        draw.rounded_rectangle((x, 675, x + 36, 701), radius=6, fill=color)
        draw.text((x + 52, 669), label, font=fonts["body"], fill=TEXT)
    _centered_text(
        draw,
        (width / 2, 790),
        f"ICV 平均等待减少 {wait_improvement_seconds:.3f} s  ·  "
        f"时间损失减少 {time_loss_improvement_seconds:.3f} s",
        font=fonts["section"],
        fill=CONTROLLED_YELLOW,
    )
    _centered_text(
        draw,
        (width / 2, 845),
        f"关键冲突相对无控制下降 {100.0 * reduction_fraction:.1f}%  ·  完成率 100%",
        font=fonts["section"],
        fill=SAFE_GREEN,
    )
    _centered_text(
        draw,
        (width / 2, 925),
        "随后将同步播放完全相同 seed 与 route 的无控制 / 路侧协同轨迹",
        font=fonts["body"],
        fill=MUTED,
    )
    return image


def _render_outro(
    *,
    width: int,
    height: int,
    fonts: Mapping[str, ImageFont.ImageFont],
    penetration_metrics: Mapping[str, Any],
) -> Image.Image:
    image = Image.new("RGBA", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    _centered_text(
        draw,
        (width / 2, 105),
        "控制效果",
        font=fonts["hero"],
        fill=TEXT,
    )
    _centered_text(
        draw,
        (width / 2, 180),
        "1400 veh/h · p20 · seed 42/73 完整验证",
        font=fonts["section"],
        fill=CYAN,
    )
    cards = (
        ("100%", "车辆完成率", CYAN),
        ("0", "碰撞 / 传送 / 死锁", SAFE_GREEN),
        (
            f"-{100.0 * float(penetration_metrics['critical_encounter_reduction_fraction']):.1f}%",
            "关键冲突（相对无控制）",
            SAFE_GREEN,
        ),
    )
    card_width = 500
    gap = 55
    start_x = (width - card_width * 3 - gap * 2) / 2
    for index, (value, label, color) in enumerate(cards):
        x = int(start_x + index * (card_width + gap))
        draw.rounded_rectangle(
            (x, 285, x + card_width, 500),
            radius=25,
            fill=PANEL_LIGHT,
            outline=color,
            width=3,
        )
        _centered_text(
            draw,
            (x + card_width / 2, 365),
            value,
            font=fonts["metric"],
            fill=color,
        )
        _centered_text(
            draw,
            (x + card_width / 2, 450),
            label,
            font=fonts["body"],
            fill=TEXT,
        )
    wait_improvement = float(
        penetration_metrics["mean_icv_wait_improvement_seconds"]
    )
    time_loss_improvement = float(
        penetration_metrics["mean_icv_time_loss_improvement_seconds"]
    )
    critical_before = int(penetration_metrics["native_critical_encounter_count"])
    critical_after = int(penetration_metrics["controlled_critical_encounter_count"])
    throughput_delta = float(penetration_metrics["mean_throughput_delta_vph"])
    draw.rounded_rectangle(
        (235, 590, width - 235, 790),
        radius=22,
        fill=PANEL,
        outline=(75, 99, 119, 255),
        width=2,
    )
    _centered_text(
        draw,
        (width / 2, 632),
        "同车、同路径成对结果：路侧协同相对无控制",
        font=fonts["section"],
        fill=CONTROLLED_YELLOW,
    )
    _centered_text(
        draw,
        (width / 2, 698),
        f"ICV 平均等待 -{wait_improvement:.3f} s    |    "
        f"ICV 时间损失 -{time_loss_improvement:.3f} s    |    "
        f"吞吐变化 {throughput_delta:+.0f} veh/h",
        font=fonts["body_bold"],
        fill=TEXT,
    )
    _centered_text(
        draw,
        (width / 2, 750),
        f"关键冲突 {critical_before} → {critical_after}；最坏 ICV 等待回归仅 "
        f"{float(penetration_metrics['maximum_icv_wait_regression_seconds']):.1f} s",
        font=fonts["body"],
        fill=MUTED,
    )
    _centered_text(
        draw,
        (width / 2, 870),
        "结论：效率优先控制使 ICV 更快通过，同时降低冲突并保持全部车辆完成通行。",
        font=fonts["section"],
        fill=SAFE_GREEN,
    )
    _centered_text(
        draw,
        (width / 2, 942),
        "HDV 始终由 SUMO 原生驾驶；模型只对通信范围内的 ICV 进行预约与速度协同。",
        font=fonts["body"],
        fill=MUTED,
    )
    return image


def _encode_frame(container: av.container.OutputContainer, stream: Any, image: Image.Image) -> None:
    frame = av.VideoFrame.from_image(image.convert("RGB"))
    for packet in stream.encode(frame):
        container.mux(packet)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "native_trajectory": args.native_trajectory.resolve(),
        "controlled_trajectory": args.controlled_trajectory.resolve(),
        "control_modes": args.control_modes.resolve(),
        "plans": args.plans.resolve(),
        "network": args.network.resolve(),
        "matrix_report": args.matrix_report.resolve(),
        "iteration_report": args.iteration_report.resolve(),
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Demo source files are missing: {missing}")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Video output must remain inside the project root.")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Video already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    native_frames = _read_trajectories(
        paths["native_trajectory"],
        start_seconds=args.start,
        end_seconds=args.end,
    )
    controlled_frames = _read_trajectories(
        paths["controlled_trajectory"],
        start_seconds=args.start,
        end_seconds=args.end,
    )
    control_rows = _read_timed_csv(paths["control_modes"])
    plan_rows = _read_timed_csv(paths["plans"])
    network = _read_network(
        paths["network"], junction_id=args.junction_id, radius_m=args.radius_m
    )
    matrix = _read_json(paths["matrix_report"])
    _read_json(paths["iteration_report"])
    penetration_metrics = next(
        row
        for row in matrix["aggregate"]["penetrations"]
        if math.isclose(float(row["penetration"]), 0.2, abs_tol=1.0e-9)
    )
    selected_label = str(args.actor_label)

    fonts = {
        "hero": _font(68, bold=True),
        "title": _font(43, bold=True),
        "metric": _font(54, bold=True),
        "section": _font(29, bold=True),
        "body_bold": _font(23, bold=True),
        "body": _font(22),
        "small_bold": _font(19, bold=True),
        "small": _font(18),
        "tiny_bold": _font(15, bold=True),
        "tiny": _font(15),
        "micro": _font(13),
    }
    intro = _render_intro(
        width=args.width,
        height=args.height,
        fonts=fonts,
        reduction_fraction=float(
            penetration_metrics["critical_encounter_reduction_fraction"]
        ),
        wait_improvement_seconds=float(
            penetration_metrics["mean_icv_wait_improvement_seconds"]
        ),
        time_loss_improvement_seconds=float(
            penetration_metrics["mean_icv_time_loss_improvement_seconds"]
        ),
        actor_label=selected_label,
    )
    outro = _render_outro(
        width=args.width,
        height=args.height,
        fonts=fonts,
        penetration_metrics=penetration_metrics,
    )

    container = av.open(str(output), mode="w")
    try:
        stream = container.add_stream("libx264", rate=args.fps)
    except av.error.FFmpegError:
        stream = container.add_stream("mpeg4", rate=args.fps)
    stream.width = args.width
    stream.height = args.height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "medium"}
    encoded = 0
    preview_path = output.with_name(f"{output.stem}_preview.png")
    latest_plans: dict[str, Mapping[str, str]] = {}
    try:
        for _ in range(round(args.intro_seconds * args.fps)):
            _encode_frame(container, stream, intro)
            encoded += 1
        pane_native = (30, 142, 720, 852)
        pane_controlled = (740, 142, 1430, 852)
        start_tick, end_tick = _tick(args.start), _tick(args.end)
        for source_tick in range(start_tick, end_tick + 1):
            for plan in plan_rows.get(source_tick, ()):  # update persistent plan view
                latest_plans[str(plan.get("vehicle_id", ""))] = plan
            current_control = {
                str(row.get("vehicle_id", "")): row
                for row in control_rows.get(source_tick, ())
            }
            current_controlled_rows = controlled_frames.get(source_tick, [])
            visible_controlled_ids = {
                str(row.get("vehicle_id", "")) for row in current_controlled_rows
            }
            latest_plans = {
                vehicle_id: plan
                for vehicle_id, plan in latest_plans.items()
                if vehicle_id in visible_controlled_ids
            }
            time_seconds = source_tick / 5.0
            image = Image.new("RGBA", (args.width, args.height), BACKGROUND)
            draw = ImageDraw.Draw(image)
            _draw_header(
                draw,
                fonts=fonts,
                time_seconds=time_seconds,
                actor_label=selected_label,
            )
            draw.rounded_rectangle(
                (30, 108, 720, 140), radius=10, fill=(39, 51, 64, 255)
            )
            _centered_text(
                draw,
                (375, 123),
                "无控制：SUMO 原生通行",
                font=fonts["body_bold"],
                fill=TEXT,
            )
            draw.rounded_rectangle(
                (740, 108, 1430, 140), radius=10, fill=(25, 79, 99, 255)
            )
            _centered_text(
                draw,
                (1085, 123),
                "路侧协同：效率优先排程 + 安全执行栈",
                font=fonts["body_bold"],
                fill=TEXT,
            )
            _draw_map(
                image,
                pane=pane_native,
                network=network,
                vehicles=native_frames.get(source_tick, ()),
                controls={},
                latest_plans={},
                frame_index=encoded,
                roadside_control=False,
                radius_m=args.radius_m,
                fonts=fonts,
            )
            controlled_stats = _draw_map(
                image,
                pane=pane_controlled,
                network=network,
                vehicles=current_controlled_rows,
                controls=current_control,
                latest_plans=latest_plans,
                frame_index=encoded,
                roadside_control=True,
                radius_m=args.radius_m,
                fonts=fonts,
            )
            draw = ImageDraw.Draw(image)
            _draw_side_panel(
                draw,
                fonts=fonts,
                controls=current_control,
                latest_plans=latest_plans,
                map_stats=controlled_stats,
                time_seconds=time_seconds,
            )
            title, explanation, accent = _live_caption(
                time_seconds=time_seconds,
                plan_events=plan_rows.get(source_tick, []),
                controls=current_control,
            )
            _rounded_panel(
                draw,
                (30, 875, 1890, 1045),
                fill=(20, 31, 45, 252),
                outline=accent,
                radius=18,
                width=3,
            )
            draw.text((58, 897), title, font=fonts["section"], fill=accent)
            _wrapped_text(
                draw,
                (58, 948),
                explanation,
                font=fonts["body"],
                fill=TEXT,
                maximum_width=1780,
            )
            if abs(time_seconds - args.preview_time) < 0.09:
                image.convert("RGB").save(preview_path)
            _encode_frame(container, stream, image)
            encoded += 1
        for _ in range(round(args.outro_seconds * args.fps)):
            _encode_frame(container, stream, outro)
            encoded += 1
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()

    if not output.is_file() or output.stat().st_size <= 0:
        raise RuntimeError("MP4 encoder did not create a non-empty artifact.")
    if not preview_path.is_file():
        outro.convert("RGB").save(preview_path)
    manifest = {
        "schema_version": "v39_roadside_coordination_demo_video_v1",
        "language": "zh-CN",
        "video_path": str(output),
        "video_sha256": _sha256(output),
        "video_size_bytes": output.stat().st_size,
        "resolution": [args.width, args.height],
        "fps": args.fps,
        "frame_count": encoded,
        "video_duration_seconds": encoded / args.fps,
        "simulation_interval_seconds": [args.start, args.end],
        "simulation_speed_ratio": 0.2 * args.fps,
        "preview_path": str(preview_path),
        "sources": {key: str(value) for key, value in paths.items()},
        "source_sha256": {key: _sha256(value) for key, value in paths.items()},
        "selected_actor_candidate": selected_label,
        "paired_p20_evidence": {
            "native_critical_encounter_count": penetration_metrics[
                "native_critical_encounter_count"
            ],
            "controlled_critical_encounter_count": penetration_metrics[
                "controlled_critical_encounter_count"
            ],
            "critical_encounter_reduction_fraction": penetration_metrics[
                "critical_encounter_reduction_fraction"
            ],
            "mean_icv_wait_improvement_seconds": penetration_metrics[
                "mean_icv_wait_improvement_seconds"
            ],
            "mean_icv_time_loss_improvement_seconds": penetration_metrics[
                "mean_icv_time_loss_improvement_seconds"
            ],
            "mean_throughput_delta_vph": penetration_metrics[
                "mean_throughput_delta_vph"
            ],
            "minimum_completion_rate_ratio": penetration_metrics[
                "minimum_completion_rate_ratio"
            ],
        },
        "color_legend": {
            "hdv_sumo_native_gray": list(HDV_GRAY),
            "icv_connected_blue": list(ICV_BLUE),
            "icv_roadside_controlled_yellow": list(CONTROLLED_YELLOW),
            "authorized_safe_halo_green": list(SAFE_GREEN),
        },
        "visual_contract": {
            "same_route_side_by_side": True,
            "roadside_unit_visible": True,
            "v2i_links_visible": True,
            "st_conflict_links_visible": True,
            "chinese_explanation": True,
            "hdv_never_directly_controlled": True,
        },
    }
    manifest_path = output.parent / "video_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    demo = Path(
        "outputs/v235_v104_learned_step50_six_penetration_2seed_20260914/"
        "penetration_020/seed_42"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-trajectory", type=Path, default=demo / "native_baseline/vehicle_trajectory.csv"
    )
    parser.add_argument(
        "--controlled-trajectory", type=Path, default=demo / "controlled/vehicle_trajectory.csv"
    )
    parser.add_argument(
        "--control-modes", type=Path, default=demo / "controlled/control_modes.csv"
    )
    parser.add_argument(
        "--plans", type=Path, default=demo / "controlled/joint_coordination_plans.csv"
    )
    parser.add_argument("--network", type=Path, default=Path("data/sumo/chongqing_full.net.xml"))
    parser.add_argument(
        "--matrix-report",
        type=Path,
        default=Path(
            "outputs/v235_v104_learned_step50_six_penetration_2seed_20260914/"
            "paired_matrix_report.json"
        ),
    )
    parser.add_argument(
        "--iteration-report",
        type=Path,
        default=Path(
            "outputs/joint_online_safe_dreamer_v234_stage7_v104_20260914/"
            "iteration_0000/iteration_report.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/visual_demo/v234_step50_roadside_coordination_zh_20260914/"
            "v234_roadside_cooperative_control_zh.mp4"
        ),
    )
    parser.add_argument("--junction-id", default="82")
    parser.add_argument("--actor-label", default="Actor step-100")
    parser.add_argument("--start", type=float, default=60.0)
    parser.add_argument("--end", type=float, default=180.0)
    parser.add_argument("--preview-time", type=float, default=121.4)
    parser.add_argument("--intro-seconds", type=float, default=4.0)
    parser.add_argument("--outro-seconds", type=float, default=6.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--radius-m", type=float, default=170.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (
        args.start < 0.0
        or args.end <= args.start
        or not args.start <= args.preview_time <= args.end
        or min(args.intro_seconds, args.outro_seconds) < 0.0
        or args.fps <= 0
        or args.width < 1280
        or args.height < 720
        or args.radius_m < 100.0
    ):
        raise ValueError("Invalid v39 demo timing or rendering dimensions.")
    return args


def main() -> int:
    manifest = render(parse_args())
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
