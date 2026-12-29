#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.joint_coordination_controller import (  # noqa: E402
    JointCoordinationController,
)
from src.control.efss_residual import V26_CONTROL_SEMANTICS  # noqa: E402
from src.control.v26_dreamer_runtime import (  # noqa: E402
    V26DreamerResidualBackend,
)
from src.control.v26_residual_runtime import (  # noqa: E402
    V26ResidualJointIntentProvider,
)
from src.evaluation.rule_baseline_gui import (  # noqa: E402
    CONTROLLED_ICV_COLOR,
    ICV_COLOR,
    run_rule_baseline_traci_episode,
)
from src.traffic.config import load_traffic_config  # noqa: E402
from src.traffic.route_generator import generate_routes  # noqa: E402


HDV_COLOR = (220, 45, 45, 255)
DEFAULT_WORLD_MODEL = Path(
    "outputs/joint_online_safe_dreamer_v26/stage_3_v26_round1/"
    "world_model/best_checkpoint"
)
DEFAULT_ACTOR = Path(
    "outputs/joint_online_safe_dreamer_v26/stage_3_v26_round1/"
    "imagined_actor/best_checkpoint"
)
DEFAULT_FFMPEG = Path(
    "/home/pc/anaconda3/lib/python3.13/site-packages/"
    "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
)


def main() -> int:
    args = parse_args()
    output_dir = _resolve(args.output_dir)
    frames_dir = output_dir / "frames"
    video_path = output_dir / args.video_name
    if frames_dir.exists() and any(frames_dir.iterdir()):
        raise FileExistsError(
            f"Frame directory is not empty; choose a new output: {frames_dir}"
        )
    if video_path.exists():
        raise FileExistsError(f"Video already exists: {video_path}")

    config = _prepare_config(_resolve(args.config), output_dir)
    world_model = _resolve(args.world_model)
    actor = _resolve(args.actor)
    backend = V26DreamerResidualBackend(
        world_model_checkpoint=world_model,
        actor_checkpoint=actor,
        planning_horizon_seconds=30.0,
        allow_unapproved_development_checkpoint=True,
    )
    provider = V26ResidualJointIntentProvider(backend)

    def controller_factory(**kwargs: Any) -> JointCoordinationController:
        return JointCoordinationController(
            **kwargs,
            joint_intent_provider=provider,
        )

    print(
        "Recording current v26 control: "
        f"flow={config.target_vehicles_per_hour:g} veh/h, "
        f"fixed ICV penetration={config.icv_penetration:.0%}, seed={config.seed}",
        flush=True,
    )
    print(
        "Legend: HDV=red, ICV outside roadside control=green, "
        "ICV under roadside/model control=yellow",
        flush=True,
    )
    summary = run_rule_baseline_traci_episode(
        project_root=ROOT,
        config=config,
        duration=args.duration,
        gui=True,
        gui_delay_ms=args.gui_delay_ms,
        output_dir=output_dir / "episode",
        print_status=False,
        status_interval=2.0,
        sumo_binary=args.sumo_binary,
        visualize_hierarchical_control=True,
        controller_factory=controller_factory,
        hdv_color=HDV_COLOR,
        frame_output_dir=frames_dir,
        frame_interval_seconds=args.frame_interval_seconds,
        frame_start_seconds=args.capture_start,
        frame_end_seconds=args.capture_end,
        frame_width=args.width,
        frame_height=args.height,
    )
    capture = dict(summary["gui_frame_capture"])
    if int(capture["frame_count"]) <= 0:
        raise RuntimeError("SUMO GUI completed without producing video frames.")
    _encode_video(
        ffmpeg=_resolve(args.ffmpeg),
        frames_dir=frames_dir,
        output=video_path,
        fps=args.video_fps,
        flow=config.target_vehicles_per_hour,
        penetration=config.icv_penetration,
    )
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        raise RuntimeError("FFmpeg did not produce a non-empty MP4 artifact.")

    manifest = {
        "schema_version": "v26_sumo_control_demo_video_v1",
        "video_path": str(video_path),
        "video_sha256": _sha256(video_path),
        "video_size_bytes": video_path.stat().st_size,
        "frame_count": int(capture["frame_count"]),
        "video_fps": args.video_fps,
        "video_duration_seconds": int(capture["frame_count"]) / args.video_fps,
        "resolution": [args.width, args.height],
        "traffic_flow_vehicles_per_hour": config.target_vehicles_per_hour,
        "fixed_icv_penetration": config.icv_penetration,
        "seed": config.seed,
        "route_sha256": _sha256(config.path("route_file")),
        "world_model_checkpoint": str(world_model),
        "actor_checkpoint": str(actor),
        "control_semantics": provider.control_semantics,
        "color_legend": {
            "hdv_sumo_native_red": list(HDV_COLOR),
            "icv_outside_control_green": list(ICV_COLOR),
            "icv_roadside_controlled_yellow": list(CONTROLLED_ICV_COLOR),
        },
        "provider_audit": provider.audit(),
        "episode_metrics": {
            key: summary.get(key)
            for key in (
                "actual_vehicle_count",
                "icv_count",
                "hdv_count",
                "arrived_vehicle_count",
                "collision_count",
                "deadlock_count",
                "average_waiting_time",
                "average_delay",
                "joint_model_error_count",
            )
        },
    }
    (output_dir / "video_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record the current v26 roadside Dreamer controller as MP4."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/curriculum/stage_3_fixed_10.yaml"),
    )
    parser.add_argument("--world-model", type=Path, default=DEFAULT_WORLD_MODEL)
    parser.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/visual_demo/v26_stage3_control_seed7_20260816"),
    )
    parser.add_argument(
        "--video-name", default="v26_stage3_1400vph_10pct_seed7.mp4"
    )
    parser.add_argument("--duration", type=float, default=285.0)
    parser.add_argument("--capture-start", type=float, default=100.0)
    parser.add_argument("--capture-end", type=float, default=280.0)
    parser.add_argument("--frame-interval-seconds", type=float, default=0.4)
    parser.add_argument("--video-fps", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--gui-delay-ms", type=int, default=0)
    parser.add_argument(
        "--sumo-binary",
        type=Path,
        default=Path(
            "/home/pc/anaconda3/envs/hdv-dreamer311/bin/sumo-gui"
        ),
    )
    parser.add_argument("--ffmpeg", type=Path, default=DEFAULT_FFMPEG)
    args = parser.parse_args()
    if (
        args.duration <= args.capture_end
        or args.capture_start < 0.0
        or args.capture_end <= args.capture_start
        or args.frame_interval_seconds <= 0.0
        or args.video_fps <= 0.0
        or args.width <= 0
        or args.height <= 0
        or args.gui_delay_ms < 0
    ):
        raise ValueError("Invalid video timing or dimensions.")
    return args


def _prepare_config(config_path: Path, output_dir: Path):
    raw = deepcopy(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    output_dir.mkdir(parents=True, exist_ok=True)
    raw["run_type"] = "v26_stage3_sumo_gui_video"
    raw["traffic_level"] = "high"
    raw["route_generation"] = dict(raw.get("route_generation", {}))
    raw["route_generation"].update(
        {
            "extend_routes_upstream": True,
            "spawn_distance_to_stop_line": 95.0,
            "random_seed": int(raw["seed"]),
        }
    )
    raw["surrogate_safety"] = dict(raw.get("surrogate_safety", {}))
    raw["surrogate_safety"]["range_m"] = 80.0
    raw["metrics"] = dict(raw.get("metrics", {}))
    raw["metrics"]["stuck_duration_threshold_seconds"] = 30
    raw.setdefault("sumo", {})["backend"] = "traci_sumo_gui"
    raw["sumo"]["allow_subprocess_fallback"] = False
    raw["rule_baseline"] = dict(raw.get("rule_baseline", {}))
    overrides = dict(raw["rule_baseline"].get("overrides", {}))
    request = dict(overrides.get("request", {}))
    request["control_zone_distance"] = 80.0
    coordination = dict(overrides.get("coordination", {}))
    coordination.update(
        {
            "joint_control_semantics": V26_CONTROL_SEMANTICS,
            "planning_horizon_seconds": 30.0,
            "joint_residual_maximum_slot_delay_seconds": 8.0,
            "joint_maximum_controlled_icvs": 32,
            "joint_replay_enabled": True,
            "joint_curriculum_stage_id": 3,
            "joint_replay_scenario_id": "v26_stage3_video_p010_seed7",
            "joint_diffusion_mode": "disabled",
        }
    )
    overrides.update({"request": request, "coordination": coordination})
    raw["rule_baseline"]["overrides"] = overrides
    raw["paths"] = dict(raw["paths"])
    raw["paths"].update(
        {
            "route_file": str((output_dir / "traffic.rou.xml").relative_to(ROOT)),
            "generation_summary": str(
                (output_dir / "traffic_generation_summary.json").relative_to(ROOT)
            ),
            "output_dir": str((output_dir / "episode").relative_to(ROOT)),
        }
    )
    config_path = output_dir / "gui_video_input.yaml"
    config_path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    config = load_traffic_config(config_path, ROOT)
    generate_routes(config)
    return config


def _encode_video(
    *,
    ffmpeg: Path,
    frames_dir: Path,
    output: Path,
    fps: float,
    flow: float,
    penetration: float,
) -> None:
    if not ffmpeg.is_file():
        raise FileNotFoundError(f"FFmpeg binary is missing: {ffmpeg}")
    title = (
        f"v26 Roadside Dreamer | {flow:g} veh/h | "
        f"Fixed ICV {penetration:.0%}"
    )
    overlay_path = frames_dir.parent / "video_overlay.ass"
    overlay_path.write_text(
        "\n".join(
            (
                "[Script Info]",
                "ScriptType: v4.00+",
                "PlayResX: 1280",
                "PlayResY: 720",
                "WrapStyle: 2",
                "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding",
                "Style: Header,DejaVu Sans,24,&H00FFFFFF,&H000000FF,&H90000000,"
                "&H90000000,-1,0,0,0,100,100,0,0,3,1,0,7,18,18,12,1",
                "Style: Legend,DejaVu Sans,15,&H00FFFFFF,&H000000FF,&H90000000,"
                "&H90000000,0,0,0,0,100,100,0,0,3,1,0,7,18,18,43,1",
                "[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
                "MarginV, Effect, Text",
                f"Dialogue: 0,0:00:00.00,1:00:00.00,Header,,0,0,0,,{title}",
                "Dialogue: 0,0:00:00.00,1:00:00.00,Legend,,0,0,0,,"
                r"{\c&H2D2DDC&}HDV / SUMO native   "
                r"{\c&H46C800&}ICV approach   "
                r"{\c&H00D7FF&}Roadside-controlled ICV",
                "",
            )
        ),
        encoding="utf-8",
    )
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "warning",
        "-framerate",
        f"{fps:g}",
        "-i",
        str(frames_dir / "frame_%06d.png"),
        "-vf",
        f"ass={overlay_path}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    subprocess.run(command, check=True)


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
