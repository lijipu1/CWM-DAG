#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "docs" / "assets" / "current_system_review_20260815"


def _font_setup() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK TC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _box(ax, x, y, width, height, text, *, color, edge="#24313a", dashed=False):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=color,
        edgecolor=edge,
        linewidth=1.6,
        linestyle="--" if dashed else "-",
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=10,
        color="#182026",
        linespacing=1.35,
    )


def _arrow(ax, x1, y1, x2, y2, *, dashed=False, color="#344955"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 1.6,
            "color": color,
            "linestyle": "--" if dashed else "-",
            "shrinkA": 2,
            "shrinkB": 2,
        },
    )


def build_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 7.4), dpi=180)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ax.text(
        7,
        7.62,
        "当前真正生效的闭环架构（2026-08-15）",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color="#17252f",
    )
    ax.text(
        7,
        7.18,
        "实线：在线生效  ·  虚线：代码存在但当前训练/控制未接入",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#52636c",
    )

    y = 4.65
    _box(ax, 0.25, y, 1.45, 1.15, "SUMO\n路口 82\n混合交通", color="#e6f2f1")
    _box(ax, 2.05, y, 1.65, 1.15, "80 m 感知\n全局/车辆状态\n12 个转向", color="#e6f2f1")
    _box(ax, 4.05, y, 1.75, 1.15, "联合场景编码\n1552 维\n稳定车辆槽位", color="#dcecf5")
    _box(ax, 6.15, y, 1.7, 1.15, "Roadside RSSM\n1536 维隐状态\nJAX DreamerV3", color="#dcecf5")
    _box(ax, 8.2, y, 1.75, 1.15, "联合 Actor-Critic\n32 x 4 意图\n128 维动作", color="#fff0cc")
    _box(ax, 10.3, y, 1.55, 1.15, "法规/时空\n硬投影器\nTTC/PET", color="#f8dfd7")
    _box(ax, 12.2, y, 1.55, 1.15, "确定性纵向\n速度跟踪 +\nSUMO 执行", color="#e8eadf")

    for left, right in ((1.7, 2.05), (3.7, 4.05), (5.8, 6.15), (7.85, 8.2), (9.95, 10.3), (11.85, 12.2)):
        _arrow(ax, left, y + 0.575, right, y + 0.575)

    _box(
        ax,
        0.65,
        1.55,
        2.55,
        1.05,
        "System-2 VLM\n接口已实现；当前无 provider\n非默认指导步数 = 0",
        color="#f2f2f2",
        edge="#a64949",
        dashed=True,
    )
    _box(
        ax,
        4.15,
        1.55,
        2.65,
        1.05,
        "Joint Diffusion WM\n仅有影子/诊断实现\n当前课程配置 mode=disabled",
        color="#f2f2f2",
        edge="#a64949",
        dashed=True,
    )
    _box(
        ax,
        7.8,
        1.55,
        2.65,
        1.05,
        "DreamerV3-Vehicle\n接口与奖励存在\n当前联合闭环未实例化",
        color="#f2f2f2",
        edge="#a64949",
        dashed=True,
    )
    _box(
        ax,
        11.15,
        1.55,
        2.25,
        1.05,
        "HDV\n始终由 SUMO 原生\n跟驰与路权逻辑控制",
        color="#f0e8e8",
        edge="#7f4b4b",
    )

    _arrow(ax, 1.95, 2.60, 8.55, 4.65, dashed=True, color="#a64949")
    _arrow(ax, 5.48, 2.60, 10.85, 4.65, dashed=True, color="#a64949")
    _arrow(ax, 9.12, 2.60, 12.85, 4.65, dashed=True, color="#a64949")
    _arrow(ax, 12.28, 2.60, 12.75, 4.65, color="#7f4b4b")

    ax.text(
        7,
        0.55,
        "因此当前系统应被准确描述为：单个学习型路侧联合策略 + 硬约束时空调度 + 确定性车辆执行器，\n而不是已经完成的 VLM + Diffusion + 路侧 Dreamer + 单车 Dreamer 双智能体系统。",
        ha="center",
        va="center",
        fontsize=11,
        color="#7a2929",
        fontweight="bold",
        linespacing=1.45,
    )
    fig.tight_layout(pad=0.5)
    fig.savefig(ASSET_DIR / "actual_architecture.png", bbox_inches="tight")
    plt.close(fig)


def build_curriculum() -> None:
    stages = list(range(1, 11))
    flows = [400, 800, 1000, 1200, 1400, 1400, 1400, 1400, 1400, 1400]
    penetrations = [10, 10, 10, 10, 10, 20, 40, 60, 80, 100]
    colors = ["#6aa784", "#6aa784", "#e0a83e"] + ["#c9ced1"] * 7

    fig, ax = plt.subplots(figsize=(13.6, 5.8), dpi=180)
    ax.bar(stages, flows, color=colors, edgecolor="#3c4a51", linewidth=0.8)
    for stage, flow, penetration in zip(stages, flows, penetrations):
        ax.text(
            stage,
            flow + 35,
            f"{penetration}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.text(1.5, 190, "历史记录称已晋级\n但属于较早控制语义", ha="center", va="center", fontsize=10, color="white", fontweight="bold")
    ax.text(3, 500, "当前停在阶段 3\n状态：7/100 episode，1/12 pair\n最新 v25 尚未验证", ha="center", va="center", fontsize=9.5, color="#342409", fontweight="bold")
    ax.set_title("十阶段联合课程配置与当前可信进度", fontsize=17, fontweight="bold", pad=20)
    ax.set_xlabel("课程阶段（柱顶为固定 ICV 渗透率）", fontsize=11)
    ax.set_ylabel("目标交通流量（veh/h）", fontsize=11)
    ax.set_xticks(stages)
    ax.set_ylim(0, 1650)
    ax.grid(axis="y", color="#d9dfe2", linewidth=0.7, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.01,
        -0.23,
        "说明：阶段 1/2 的晋级证据产生于更早的控制合同；v23→v24→v25 多次改变控制语义。若以当前 v25 为对象，必须重新建立证据，不能继承旧晋级结论。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        color="#7a2929",
    )
    fig.tight_layout(pad=1.0)
    fig.savefig(ASSET_DIR / "curriculum_progress.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    _font_setup()
    build_architecture()
    build_curriculum()
    print(ASSET_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
