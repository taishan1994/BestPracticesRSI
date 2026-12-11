"""Reproduce manuscript plots from the archived Dashboard trajectory records."""

from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

PAPER = Path(__file__).resolve().parent
PROJECTS = PAPER.parent / "projects"
FIGURES = PAPER / "figures"
BLUE, PURPLE, GREEN, ORANGE = "#205d92", "#614388", "#167044", "#a34a19"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_tracks(project):
    archive = PROJECTS / project / "observability"
    history = read_json(archive / "trajectory.json")
    for track in history["tracks"]:
        points = []
        for label, point in zip(history["stages"], track["points"], strict=True):
            if point and point.get("id"):
                record = read_json(archive / "iterations" / (point["id"] + ".json"))
                value = record["metrics"][track["metric"]]
                assert isinstance(value, (int, float)), (point["id"], value)
                points.append((label, record["round"], value, record["status"]))
        yield track, points


def style(axis, ylabel, background="#f3f6fb"):
    axis.set_facecolor(background)
    axis.set_ylabel(ylabel)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#ced8e2", linewidth=.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#708096")
    axis.tick_params(length=3, color="#708096")


def curve(axis, points, color, *, marker="o", linestyle="-", label=None):
    if points:
        x, y = zip(*points)
        axis.plot(x, y, color=color, marker=marker, linestyle=linestyle,
                  linewidth=1.25, markersize=3.3, markeredgewidth=.55,
                  markeredgecolor="white", label=label)


def legend(fig, items, columns):
    fig.legend(handles=items, loc="lower center", ncol=columns, frameon=False, fontsize=8.5)


def key(label, color, marker="o", linestyle="-", *, hollow=False):
    return Line2D([], [], color=color, marker=marker, linestyle=linestyle,
                  linewidth=1.25, markersize=4.5,
                  markerfacecolor="white" if hollow else color, label=label)


def draw_qwen():
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.55))
    figure.subplots_adjust(left=.113, right=.983, top=.84, bottom=.27, wspace=.45)
    tracks = list(read_tracks("pro6000_qwen3_35b_a3b"))
    assert len(tracks) == 2
    for index, (axis, (_, rows), color, title, ylabel) in enumerate(zip(
        axes, tracks, (BLUE, PURPLE), ("(a) Prefill", "(b) Decode"),
        ("Input tokens/s", "Output tokens/s"), strict=True,
    )):
        style(axis, ylabel, ("#eef5fc", "#f2f0fa")[index])
        axis.set_title(title, loc="left", weight="bold")
        assert len(rows) == 44 and round(rows[-2][2], 2) == (36244.36, 2461.68)[index]
        for cache_on in (True, False):
            points = []
            for label, _, value, status in rows:
                match = re.search(r"R(\d+)", label)
                round_no = int(match[1]) if match else 31.65
                if (round_no <= 31) == cache_on:
                    points.append((round_no, value))
                    if status == "not_promoted":
                        axis.scatter(round_no, value, s=17, marker="o", facecolors="white",
                                     edgecolors=ORANGE, linewidths=.75, zorder=4)
            curve(axis, points, color)
        axis.axvline(31.35, color="#6e7887", linestyle=":", linewidth=.9)
        axis.scatter(41, rows[-2][2], s=32, marker="D", color=GREEN, edgecolors="white", zorder=5)
        axis.set_xticks(range(0, 43, 10))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    figure.text(.54, .15, "Optimization round", ha="center")
    legend(figure, [key("Historical observation", BLUE), key("Unpromoted", ORANGE, "o", "none", hollow=True),
                    key("Selected R41", GREEN, "D", "none")], 3)
    figure.savefig(FIGURES / "qwen-trajectories.pdf")
    plt.close(figure)


def draw_fa4():
    figure, axis = plt.subplots(figsize=(6.8, 2.65))
    figure.subplots_adjust(left=.13, right=.985, top=.94, bottom=.28)
    style(axis, "Geometric mean speedup")
    axis.axhline(1, color="#7a8493", linewidth=.8, linestyle=":")
    tracks = list(read_tracks("FA4"))
    assert len(tracks) == 2
    # Same-frequency R15 values from the separate acceptance archive.
    for (_, rows), color, value in zip(tracks, (BLUE, PURPLE), (1.0406, 1.2100), strict=True):
        assert len(rows) == 15 and rows[-1][1] == 15
        curve(axis, [(round_no, speedup) for _, round_no, speedup, _ in rows], color)
        axis.scatter(17.7, value, s=37, color=color, marker="D", edgecolors="white", zorder=5)
    axis.axvline(16.3, color="#6e7887", linestyle=":", linewidth=.8)
    axis.set_ylim(.96, 1.24)
    axis.set_xticks([0, 3, 6, 9, 12, 15, 17.7], ["R0", "R3", "R6", "R9", "R12", "R15", "R15 retest"])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}×"))
    legend(figure, [key("Forward trajectory", BLUE), key("Decode trajectory", PURPLE),
                    key("Separate same-clock retest", "#415163", "D", "none")], 3)
    figure.savefig(FIGURES / "fa4-trajectory.pdf")
    plt.close(figure)


def draw_kld():
    figure, axis = plt.subplots(figsize=(6.8, 2.85))
    figure.subplots_adjust(left=.109, right=.98, top=.94, bottom=.30)
    style(axis, "Geometric mean steps/s")
    groups = {
        "kld-se-gpu3-v3-omp4": ("GPU 3, early", "#64748b"),
        "kld-se-gpu3-v3-torch211": ("GPU 3, PyTorch 2.11", BLUE),
        "kld-se-gpu0-v3-torch211": ("GPU 0, PyTorch 2.11", PURPLE),
        "kld-se-gpu0-v3-l2-sweep": ("GPU 0, L2-controlled retests", GREEN),
    }
    for track, rows in read_tracks("pro6000_KLD"):
        group = track["comparison_key"]
        if track["metric"] != "throughput_tok_s" or group not in groups:
            continue
        _, color = groups[group]
        if group.endswith("l2-sweep"):
            assert len(rows) == 10
            curve(axis, [(round_no, steps) for _, round_no, steps, _ in rows],
                  color, marker="D", linestyle="none")
        else:
            curve(axis, [(round_no, steps) for _, round_no, steps, _ in rows], color)
            if group == "kld-se-gpu0-v3-torch211":
                point = next((round_no, steps) for _, round_no, steps, _ in rows if round_no == 184)
                axis.annotate("R184", point, xytext=(-8, -26), textcoords="offset points",
                              color=PURPLE, arrowprops={"arrowstyle": "-", "color": PURPLE, "lw": .7})
    axis.set_xticks([0, 50, 100, 150, 200, 250])
    axis.set_ylim(0, 3200)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.set_xlabel("Optimization or retest round")
    handles = [key(label, color, "D" if name.endswith("l2-sweep") else "o",
                   "none" if name.endswith("l2-sweep") else "-")
               for name, (label, color) in groups.items()]
    legend(figure, handles, 2)
    figure.savefig(FIGURES / "kimi-linear-trajectory.pdf")
    plt.close(figure)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42})
    draw_qwen()
    draw_fa4()
    draw_kld()
