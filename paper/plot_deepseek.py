"""Plot the archived DeepSeek trajectory for the manuscript."""

from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

PAPER = Path(__file__).resolve().parent
HISTORY = (
    PAPER.parent / "projects/pro6000se/deepseek-v4.1-flash/reports/"
    "closeout-20261123/optimization-history.md"
)
RELEASE_ROUND = 41


def read_rounds(stage, count):
    text = HISTORY.read_text(encoding="utf-8")
    section = re.split(r"^## ", text, flags=re.M)
    current = next(part for part in section if part.startswith(stage))
    observations = []
    for row in current.splitlines():
        if not row.startswith("|"):
            continue
        iteration, _, _, throughput, _, _ = [part.strip() for part in row.strip("|").split("|")]
        if iteration.startswith("Baseline"):
            number = 0
        elif re.match(r"^\d", iteration):
            number = int(re.findall(r"\d+", iteration)[-1])
        else:
            continue
        observations.append((number, float(throughput.replace(",", ""))))
    assert len(observations) == count
    assert observations == sorted(observations)
    return observations


def draw_panel(ax, points, title, y_label, color, background, bounds, spacing, annotation):
    ax.set_facecolor(background)
    classic = [(round_no, value) for round_no, value in points if round_no <= RELEASE_ROUND]
    candidates = [(round_no, value) for round_no, value in points if round_no >= RELEASE_ROUND]
    ax.plot(*zip(*classic), color=color, lw=1.6, marker="o", ms=3.1, mec="white", mew=.45)
    ax.plot(*zip(*candidates), color="#a34a19", lw=1.35, ls="--")
    ax.scatter(*zip(*candidates[1:]), color="white", edgecolor="#a34a19", s=15, linewidth=.8, zorder=4)
    ax.scatter(*classic[0], color="white", edgecolor=color, s=24, linewidth=.9, marker="s", zorder=5)
    ax.scatter(*classic[-1], color="#167044", edgecolor="white", s=43, linewidth=.8, marker="D", zorder=5)

    step, caption, offset = annotation
    ax.annotate(
        caption, xy=(step, dict(classic)[step]), xytext=offset, textcoords="offset points",
        fontsize=8.3, color="#27354a", arrowprops={"arrowstyle": "-", "color": "#65758a", "lw": .7},
    )
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10.3)
    ax.set_ylabel(y_label, fontsize=9)
    ax.set_xlim(-1, 51)
    ax.set_ylim(*bounds)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(spacing))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.grid(axis="y", color="#c9d4de", lw=.55, alpha=.73)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.25, color="#647488", length=2.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#6f7e91")
        ax.spines[side].set_linewidth(.65)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    prefill = read_rounds("Prefill", 22)
    decode = read_rounds("Decode", 13)
    assert (prefill[0][1], dict(prefill)[41]) == (18692.26, 24892.34)
    assert (decode[0][1], dict(decode)[41]) == (689.49, 901.94)

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.58))
    fig.subplots_adjust(left=.105, right=.985, top=.865, bottom=.26, wspace=.34)
    draw_panel(
        left, prefill, "(a) Prefill  |  Mean TTFT ≤ 2 s", "Input throughput (tok/s)",
        "#205d92", "#eef5fc", (17500, 28200), 2500, (10, "R10: INT8 Ring", (-8, 18)),
    )
    draw_panel(
        right, decode, "(b) Decode  |  Mean TPOT ≤ 30 ms", "Output throughput (tok/s)",
        "#614388", "#f2f0fa", (590, 1010), 100, (11, "R11: Combined recipe", (-19, 22)),
    )
    fig.text(.54, .15, "Optimization round", ha="center", fontsize=9)
    legend = [
        Line2D([], [], color="#205d92", marker="o", ms=3, label="Historical observation"),
        Line2D([], [], color="#167044", marker="D", ls="none", ms=5, label="Confirmed release"),
        Line2D([], [], color="#a34a19", ls="--", marker="o", mfc="white", ms=4, label="Candidate without joint promotion"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=8.2)
    fig.savefig(PAPER / "figures/deepseek-trajectories.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
