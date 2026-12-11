"""Render the four-node Kimi analytic replay versus measured AgentX points."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PAPER = Path(__file__).resolve().parent
BLUE, PURPLE, GREEN, INK = "#205d92", "#614388", "#167044", "#485569"


def load_points(simulation):
    path = simulation / "simulation/results/agentx-4node-mean-sla.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {int(row["concurrency"]): row for row in csv.DictReader(stream)}
    assert rows[363]["status"] == "pass" and rows[364]["status"] == "fail"
    assert max(float(rows[373][key]) for key in ("a_ttft_mean_s", "b_ttft_mean_s")) > 10
    assert float(rows[373]["measured_ttft_mean_s"]) < 10
    # Focus on the frontier and show only recorded measurements.
    return [row for concurrent, row in sorted(rows.items()) if 320 <= concurrent <= 392]


def configure(axis, background, title, ylabel):
    axis.set_facecolor(background)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#cad5df", lw=.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#738096")
    axis.tick_params(length=3, color="#738096")
    axis.set_title(title, loc="left", weight="bold", fontsize=10)
    axis.set_ylabel(ylabel, fontsize=9)
    axis.set_xlim(318, 394)
    axis.set_xticks([320, 340, 360, 380])
    axis.axvline(373, color="#778498", lw=.9, ls=":")


def render(simulation):
    rows = load_points(simulation)
    x = [int(row["concurrency"]) for row in rows]
    fig, (ttft, output) = plt.subplots(1, 2, figsize=(6.8, 2.65))
    fig.subplots_adjust(left=.095, right=.975, top=.88, bottom=.27, wspace=.40)
    configure(ttft, "#eef5fc", "(a) Time to first token", "Mean TTFT (s)")
    configure(output, "#f2f0fa", "(b) Output throughput", "Output tokens/s/GPU")
    for key, linestyle in (("a_ttft_mean_s", "-"), ("b_ttft_mean_s", "--")):
        ttft.plot(x, [float(row[key]) for row in rows], color=BLUE, lw=1.2, ls=linestyle)
    ttft.axhline(10, color="#a34a19", lw=.9, ls="-.")
    ttft.text(320, 10.55, "10 s gate", color="#a34a19", fontsize=8)
    output.plot(x, [float(row["tok_s_gpu"]) for row in rows], color=PURPLE, lw=1.2)
    for axis, key in ((ttft, "measured_ttft_mean_s"), (output, "measured_tok_s_gpu")):
        measured = [(int(row["concurrency"]), float(row[key])) for row in rows if row[key]]
        axis.scatter(*zip(*measured), s=21, facecolor=GREEN, edgecolor="white", linewidth=.6, zorder=5)
    ttft.set_ylim(0, 20)
    output.set_ylim(180, 348)
    output.annotate("C373", (373, 234.94), xytext=(-16, -18), textcoords="offset points",
                    color=INK, fontsize=8,
                    arrowprops={"arrowstyle": "-", "color": INK, "lw": .6})
    fig.text(.535, .148, "Client concurrency", ha="center", fontsize=9)
    items = [
        Line2D([], [], color=BLUE, label="Window A"),
        Line2D([], [], color=BLUE, ls="--", label="Window B"),
        Line2D([], [], color=PURPLE, label="Two-window mean output"),
        Line2D([], [], color=GREEN, marker="o", ls="none", label="Measured"),
    ]
    fig.legend(handles=items, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(PAPER / "figures/simulation-agentx.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, default=PAPER.parent.parent / "Simulation")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    render(args.simulation)
