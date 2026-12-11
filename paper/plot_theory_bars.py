"""Render theory-versus-measurement bar charts from the archived Simulation CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PAPER = Path(__file__).resolve().parent
BLUE, GREEN, INK = "#205d92", "#167044", "#495a6b"
BASE = {"facecolor": "#a9b9c9", "edgecolor": "#5e7084", "linewidth": .65}
OPT = {"facecolor": BLUE, "edgecolor": "#174c79", "linewidth": .65}
MODEL = {"facecolor": "#eef0f6", "edgecolor": "#614388", "linewidth": .75, "hatch": "///"}
MEAS = {"facecolor": GREEN, "edgecolor": "#105833", "linewidth": .65}

FA4_LABELS = (
    ("D64 MHA\n512", "D96 MHA\n2K local", "D128 GQA\n2K", "D128 GQA\n8K causal",
     "D256 GQA\n8K local"),
    ("D64 / B1\n512", "D64 / B8\n4K", "D128 / B32\n32K", "D128 / B32\npaged",
     "D256 / B128\npaged"),
)


def records(root, relpath):
    with (root / "simulation" / relpath).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def style(axis, title, ylabel, labels, top):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce4ec", linewidth=.65)
    axis.set_title(title, loc="left", weight="bold", fontsize=10)
    axis.set_ylabel(ylabel)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylim(0, top)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#748297")
    axis.tick_params(axis="both", color="#748297", length=2.5)


def bars(axis, values, offset, width, appearance):
    return axis.bar([x + offset for x in range(len(values))], values, width, **appearance)


def legend(fig, entries, *, y=0.012):
    items = [Patch(label=name, **appearance) for name, appearance in entries]
    fig.legend(handles=items, loc="lower center", bbox_to_anchor=(.52, y),
               ncol=len(items), frameon=False, fontsize=8.5)


def draw_fa4(root):
    data = records(root, "pro6000se/fa4/fa4-pr3109-vs-r15.csv")
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 4.45))
    fig.subplots_adjust(left=.116, right=.985, top=.93, bottom=.17, hspace=.64)
    for axis, phase, labels, title in zip(
        axes, ("prefill", "decode"), FA4_LABELS,
        ("(a) Prefill: selected BF16 shapes", "(b) Decode: selected BF16 shapes"), strict=True,
    ):
        rows = [row for row in data if row["phase"] == phase]
        assert len(rows) == len(labels) == 5
        base = [100 * float(row["sol_us"]) / float(row["pr3109_us"]) for row in rows]
        opt = [100 * float(row["sol_us"]) / float(row["r15_us"]) for row in rows]
        expected = [float(row["r15_of_theory_pct"]) for row in rows]
        assert all(abs(value - target) < 1e-8 for value, target in zip(opt, expected, strict=True))
        style(axis, title, "Speed-of-light\nthroughput (%)", labels, 115)
        axis.set_yticks([0, 25, 50, 75, 100])
        bars(axis, base, -.24, .22, BASE)
        opt_bars = bars(axis, opt, 0, .22, OPT)
        bars(axis, [100] * len(rows), .24, .22, MODEL)
        axis.bar_label(opt_bars, labels=[f"{value:.1f}" for value in opt], padding=2,
                       color=BLUE, fontsize=8)
    legend(fig, [("PR3109 measured", BASE), ("R15 measured", OPT), ("Analytical roofline", MODEL)])
    fig.savefig(PAPER / "figures/fa4-theory-bars.pdf")
    plt.close(fig)


def draw_service(root):
    sources = [
        ("Qwen4 R41", records(root, "pro6000se/qwen4/qwen4-sol-vs-r41.csv"), "baseline", "r41"),
        ("DeepSeek fusion", records(root, "pro6000se/deepseek-v41/dsv41-tp4-baseline-vs-fusion.csv"),
         "baseline", "optimized"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.78))
    fig.subplots_adjust(left=.092, right=.99, top=.88, bottom=.25, wspace=.36)
    for axis, phase, ylabel, top in zip(
        axes, ("Prefill", "Decode"), ("Input (k tok/s)", "Output (k tok/s)"), (130, 14.0), strict=True,
    ):
        groups = []
        for _, rows, base_field, opt_field in sources:
            row, = [point for point in rows if point["phase"] == phase
                    and point["case"].startswith("\u56fa\u5b9a 8K")]
            groups.append(tuple(float(row[name]) / 1000 for name in (base_field, opt_field, "theory")))
        title = ("(a) " if phase == "Prefill" else "(b) ") + phase + " service"
        style(axis, title, ylabel, [source[0] for source in sources], top)
        for column, (offset, appearance) in enumerate(zip((-.25, 0, .25), (BASE, OPT, MODEL), strict=True)):
            values = [pair[column] for pair in groups]
            collection = bars(axis, values, offset, .23, appearance)
            axis.bar_label(collection, labels=[f"{value:.2f}" for value in values],
                           padding=3, fontsize=7.7, color=INK)
    legend(fig, [("Measured baseline", BASE), ("Measured optimized", OPT), ("Analytical reference", MODEL)])
    fig.savefig(PAPER / "figures/service-theory-bars.pdf")
    plt.close(fig)


def draw_kimi(root):
    four, = [row for row in records(root, "results/agentx-4node-mean-sla.csv")
             if row["concurrency"] == "373"]
    two = records(root, "results/agentx-2node-mean-sla.csv")
    one, = [row for row in two if row["mode"] == "1p1d" and row["concurrency"] == "165"]
    replica, = [row for row in two if row["mode"] == "tp8x2" and row["concurrency"] == "111"]
    one_measured, = [row for row in records(root, "results/agentx-2node-1p1d-measured.csv")
                     if row["concurrency"] == "165"]
    replica_measured, = [row for row in records(root, "results/agentx-2node-dual-tp8-measured.csv")
                         if row["concurrency"] == "111"]
    observed = [float(four["measured_tok_s_gpu"]), float(one_measured["tok_s_gpu"]),
                float(replica_measured["tok_s_gpu"])]
    modeled = [float(row["tok_s_gpu"]) for row in (four, one, replica)]
    fig, axis = plt.subplots(figsize=(6.8, 2.75))
    fig.subplots_adjust(left=.11, right=.985, top=.90, bottom=.29)
    style(axis, "Kimi AgentX at matched client concurrency", "Output tokens/s/GPU",
          ["Four-node 2P2D\nC373", "Two-node 1P1D\nC165", "Two TP8 replicas\nC111"], 370)
    measured = bars(axis, observed, -.18, .32, MEAS)
    reference = bars(axis, modeled, .18, .32, MODEL)
    for series, values in ((measured, observed), (reference, modeled)):
        axis.bar_label(series, labels=[f"{value:.1f}" for value in values],
                       padding=3, fontsize=8.5, color=INK)
    legend(fig, [("Measured service", MEAS), ("Two-window replay mean", MODEL)])
    fig.savefig(PAPER / "figures/kimi-simulation-bars.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, default=PAPER.parent.parent / "Simulation")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    draw_fa4(args.simulation)
    draw_service(args.simulation)
    draw_kimi(args.simulation)
