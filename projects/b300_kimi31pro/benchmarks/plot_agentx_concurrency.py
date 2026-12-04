#!/usr/bin/env python3
"""Plot measured AgentX tradeoffs and locate the feasible Pareto knee."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def knee(points):
    feasible = [p for p in points if p["status"] == "pass"]
    front = []
    for point in sorted(feasible, key=lambda p: (p["tok_s_user"], p["tok_s_gpu"]), reverse=True):
        if not front or point["tok_s_gpu"] > front[-1]["tok_s_gpu"]:
            front.append(point)
    if len(front) < 3:
        return None
    fast, dense = front[0], front[-1]
    x_span = fast["tok_s_user"] - dense["tok_s_user"]
    y_span = dense["tok_s_gpu"] - fast["tok_s_gpu"]
    if x_span <= 0 or y_span <= 0:
        return None

    def above_chord(p):
        return ((p["tok_s_user"] - dense["tok_s_user"]) / x_span
                + (p["tok_s_gpu"] - fast["tok_s_gpu"]) / y_span - 1)

    bend = max(front[1:-1], key=above_chord)
    return bend if above_chord(bend) > 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--series", nargs=2, action="append", required=True,
                        metavar=("LABEL", "POINTS_JSON"))
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for label, path in args.series:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        points = sorted(
            (p for p in data["points"] if p["status"] in {"pass", "fail"}
             and p["tok_s_user"] is not None and p["tok_s_gpu"] is not None),
            key=lambda p: p["concurrency"],
        )
        if not points:
            continue
        line, = ax.plot([p["tok_s_user"] for p in points], [p["tok_s_gpu"] for p in points],
                        label=label, alpha=.85)
        for point in points:
            passed = point["status"] == "pass"
            xy = point["tok_s_user"], point["tok_s_gpu"]
            ax.scatter(*xy, marker="o" if passed else "x", color=line.get_color())
            ax.annotate(f"C{point['concurrency']}", xy, xytext=(5, 6),
                        textcoords="offset points", fontsize=8)
        bend = knee(points)
        if bend:
            ax.scatter(bend["tok_s_user"], bend["tok_s_gpu"], s=180, marker="*",
                       color=line.get_color(), zorder=5)
        print(json.dumps({"series": label, "measured_points": len(points),
                          "knee_concurrency": bend["concurrency"] if bend else None}))
    if not ax.lines:
        parser.error("No measured points with both axes")
    ax.set(xlabel="Output tokens/s/user (AgentX mean)", ylabel="Output tokens/s/GPU",
           title="AgentX throughput tradeoff")
    ax.text(.01, .02, "Circle: passes mean SLA · Cross: fails · Star: feasible knee",
            transform=ax.transAxes, fontsize=9)
    ax.grid(alpha=.2)
    ax.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=190)


if __name__ == "__main__":
    main()
