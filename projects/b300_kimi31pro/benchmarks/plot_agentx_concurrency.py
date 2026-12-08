#!/usr/bin/env python3
"""Plot measured AgentX tradeoffs and locate the feasible Pareto knee."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox


def e2e_interactivity(point, points_path):
    if point.get("tok_s_user_e2e_p90") is not None:
        return point["tok_s_user_e2e_p90"]
    # Search indexes written before this metric was retained still have the raw profile.
    relative_summary = point.get("summary")
    if relative_summary is None:
        return None
    run_dir = points_path.parent / Path(relative_summary).parent
    profile = run_dir / "aiperf_artifacts" / "profile_export_aiperf.json"
    if not profile.is_file():
        return None
    metric = json.loads(profile.read_text(encoding="utf-8")).get("e2e_normalized_interactivity_p90", {})
    if metric.get("unit") != "tokens/sec/user":
        return None
    return metric.get("avg")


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


def annotate_points(fig, ax, labels):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    radius = renderer.points_to_pixels(6)
    occupied = [ax.get_legend().get_window_extent(renderer)]
    for xy, _, _ in labels:
        x, y = ax.transData.transform(xy)
        occupied.append(Bbox.from_extents(x - radius, y - radius, x + radius, y + radius))
    offsets = ((7, 8), (7, -15), (-31, 8), (-31, -15), (7, 19), (7, -26), (-31, 25),
               (20, 8), (20, -15), (-43, 8), (-43, -15), (20, 25), (20, -30))
    offsets += tuple((x, y) for y in (36, -42, 49, -55, 62, -68, 75, -81)
                     for x in (7, 31, -34, 55, -58, 79, -82))
    for xy, name, color in labels:
        annotation = ax.annotate(
            name, xy, xytext=offsets[0], textcoords="offset points", fontsize=8, color=color,
            arrowprops={"arrowstyle": "-", "color": color, "alpha": .55, "lw": 0.6, "shrinkB": 4},
        )
        annotation.set_in_layout(False)
        for offset in offsets:
            annotation.set_position(offset)
            annotation.update_positions(renderer)
            bounds = Text.get_window_extent(annotation, renderer).expanded(1.08, 1.16)
            if (ax.bbox.contains(bounds.x0, bounds.y0) and ax.bbox.contains(bounds.x1, bounds.y1)
                    and not any(bounds.overlaps(previous) for previous in occupied)):
                occupied.append(bounds)
                break
        else:
            annotation.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--series", nargs=2, action="append", required=True,
                        metavar=("LABEL", "POINTS_JSON"),
                        help="Repeat a label to combine points from the same deployment")
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    labels = []
    points_by_series = {}
    for label, path in args.series:
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        points = points_by_series.setdefault(label, [])
        skipped = []
        for point in data["points"]:
            if point["status"] not in {"pass", "fail"}:
                continue
            interactivity = e2e_interactivity(point, source)
            if interactivity is None or point.get("tok_s_gpu") is None:
                skipped.append(point["concurrency"])
                continue
            points.append(dict(point, tok_s_user=interactivity))
        if skipped:
            print(json.dumps({"series": label, "missing_plot_metrics_at": skipped}))
    for label, points in points_by_series.items():
        if not points:
            continue
        points.sort(key=lambda point: point["concurrency"])
        line, = ax.plot([p["tok_s_user"] for p in points], [p["tok_s_gpu"] for p in points],
                        label=label, alpha=.85)
        for point in points:
            passed = point["status"] == "pass"
            xy = point["tok_s_user"], point["tok_s_gpu"]
            ax.scatter(*xy, marker="o" if passed else "x", color=line.get_color())
            labels.append((xy, f"C{point['concurrency']}", line.get_color()))
        bend = knee(points)
        if bend:
            ax.scatter(bend["tok_s_user"], bend["tok_s_gpu"], s=180, marker="*",
                       color=line.get_color(), zorder=5)
        print(json.dumps({"series": label, "measured_points": len(points),
                          "knee_concurrency": bend["concurrency"] if bend else None}))
    if not ax.lines:
        parser.error("No measured points with both axes")
    ax.set(xlabel="Output tokens/s/user (AgentX E2E normalized interactivity P90)", ylabel="Output tokens/s/GPU",
           title="AgentX throughput tradeoff")
    ax.margins(y=.08)
    ax.grid(alpha=.2)
    handles, _ = ax.get_legend_handles_labels()
    markers = [Line2D([], [], marker=marker, linestyle="none", color="0.35", label=label)
               for marker, label in (("o", "Meets mean SLA"), ("x", "Exceeds mean SLA"),
                                     ("*", "Pareto knee"))]
    ax.legend(handles=handles + markers, loc="best", fontsize=9)
    annotate_points(fig, ax, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=190)


if __name__ == "__main__":
    main()
