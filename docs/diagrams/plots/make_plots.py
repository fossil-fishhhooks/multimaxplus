"""Generate runtime, speedup, and standard-problem accuracy figures.

Usage: python docs/diagrams/plots/make_plots.py DATA [OUTPUT]
OUTPUT defaults to this folder. Input directories contain CSVs and settings.json.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "original": "Original mumax⁺ · 1 GPU",
    "normal": "multimax⁺ · 1 GPU",
    "exact2": "multimax⁺ · 2 GPUs",
    "extrapolated2": "multimax⁺ · 2 GPUs + extrapolation",
}
COLORS = ["#b4bac2", "#84b9f3", "#1b64be", "#009e73"]


def datasets(data, filename):
    paths = [data / filename] if (data / filename).exists() else sorted(data.rglob(filename))
    result = []
    for path in paths:
        settings = path.with_name("settings.json")
        if not settings.exists():
            continue
        config = json.loads(settings.read_text())
        if config.get("near"):
            continue
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        result.append((path, config, rows))
    return result


def title(settings, grid=None):
    case = settings["case"]
    name = {"standard4a": "SP4 · field 1", "standard4b": "SP4 · field 2"}.get(case, f"Synthetic {case}")
    grid = grid or "x".join(map(str, settings["grid"]))
    precision = {"SINGLE": "Single precision", "DOUBLE": "Double precision"}.get(settings.get("precision"), "Precision unrecorded")
    return f"{name} · {precision}\n{grid.replace('x', '×')}"


def style(ax):
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(left=False, bottom=False)
    ax.set_axisbelow(True)


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=200, facecolor="white")
    fig.savefig(output / f"{name}.svg", facecolor="white")
    plt.close(fig)


def legend(fig, modes):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[list(LABELS).index(mode)]) for mode in modes]
    fig.legend(handles, [LABELS[mode] for mode in modes], loc="upper left",
               bbox_to_anchor=(.035, .87), ncol=2, frameon=False, fontsize=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    timing = [(p, s, rows) for p, s, rows in datasets(args.data, "timings.csv")
              if not s["case"].startswith("standard4")]
    accuracy = datasets(args.data, "errors.csv")
    for path, settings, rows in accuracy:
        limit = settings.get("max_error")
        if limit is not None and any(float(row["max_error"]) > limit
                                     for row in rows if row["comparison"] == "fine_reference"):
            parser.error(f"Accuracy validation failed in {path}; resolve it before generating performance plots")
    if not timing:
        parser.error("Need performance timing CSVs with their settings.json files")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    panels, export = [], []
    for path, settings, rows in timing:
        for grid in dict.fromkeys(row["grid"] for row in rows):
            groups = {}
            for mode in LABELS:
                batches = [float(r["ms_per_step"]) for r in rows if r["grid"] == grid and r["mode"] == mode]
                if batches:
                    groups[mode] = batches
            panels.append((settings, grid, groups))
        for row in rows:
            if row["mode"] in LABELS:
                export.append(dict(source=str(path.relative_to(args.data)), case=settings["case"], precision=settings.get("precision", "unrecorded"),
                                   dt_ps=settings["dt_ps"], **row))
    columns = min(4, len(panels))
    lines = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(lines, columns, figsize=(max(12, 3.6 * columns), 3.5 * lines + 2), squeeze=False)
    fig.subplots_adjust(left=.04, right=.98, top=.68, bottom=.12, hspace=.55, wspace=.25)
    fig.text(.04, .96, "Time per simulation step", fontsize=19, weight="semibold", va="top")
    fig.text(.04, .90, "Milliseconds per Fehlberg step. Lower is better; each panel has its own scale.", color="#666666", fontsize=10)
    legend(fig, LABELS)
    for ax, (settings, grid, groups) in zip(axes.flat, panels):
        maximum = max(max(values) for values in groups.values())
        for i, (mode, batches) in enumerate(groups.items()):
            median = statistics.median(batches)
            ax.bar(i, median, width=.72, color=COLORS[list(LABELS).index(mode)])
            ax.errorbar(i, median, yerr=[[median - min(batches)], [max(batches) - median]],
                        color="#333333", capsize=2, fmt="none", linewidth=.7)
            ax.text(i, max(batches) + .025 * maximum, f"{median:.2f}", ha="center", fontsize=10)
        style(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylim(0, maximum * 1.17)
        ax.set_title(title(settings, grid), fontsize=12, pad=16)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.text(.04, .025, "Batch medians; whiskers show the observed range.", fontsize=9, color="#666666")
    save(fig, args.output, "01_timestep_time")

    baselines = ("original", "normal") if any("original" in groups for _, _, groups in panels) else ("normal",)
    fig, axes = plt.subplots(1, len(baselines), figsize=(14, 5.5), squeeze=False)
    fig.subplots_adjust(left=.05, right=.98, top=.66, bottom=.20, wspace=.2)
    fig.text(.04, .96, "Simulation speedup", fontsize=19, weight="semibold", va="top")
    legend(fig, ("normal", "exact2", "extrapolated2"))
    modes = ("normal", "exact2", "extrapolated2")
    for ax, baseline in zip(axes.flat, baselines):
        for i, (_, _, groups) in enumerate(panels):
            for j, mode in enumerate(modes):
                if baseline not in groups or mode not in groups:
                    continue
                value = statistics.median(groups[baseline]) / statistics.median(groups[mode])
                x = i + (j - 1) * .25
                ax.bar(x, value, width=.23, color=COLORS[list(LABELS).index(mode)])
                ax.text(x, value, f"{value:.2f}×", ha="center", va="bottom", fontsize=8)
        ax.axhline(1, color="#666666", linewidth=.8)
        ax.set_xticks(range(len(panels)), [title(s, g) for s, g, _ in panels], fontsize=9)
        ax.set_title(f"Compared with {LABELS[baseline]}", loc="left", fontsize=12, pad=18)
        style(ax)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    fig.text(.04, .025, "1.0× marks equal performance.", fontsize=9, color="#666666")
    save(fig, args.output, "02_speedup")

    standard = [(p, s, r) for p, s, r in accuracy if s["case"].startswith("standard4")]
    if standard:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        fig.subplots_adjust(left=.12, right=.97, top=.85, bottom=.15)
        for _, settings, rows in standard:
            rows = [r for r in rows if r["mode"] == "extrapolated" and r["comparison"] == "fine_reference"
                    and float(r["dt_ps"]) == float(settings["base_dt_ps"])]
            rows.sort(key=lambda r: float(r["time_ps"]))
            ax.plot([float(r["time_ps"]) for r in rows],
                    [max(float(r["max_error"]), 1e-16) for r in rows],
                    "o-", label=title(settings).split("\n")[0])
        ax.set_title("Standard Problem 4 · extrapolation accuracy", loc="left", pad=16)
        ax.set_xlabel("Simulation time (ps)")
        ax.set_ylabel("Maximum magnetization vector error")
        ax.set_yscale("log")
        style(ax)
        ax.legend(frameon=False)
        save(fig, args.output, "03_standard_problem_accuracy")

    with (args.output / "plot_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(export[0]))
        writer.writeheader()
        writer.writerows(export)
    manifest = {"input": str(args.data.resolve()),
                "timing": [str(p.relative_to(args.data)) for p, _, _ in timing],
                "accuracy": [str(p.relative_to(args.data)) for p, _, _ in standard],
                "errorbars": "Full observed batch range"}
    (args.output / "plot_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated figures and source table in {args.output}")


if __name__ == "__main__":
    main()
