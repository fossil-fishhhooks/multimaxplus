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
    notes = []
    for _, config, _ in timing:
        models = [line.split(",")[0] for line in config.get("gpu", "").splitlines()]
        hardware = f"{len(models)}× {models[0]}" if models and len(set(models)) == 1 else ", ".join(models)
        start = (6 + config.get("warmup", 0)) * config["dt_ps"]
        end = start + config.get("steps", 0) * config.get("batches", 0) * config["dt_ps"]
        notes.append(f"{hardware} · dt = {config['dt_ps']:g} ps · timed evolution {start:g}–{end:g} ps")
    caption = " / ".join(dict.fromkeys(notes))
    columns = min(4, len(panels))
    lines = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(lines, columns, figsize=(max(12, 3.6 * columns), 3.5 * lines + 2), squeeze=False)
    fig.subplots_adjust(left=.04, right=.98, top=.68, bottom=.12, hspace=.55, wspace=.25)
    fig.text(.04, .96, "Time per simulation step", fontsize=19, weight="semibold", va="top")
    fig.text(.04, .90, "Milliseconds per Fehlberg step. Lower is better; each panel has its own scale.", color="#666666", fontsize=10)
    available = [mode for mode in LABELS if any(mode in groups for _, _, groups in panels)]
    legend(fig, available)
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
    fig.text(.04, .025, caption + "\nBatch medians; whiskers show the observed range.", fontsize=8.5, color="#666666")
    save(fig, args.output, "01_timestep_time")

    baselines = ("original", "normal") if any("original" in groups for _, _, groups in panels) else ("normal",)
    fig, axes = plt.subplots(1, len(baselines), figsize=(14, 5.5), squeeze=False)
    fig.subplots_adjust(left=.05, right=.98, top=.66, bottom=.20, wspace=.2)
    fig.text(.04, .96, "Simulation speedup", fontsize=19, weight="semibold", va="top")
    modes = ("normal", "exact2", "extrapolated2") if "original" in baselines else ("exact2", "extrapolated2")
    legend(fig, modes)
    for ax, baseline in zip(axes.flat, baselines):
        for i, (_, _, groups) in enumerate(panels):
            for j, mode in enumerate(modes):
                if baseline not in groups or mode not in groups:
                    continue
                value = statistics.median(groups[baseline]) / statistics.median(groups[mode])
                x = i + (j - (len(modes) - 1) / 2) * .30
                ax.bar(x, value, width=.28, color=COLORS[list(LABELS).index(mode)])
                ax.text(x, value, f"{value:.2f}×", ha="center", va="bottom", fontsize=11)
        ax.axhline(1, color="#666666", linewidth=.8)
        ax.set_xticks(range(len(panels)), [title(s, g) for s, g, _ in panels], fontsize=9)
        ax.set_title(f"Compared with {LABELS[baseline]}", loc="left", fontsize=12, pad=18)
        style(ax)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    fig.text(.04, .025, caption + "\n1.0× marks equal performance.", fontsize=8.5, color="#666666")
    save(fig, args.output, "02_speedup")

    accuracy_rows = []
    for path, settings, rows in accuracy:
        if not rows:
            continue
        endpoint = max(float(row["time_ps"]) for row in rows)
        dt = float(settings["base_dt_ps"])
        for mode in ("exact", "extrapolated"):
            selected = [row for row in rows if row["mode"] == mode
                        and row["comparison"] == "fine_reference"
                        and float(row["dt_ps"]) == dt and float(row["time_ps"]) == endpoint]
            if len(selected) != 1:
                raise ValueError(f"Expected one accuracy result for {mode} in {path}")
            accuracy_rows.append(dict(source=str(path.relative_to(args.data)),
                case=settings["case"], grid="x".join(map(str, settings["grid"])),
                precision=settings.get("precision", "unrecorded"), time_ps=endpoint,
                dt_ps=dt, reference_dt_ps=min(float(row["dt_ps"]) for row in rows if row["mode"] == "exact"),
                mode=mode, max_error=float(selected[0]["max_error"]),
                rms_error=float(selected[0]["rms_error"])))
    if accuracy_rows:
        cases = list(dict.fromkeys(row["source"] for row in accuracy_rows))
        cases.sort(key=lambda source: (
            not next(row for row in accuracy_rows if row["source"] == source)["case"].startswith("standard4"),
            source))
        fig, ax = plt.subplots(figsize=(11, 5.5))
        fig.subplots_adjust(left=.11, right=.97, top=.70, bottom=.20)
        fig.text(.04, .96, "Accuracy against a finer exact reference", fontsize=19,
                 weight="semibold", va="top")
        fig.text(.04, .90, "Maximum magnetization vector error. Lower is better.", color="#666666", fontsize=10)
        handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (COLORS[2], COLORS[3])]
        fig.legend(handles, ["Exact demag", "Checked extrapolation"], loc="upper left",
                   bbox_to_anchor=(.035, .86), ncol=2, frameon=False)
        labels = []
        for i, case in enumerate(cases):
            group = [row for row in accuracy_rows if row["source"] == case]
            example = group[0]
            case = example["case"]
            name = {"standard4a": "SP4 · field 1", "standard4b": "SP4 · field 2"}.get(case,
                   example["grid"].replace("x", "×") + " · 3D relaxation")
            labels.append(f"{name}\n{example['time_ps']:g} ps")
            for j, mode in enumerate(("exact", "extrapolated")):
                row = next(row for row in group if row["mode"] == mode)
                value = max(row["max_error"], 1e-16)
                x = i + (j - .5) * .30
                ax.bar(x, value, bottom=1e-16, width=.28, color=(COLORS[2], COLORS[3])[j])
                ax.text(x, value * 1.5, f"{value:.1e}", ha="center", fontsize=10)
        ax.set_yscale("log")
        ax.set_xticks(range(len(cases)), labels, fontsize=10)
        ax.set_ylabel("Maximum vector error")
        ax.set_ylim(min(max(row["max_error"], 1e-16) for row in accuracy_rows) / 10,
                    max(row["max_error"] for row in accuracy_rows) * 20)
        style(ax)
        ax.grid(axis="y", alpha=.15)
        descriptions = {
            f"{row['precision'].capitalize()} precision · dt = {row['dt_ps']:g} ps · "
            f"exact reference dt = {row['reference_dt_ps']:g} ps" for row in accuracy_rows}
        fig.text(.04, .035, " / ".join(sorted(descriptions)), fontsize=9, color="#666666")
        save(fig, args.output, "03_accuracy")
        with (args.output / "accuracy_data.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(accuracy_rows[0]))
            writer.writeheader()
            writer.writerows(accuracy_rows)

    with (args.output / "plot_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(export[0]))
        writer.writeheader()
        writer.writerows(export)
    manifest = {"input": str(args.data.resolve()),
                "timing": [str(p.relative_to(args.data)) for p, _, _ in timing],
                "accuracy": [str(p.relative_to(args.data)) for p, _, _ in accuracy],
                "settings": {str(p.relative_to(args.data)): config for p, config, _ in timing + accuracy},
                "errorbars": "Full observed batch range"}
    (args.output / "plot_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated figures and source table in {args.output}")


if __name__ == "__main__":
    main()
