import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from .config import FAMILIES, FIGURES, GENERATORS, LABELS, TABLES
from .metrics import auc

INK = "#111827"
MUTED = "#6b7280"
GRID = "#eceef1"
AXIS = "#d5d9df"
QUIET = "#c3c8d0"
ABSENT = "#ffffff"
BLUE = "#0072b2"
ORANGE = "#d55e00"
BLUE_TINT = "#8fc1e3"
ORANGE_TINT = "#f0b48a"
TASKS = {"detection": BLUE, "attribution": ORANGE}
RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#eaf2f8", "#dcebf5", "#b9d9ee", "#8fc1e3", "#3d94c7", "#0072b2", "#004c78"]
)
RAMP.set_bad(ABSENT)


def theme():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": MUTED,
            "axes.labelsize": 10,
            "axes.labelpad": 7,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.titlepad": 10,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "ytick.major.size": 0,
            "xtick.major.width": 0.8,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )


def save(figure, name):
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png")
    plt.show()


def _task_legend(figure, anchor=(0.5, 1.0)):
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=7, color=color, label=task.capitalize())
        for task, color in TASKS.items()
    ]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=anchor, ncols=2, handletextpad=0.3)


def labelled_pairs(pairs):
    figure, axes = plt.subplots(3, 3, figsize=(10.4, 6.4), sharex=True, layout="constrained")
    figure.get_layout_engine().set(w_pad=0.18, h_pad=0.12)
    for axis, generator in zip(axes.ravel(), GENERATORS):
        group = pairs[pairs["generator"] == generator].sort_values("table", ascending=False).reset_index(drop=True)
        axis.grid(axis="x")
        axis.set_axisbelow(True)
        low = group[["detection", "attribution"]].min(axis=1)
        high = group[["detection", "attribution"]].max(axis=1)
        axis.hlines(group.index, low, high, color=QUIET, linewidth=1.4, zorder=2)
        for task, color in TASKS.items():
            axis.scatter(group[task], group.index, s=42, color=color, edgecolor="white", linewidth=1.3, zorder=3)
        axis.set_yticks(group.index, group["table"])
        axis.set_ylim(-0.7, 4.7)
        axis.set_xlim(0.75, 1.008)
        axis.set_xticks([0.8, 0.9, 1.0])
        axis.set_title(LABELS[generator])
        axis.spines["left"].set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("AUC on labelled rows")
    _task_legend(figure)
    return figure


def calibration(pairs, named=(("T36", "G4"), ("T36", "G1"), ("T15", "G8"))):
    present = pairs.dropna(subset=["attribution_expected"])
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.7), sharex=True, sharey=True, layout="constrained")
    figure.get_layout_engine().set(w_pad=0.2)
    for axis, (task, color) in zip(axes, TASKS.items()):
        axis.grid(True)
        axis.set_axisbelow(True)
        axis.plot([0.75, 1], [0.75, 1], color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
        axis.errorbar(
            present[f"{task}_expected"],
            present[task],
            yerr=present[f"{task}_error"],
            fmt="none",
            ecolor=QUIET,
            elinewidth=1.1,
            zorder=3,
        )
        axis.scatter(
            present[f"{task}_expected"], present[task], s=40, color=color, edgecolor="white", linewidth=1.3, zorder=4
        )
        for row in present.itertuples():
            if (row.table, row.generator) in named and abs(getattr(row, task) - getattr(row, f"{task}_expected")) > 0.015:
                axis.annotate(
                    f"{row.table} {row.generator}",
                    (getattr(row, f"{task}_expected"), getattr(row, task)),
                    xytext=(8, -3),
                    textcoords="offset points",
                    fontsize=8.5,
                )
        axis.set_title(task.capitalize())
        axis.set_xlim(0.77, 1.006)
        axis.set_ylim(0.75, 1.006)
        axis.set_aspect("equal")
        axis.set_xlabel("AUC expected by the model")
    axes[0].set_ylabel("AUC observed on labelled rows")
    return figure


def confusion(matrix):
    figure, axis = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    values = matrix.to_numpy()
    image = _cells(axis, values, 1, 3)
    for i, j in np.ndindex(values.shape):
        if values[i, j] >= 0.05:
            axis.text(
                j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if values[i, j] > 0.5 else INK,
            )
    axis.set_xticks(range(values.shape[1]), ["Real"] + GENERATORS)
    axis.set_yticks(range(len(GENERATORS)), [LABELS[g] for g in GENERATORS])
    axis.tick_params(length=0)
    axis.xaxis.tick_top()
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_ylabel("True generator of the labelled rows")
    axis.set_xlabel("Class assigned by the model")
    axis.xaxis.set_label_position("top")
    bar = figure.colorbar(image, ax=axis, shrink=0.8, pad=0.02)
    bar.set_label("Mean posterior share")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    return figure


def _cells(axis, values, largest, gap):
    rows, columns = values.shape
    image = axis.pcolormesh(
        np.arange(columns + 1) - 0.5,
        np.arange(rows + 1) - 0.5,
        values,
        cmap=RAMP,
        vmin=0,
        vmax=largest,
        edgecolors="white",
        linewidth=gap,
    )
    axis.set_xlim(-0.5, columns - 0.5)
    axis.set_ylim(rows - 0.5, -0.5)
    return image


def _grid(matrix, top, side, value_label, top_label, side_label, largest=None):
    figure = plt.figure(figsize=(12.6, 4.9), layout="constrained")
    layout = figure.add_gridspec(2, 3, height_ratios=[1, 3.3], width_ratios=[30, 4.2, 0.55])
    main = figure.add_subplot(layout[1, 0])
    upper = figure.add_subplot(layout[0, 0], sharex=main)
    right = figure.add_subplot(layout[1, 1], sharey=main)
    scale = figure.add_subplot(layout[1, 2])
    image = _cells(main, np.ma.masked_invalid(matrix), largest, 2.2)
    main.set_xticks(range(len(TABLES)), [t[1:] for t in TABLES])
    main.set_yticks(range(len(GENERATORS)), [LABELS[g] for g in GENERATORS])
    main.tick_params(length=0)
    main.set_xlabel("Table")
    for spine in main.spines.values():
        spine.set_visible(False)
    upper.bar(range(len(TABLES)), top, width=0.56, color=BLUE_TINT)
    upper.grid(axis="y")
    upper.set_axisbelow(True)
    upper.tick_params(which="both", labelbottom=False, length=0)
    upper.set_ylim(0, 1.08 * np.nanmax(top))
    upper.set_ylabel(top_label)
    upper.spines["left"].set_visible(False)
    right.barh(range(len(GENERATORS)), side, height=0.5, color=BLUE_TINT)
    right.grid(axis="x")
    right.set_axisbelow(True)
    right.tick_params(which="both", labelleft=False, length=0)
    right.set_xlabel(side_label)
    right.spines["bottom"].set_visible(False)
    bar = figure.colorbar(image, cax=scale)
    bar.set_label(value_label)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    return figure


def loss_map(loss):
    lost = loss.assign(points=1000 * loss["lost"])
    matrix = lost.pivot(index="generator", columns="table", values="points").reindex(index=GENERATORS, columns=TABLES)
    return _grid(
        matrix.to_numpy(),
        matrix.sum(axis=0).to_numpy(),
        matrix.sum(axis=1).to_numpy(),
        "Expected loss per pair, thousandths",
        "Per table",
        "Per generator",
    )


def composition(facts):
    rows = np.array([facts[t]["rows_per_generator"] for t in TABLES]).T
    share = 100 * np.array([facts[t]["synthetic_test_rows"] / facts[t]["test_rows"] for t in TABLES])
    matrix = np.where(rows >= 20, rows, np.nan)
    return _grid(
        matrix,
        share,
        np.nansum(matrix, axis=1),
        "Estimated test rows",
        "Synthetic, %",
        "Rows in all tables",
    )


def roc(curves):
    figure, axes = plt.subplots(3, 3, figsize=(10, 8.8), sharex=True, sharey=True, layout="constrained")
    figure.get_layout_engine().set(w_pad=0.15, h_pad=0.12)
    for axis, generator in zip(axes.ravel(), GENERATORS):
        axis.grid(True)
        axis.set_axisbelow(True)
        for row, (task, color) in enumerate(TASKS.items()):
            false, true = curves[generator][task]
            axis.plot(np.maximum(false, 1e-3), true, color=color, drawstyle="steps-post")
            axis.plot([0.26, 0.36], [0.2 - 0.1 * row] * 2, color=color, transform=axis.transAxes)
            axis.text(
                0.4, 0.2 - 0.1 * row, f"{task.capitalize()}  {auc(curves[generator][task]):.3f}",
                transform=axis.transAxes, va="center", fontsize=8.5,
            )
        axis.set_xscale("log")
        axis.set_xlim(1e-3, 1)
        axis.set_ylim(0, 1.02)
        axis.set_xticks([1e-3, 1e-2, 1e-1, 1], ["0.001", "0.01", "0.1", "1"])
        axis.minorticks_off()
        axis.set_title(LABELS[generator])
    for axis in axes[-1]:
        axis.set_xlabel("False positive rate")
    for axis in axes[:, 0]:
        axis.set_ylabel("True positive rate")
    return figure


def arithmetic(shares):
    tables = list(dict.fromkeys(shares["table"]))
    sizes = [int((shares["table"] == t).sum()) for t in tables]
    figure, axes = plt.subplots(
        len(tables), 1, figsize=(7.4, 0.5 * sum(sizes) + 1.7), sharex=True, layout="constrained",
        height_ratios=sizes,
    )
    for axis, table in zip(axes, tables):
        group = shares[shares["table"] == table].iloc[::-1].reset_index(drop=True)
        names = ["Real rows" if x == "real" else f"{x}  {FAMILIES[x]}" for x in group["label"]]
        colors = [BLUE if x == "real" else ORANGE_TINT for x in group["label"]]
        axis.grid(axis="x")
        axis.set_axisbelow(True)
        axis.barh(group.index, 100 * group["consistent"], height=0.46, color=colors)
        axis.scatter(100 * group["chance"], group.index, marker="|", s=260, color=INK, linewidth=1.6, zorder=3)
        for row in group.itertuples():
            axis.text(100 * max(row.consistent, row.chance) + 1.5, row.Index, f"{100 * row.consistent:.0f}%", va="center", fontsize=8.5)
        axis.set_yticks(group.index, names)
        axis.set_ylim(-0.6, len(group) - 0.4)
        axis.set_xlim(0, 100)
        axis.set_title(f"Table {table[1:]}")
        axis.spines["left"].set_visible(False)
    axes[-1].set_xlabel("Rows whose spread is attainable from their count of whole numbers, %")
    handles = [
        Line2D([], [], marker="|", linestyle="", markersize=11, markeredgewidth=1.6, color=INK, label="Expected by chance")
    ]
    figure.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), handletextpad=0.2)
    return figure
