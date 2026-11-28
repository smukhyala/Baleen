"""Research plots in the repo's dark minimal style (``baleen.mplstyle``).

Line charts take summary frames with ``{y}_mean``, ``{y}_lo`` and ``{y}_hi`` columns (as in
``summary.csv``) and draw CI bands as translucent fills. Categorical colors follow the
entity (``order``), never its rank, and are never cycled past eight series. Figures are
built with ``matplotlib.figure.Figure`` (no pyplot state) and saved as PNG at 200 dpi.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.style
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

STYLE_PATH = Path(__file__).with_name("baleen.mplstyle")

# Dark-mode categorical slots, validated on the #111110 surface (see the style file).
PALETTE: tuple[str, ...] = (
    "#3987e5",
    "#d95926",
    "#199e70",
    "#c98500",
    "#d55181",
    "#0ca30c",
    "#9085e9",
    "#e66767",
)
SURFACE = "#111110"
INK_PRIMARY = "#f0efec"
INK_SECONDARY = "#c3c2b7"
INK_MUTED = "#898781"
BAND_ALPHA = 0.18
DPI = 200
DIRECT_LABEL_MAX = 4

# Sequential blue ramp for dark surfaces: low values recede toward the surface.
_SEQUENTIAL_DARK = ("#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb")


def _save(fig: Figure, out_path: Path | None) -> None:
    if out_path is None:
        return
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, format="png")


def _colors_for(groups: Sequence[str], order: Sequence[str] | None) -> dict[str, str]:
    reference = list(order) if order is not None else sorted(groups)
    for group in groups:
        if group not in reference:
            raise ValueError(f"group {group!r} missing from order {reference}")
    if len(reference) > len(PALETTE):
        raise ValueError(
            f"{len(reference)} series exceed the {len(PALETTE)} categorical slots; facet or fold into 'Other'"
        )
    colors = {}
    for index, name in enumerate(reference):
        colors[name] = PALETTE[index]
    return colors


def _line_band_plot(
    df: pl.DataFrame,
    *,
    x: str,
    y: str,
    group: str | None,
    order: Sequence[str] | None,
    title: str | None,
    xlabel: str | None,
    ylabel: str | None,
    log_x: bool,
    out_path: Path | None,
) -> Figure:
    mean_col = f"{y}_mean"
    lo_col = f"{y}_lo"
    hi_col = f"{y}_hi"
    for column in (x, mean_col, lo_col, hi_col):
        if column not in df.columns:
            raise ValueError(f"missing column {column!r}")
    groups: list[str] = []
    if group is not None:
        for value in df[group].unique(maintain_order=True).to_list():
            groups.append(str(value))
    else:
        groups.append("")
    colors = _colors_for(groups, order) if group is not None else {"": PALETTE[0]}

    with matplotlib.style.context(STYLE_PATH):
        fig = Figure()
        ax = fig.subplots()
        x_values: set[float] = set()
        endpoints = []
        for name in groups:
            subset = df if group is None else df.filter(pl.col(group).cast(pl.String) == name)
            subset = subset.sort(x)
            xs = subset[x].cast(pl.Float64).to_numpy()
            mean = subset[mean_col].cast(pl.Float64).to_numpy()
            lo = subset[lo_col].cast(pl.Float64).to_numpy()
            hi = subset[hi_col].cast(pl.Float64).to_numpy()
            for value in xs:
                x_values.add(float(value))
            color = colors[name]
            ax.fill_between(xs, lo, hi, color=color, alpha=BAND_ALPHA, linewidth=0)
            ax.plot(xs, mean, color=color, marker="o", label=name if group is not None else None)
            if len(xs) > 0:
                endpoints.append((name, float(xs[-1]), float(mean[-1])))
        if log_x:
            ax.set_xscale("log")
        ticks = sorted(x_values)
        ax.set_xticks(ticks)
        labels = []
        for tick in ticks:
            labels.append(f"{tick:g}")
        ax.set_xticklabels(labels)
        ax.minorticks_off()
        ax.set_xlabel(xlabel if xlabel is not None else x)
        ax.set_ylabel(ylabel if ylabel is not None else y.replace("_", " "))
        has_legend = group is not None and len(groups) >= 2
        legend_columns = min(len(groups), 4)
        legend_rows = (len(groups) + legend_columns - 1) // legend_columns
        if title is not None:
            pad = None
            if has_legend:
                pad = 12 + 20 * legend_rows
            ax.set_title(title, pad=pad)
        if has_legend:
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=legend_columns, borderaxespad=0.3)
            if len(groups) <= DIRECT_LABEL_MAX:
                y_low, y_high = ax.get_ylim()
                min_gap = 0.04 * (y_high - y_low)
                placed: list[float] = []
                for name, end_x, end_y in endpoints:
                    if not np.isfinite(end_y):
                        continue
                    crowded = False
                    for other in placed:
                        if abs(other - end_y) < min_gap:
                            crowded = True
                    if crowded:
                        continue  # the legend still names this series; skip an overlapping label
                    placed.append(end_y)
                    if np.isfinite(end_y):
                        ax.annotate(
                            name,
                            (end_x, end_y),
                            xytext=(6, 0),
                            textcoords="offset points",
                            va="center",
                            fontsize=8,
                            color=INK_SECONDARY,
                        )
        _save(fig, out_path)
    return fig


def reward_vs_budget(
    df: pl.DataFrame,
    *,
    x: str = "K",
    y: str = "episode_score",
    group: str = "method",
    order: Sequence[str] | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    log_x: bool | None = None,
    out_path: Path | None = None,
) -> Figure:
    """Methods as lines with CI bands against test budget K or discovery budget D."""
    if x != "K" and x != "D":
        raise ValueError("x must be 'K' or 'D'")
    use_log = log_x if log_x is not None else x == "D"
    default_label = "test budget K (submissions per question)"
    if x == "D":
        default_label = "discovery budget D (queries)"
    return _line_band_plot(
        df,
        x=x,
        y=y,
        group=group,
        order=order,
        title=title,
        xlabel=xlabel if xlabel is not None else default_label,
        ylabel=ylabel,
        log_x=use_log,
        out_path=out_path,
    )


def sysid_curve(
    df: pl.DataFrame,
    *,
    x: str = "n_probes",
    y: str = "posterior_true",
    group: str = "strategy",
    order: Sequence[str] | None = None,
    title: str | None = None,
    xlabel: str | None = "probes",
    ylabel: str | None = "posterior mass on true class",
    out_path: Path | None = None,
) -> Figure:
    """System-identification recovery curves per probe strategy."""
    return _line_band_plot(
        df,
        x=x,
        y=y,
        group=group,
        order=order,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        log_x=False,
        out_path=out_path,
    )


def dose_response(
    df: pl.DataFrame,
    *,
    x: str = "p_shared",
    y: str = "detection_rate",
    group: str | None = None,
    order: Sequence[str] | None = None,
    title: str | None = None,
    xlabel: str | None = "shared-structure dose p_shared",
    ylabel: str | None = None,
    out_path: Path | None = None,
) -> Figure:
    """A response metric against the planted-structure dose, with CI bands."""
    return _line_band_plot(
        df,
        x=x,
        y=y,
        group=group,
        order=order,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        log_x=False,
        out_path=out_path,
    )


def mutation_heatmap(
    df: pl.DataFrame,
    *,
    string: str,
    position_col: str = "position",
    char_col: str = "char",
    value_col: str = "value",
    title: str | None = None,
    colorbar_label: str = "mean reward",
    out_path: Path | None = None,
) -> Figure:
    """Single-substitution landscape: rows = substituted character, columns = position.

    Uses a one-hue sequential ramp (low values recede toward the surface). The original
    character at each position is outlined.
    """
    chars = sorted(set(df[char_col].cast(pl.String).to_list()))
    n_positions = len(string)
    matrix = np.full((len(chars), n_positions), np.nan)
    row_of = {}
    for index, char in enumerate(chars):
        row_of[char] = index
    for row in df.iter_rows(named=True):
        position = int(row[position_col])
        if 0 <= position < n_positions and row[value_col] is not None:
            matrix[row_of[str(row[char_col])], position] = float(row[value_col])
    cmap = LinearSegmentedColormap.from_list("baleen_seq_dark", list(_SEQUENTIAL_DARK)).with_extremes(bad=SURFACE)

    with matplotlib.style.context(STYLE_PATH):
        height = max(3.0, 0.22 * len(chars) + 1.2)
        fig = Figure(figsize=(max(3.5, 0.5 * n_positions + 2.0), height))
        ax = fig.subplots()
        ax.grid(False)
        image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap)
        ax.set_xticks(list(range(n_positions)))
        tick_labels = []
        for position in range(n_positions):
            tick_labels.append(f"{string[position]}\n{position}")
        ax.set_xticklabels(tick_labels)
        ax.set_yticks(list(range(len(chars))))
        ax.set_yticklabels(chars)
        for position in range(n_positions):
            original = string[position]
            if original in row_of:
                ax.add_patch(
                    Rectangle(
                        (position - 0.5, row_of[original] - 0.5),
                        1.0,
                        1.0,
                        fill=False,
                        edgecolor=INK_PRIMARY,
                        linewidth=0.8,
                    )
                )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("position in original string")
        ax.set_ylabel("substituted character")
        if title is not None:
            ax.set_title(title)
        colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
        colorbar.outline.set_visible(False)
        colorbar.ax.tick_params(colors=INK_MUTED, labelsize=8, length=0)
        colorbar.set_label(colorbar_label, color=INK_SECONDARY)
        _save(fig, out_path)
    return fig
