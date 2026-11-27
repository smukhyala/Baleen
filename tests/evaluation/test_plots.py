"""Plot helpers: style file, PNG output at 200 dpi, palette rules."""

from __future__ import annotations

import struct
from pathlib import Path

import matplotlib.colors as mcolors
import polars as pl
import pytest
from matplotlib import rc_params_from_file

from baleen.evaluation.plots import (
    PALETTE,
    STYLE_PATH,
    dose_response,
    mutation_heatmap,
    reward_vs_budget,
    sysid_curve,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _png_dpi(path: Path) -> float:
    data = path.read_bytes()
    assert data[:8] == PNG_MAGIC
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        if kind == b"pHYs":
            per_meter = struct.unpack(">I", data[offset + 8 : offset + 12])[0]
            return per_meter * 0.0254
        offset += 12 + length
    raise AssertionError("no pHYs chunk")


def _budget_frame(methods: list[str]) -> pl.DataFrame:
    rows = []
    for i, method in enumerate(methods):
        for K in (1, 5, 20):
            mean = float(i + K)
            rows.append(
                {
                    "method": method,
                    "K": K,
                    "episode_score_mean": mean,
                    "episode_score_lo": mean - 1.0,
                    "episode_score_hi": mean + 1.0,
                }
            )
    return pl.DataFrame(rows)


def test_style_file_is_dark_minimal():
    params = rc_params_from_file(str(STYLE_PATH), use_default_template=False)
    face = mcolors.to_rgb(params["figure.facecolor"])
    assert max(face) < 0.1
    text = mcolors.to_rgb(params["text.color"])
    assert min(text) > 0.7
    assert params["axes.spines.top"] is False
    assert params["axes.spines.right"] is False
    assert params["savefig.dpi"] == 200
    assert params["font.family"] == ["sans-serif"]
    cycle_colors = []
    for entry in params["axes.prop_cycle"]:
        cycle_colors.append(mcolors.to_hex(entry["color"]))
    assert cycle_colors == list(PALETTE)


def test_reward_vs_budget_writes_png_at_200_dpi(tmp_path):
    out = tmp_path / "reward_vs_k.png"
    fig = reward_vs_budget(_budget_frame(["evolution", "random_search"]), x="K", out_path=out)
    assert out.exists()
    assert _png_dpi(out) == pytest.approx(200.0, abs=0.5)
    ax = fig.axes[0]
    assert len(ax.lines) >= 2
    assert len(ax.collections) == 2  # one translucent CI band per method
    for band in ax.collections:
        assert band.get_alpha() is not None and band.get_alpha() < 0.5


def test_colors_follow_entity_not_rank(tmp_path):
    order = ["a", "b", "c"]
    full = reward_vs_budget(_budget_frame(order), order=order)
    subset = reward_vs_budget(_budget_frame(["c"]), order=order)
    full_color = None
    for line in full.axes[0].lines:
        if line.get_label() == "c":
            full_color = line.get_color()
    subset_color = None
    for line in subset.axes[0].lines:
        if line.get_label() == "c":
            subset_color = line.get_color()
    assert full_color == subset_color == PALETTE[2]


def test_more_than_eight_series_refused():
    methods = []
    for i in range(9):
        methods.append(f"m{i}")
    with pytest.raises(ValueError):
        reward_vs_budget(_budget_frame(methods))


def test_sysid_and_dose_response_and_heatmap_write_pngs(tmp_path):
    sysid = pl.DataFrame(
        {
            "strategy": ["eig", "eig", "random", "random"],
            "n_probes": [5, 10, 5, 10],
            "posterior_true_mean": [0.4, 0.8, 0.3, 0.5],
            "posterior_true_lo": [0.3, 0.7, 0.2, 0.4],
            "posterior_true_hi": [0.5, 0.9, 0.4, 0.6],
        }
    )
    sysid_curve(sysid, out_path=tmp_path / "sysid.png")
    dose = pl.DataFrame(
        {
            "p_shared": [0.0, 0.15, 0.4],
            "detection_rate_mean": [0.02, 0.2, 0.6],
            "detection_rate_lo": [0.0, 0.1, 0.5],
            "detection_rate_hi": [0.05, 0.3, 0.7],
        }
    )
    dose_response(dose, out_path=tmp_path / "dose.png")
    rows = []
    for position in range(3):
        for char in "abc":
            rows.append({"position": position, "char": char, "value": float(position)})
    mutation_heatmap(pl.DataFrame(rows), string="abc", out_path=tmp_path / "heat.png")
    for name in ("sysid.png", "dose.png", "heat.png"):
        assert _png_dpi(tmp_path / name) == pytest.approx(200.0, abs=0.5)
