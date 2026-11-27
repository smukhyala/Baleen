from __future__ import annotations

import math

import numpy as np
import pytest

from baleen.models.calibration import ece, reliability_table


def test_ece_known_values():
    assert ece(np.array([0.1, 0.1, 0.9, 0.9]), np.array([0, 0, 1, 1])) == pytest.approx(0.1)
    assert ece(np.array([0.25, 0.25, 0.25, 0.25]), np.array([1, 0, 0, 0])) == pytest.approx(0.0)
    assert ece(np.array([1.0]), np.array([0])) == pytest.approx(1.0)
    assert ece(np.array([0.0, 1.0]), np.array([0, 1])) == pytest.approx(0.0)
    # two bins with different weights: |0.3-0| * 2/5 + |0.8-2/3| * 3/5
    p = np.array([0.3, 0.3, 0.8, 0.8, 0.8])
    y = np.array([0, 0, 1, 1, 0])
    assert ece(p, y) == pytest.approx(0.3 * 0.4 + abs(0.8 - 2 / 3) * 0.6)


def test_ece_single_bin_is_mean_gap():
    p = np.array([0.1, 0.5, 0.9])
    y = np.array([1, 1, 0])
    assert ece(p, y, bins=1) == pytest.approx(abs(p.mean() - y.mean()))


def test_ece_accepts_booleans_and_lists():
    assert ece([0.9, 0.9], [True, True]) == pytest.approx(0.1)


def test_ece_edge_cases():
    assert math.isnan(ece(np.array([]), np.array([])))
    with pytest.raises(ValueError):
        ece(np.array([0.5]), np.array([1, 0]))
    with pytest.raises(ValueError):
        ece(np.array([1.5]), np.array([1]))
    with pytest.raises(ValueError):
        ece(np.array([0.5]), np.array([1]), bins=0)


def test_reliability_table():
    p = np.array([0.05, 0.15, 0.15, 0.95, 1.0])
    y = np.array([0, 1, 0, 1, 1])
    table = reliability_table(p, y, bins=10)
    assert len(table) == 10
    total = 0
    for row in table:
        total += row["n"]
    assert total == 5
    assert table[0]["bin_lo"] == 0.0 and table[9]["bin_hi"] == 1.0
    assert table[1]["n"] == 2
    assert table[1]["mean_pred"] == pytest.approx(0.15)
    assert table[1]["frac_pos"] == pytest.approx(0.5)
    assert table[9]["n"] == 2
    assert math.isnan(table[5]["mean_pred"]) and math.isnan(table[5]["frac_pos"])
    # ECE is the n-weighted mean absolute gap of the table
    gap = 0.0
    for row in table:
        if row["n"] > 0:
            gap += row["n"] / 5 * abs(row["mean_pred"] - row["frac_pos"])
    assert ece(p, y) == pytest.approx(gap)
