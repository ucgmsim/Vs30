"""A water level one rounding step from a layer boundary gives an ordinary stress profile.

The layers and levels are those of two NZGD borehole reports. Layers split at the level sum to
it only to the last digit: just above it in the first report, just below it in the second.
"""

import numpy as np
import pandas as pd
import pytest

from vs_calc import SPT, SPT_CORRELATIONS, constants, utils

COLUMNS = (
    "layer_thickness_m",
    "unsaturated_unit_weight_kN/m3",
    "saturated_unit_weight_kN/m3",
)
REPORT_14 = {
    "level": 1.49,
    "layers": (
        [
            0.05,
            0.35000000000000003,
            2.25,
            1.85,
            0.5,
            0.9299999999999997,
            2.0200000000000005,
            1.1649999999999983,
            0.8850000000000016,
            4.6,
            5.214800000000002,
        ],
        [23, 19, 18, 19, 19, 18, 18, 18, 18, 18, 18],
        [23, 17, 20, 17, 17, 20, 20, 20, 20, 20, 20],
    ),
    "depth": [1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 13.5, 15.0, 16.5, 18.0, 19.5],
    "n": [6.0, 13.0, 9.0, 20.0, 14.0, 18.0, 23.0, 24.0, 29.0, 33.0, 32.0, 36.0, 27.0],
}
REPORT_43 = {
    "level": 1.7,
    "layers": (
        [0.01, 0.24, 0.35, 7.700000000000001, 0.1999999999999993, 11.314800000000002],
        [23, 19, 18, 18, 19, 18],
        [23, 17, 20, 20, 17, 20],
    ),
    "depth": [1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 12.0, 13.5, 15.0, 16.5, 18.0, 19.5],
    "n": [6.0, 11.0, 11.0, 26.0, 22.0, 47.0, 50.0, 23.0, 45.0, 23.0, 50.0, 33.0],
}
REPORTS = pytest.mark.parametrize(
    "report", [REPORT_14, REPORT_43], ids=["report 14", "report 43"]
)


def spt_of(report: dict) -> SPT:
    """The SPT object of a report, with its layers and its measured water level."""
    layers = pd.DataFrame(dict(zip(COLUMNS, report["layers"])))
    return SPT(
        "test",
        report["depth"],
        report["n"],
        layers=layers,
        groundwater_level=report["level"],
    )


def stress_by_hand(report: dict, depth: float) -> float:
    """Effective stress at a depth, summed layer by layer: dry weight above the level, buoyant weight below."""
    stress, top = 0.0, 0.0
    for thickness, unsaturated, saturated in zip(*report["layers"]):
        bottom = top + thickness
        above_level = max(0.0, min(bottom, depth, report["level"]) - top)
        below_level = max(0.0, min(bottom, depth) - max(top, report["level"]))
        stress += above_level * unsaturated + below_level * (
            saturated - constants.WATER_UNIT_WEIGHT_KN_M3
        )
        top = bottom
    return stress


@REPORTS
def test_there_is_one_stress_for_each_layer_boundary(report):
    spt = spt_of(report)

    assert len(spt._effective_stresses) == len(spt._layer_bottoms)


@REPORTS
def test_splitting_the_layers_again_at_the_level_changes_nothing(report):
    spt = spt_of(report)

    again = utils.split_layers_at_depths(spt.layers, report["level"])

    assert again["layer_thickness_m"].tolist() == pytest.approx(
        spt.layers["layer_thickness_m"].tolist(), abs=1e-12
    )


@REPORTS
def test_the_stress_at_each_test_is_that_of_the_measured_level(report):
    spt = spt_of(report)

    for depth in report["depth"]:
        from_profile = np.interp(
            depth, np.r_[0.0, spt._layer_bottoms], np.r_[0.0, spt._effective_stresses]
        )
        assert from_profile == pytest.approx(stress_by_hand(report, depth), rel=1e-9)


@REPORTS
@pytest.mark.parametrize("name", sorted(SPT_CORRELATIONS))
def test_every_correlation_gives_a_velocity_at_every_test(report, name):
    vs, _, depth, _ = SPT_CORRELATIONS[name](spt_of(report))

    assert len(vs) == len(depth) > 0
    assert np.isfinite(vs).all() and (np.asarray(vs) > 0).all()
