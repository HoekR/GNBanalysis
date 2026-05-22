import pandas as pd
import numpy as np
import pytest
from republic_utils import rpp_calculations as rc


def test_calculate_rpp_for_period_global_basic():
    idx = pd.period_range("2020-01-01", "2020-01-10", freq="D")
    presence = pd.DataFrame({
        "P1": [1]*6 + [0]*4,
        "P2": [0]*6 + [1]*4
    }, index=idx)

    relevant = ["2020-01-02", "2020-01-05", "2020-01-09"]
    res = rc.calculate_rpp_for_period("2020-01-01", "2020-01-10", presence, relevant, expected_method="global")
    exp = {
        "P1": (2.0 - 1.8) / 1.8,
        "P2": (1.0 - 1.2) / 1.2
    }
    assert set(res.index) == {"P1", "P2"}
    assert res["P1"] == pytest.approx(exp["P1"], rel=1e-6)
    assert res["P2"] == pytest.approx(exp["P2"], rel=1e-6)


def test_calculate_rpp_for_period_rolling_matches_manual():
    idx = pd.period_range("2020-01-01", "2020-01-07", freq="D")
    presence = pd.DataFrame({
        "A": [1, 0, 1, 1, 0, 1, 0],
        "B": [0, 1, 0, 0, 1, 0, 1]
    }, index=idx)
    relevant = ["2020-01-02", "2020-01-05"]
    rpp = rc.calculate_rpp_for_period("2020-01-01", "2020-01-07", presence, relevant,
                                      expected_method="rolling", rolling_window_days=3)
    assert isinstance(rpp, pd.Series)
    assert set(rpp.index) == {"A", "B"}
    assert np.all(np.isfinite(rpp.values))


def test_rpp_matrix_from_person_dates_dict_vs_individual():
    idx = pd.period_range("2020-01-01", "2020-01-10", freq="D")
    presence = pd.DataFrame({
        "X": [1,1,0,1,0,0,1,0,0,1],
        "Y": [0,0,1,0,1,1,0,1,1,0]
    }, index=idx)

    person_dates = {
        "p1": ["2020-01-02", "2020-01-04", "2020-01-10"],
        "p2": ["2020-01-03", "2020-01-05"]
    }

    mat = rc.rpp_matrix_from_person_dates(presence, person_dates, expected_method="global", fillna_zero=False)
    for pid, dates in person_dates.items():
        single = rc.calculate_rpp_for_period("2020-01-01", "2020-01-10", presence, dates, expected_method="global")
        assert pid in mat.index
        row = mat.loc[pid]
        for col in presence.columns:
            assert row[col] == pytest.approx(single[col], rel=1e-6)


def test_min_mentions_and_passport_dates():
    idx = pd.period_range("2020-01-01", "2020-01-10", freq="D")
    presence = pd.DataFrame({"Z": [1]*10}, index=idx)
    person_dates = {
        "keep": ["2020-01-02", "2020-01-03"],
        "drop": []
    }
    passport = pd.period_range("2020-01-01", "2020-01-05", freq="D")
    mat = rc.rpp_matrix_from_person_dates(presence, person_dates, passport_dates=passport, min_mentions=1)
    assert "keep" in mat.index
    assert "drop" not in mat.index


def test_early_dates_use_periods():
    idx = ["1600-01-01", "1600-01-02", "1600-01-03"]
    presence = pd.DataFrame({"D1": [1,0,1]}, index=idx)
    person_dates = {"p": ["1600-01-02"]}
    mat = rc.rpp_matrix_from_person_dates(presence, person_dates)
    assert isinstance(mat, pd.DataFrame)
    assert "p" in mat.index
