import pandas as pd
import pytest

from draftatlas.metrics import win_metrics, scored_groups


def test_wilson_beta_and_support():
    numbers = [0, 4, 5, 9, 10, 29, 30]
    result = win_metrics(pd.DataFrame({"n": numbers, "wins": [0, 2, 1, 4, 5, 4, 30]}))
    assert result.support_level.tolist() == ["INSUFFICIENT", "INSUFFICIENT", "LOW", "LOW", "MODERATE", "MODERATE", "HIGHER"]
    assert result.loc[0, ["raw_win_rate", "beta_smoothed_win_rate", "wilson_low", "wilson_high"]].isna().all()
    assert result.loc[2, "beta_smoothed_win_rate"] == pytest.approx(1 / 3)
    assert result.loc[4, "wilson_low"] == pytest.approx(.23659309)
    assert result.loc[4, "wilson_high"] == pytest.approx(.76340691)


def test_out_of_time_residual_uses_identical_subset():
    rows = pd.DataFrame({"group": ["a"] * 8, "won": [True] * 5 + [False] * 3,
                         "p_self": [.4] * 5 + [None] * 3})
    result = scored_groups(rows, ["group"]).iloc[0]
    assert result.raw_win_rate == .625
    assert result.observed_win_rate_oof == 1
    assert result.adjusted_residual == .6
    assert scored_groups(rows.iloc[:4], ["group"]).expected_win_rate.isna().all()
