"""Shared sparse statistics and scored-subset residuals."""

import numpy as np
import pandas as pd

from .config import RULES


def divide(numerator, denominator):
    num, den = np.broadcast_arrays(np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float))
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def win_metrics(frame, n="n", w="wins"):
    a, b = RULES["beta_prior"]
    z = RULES["wilson_z"]
    size, wins = frame[n].astype(float), frame[w].astype(float)
    rate = divide(wins, size)
    safe = size.where(size.gt(0))
    center = rate + z * z / (2 * safe)
    radius = z * np.sqrt(rate * (1 - rate) / safe + z * z / (4 * safe * safe))
    norm = 1 + z * z / safe
    frame["sample_count"] = frame[n]
    frame["raw_win_rate"] = rate
    frame["beta_smoothed_win_rate"] = np.where(size > 0, (wins + a) / (size + a + b), np.nan)
    frame["wilson_low"] = ((center - radius) / norm).clip(0, 1)
    frame["wilson_high"] = ((center + radius) / norm).clip(0, 1)
    frame["support_level"] = np.select(
        [size.lt(threshold) for threshold in RULES["support_thresholds"]],
        ["INSUFFICIENT", "LOW", "MODERATE"], default="HIGHER")
    return frame


def scored_groups(rows, keys):
    observed = rows.assign(scored_win=rows.won.astype(int).where(rows.p_self.notna(), 0))
    result = observed.groupby(keys, dropna=False).agg(
        n=("won", "size"), wins=("won", "sum"), n_scored=("p_self", "count"),
        wins_scored=("scored_win", "sum"), expected_win_rate=("p_self", "mean")).reset_index()
    supported = result.n_scored.ge(5)
    result["expected_win_rate"] = result.expected_win_rate.where(supported)
    result["observed_win_rate_oof"] = pd.Series(divide(result.wins_scored, result.n_scored), index=result.index)
    result["adjusted_residual"] = result.observed_win_rate_oof - result.expected_win_rate
    result["scored_coverage"] = divide(result.n_scored, result.n)
    result["baseline_insufficient"] = ~supported
    return win_metrics(result)


def ranked(frame, n, keys):
    return frame.sort_values([n, *keys], ascending=[False, *([True] * len(keys))]).reset_index(drop=True)
