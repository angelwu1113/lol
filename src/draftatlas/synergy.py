"""M3 and M4 unordered allied champion combinations."""

from collections import Counter
from itertools import combinations

import pandas as pd

from .metrics import ranked, scored_groups


def combinations_for(champions, size):
    ordered = sorted(champions)
    if len(ordered) != 5 or len(set(ordered)) != 5:
        raise ValueError("Expected a complete team with five distinct champions")
    return combinations(ordered, size)


def compute(teams, names):
    outputs = {}
    marginal = Counter(champion for lineup in teams.champion_ids for champion in lineup)
    for size, name in ((2, "champion_synergy_matrix"), (3, "champion_triple_matrix")):
        labels = "abc"[:size]
        keys = [f"champion_{letter}_id" for letter in labels]
        rows = pd.DataFrame(
            [(*combo, r.won, r.p_self) for r in teams.itertuples()
             for combo in combinations_for(r.champion_ids, size)],
            columns=[*keys, "won", "p_self"]).astype({"won": bool, "p_self": float})
        result = scored_groups(rows, keys)
        if int(result.n.sum()) != 10 * len(teams):
            raise ValueError("Allied combination denominator failed")
        result["n_team_games"] = len(teams)
        for letter, column in zip(labels, keys):
            result[f"champion_{letter}_name"] = result[column].map(names)
            result[f"n_{letter}"] = result[column].map(marginal)
            result[f"p_{letter}"] = result[f"n_{letter}"] / len(teams)
        expected = len(teams) * result[[f"p_{letter}" for letter in labels]].prod(axis=1)
        result["co_pick_rate"] = result.n / len(teams)
        result["expected_co_pick_count"] = expected
        result["synergy_lift"] = result.n / expected
        result["synergy_advantage"] = result.adjusted_residual
        result["games_together"] = result.n
        result["wins_together"] = result.wins
        if size == 2:
            result["conditional_b_given_a"] = result.n / result.n_a
            result["conditional_a_given_b"] = result.n / result.n_b
        outputs[name] = ranked(result, "n", keys)
    return outputs
