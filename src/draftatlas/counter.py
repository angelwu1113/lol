"""M5–M7 directed opposition with explicit eligible exposure denominators."""

import pandas as pd

from .metrics import ranked, scored_groups

IDS = ["self_champion_id", "enemy_champion_id"]
OBS_COLUMNS = ["game_key", "team_id", "opponent_id", *IDS, "self_role", "enemy_role", "won"]


def observations(players):
    fields = ["game_key", "team_id", "opponent_id", "champion_id", "role", "won"]
    clean = players.copy()
    clean["role"] = clean.role.where(clean.role_verified & ~clean.role_conflict, "UNKNOWN")
    left = clean[fields].rename(columns={"champion_id": IDS[0], "role": "self_role"})
    right = clean[["game_key", "team_id", "champion_id", "role"]].rename(
        columns={"team_id": "opponent_id", "champion_id": IDS[1], "role": "enemy_role"})
    return left.merge(right, on=["game_key", "opponent_id"], validate="many_to_many")[OBS_COLUMNS]


def compute(teams, opposed, names):
    eligible = teams[["game_key", "team_id", "p_self"]]
    rows = opposed.merge(eligible, on=["game_key", "team_id"], validate="many_to_one")
    verified = rows.loc[rows.self_role.ne("UNKNOWN") & rows.enemy_role.ne("UNKNOWN")]
    same = verified.loc[verified.self_role.eq(verified.enemy_role)]
    cross = verified.loc[verified.self_role.ne(verified.enemy_role)]
    results = {}
    for name, selected, keys, per_team in (
            ("opposed_champion_matrix", rows, IDS, 25),
            ("lane_counter_matrix", same, [*IDS, "role"], 5),
            ("cross_role_counter_matrix", cross, [*IDS, "self_role", "enemy_role"], 20)):
        selected = selected.rename(columns={"self_role": "role"}) if "role" in keys else selected
        matrix = scored_groups(selected, keys)
        self_keys = [k for k in keys if k not in (IDS[1], "enemy_role")]
        exposure = selected.drop_duplicates(["game_key", "team_id", *self_keys])
        totals = exposure.groupby(self_keys).size().rename("self_eligible_team_games").reset_index()
        matrix = matrix.merge(totals, on=self_keys, validate="many_to_one")
        matrix["exposure_share"] = matrix.n / matrix.self_eligible_team_games
        matrix["eligible_directed_pairs"] = len(selected)
        matrix["possible_directed_pairs"] = per_team * len(teams)
        matrix["pair_coverage"] = len(selected) / (per_team * len(teams)) if len(teams) else None
        matrix["self_champion_name"] = matrix[IDS[0]].map(names)
        matrix["enemy_champion_name"] = matrix[IDS[1]].map(names)
        results[name] = ranked(matrix, "n", keys)
    return results
