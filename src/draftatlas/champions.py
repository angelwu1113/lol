"""M2 champion presence and verified position distribution."""

from .config import RULES
from .metrics import ranked, win_metrics


def compute(players):
    verified = players.loc[players.role_verified & ~players.role_conflict]
    outputs = {}
    for name, by in (("champion_summary", []), ("champion_patch_matrix", ["patch"]),
                     ("champion_side_matrix", ["side"]), ("champion_role_matrix", ["role"])):
        selected = verified if by == ["role"] else players
        keys = [*by, "champion_id"]
        matrix = selected.groupby(keys).agg(n=("won", "size"), wins=("won", "sum"),
                                            champion_name=("champion_name", "last")).reset_index()
        eligible = players.drop_duplicates(["game_key", "team_id"])
        if by == ["role"]:
            matrix["verified_champion_picks"] = matrix.groupby("champion_id").n.transform("sum")
            matrix["role_share"] = matrix.n / matrix.verified_champion_picks
            supported = matrix.n.ge(RULES["support_thresholds"][0]) & matrix.role_share.ge(.10)
            flex = matrix.loc[supported].groupby("champion_id").size().ge(2)
            matrix["historical_flex_candidate"] = matrix.champion_id.isin(flex.index[flex])
        else:
            if by:
                denominators = eligible.groupby(by).agg(n_games=("game_key", "nunique"),
                                                         n_team_games=("game_key", "size")).reset_index()
                matrix = matrix.merge(denominators, on=by, validate="many_to_one")
            else:
                matrix["n_games"] = eligible.game_key.nunique()
                matrix["n_team_games"] = len(eligible)
            matrix["team_pick_share"] = matrix.n / matrix.n_team_games
            complete = players.groupby("game_key").size()
            full = matrix.n_team_games.eq(2 * matrix.n_games) & bool(complete.eq(10).all())
            matrix["game_pick_presence"] = (matrix.n / matrix.n_games).where(full)
            matrix["denominator_grain"] = full.map({True: "FULL_GAME_AND_TEAM_GAME", False: "ELIGIBLE_TEAM_GAME"})
        outputs[name] = ranked(win_metrics(matrix), "n", keys)
    return outputs
