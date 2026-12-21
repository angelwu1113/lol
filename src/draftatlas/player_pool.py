"""M1 player picks, shares, and concentration."""

from .metrics import divide, ranked, win_metrics


def compute(players, per_patch=False):
    player_key = ["patch", "player_id"] if per_patch else ["player_id"]
    picked = players.groupby([*player_key, "champion_id"]).agg(
        n=("won", "size"), wins=("won", "sum"), last_played_at=("started_at", "max"),
        champion_name=("champion_name", "last"), player_name=("player_name", "last")).reset_index()
    picked["player_total_games"] = picked.groupby(player_key).n.transform("sum")
    picked["pick_share"] = picked.n / picked.player_total_games
    picked = ranked(win_metrics(picked), "n", [*player_key, "champion_id"])
    picked["share_squared"] = picked.pick_share.pow(2)
    pools = picked.groupby(player_key).agg(
        player_name=("player_name", "first"), player_total_games=("player_total_games", "first"),
        unique_champions=("champion_id", "size"), top1_share=("pick_share", "first"),
        top3_share=("pick_share", lambda s: s.iloc[:3].sum()), hhi=("share_squared", "sum")).reset_index()
    pools["effective_pool"] = divide(1.0, pools.hhi.astype(float))
    return {"player_champion_matrix": picked.drop(columns="share_squared"),
            "player_pool_summary": ranked(pools, "player_total_games", player_key)}
