import pandas as pd

from draftatlas.roles import coverage, resolve


def test_interval_and_exact_conflict(tables, evidence):
    players = tables["player_game"]
    chosen = players.query("player_id == '011'").sort_values("started_at")
    exact_game = chosen.game_key.iloc[0]
    local = pd.DataFrame([evidence(), evidence(role="MID", scope="GAME", game_key=exact_game, identity="e2")])
    mapped, _ = resolve(players, local)
    rows = mapped.query("player_id == '011'").sort_values("started_at")
    assert rows.role.tolist() == ["UNKNOWN", "TOP", "TOP", "UNKNOWN"]
    assert rows.role_conflict.tolist() == [True, False, False, False]


def test_exact_priority_low_tier_and_duplicate_positions(tables, evidence):
    players = tables["player_game"]
    game = players.game_key.iloc[0]
    rows = pd.DataFrame([evidence(scope="GAME", game_key=game),
                         evidence(player="012", tier="3", role="BOT", identity="e2"),
                         evidence(player="013", role="TOP", scope="GAME", game_key=game, identity="e3"),
                         evidence(team="02", role="SUPPORT", identity="e4")])
    mapped, invalid = resolve(players, rows)
    assert invalid == 0
    assert mapped.role_verified.sum() == 0
    assert mapped.role_conflict.sum() == 2
    assert set(mapped.query("player_id == '012'").role_candidate.dropna()) == {"BOT"}
    assert set(mapped.role) == {"UNKNOWN"}
    assert coverage(mapped).iloc[0].total == 40
    single, _ = resolve(players, rows.iloc[:1])
    assert single.role_verified.sum() == 1
    assert single.loc[single.role_verified, "role_confidence"].item() == "HIGH"


def test_equal_priority_conflict_and_no_extrapolation(tables, evidence):
    mapped, _ = resolve(tables["player_game"], pd.DataFrame([evidence(), evidence(role="BOT", identity="e2")]))
    assert mapped.role_conflict.sum() == 3
    assert not mapped.role_verified.any()
    assert coverage(mapped).query("grouping == 'focal_2026'").coverage.isna().all()
