import pytest

from draftatlas.champions import compute as champions
from draftatlas.config import FilterSpec
from draftatlas.player_pool import compute


def test_player_share_concentration_and_patch(tables):
    players = tables["player_game"]
    result = compute(players)
    assert result["player_champion_matrix"].groupby("player_id").pick_share.sum().eq(1).all()
    pool = result["player_pool_summary"].query("player_id == '011'").iloc[0]
    assert pool.hhi == .625
    assert pool.effective_pool == 1.6
    assert set(compute(players, per_patch=True)["player_champion_matrix"].patch) == {"15.1", "15.10"}
    assert len(FilterSpec(patch="15.1").apply(players)) == 20
    with pytest.raises(ValueError, match="grain"):
        FilterSpec(player_id="011").apply(tables["team_game"])


def test_champion_eligible_denominator_and_verified_roles(tables, verified):
    players = tables["player_game"]
    result = champions(players)
    assert result["champion_summary"].game_pick_presence.sum() == pytest.approx(10)
    assert result["champion_summary"].team_pick_share.sum() == pytest.approx(5)
    assert result["champion_role_matrix"].empty
    blue = champions(FilterSpec(side="blue").apply(verified))
    assert blue["champion_summary"].game_pick_presence.isna().all()
    assert blue["champion_summary"].team_pick_share.sum() == pytest.approx(5)
    assert blue["champion_role_matrix"].n.sum() == 20
