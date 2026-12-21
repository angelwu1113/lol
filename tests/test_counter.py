from draftatlas.counter import compute, observations
from draftatlas.reporting import reciprocal


def test_directed_perspective_and_partial_roles(tables, verified):
    team = tables["team_game"].assign(p_self=.5)
    names = verified.set_index("champion_id").champion_name.to_dict()
    matrices = compute(team, observations(verified), names)
    for name, count, roles in (("opposed_champion_matrix", 200, ()), ("lane_counter_matrix", 40, ("role",)),
                               ("cross_role_counter_matrix", 160, ("self_role", "enemy_role"))):
        assert matrices[name].n.sum() == count
        assert reciprocal(matrices[name], roles)
    verified.loc[0, "role_verified"] = False
    matrices = compute(team, observations(verified), names)
    assert matrices["opposed_champion_matrix"].n.sum() == 200
    assert matrices["lane_counter_matrix"].n.sum() == 38
    assert matrices["cross_role_counter_matrix"].n.sum() == 152
    focal = compute(team.query("team_id == '01'"), observations(verified), names)
    assert focal["opposed_champion_matrix"].n.sum() == 100
    assert not reciprocal(focal["opposed_champion_matrix"])
