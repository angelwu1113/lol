import pytest

from draftatlas.synergy import combinations_for, compute


def test_sparse_combinations_and_denominator(tables):
    team = tables["team_game"].query("team_id == '01'").assign(p_self=.4)
    names = {c: c for c in "ABCDEFG"}
    result = compute(team, names)
    matrix = result["champion_synergy_matrix"]
    triples = result["champion_triple_matrix"]
    assert matrix.n.sum() == triples.n.sum() == 40
    assert (matrix.champion_a_id < matrix.champion_b_id).all()
    assert set(matrix.champion_a_id).union(matrix.champion_b_id) <= set("ABCDEFG")
    row = matrix.query("champion_a_id == 'A' and champion_b_id == 'B'").iloc[0]
    assert (row.n_a, row.n_b, row.n, row.wins) == (3, 2, 2, 1)
    assert row.synergy_lift == pytest.approx(4 / 3)
    assert row.conditional_b_given_a == pytest.approx(2 / 3)
    assert row.raw_win_rate == .5
    assert triples.loc[triples.n.ge(5)].empty
    assert list(combinations_for("EDCBA", 2)) == list(combinations_for("ABCDE", 2))
    with pytest.raises(ValueError):
        list(combinations_for("AACDE", 2))
