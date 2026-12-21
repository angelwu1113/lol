import numpy as np
import pandas as pd

from draftatlas.baseline import features, fit, oriented, splits


def example(tables):
    base = tables["team_game"].query("series_id == 'S1'").iloc[:2].copy()
    game_tables = []
    for i in range(265):
        item = base.copy()
        item["series_id"] = f"s{i:03}"
        item["game_key"] = f"g{i:03}"
        item["started_at"] = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=i // 2)
        item["won"] = [i % 3 == 0, i % 3 != 0]
        item["patch"] = "15.1" if i < 106 else "15.10"
        game_tables.append(item)
    long_game = game_tables[0].assign(game_key="g999", started_at=pd.Timestamp("2025-05-01", tz="UTC"))
    return pd.concat([*game_tables, long_game], ignore_index=True)


def test_series_windows_purge_and_prior_vocabulary(tables):
    teams = example(tables)
    for _, train, test, _ in splits(oriented(teams)):
        assert set(train.series_id).isdisjoint(test.series_id)
        assert train.started_at.max() < test.started_at.min()
    row = next(oriented(teams).itertuples())
    fields = features(row)
    assert all(k.split("=")[0] in {"champion", "team", "patch"} for k in fields)
    output, folds, diagnostic = fit(teams)
    assert folds.purged_series.iloc[0] == 1
    assert folds.unseen_categories.iloc[0] == 1
    assert output.loc[output.series_id.eq("s000"), "p_blue"].isna().all()
    scored = output.dropna(subset=["p_blue"])
    assert np.allclose(scored.p_blue + scored.p_red, 1)
    assert diagnostic["scored_games"] == len(scored) > 0
