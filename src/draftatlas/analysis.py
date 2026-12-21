"""Materialized historical scopes, with one shared out-of-time baseline."""

import json
from collections import defaultdict
from dataclasses import asdict

import pandas as pd

from . import baseline, champions, composition, counter, player_pool, synergy
from .config import FOCAL, SCOPES, FilterSpec
from .io import parquet, put


def on_demand(paths, spec, manifest_id):
    """Compute a sparse analysis view with eligible teams or a player-only filter."""
    players = parquet(paths.output, "player_game")
    selected_players = spec.apply(players)
    results = {**player_pool.compute(selected_players), **champions.compute(selected_players)}
    if spec.role is not None:
        for name in ("player_champion_matrix", "player_pool_summary"):
            results[name]["verified_role"] = spec.role
    if spec.player_id is None and spec.role is None:
        all_teams = parquet(paths.output, "team_game")
        teams = spec.apply(all_teams)
        scores = parquet(paths.output, "baseline_oof")[["game_key", "p_blue", "p_red"]]
        teams = teams.merge(scores, on="game_key", validate="many_to_one")
        teams["p_self"] = teams.p_blue.where(teams.side.eq("blue"), teams.p_red)
        names = players.dropna(subset=["champion_name"]).drop_duplicates("champion_id").set_index("champion_id").champion_name
        # Opponents come from complete source games even when a side or focal team is selected.
        relevant = players.loc[players.game_key.isin(teams.game_key)]
        results.update(synergy.compute(teams, names))
        results.update(counter.compute(teams, counter.observations(relevant), names))
        compositions = spec.apply(parquet(paths.output, "team_composition_features"))
        results["composition_summary"] = composition.summarize(compositions)
    filter_json = json.dumps(asdict(spec), sort_keys=True)
    return {name: frame.assign(scope=spec.scope, focal_team=spec.team_id or "GLOBAL",
                               filter_grain="custom", filter_spec=filter_json, manifest_id=manifest_id)
            for name, frame in results.items()}


def run(paths, manifest_id):
    players = parquet(paths.output, "player_game")
    teams = parquet(paths.output, "team_game")
    mapping = parquet(paths.output, "champion_mapping")
    oof, diagnostic = baseline.run(paths.output, teams)
    teams = teams.merge(oof[["game_key", "p_blue", "p_red"]], on="game_key", validate="many_to_one")
    teams["p_self"] = teams.p_blue.where(teams.side.eq("blue"), teams.p_red)
    opposed = counter.observations(players)
    names = (players.sort_values(["started_at", "game_key"]).dropna(subset=["champion_name"])
             .drop_duplicates("champion_id", keep="last").set_index("champion_id").champion_name)
    compositions, coverage = composition.run(paths, teams, mapping, manifest_id)
    buffers = defaultdict(list)

    def collect(tables, scope, team, grain="scope"):
        for name, frame in tables.items():
            buffers[name].append(frame.assign(scope=scope, focal_team=team, filter_grain=grain,
                                               manifest_id=manifest_id))

    for scope in SCOPES:
        for team in (None, *FOCAL):
            spec = FilterSpec(scope=scope, team_id=team)
            ps, ts, cs = (spec.apply(frame) for frame in (players, teams, compositions))
            label = team or "GLOBAL"
            collect(player_pool.compute(ps), scope, label)
            collect(player_pool.compute(ps, per_patch=True), scope, label, "patch")
            collect(champions.compute(ps), scope, label)
            collect(synergy.compute(ts, names), scope, label)
            collect(counter.compute(ts, opposed, names), scope, label)
            collect({"composition_summary": composition.summarize(cs)}, scope, label)
    sizes = {}
    for name, frames in buffers.items():
        populated = [frame for frame in frames if not frame.empty]
        table = pd.concat(populated, ignore_index=True) if populated else frames[0]
        for column in table.columns:
            if table[column].dtype == object and (column.endswith(("_id", "_name")) or column in
                                                    ("role", "side", "patch", "tag_signature")):
                table[column] = table[column].astype("string")
        put(paths.output / "matrices" / f"{name}.parquet", table)
        sizes[name] = len(table)
    return ("PASS" if diagnostic["scored_games"] and sizes["lane_counter_matrix"] and sizes["cross_role_counter_matrix"]
            else "PARTIAL"), {"matrices": sizes, "baseline": diagnostic, "features": coverage.to_dict("records"),
                              "same_position": "PASS" if sizes["lane_counter_matrix"] else "BLOCKED",
                              "cross_role": "PASS" if sizes["cross_role_counter_matrix"] else "BLOCKED",
                              "tactical": "PASS" if coverage.iloc[1:].coverage.eq(1).all() else "PARTIAL"}
