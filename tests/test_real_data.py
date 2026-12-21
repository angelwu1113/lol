"""Independent checks on the authorized LoL snapshot and saved analysis."""

import csv
import json
import math
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime

import nbformat
import numpy as np
import pandas as pd
import pytest
import zstandard

from draftatlas.config import FOCAL, ROOT, ROLES, RULES, Paths
from draftatlas.io import digest, put
from draftatlas.reporting import NOTEBOOKS, security

pytestmark = pytest.mark.real_data
PRIOR_SNAPSHOT = {
    "meta/games.csv": "b4161bb5b31ef47bce33b02bb1603a06e0ae7f2b",
    "meta/rosters.csv": "333e62a7062a334c1078977878a3b1bf62caad59",
    "lol/series.csv": "5fd9bca59a5e7cb25551c94dd6b3336e60b39b43",
}


@pytest.fixture(scope="module")
def local():
    paths = Paths.load()
    assert paths.source.is_dir(), "Real GRID is required through STL_DATA_DIR"
    assert (paths.output / "processed/games_clean.parquet").is_file(), "Run the real cleaning pipeline first"
    return paths


def read(local, name, directory="processed"):
    return pd.read_parquet(local.output / directory / f"{name}.parquet")


def report(local, name):
    return json.loads((local.output / "reports" / f"{name}.json").read_text())


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def raw_game_key(row):
    return tuple(row[k] for k in ("title", "series_id", "session", "game_id"))


@pytest.fixture(scope="module")
def raw_reference(local):
    raw_games = [r for r in csv_rows(local.source / "meta/games.csv") if r["title"] == "lol"]
    roster = [r for r in csv_rows(local.source / "meta/rosters.csv") if r["title"] == "lol"]
    active = [r for r in roster if r["participation_status"].strip().lower() == "active"]
    series = csv_rows(local.source / "lol/series.csv")
    by_key, games = defaultdict(list), defaultdict(list)
    for row in active:
        by_key[raw_game_key(row)].append(row)
    for row in raw_games:
        games[raw_game_key(row)].append(row)
    completed, strict = {}, {}
    for key, duplicates in games.items():
        if any(d != duplicates[0] for d in duplicates):
            continue
        r = duplicates[0]
        sides = {r["team1_id"]: r["team1_side"].lower(), r["team2_id"]: r["team2_side"].lower()}
        if (r["session_valid"].lower() not in ("true", "1") or r["finished"].lower() not in ("true", "1")
                or r["winner_team_id"] not in sides or len(sides) != 2 or not all(sides)
                or set(sides.values()) != {"blue", "red"} or not r["patch"] or not r["game_number"].isdigit()
                or int(r["game_number"]) < 1 or any(not x or "|" in x for x in key)):
            continue
        try:
            datetime.fromisoformat(r["started_at"]).astimezone(UTC)
        except ValueError:
            continue
        completed[key] = r
        lineup = [dict(items) for items in dict.fromkeys(tuple(r.items()) for r in by_key[key])]
        if Counter(p["team_id"] for p in lineup) != Counter({t: 5 for t in sides}):
            continue
        if any(len({p[col] for p in lineup}) != 10 or any(not p[col] for p in lineup)
               for col in ("player_id", "character_id")):
            continue
        if any(p["game_number"] != r["game_number"] or sides.get(p["team_id"]) != p["side"].lower() for p in lineup):
            continue
        strict[key] = (r, lineup)
    return raw_games, roster, active, series, completed, strict, by_key


def test_independent_reference_and_focal_regressions(local, raw_reference):
    raw_games, roster, active, series, complete, cleaned, by_key = raw_reference
    summary = report(local, "clean_summary")
    saved = read(local, "games_clean")
    assert set(saved.game_key) == {"|".join(k) for k in cleaned}
    counts = {"series": len(series), "raw_games": len(raw_games), "eligible_games": len(complete),
              "clean_games": len(cleaned), "game1": 0, "recent_game1": 0, "raw_roster": len(roster),
              "active_roster": len(active), "joined_active": sum(len(by_key[k]) for k in complete)}
    focal, blaber, duo = Counter(), Counter(), Counter()
    for game, lineup in cleaned.values():
        game1 = int(game["game_number"]) == 1
        recent = datetime.fromisoformat(game["started_at"]).astimezone(UTC).year == 2026
        counts["game1"] += game1
        counts["recent_game1"] += game1 and recent
        for team in (game["team1_id"], game["team2_id"]):
            won = game["winner_team_id"] == team
            if team in FOCAL:
                focal[team, "games"] += 1
                focal[team, "wins"] += won
                focal[team, "game1"] += game1
                focal[team, "game1_wins"] += won and game1
            players = [p for p in lineup if p["team_id"] == team]
            if team == FOCAL[0] and any(p["player_name"].casefold() == "blaber" and
                                      p["character_name"].casefold() == "vi" for p in players):
                blaber["n"] += 1
                blaber["wins"] += won
                blaber["game1_n"] += game1
                blaber["game1_wins"] += won and game1
            if {"xayah", "rakan"} <= {p["character_name"].casefold() for p in players}:
                duo["n"] += 1
                duo["wins"] += won
                duo["game1_n"] += game1
                duo["game1_wins"] += won and game1
    assert summary["eligible_games"] == counts["eligible_games"]
    assert summary["joined_active_rows"] == counts["joined_active"]
    assert summary["player_games"] == len(cleaned) * 10
    assert summary["team_games"] == len(cleaned) * 2
    archive = json.loads((local.output / "manifests/run_manifest.json").read_text())
    same = all(archive["sources"][p]["git_blob"] == expected for p, expected in PRIOR_SNAPSHOT.items())
    exclusions = read(local, "exclusions")
    reasons = exclusions.loc[exclusions.first_failed_step.isin(["game", "roster"]) &
                             exclusions.severity.eq("ERROR")].reason_code.value_counts().to_dict()
    put(local.output / "reports/reference_reconciliation.json",
        {"same_snapshot": same, "source_commit": archive["source_commit"], "observed": counts,
         "focal": {t: {scope: focal[t, scope] for scope in ("games", "wins", "game1", "game1_wins")} for t in FOCAL},
         "cloud9_blaber_vi": dict(blaber), "xayah_rakan": dict(duo), "exclusion_reason_counts": reasons,
         "source_change": None if same else "One or more source blobs differ from the reference; verify against current raw rows."})
    if same:
        assert tuple(counts.values()) == (745, 1741, 1697, 1694, 728, 202, 17427, 17415, 16973)
        assert [focal[FOCAL[0], k] for k in ("games", "wins", "game1", "game1_wins")] == [141, 89, 53, 36]
        assert [focal[FOCAL[1], k] for k in ("games", "wins", "game1", "game1_wins")] == [94, 53, 37, 19]
        assert list(blaber.values()) == [18, 12, 13, 9]
        assert list(duo.values()) == [119, 72, 46, 32]
    pool = read(local, "player_champion_matrix", "matrices")
    cohesion = read(local, "champion_synergy_matrix", "matrices")
    for scope, prefix in (("ALL", ""), ("GAME1", "game1_")):
        cell = pool.loc[pool.scope.eq(scope) & pool.focal_team.eq(FOCAL[0]) &
                        pool.filter_grain.eq("scope") & pool.player_name.str.casefold().eq("blaber") &
                        pool.champion_name.str.casefold().eq("vi")]
        assert len(cell) == 1 and (cell.n.item(), cell.wins.item()) == (blaber[prefix + "n"], blaber[prefix + "wins"])
        cells = cohesion.loc[cohesion.scope.eq(scope) & cohesion.focal_team.eq("GLOBAL")]
        idx = [frozenset(pair) == {"Xayah", "Rakan"} for pair in zip(cells.champion_a_name, cells.champion_b_name)]
        cell = cells.loc[idx]
        assert len(cell) == 1 and (cell.n.item(), cell.wins.item()) == (duo[prefix + "n"], duo[prefix + "wins"])


def test_persisted_canonical_integrity_sources_and_scopes(local):
    games, players, teams = [read(local, t) for t in ("games_clean", "player_game", "team_game")]
    for frame, cols in [(games, ["game_key"]), (teams, ["game_key", "team_id"]),
                        (players, ["game_key", "team_id", "player_id"])]:
        assert not frame.duplicated(cols).any()
        assert frame[cols].equals(frame.sort_values(cols)[cols].reset_index(drop=True))
        assert set(frame.game_key) == set(games.game_key)
        assert str(frame.started_at.dt.tz) == "UTC"
        assert all(isinstance(k, str) for k in frame.patch)
        assert frame.is_game1.equals(frame.game_number.eq(1))
        assert frame.is_recent_2026.equals(frame.started_at.dt.year.eq(2026))
    assert players.groupby(["game_key", "team_id"]).size().eq(5).all()
    assert players.groupby("game_key").player_id.nunique().eq(10).all()
    assert players.groupby("game_key").champion_id.nunique().eq(10).all()
    assert teams.groupby("game_key").won.sum().eq(1).all()
    assert teams.groupby("game_key").side.agg(set).eq({"blue", "red"}).all()
    assert len(players.merge(teams[["game_key", "team_id"]], on=["game_key", "team_id"])) == len(players)
    check = teams.merge(games[["game_key", "winner_team_id"]], on="game_key", validate="many_to_one")
    assert check.won.equals(check.team_id.eq(check.winner_team_id))
    assert all(list(c) == sorted(set(c)) and len(c) == 5 for c in teams.champion_ids)
    manifest = json.loads((local.output / "manifests/run_manifest.json").read_text())
    for name, info in manifest["sources"].items():
        assert digest(local.source / name) == info["sha256"]
    assert manifest["source_unchanged"]
    validation = report(local, "validation")
    for path, info in validation["artifacts"].items():
        if path.endswith(".parquet"):
            assert digest(local.output / path) == info["sha256"]


def test_matrix_scope_invariants(local):
    players, teams = read(local, "player_game"), read(local, "team_game")
    lookup = {name: read(local, name, "matrices") for name in (
        "champion_synergy_matrix", "champion_triple_matrix", "opposed_champion_matrix",
        "lane_counter_matrix", "cross_role_counter_matrix", "champion_summary", "player_champion_matrix")}
    role_count = players.loc[players.role_verified].groupby(["game_key", "role"]).team_id.nunique()
    roles = read(local, "role_coverage")
    paired = roles.loc[roles.grouping.eq("same_position_pairs")].iloc[0]
    assert paired.verified == role_count.eq(2).sum()
    assert paired.total == 5 * teams.game_key.nunique()
    for scope in ("ALL", "GAME1", "RECENT_2026", "RECENT_2026_GAME1"):
        selected = teams.loc[(teams.game_number.eq(1) if "GAME1" in scope else True) &
                             (teams.started_at.dt.year.eq(2026) if "RECENT" in scope else True)] if scope != "ALL" else teams
        for target in ("GLOBAL", *FOCAL):
            eligible = selected if target == "GLOBAL" else selected.loc[selected.team_id.eq(target)]
            chosen = {name: m.loc[m.scope.eq(scope) & m.focal_team.eq(target) & m.filter_grain.eq("scope")]
                      for name, m in lookup.items()}
            for name in ("champion_synergy_matrix", "champion_triple_matrix"):
                assert chosen[name].n.sum() == 10 * len(eligible)
            assert chosen["opposed_champion_matrix"].n.sum() == 25 * len(eligible)
            assert chosen["champion_summary"].team_pick_share.sum() == pytest.approx(5)
            assert chosen["player_champion_matrix"].groupby("player_id").pick_share.sum().sub(1).abs().lt(1e-12).all()
            if target != "GLOBAL":
                continue
            assert chosen["champion_summary"].game_pick_presence.sum() == pytest.approx(10)
            for name, roles in (("opposed_champion_matrix", ()), ("lane_counter_matrix", ("role",)),
                                ("cross_role_counter_matrix", ("self_role", "enemy_role"))):
                frame = chosen[name]
                keys = ["self_champion_id", "enemy_champion_id", *roles]
                counts = {tuple(row[k] for k in keys): (row["n"], row["wins"]) for row in frame.to_dict("records")}
                for k, (n, w) in counts.items():
                    reverse = (k[1], k[0], *k[2:][::-1])
                    assert counts[reverse] == (n, n - w)


def test_fixed_seed_matrix_spot_checks(local):
    rng = random.Random(42)
    players = read(local, "player_game")
    teams = read(local, "team_game")
    lineup = {(r.game_key, r.team_id): set(r.champion_ids) for r in teams.itertuples()}
    role_index = {(r.game_key, r.team_id, r.champion_id): r.role for r in players.itertuples() if r.role_verified}
    team_rows, player_rows = list(teams.itertuples()), list(players.itertuples())
    oof = read(local, "baseline_oof").set_index("game_key")
    checked = {}
    specs = {
        "player_champion_matrix": "M1", "champion_patch_matrix": "M2",
        "champion_synergy_matrix": "M3", "champion_triple_matrix": "M4",
        "opposed_champion_matrix": "M5", "lane_counter_matrix": "M6",
        "cross_role_counter_matrix": "M7", "composition_summary": "M8",
    }
    mapped = read(local, "champion_mapping")
    tags = {(r.patch, r.champion_id): list(r.tags) for r in mapped.itertuples() if r.mapping_status == "MATCHED"}
    signatures = {}
    for t in team_rows:
        keys = [(t.patch, c) for c in t.champion_ids]
        if all(k in tags for k in keys):
            mix = Counter(tag for k in keys for tag in tags[k])
            signatures[t.game_key, t.team_id] = "|".join(f"{tag}:{mix[tag]}" for tag in
                                                       ("Tank", "Fighter", "Mage", "Assassin", "Marksman", "Support"))
    for name, matrix_id in specs.items():
        all_rows = read(local, name, "matrices")
        manifest = json.loads((local.output / "manifests/run_manifest.json").read_text())
        assert all_rows.manifest_id.eq(manifest["manifest_id"]).all()
        table = all_rows.loc[all_rows.scope.eq("ALL") & all_rows.focal_team.eq("GLOBAL")]
        expected_columns = {"n", "wins", "raw_win_rate", "beta_smoothed_win_rate", "wilson_low", "wilson_high"}
        assert expected_columns <= set(all_rows)
        assert not np.isinf(all_rows.select_dtypes(include="number").to_numpy(dtype=float, na_value=np.nan)).any()
        choices = table.loc[table.n.ge(5)]
        if choices.empty:
            choices = table
        if choices.empty:
            checked[matrix_id] = {"status": "BLOCKED", "cells": 0}
            continue
        if name == "player_champion_matrix":
            patch = choices.loc[choices.filter_grain.eq("patch")]
            scope = choices.loc[choices.filter_grain.eq("scope")]
            sample = [*rng.sample(list(scope.itertuples()), min(4, len(scope))),
                      *rng.sample(list(patch.itertuples()), min(1, len(patch)))]
        else:
            sample = rng.sample(list(choices.itertuples()), min(5, len(choices)))
        cells = []
        for cell in sample:
            scored = []
            if matrix_id == "M1":
                base = [p for p in player_rows if p.player_id == cell.player_id and
                        (cell.filter_grain != "patch" or p.patch == cell.patch)]
                observations = [p for p in base if p.champion_id == cell.champion_id]
                assert cell.player_total_games == len(base)
                assert cell.pick_share == pytest.approx(len(observations) / len(base))
            elif matrix_id == "M2":
                observations = [p for p in player_rows if p.patch == cell.patch and p.champion_id == cell.champion_id]
                eligible = [t for t in team_rows if t.patch == cell.patch]
                assert cell.n_team_games == len(eligible)
                assert cell.team_pick_share == pytest.approx(len(observations) / len(eligible))
            elif matrix_id in ("M3", "M4"):
                champions = {cell.champion_a_id, cell.champion_b_id}
                if matrix_id == "M4":
                    champions.add(cell.champion_c_id)
                observations = [t for t in team_rows if champions <= lineup[t.game_key, t.team_id]]
                marginal = [sum(c in t.champion_ids for t in team_rows) for c in champions]
                expected = math.prod(marginal) / len(team_rows) ** (len(champions) - 1)
                assert cell.n_team_games == len(team_rows)
                assert cell.expected_co_pick_count == pytest.approx(expected)
                assert cell.synergy_lift == pytest.approx(len(observations) / expected)
            elif matrix_id in ("M5", "M6", "M7"):
                observations = []
                eligible = []
                for t in team_rows:
                    if cell.self_champion_id not in t.champion_ids:
                        continue
                    other = lineup[t.game_key, t.opponent_id]
                    role = role_index.get((t.game_key, t.team_id, cell.self_champion_id))
                    opposing = (cell.enemy_champion_id in other)
                    if matrix_id == "M6":
                        if role != cell.role or not any(role_index.get((t.game_key, t.opponent_id, c)) == cell.role for c in other):
                            continue
                        opposing &= role_index.get((t.game_key, t.opponent_id, cell.enemy_champion_id)) == cell.role
                    if matrix_id == "M7":
                        if role != cell.self_role or not any(r and r != role for r in
                                [role_index.get((t.game_key, t.opponent_id, c)) for c in other]):
                            continue
                        opposing &= role_index.get((t.game_key, t.opponent_id, cell.enemy_champion_id)) == cell.enemy_role
                    eligible.append(t)
                    if opposing:
                        observations.append(t)
                assert cell.self_eligible_team_games == len(eligible)
                assert cell.exposure_share == pytest.approx(len(observations) / len(eligible))
            else:
                observations = [t for t in team_rows if signatures.get((t.game_key, t.team_id)) == cell.tag_signature]
                assert cell.eligible_team_games == len(signatures)
                assert cell.excluded_partial_team_games == len(team_rows) - len(signatures)
            won, n = sum(r.won for r in observations), len(observations)
            assert cell.n == n and cell.wins == won
            assert cell.raw_win_rate == pytest.approx(won / n)
            assert cell.beta_smoothed_win_rate == pytest.approx((won + 2) / (n + 4))
            assert cell.wilson_low <= cell.raw_win_rate + 1e-12 and cell.wilson_high >= cell.raw_win_rate - 1e-12
            if matrix_id in ("M3", "M4", "M5", "M6", "M7"):
                scored = [(t.won, oof.at[t.game_key, "p_blue" if t.side == "blue" else "p_red"]) for t in observations]
                scored = [(w, p) for w, p in scored if pd.notna(p)]
                assert cell.n_scored == len(scored) and cell.wins_scored == sum(w for w, _ in scored)
                if len(scored) >= 5:
                    assert cell.expected_win_rate == pytest.approx(sum(p for _, p in scored) / len(scored))
                    assert cell.adjusted_residual == pytest.approx(sum(w - p for w, p in scored) / len(scored))
                else:
                    assert pd.isna(cell.expected_win_rate) and pd.isna(cell.adjusted_residual)
            ids = {k: v for k, v in cell._asdict().items() if k.endswith("_id") and k != "manifest_id"}
            cells.append({"keys": ids, "patch": str(getattr(cell, "patch", "ALL")), "n": n, "wins": won,
                          "scored_n": len(scored) if matrix_id in ("M3", "M4", "M5", "M6", "M7") else None})
        checked[matrix_id] = {"status": "PASS", "cells": cells}
    composition = read(local, "team_composition_features")
    feature_rows = []
    for number in rng.sample(range(len(composition)), min(5, len(composition))):
        row = composition.iloc[number]
        known = [tags[(row.patch, c)] for c in row.champion_ids if (row.patch, c) in tags]
        counted = Counter(tag for group in known for tag in group)
        assert row.mapping_coverage == len(known) / 5
        assert row.unknown_count == 5 - len(known)
        for tag in ("Tank", "Fighter", "Mage", "Assassin", "Marksman", "Support"):
            assert row[f"tag_{tag.lower()}"] == counted[tag]
        feature_rows.append({"game_key": row.game_key, "team_id": row.team_id, "known": len(known), "possible": 5})
    checked["M8"]["team_feature_cells"] = feature_rows
    put(local.output / "reports/matrix_spot_checks.json", checked)


def test_roles_enrichment_and_tactical_gates(local):
    players = read(local, "player_game")
    evidence = pd.read_csv(local.output / "external/role_evidence.csv", dtype=str, keep_default_na=False).set_index("evidence_id")
    verified = players.loc[players.role_verified]
    assert not verified.role_conflict.any()
    assert set(verified.role) <= set(ROLES)
    assert not verified.duplicated(["game_key", "team_id", "role"]).any()
    assert set(verified.evidence_id) <= set(evidence.index)
    assert players.loc[~players.role_verified, "role"].eq("UNKNOWN").all()
    for r in verified.itertuples():
        entry = evidence.loc[r.evidence_id]
        assert (entry.player_id, entry.team_id, entry.role) == (r.player_id, r.team_id, r.role)
        assert entry.source_url.startswith("https://") and entry.source_date and entry.evidence_summary
        assert entry.source_tier in ("1", "2") and entry.review_status == "approved"
        if entry.scope == "GAME":
            assert entry.game_key == r.game_key
        else:
            assert pd.Timestamp(entry.valid_from_utc, tz="UTC") <= r.started_at < pd.Timestamp(entry.valid_to_utc, tz="UTC")
            assert not entry.event or entry.event == r.event
    assert len(verified) / len(players) >= RULES["role_overall_min"]
    for t in FOCAL:
        rows = players.loc[players.team_id.eq(t) & players.started_at.dt.year.eq(2026)]
        assert len(rows) and rows.role_verified.mean() >= RULES["role_focal_min"]
    mapping = read(local, "champion_mapping")
    hits = mapping.loc[mapping.mapping_status.eq("MATCHED")]
    assert hits.player_games.sum() / len(players) >= RULES["ddragon_rows_min"]
    assert len(hits) / len(mapping) >= RULES["ddragon_keys_min"]
    versions = json.loads((local.output / "external/ddragon/api/versions.json").read_text())
    for r in hits.itertuples():
        assert r.version == max((v for v in versions if v.rsplit(".", 1)[0] == r.patch),
                                key=lambda v: tuple(map(int, v.split("."))))
        assert r.mapping_method in ("EXACT_NORMALIZED", "REVIEWED_ALIAS")
    features = read(local, "champion_features")
    from draftatlas.composition import TRAITS

    reviews = local.output / "external/champion_features.csv"
    if not reviews.is_file():
        assert features[list(TRAITS)].isna().all().all()
    composition = read(local, "team_composition_features")
    for trait in TRAITS:
        assert composition.loc[composition[f"{trait}_count_known"].lt(5), f"{trait}_total"].isna().all()
    assert (composition.mapping_coverage == composition.mapped_count / 5).all()


def test_saved_baseline(local):
    predictions = read(local, "baseline_oof")
    folds = read(local, "baseline_folds")
    assert (folds.train_end < folds.test_start).all()
    assert folds.train_games.ge(100).all()
    assert predictions.groupby("series_id").fold.nunique().le(1).all()
    scored = predictions.dropna(subset=["p_blue"])
    assert len(scored) and scored.p_blue.between(0, 1).all()
    assert (scored.p_blue + scored.p_red).sub(1).abs().lt(1e-12).all()
    assert predictions.loc[predictions.fold.isna(), "p_blue"].isna().all()


def test_both_feeds_were_exercised_and_reconciled(local):
    index = {r["series_id"]: r["file"] for r in csv_rows(local.source / "lol/series.csv")}
    expected = {"2754338": (2413, 2700, 62, 3), "3000378": (3907, 4338, 78, 4)}
    schema, results = report(local, "event_schema_audit"), report(local, "draft_sample_validation")
    actions = read(local, "draft_actions_sample", "reports")
    assert not actions.duplicated(["game_key", "action_order"]).any()
    archive = json.loads((local.output / "manifests/run_manifest.json").read_text())
    same_source = all(archive["sources"][p]["git_blob"] == v for p, v in PRIOR_SNAPSHOT.items())
    for series in expected:
        feed, counts, envelopes, dragon_overlap = local.source / index[series], Counter(), 0, 0
        with zstandard.open(feed, "rt", encoding="utf-8") as stream:
            for line in stream:
                ep = json.loads(line)
                envelopes += 1
                event_types = [event["type"] for event in ep["events"]]
                counts.update(event_types)
                dragon_overlap += ("player-completed-slayDragon" in event_types and
                                   any(k.startswith("player-completed-slay") and k.endswith("Drake") for k in event_types))
        assert schema[series]["file_sha256"] == digest(feed)
        assert (schema[series]["envelopes"], schema[series]["events"], schema[series]["types"]) == (
            envelopes, sum(counts.values()), len(counts))
        assert results[series]["status"] == "PASS"
        selected = actions.loc[actions.series_id.eq(series)]
        assert selected.groupby(["game_key", "team_id", "action_type"]).size().eq(5).all()
        assert schema[series]["typed_generic_dragon_same_envelope"] == dragon_overlap
        if same_source:
            assert (envelopes, sum(counts.values()), len(counts), selected.game_key.nunique()) == expected[series]
            assert all(not c.get("prior_pick_overlap") for c in results[series]["checks"])
            assert (dragon_overlap > 0) is (series == "3000378")
            assert schema[series]["explicit_ward_events"] == 0


def test_executed_notebooks_figures_docs_and_git(local):
    statuses = report(local, "notebook_execution")
    assert {r["name"] for r in statuses if r["status"] == "PASS"} == set(NOTEBOOKS)
    for r in statuses:
        source = nbformat.read(ROOT / "notebooks" / (r["name"] + ".ipynb"), as_version=4)
        executed = nbformat.read(local.output / r["executed"], as_version=4)
        assert all(not c.outputs and c.execution_count is None for c in source.cells if c.cell_type == "code")
        assert all(c.execution_count and all(o.output_type != "error" for o in c.outputs)
                   for c in executed.cells if c.cell_type == "code")
        assert (local.output / r["figure"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for relative in ("README.md", "docs/DATA_DICTIONARY.md", "docs/METHODOLOGY.md",
                     "docs/ROLE_EVIDENCE_GUIDE.md", "docs/TEST_PLAN.md"):
        assert (ROOT / relative).stat().st_size > 0
    for stage in ("audit", "clean", "roles", "enrich", "analyze", "events-smoke", "notebooks", "validate", "run-all"):
        assert f"python -m draftatlas.cli {stage}" in (ROOT / "README.md").read_text()
    assert (local.output / "reports/FINAL_VALIDATION.md").stat().st_size > 0
    assert security(local)["passed"]
