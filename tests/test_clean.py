import pandas as pd
import pytest

from draftatlas.clean import clean_tables
from draftatlas.io import REQUIRED, digest


def test_preserves_full_session_patch_and_source(raw, fixture_root):
    before = {name: digest(fixture_root / name) for name in REQUIRED}
    frames, counts = clean_tables(raw)
    games, roster = frames["games_clean"], frames["player_game"]
    assert (counts["clean_games"], len(roster), len(frames["team_game"])) == (4, 40, 8)
    assert set(games.patch) == {"15.1", "15.10"}
    assert set(games.loc[games.series_id.eq("S1") & games.game_id.eq("G1"), "session"]) == {"1", "2"}
    assert roster.player_id.str.startswith("0").all()
    assert str(games.started_at.dt.tz) == "UTC"
    assert before == {name: digest(fixture_root / name) for name in REQUIRED}


@pytest.mark.parametrize(("column", "value", "reason"), [
    ("finished", "false", "UNFINISHED"), ("session_valid", "false", "INVALID_SESSION"),
    ("winner_team_id", "", "INVALID_WINNER"), ("winner_team_id", "03", "INVALID_WINNER"),
    ("team2_side", "blue", "INVALID_SIDES"), ("game_number", "1.5", "INVALID_GAME_NUMBER"),
    ("started_at", "not a date", "INVALID_UTC_START"),
])
def test_game_filters(raw, column, value, reason):
    raw["games"].loc[0, column] = value
    frames, counts = clean_tables(raw)
    assert counts["clean_games"] == 3
    errors = frames["exclusions"].query("first_failed_step == 'game'")
    assert reason in set(errors.reason_code)


def test_duplicates_and_inactive(raw):
    roster = raw["rosters"]
    exact = roster.iloc[[0]]
    inactive = roster.iloc[[0]].assign(player_id="098", character_id="R", participation_status=" INACTIVE ")
    raw["rosters"] = pd.concat([roster, exact, inactive], ignore_index=True)
    frames, counts = clean_tables(raw)
    assert counts["clean_games"] == 4
    assert {"EXACT_DUPLICATE", "INACTIVE"} <= set(frames["exclusions"].reason_code)
    changed = exact.assign(character_id="R")
    raw["rosters"] = pd.concat([roster, changed], ignore_index=True)
    frames, counts = clean_tables(raw)
    assert counts["clean_games"] == 3
    assert "CONFLICTING_ROSTER_KEY" in set(frames["exclusions"].reason_code)


def test_rejects_eleven_and_wrong_team_distribution(raw):
    roster = raw["rosters"]
    extra = roster.iloc[[0]].assign(player_id="098", character_id="R")
    raw["rosters"] = pd.concat([roster, extra], ignore_index=True)
    assert clean_tables(raw)[1]["clean_games"] == 3
    raw["rosters"] = roster.copy()
    raw["rosters"].loc[0, ["team_id", "side"]] = ["02", "blue"]
    result, counts = clean_tables(raw)
    assert counts["clean_games"] == 3
    assert {"TEAM_CARDINALITY", "ROSTER_SIDE"} <= set(result["exclusions"].reason_code)


def test_game_duplicate_quarantines_both_versions(raw):
    games = raw["games"]
    raw["games"] = pd.concat([games, games.iloc[[0]], games.iloc[[1]].assign(winner_team_id="01")], ignore_index=True)
    result, counts = clean_tables(raw)
    assert counts["clean_games"] == 3
    assert {"EXACT_DUPLICATE", "CONFLICTING_GAME_KEY"} <= set(result["exclusions"].reason_code)
