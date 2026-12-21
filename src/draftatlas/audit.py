"""Describe the source tables before exclusions."""

from .config import utc
from .io import GAME_IDS, inputs, put

import pandas as pd


def run(paths):
    raw = inputs(paths.source)
    columns, issues = [], []

    def note(table, code, count):
        issues.append({"table": table, "reason_code": code, "count": int(count)})

    keys = {"games": GAME_IDS, "rosters": GAME_IDS + ["team_id", "player_id"],
            "teams": ["title", "team_id"], "players": ["title", "player_id"],
            "characters": ["title", "character_id"], "series": ["series_id"]}
    titles = {}
    for name, frame in raw.items():
        if "title" in frame:
            titles[name] = frame.title.value_counts().to_dict()
        note(name, "exact_duplicate_copy", frame.duplicated().sum())
        distinct = frame.drop_duplicates()
        note(name, "conflicting_key_rows", distinct.duplicated(keys[name], keep=False).sum())
        for column in frame:
            columns.append({"table": name, "column": column, "dtype": str(frame[column].dtype),
                            "missing": int(frame[column].str.strip().eq("").sum()), "rows": len(frame)})
    games = raw["games"].query("title == 'lol'")
    roster = raw["rosters"].query("title == 'lol'")
    joined = roster.merge(games.drop_duplicates(GAME_IDS), on=GAME_IDS, how="left",
                          suffixes=("", "_game"), indicator=True)
    matched = joined.loc[joined._merge.eq("both")]
    note("rosters", "orphan_game_key", joined._merge.eq("left_only").sum())
    note("rosters", "game_number_mismatch", matched.game_number.ne(matched.game_number_game).sum())
    side_ok = ((matched.team_id.eq(matched.team1_id) & matched.side.eq(matched.team1_side)) |
               (matched.team_id.eq(matched.team2_id) & matched.side.eq(matched.team2_side)))
    note("rosters", "team_or_side_mismatch", (~side_ok).sum())
    for name, col in (("teams", "team_id"), ("players", "player_id"), ("characters", "character_id")):
        note("rosters", f"missing_{name}_lookup",
             (~roster[col].isin(raw[name].query("title == 'lol'")[col])).sum())
    times = utc(games.started_at)
    note("games", "invalid_started_at", times.isna().sum())
    active = roster.loc[roster.participation_status.str.strip().str.casefold().eq("active")]
    summary = {"title_counts": titles, "lol_series": len(raw["series"]), "lol_games": len(games),
               "lol_roster_rows": len(roster), "lol_active_rows": len(active),
               "utc_start": str(times.min()), "utc_end": str(times.max()),
               "patch_counts": games.patch.value_counts().to_dict(),
               "game_number_counts": games.game_number.value_counts().to_dict(),
               "year_counts": times.dt.year.dropna().astype(int).value_counts().to_dict(),
               "finished": games.finished.value_counts().to_dict(),
               "session_valid": games.session_valid.value_counts().to_dict(),
               "winner_missing": int(games.winner_team_id.eq("").sum()),
               "participation": roster.participation_status.value_counts().to_dict(),
               "active_cardinality": active.groupby(GAME_IDS).size().value_counts().to_dict()}
    out = paths.output / "reports"
    put(out / "audit_summary.json", summary)
    put(out / "audit_columns.parquet", pd.DataFrame(columns))
    put(out / "audit_issue_counts.parquet", pd.DataFrame(issues))
    return "PASS", summary
