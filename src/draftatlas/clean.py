"""Validate full game and roster keys before materializing analytics grains."""

from collections import Counter

import pandas as pd

from .config import Blocked, FOCAL, ROLES, utc
from .io import GAME_IDS, inputs, key, parse_bool, put

ROLE_DEFAULTS = {
    "role": "UNKNOWN", "role_source": None, "role_confidence": "UNKNOWN",
    "role_verified": False, "role_scope": None, "evidence_id": None,
    "role_conflict": False, "role_candidate": None,
}


def clean_tables(raw):
    exclusions = []

    def log(table, game_key, reasons, stage, severity="ERROR", source=None, first=None):
        for reason in reasons:
            exclusions.append((game_key, source or game_key, reason, stage, severity, table, first or stage))

    def deduplicate(name, frame, columns):
        copies = frame.duplicated(keep="first")
        for index, row in frame.loc[copies].iterrows():
            log(name, row.get("game_key"), ["EXACT_DUPLICATE"], "deduplicate", "INFO", str(index + 2))
        frame = frame.loc[~copies]
        conflicts = frame.duplicated(columns, keep=False)
        for index, row in frame.loc[conflicts].iterrows():
            log(name, row.get("game_key"), ["CONFLICTING_KEY"], "deduplicate", source=str(index + 2))
        return frame, conflicts

    tables = {}
    for name, frame in raw.items():
        if "title" in frame:
            for index in frame.index[frame.title.ne("lol")]:
                log(name, None, ["OTHER_TITLE"], "title", "INFO", str(index + 2))
            frame = frame.loc[frame.title.eq("lol")].copy()
        if name in ("games", "rosters"):
            frame["game_key"] = [key(*parts) for parts in frame[GAME_IDS].itertuples(index=False, name=None)]
        tables[name] = frame

    lookup = {}
    for name, id_col in (("series", "series_id"), ("teams", "team_id"), ("players", "player_id"),
                         ("characters", "character_id")):
        frame, conflict = deduplicate(name, tables[name], [id_col])
        lookup[name] = frame.loc[~conflict & frame[id_col].str.strip().ne("")].set_index(id_col)
    games, game_conflicts = deduplicate("games", tables["games"], GAME_IDS)
    roster, roster_conflicts = deduplicate("rosters", tables["rosters"], GAME_IDS + ["team_id", "player_id"])
    active_mask = roster.participation_status.str.strip().str.casefold().eq("active")
    for index, row in roster.loc[~active_mask].iterrows():
        log("rosters", row.game_key, ["INACTIVE"], "roster", "INFO", str(index + 2))
    orphan = ~roster.game_key.isin(games.game_key.dropna())
    for index, row in roster.loc[orphan].iterrows():
        log("rosters", row.game_key, ["ORPHAN_GAME_KEY"], "roster", "WARN", str(index + 2))
    active = {k: f for k, f in roster.loc[active_mask & ~orphan].groupby("game_key")}
    conflicting_rosters = set(roster.loc[roster_conflicts & active_mask, "game_key"])
    clean_games, players, teams = [], [], []
    eligible = joined = 0
    dates = utc(games.started_at)

    for g in games.itertuples():
        gk = g.game_key
        started = dates.at[g.Index]
        game_num = int(g.game_number) if g.game_number.isascii() and g.game_number.isdecimal() else 0
        sides = {g.team1_id: g.team1_side.strip().lower(), g.team2_id: g.team2_side.strip().lower()}
        group = active.get(gk, roster.iloc[:0])
        failures = [
            ("CONFLICTING_GAME_KEY", bool(game_conflicts.at[g.Index])),
            ("INVALID_SESSION", parse_bool(g.session_valid) is not True),
            ("UNFINISHED", parse_bool(g.finished) is not True),
            ("INVALID_WINNER", not g.winner_team_id.strip() or g.winner_team_id not in sides),
            ("INVALID_TEAMS", len(sides) != 2 or any(not t.strip() for t in sides)),
            ("INVALID_SIDES", set(sides.values()) != {"blue", "red"}),
            ("INVALID_GAME_NUMBER", game_num <= 0),
            ("INVALID_KEY", gk is None),
            ("MISSING_PATCH", not g.patch.strip()),
            ("INVALID_UTC_START", pd.isna(started)),
        ]
        game_reasons = [reason for reason, bad in failures if bad]
        if not game_reasons:
            eligible += 1
            joined += len(group)
        counts = Counter(group.team_id)
        roster_reasons = [
            ("CONFLICTING_ROSTER_KEY", gk in conflicting_rosters),
            ("ACTIVE_CARDINALITY", len(group) != 10),
            ("TEAM_CARDINALITY", counts != Counter({t: 5 for t in sides})),
            ("PLAYER_IDS", group.player_id.nunique() != len(group) or group.player_id.str.strip().eq("").any()),
            ("CHAMPION_IDS", group.character_id.nunique() != len(group) or group.character_id.str.strip().eq("").any()),
            ("ROSTER_SIDE", any(str(r.side).strip().lower() != sides.get(r.team_id) for r in group.itertuples())),
            ("ROSTER_GAME_NUMBER", pd.to_numeric(group.game_number, errors="coerce").ne(game_num).any()),
        ]
        roster_reasons = [reason for reason, bad in roster_reasons if bad]
        if game_reasons or roster_reasons:
            first = "game" if game_reasons else "roster"
            log("games", gk, game_reasons, "game", source=str(g.Index + 2), first=first)
            log("rosters", gk, roster_reasons, "roster", source=str(g.Index + 2), first=first)
            continue
        series = lookup["series"]
        shared = {"game_key": gk, "title": g.title, "series_id": g.series_id, "session": g.session,
                  "game_id": g.game_id, "patch": g.patch, "started_at": started,
                  "game_number": game_num, "is_game1": game_num == 1, "is_recent_2026": started.year == 2026}
        for col in ("event", "stage", "scheduled_start"):
            shared[col] = series.at[g.series_id, col] if g.series_id in series.index else None
        shared["scheduled_start"] = utc(shared["scheduled_start"])
        flags = []
        if g.series_id not in series.index:
            flags.append("SERIES_LOOKUP_MISSING")
        for t, side in sides.items():
            opponent = next(other for other in sides if other != t)
            won = t == g.winner_team_id
            lineup = group.loc[group.team_id.eq(t)]
            team_alias = lookup["teams"]["name"].get(t) or None
            if team_alias is None:
                flags.append("TEAM_LOOKUP_MISSING")
            team = {**shared, "team_id": t, "opponent_id": opponent, "side": side, "won": won,
                    "team_name": g.team1_name if t == g.team1_id else g.team2_name, "team_alias": team_alias}
            teams.append({**team, "champion_ids": sorted(lineup.character_id), "player_ids": sorted(lineup.player_id),
                          "role_coverage": 0.0, **{f"{role.lower()}_champion_id": None for role in ROLES}})
            for r in lineup.itertuples():
                player_alias = lookup["players"]["name"].get(r.player_id) or None
                champion_alias = lookup["characters"]["name"].get(r.character_id) or None
                if player_alias is None:
                    flags.append("PLAYER_LOOKUP_MISSING")
                if champion_alias is None:
                    flags.append("CHAMPION_LOOKUP_MISSING")
                players.append({**team, "team_name": r.team_name or team["team_name"], "player_id": r.player_id,
                                "player_name": r.player_name or None, "player_alias": player_alias,
                                "champion_id": r.character_id, "champion_name": r.character_name or None,
                                "champion_alias": champion_alias, **ROLE_DEFAULTS})
        log("games", gk, sorted(set(flags)), "metadata", "WARN")
        game = g._asdict()
        game.pop("Index")
        clean_games.append({**game, **shared, "team1_side": sides[g.team1_id], "team2_side": sides[g.team2_id],
                            "finished": True, "session_valid": True, "quality_flags": sorted(set(flags))})

    frames = {"exclusions": pd.DataFrame(exclusions, columns=[
        "game_key", "source_row_key", "reason_code", "stage", "severity", "table", "first_failed_step"])}
    for name, rows, columns in (("games_clean", clean_games, ["game_key"]),
                                 ("team_game", teams, ["game_key", "team_id"]),
                                 ("player_game", players, ["game_key", "team_id", "player_id"])):
        if not rows:
            raise Blocked("No games meet all integrity requirements")
        frames[name] = pd.DataFrame(rows).sort_values(columns).reset_index(drop=True)
    frames.update({f"{out}_clean": lookup[name].sort_index().reset_index().rename(
        columns={"character_id": "champion_id", "name": "champion_name"} if name == "characters" else {})
        for name, out in (("players", "players"), ("teams", "teams"), ("characters", "champions"))})
    summary = {"raw_lol_games": len(tables["games"]), "eligible_games": eligible,
               "joined_active_rows": joined, "clean_games": len(clean_games),
               "player_games": len(players), "team_games": len(teams)}
    return frames, summary


def run(paths):
    frames, summary = clean_tables(inputs(paths.source))
    if not paths.synthetic:
        names = frames["teams_clean"].set_index("team_id").name
        if not all(expected in str(names.get(team, "")).lower() for team, expected in zip(FOCAL, ("cloud9", "lyon"))):
            raise Blocked("Focal IDs did not reconcile with the team metadata")
        summary["focal_names_verified"] = True
    for name, frame in frames.items():
        put(paths.output / "processed" / f"{name}.parquet", frame)
    put(paths.output / "reports/clean_summary.json", summary)
    return "PASS", summary
