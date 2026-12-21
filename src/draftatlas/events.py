"""Stream only the named feeds and reconcile their last full states."""

import json
from collections import Counter, defaultdict

import pandas as pd
import zstandard

from .config import Blocked
from .io import digest, inputs, key, parse_bool, put

SAMPLES = ("2754338", "3000378")
ACTION_COLUMNS = ["game_key", "series_id", "session", "game_id", "game_number", "action_order",
                  "action_id", "action_type", "team_id", "champion_id", "champion_name"]


def parse_feed(path, series_id):
    counts = Counter()
    sessions = {}
    totals = Counter(typed_generic_dragon_same_envelope=0, typed_generic_dragon_same_actor=0,
                     sequence_discontinuities=0, sequence_slots_skipped=0, missing_state=0,
                     full_states=0, partial_states=0)
    schema = defaultdict(Counter)
    session = previous = 0
    with zstandard.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            envelope = json.loads(line)
            if str(envelope.get("seriesId")) != series_id:
                raise ValueError("Envelope does not match the indexed series")
            totals["envelopes"] += 1
            schema["envelope"].update(envelope.keys())
            events = envelope.get("events", [])
            if not session or any(e.get("type") == "grid-started-feed" for e in events):
                session += 1
                previous = 0
                sessions[session] = None
            seq = envelope["sequenceNumber"]
            if previous and seq != previous + 1:
                totals["sequence_discontinuities"] += 1
                totals["sequence_slots_skipped"] += max(0, seq - previous - 1)
            previous = seq
            generic = [e for e in events if e.get("type") == "player-completed-slayDragon"]
            typed = [e for e in events if e.get("type", "").startswith("player-completed-slay")
                     and e.get("type", "").endswith("Drake")]
            if generic and typed:
                totals["typed_generic_dragon_same_envelope"] += 1
                generic_actors = {(e.get("actor") or {}).get("id") for e in generic} - {None, ""}
                typed_actors = {(e.get("actor") or {}).get("id") for e in typed} - {None, ""}
                totals["typed_generic_dragon_same_actor"] += bool(generic_actors & typed_actors)
            for event in events:
                totals["events"] += 1
                kind = event.get("type", "UNKNOWN")
                counts[session, kind] += 1
                schema["event"].update(event.keys())
                state = event.get("seriesState")
                if not state:
                    totals["missing_state"] += 1
                elif event.get("includesFullState") is True:
                    totals["full_states"] += 1
                    sessions[session] = state
                    schema["full_state"].update(state.keys())
                else:
                    totals["partial_states"] += 1
    totals["types"] = len({event for _, event in counts})
    totals["explicit_ward_events"] = sum(count for (_, name), count in counts.items() if "ward" in name.casefold()
                                         and "reward" not in name.casefold() and "toward" not in name.casefold())
    return sessions, counts, dict(totals), {name: dict(counter) for name, counter in schema.items()}


def check_states(series_id, sessions, games, roster):
    actions, results = [], []
    for session, state in sorted(sessions.items()):
        prior = set()
        expected = games.loc[games.session.eq(str(session))]
        if state is None:
            results.append({"session": session, "status": "FAIL", "reason": "Missing full state"})
            continue
        valid = state.get("valid")
        observed_ids = {str(g["id"]) for g in state.get("games", [])}
        validity = all(parse_bool(value) is valid for value in expected.session_valid)
        ids_match = observed_ids == set(expected.game_id)
        results.append({"session": session, "status": "PASS" if validity and ids_match else "FAIL",
                        "valid": valid, "metadata_game_ids_match": ids_match, "validity_matches": validity})
        if valid is not True:
            continue
        ordered_games = sorted(state.get("games", []), key=lambda game: int(game.get("sequenceNumber", 0)))
        for game in ordered_games:
            game_id = str(game["id"])
            gk = key("lol", series_id, str(session), game_id)
            meta = expected.loc[expected.game_id.eq(game_id)]
            if len(meta) != 1:
                results.append({"game_key": gk, "status": "FAIL", "reason": "Missing or duplicate metadata game"})
                continue
            g = meta.iloc[0]
            slots = []
            for action in game.get("draftActions") or []:
                drafter, draftable = action.get("drafter") or {}, action.get("draftable") or {}
                slots.append((gk, series_id, str(session), game_id, int(g.game_number), int(action["sequenceNumber"]),
                              str(action.get("id", "")), str(action["type"]).lower(), str(drafter.get("id", "")),
                              str(draftable.get("id", "")), draftable.get("name")))
            slots.sort(key=lambda item: item[5])
            actions.extend(slots)
            counts = Counter((row[8], row[7]) for row in slots)
            teams = {g.team1_id, g.team2_id}
            expected_counts = Counter({(team, action): 5 for team in teams for action in ("pick", "ban")})
            roster_game = roster.loc[roster.game_id.eq(game_id) & roster.session.eq(str(session)) &
                                     roster.participation_status.str.strip().str.casefold().eq("active")]
            picks = {(row[8], row[9]) for row in slots if row[7] == "pick"}
            winners = {str(team["id"]) for team in game.get("teams", []) if team.get("won") is True}
            order = [row[5] for row in slots]
            picked_champions = {champ for _, champ in picks}
            record = {"game_key": gk, "session": session, "game_number": int(g.game_number), "picks": len(picks),
                      "bans": sum(row[7] == "ban" for row in slots),
                      "counts_complete": counts == expected_counts,
                      "pick_roster_match": picks == set(zip(roster_game.team_id, roster_game.character_id)),
                      "result_match": winners == {g.winner_team_id} and game.get("finished") is parse_bool(g.finished),
                      "slots_unique_ordered": len(set(order)) == len(order) and order == sorted(order),
                      "prior_picked_ids": sorted(prior), "prior_pick_overlap": sorted(prior & picked_champions)}
            record["status"] = "PASS" if all(record[k] for k in ("counts_complete", "pick_roster_match",
                                                                    "result_match", "slots_unique_ordered")) else "FAIL"
            results.append(record)
            prior |= picked_champions
    if set(games.session) - {str(session) for session in sessions}:
        results.append({"status": "FAIL", "reason": "Metadata session missing from feed"})
    return actions, results


def run(paths):
    raw = inputs(paths.source)
    index = raw["series"].drop_duplicates().set_index("series_id")
    if not index.index.is_unique:
        raise Blocked("Series index contains conflicting duplicate IDs")
    out = paths.output / "reports"
    all_actions, all_counts, audit, validation = [], [], {}, {}
    for series_id in SAMPLES:
        if series_id not in index.index:
            validation[series_id] = {"status": "BLOCKED", "reason": "Fixed series missing from index"}
            continue
        feed = (paths.source / index.at[series_id, "file"]).resolve()
        if not feed.is_relative_to(paths.source) or not feed.is_file():
            validation[series_id] = {"status": "BLOCKED", "reason": "Indexed compressed feed unavailable"}
            continue
        before = digest(feed)
        sessions, counts, totals, schema = parse_feed(feed, series_id)
        games = raw["games"].loc[raw["games"].title.eq("lol") & raw["games"].series_id.eq(series_id)]
        roster = raw["rosters"].loc[raw["rosters"].title.eq("lol") & raw["rosters"].series_id.eq(series_id)]
        actions, records = check_states(series_id, sessions, games, roster)
        examined = sum("game_key" in r and r["status"] == "PASS" for r in records)
        status = "PASS" if examined and all(r["status"] == "PASS" for r in records) and digest(feed) == before else "FAIL"
        validation[series_id] = {"status": status, "games_reconciled": examined, "checks": records}
        audit[series_id] = {**totals, "file_sha256": before, "size_bytes": feed.stat().st_size, "schema": schema}
        all_actions.extend(actions)
        all_counts.extend((series_id, session, event, n) for (session, event), n in sorted(counts.items()))
    put(out / "draft_actions_sample.parquet", pd.DataFrame(all_actions, columns=ACTION_COLUMNS))
    put(out / "event_counts_sample.parquet", pd.DataFrame(all_counts, columns=["series_id", "session", "event_type", "count"]))
    put(out / "event_schema_audit.json", audit)
    put(out / "draft_sample_validation.json", validation)
    statuses = [r["status"] for r in validation.values()]
    stage = "FAIL" if "FAIL" in statuses else "BLOCKED" if "BLOCKED" in statuses else "PASS"
    stats_fields = ("envelopes", "events", "types", "sequence_discontinuities", "explicit_ward_events",
                    "typed_generic_dragon_same_envelope", "typed_generic_dragon_same_actor")
    return stage, {"series": {series_id: {**{k: v for k, v in record.items() if k != "checks"},
                                         **{k: audit[series_id][k] for k in stats_fields if k in audit.get(series_id, {})}}
                             for series_id, record in validation.items()}}
