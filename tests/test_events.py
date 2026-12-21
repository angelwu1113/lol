import json

import zstandard

from draftatlas.events import check_states, parse_feed


def test_stream_partial_session_gaps_and_duplicate_dragon(tmp_path, raw):
    games = raw["games"].query("series_id == 'S1'")
    roster = raw["rosters"].query("series_id == 'S1'")
    sequence = []
    for number in (1, 2):
        games_in_session = games.loc[games.session.eq(str(number))]
        draft = []
        for game in games_in_session.itertuples():
            lineup = roster.loc[roster.session.eq(str(number)) & roster.game_id.eq(game.game_id)]
            actions = [{"id": str(i % 10), "sequenceNumber": i + 1, "type": "pick" if i < 10 else "ban",
                        "drafter": {"id": r.team_id}, "draftable": {"id": r.character_id if i < 10 else f"Z{i}"}}
                       for i, r in enumerate([*lineup.itertuples(), *lineup.itertuples()])]
            draft.append({"id": game.game_id, "sequenceNumber": int(game.game_number), "finished": True,
                          "teams": [{"id": game.winner_team_id, "won": True}], "draftActions": actions})
        full = {"games": draft, "valid": True}
        sequence.extend([{"seriesId": "S1", "sequenceNumber": 1, "events": [
            {"type": "grid-started-feed"}, {"type": "full", "includesFullState": True, "seriesState": full}]},
            {"seriesId": "S1", "sequenceNumber": 3, "events": [
                {"type": "player-completed-slayDragon", "seriesState": {"games": []}, "includesFullState": False},
                {"type": "player-completed-slayInfernalDrake"}]}])
    sequence.append({"seriesId": "S1", "sequenceNumber": 1, "events": [
        {"type": "grid-started-feed", "includesFullState": True, "seriesState": {"games": [], "valid": False}}]})
    path = tmp_path / "events.jsonl.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress("\n".join(map(json.dumps, sequence)).encode()))
    sessions, counts, totals, _ = parse_feed(path, "S1")
    assert len(sessions) == 3 and sessions[3]["valid"] is False
    assert totals["sequence_slots_skipped"] == 2
    assert totals["partial_states"] == 2
    assert totals["typed_generic_dragon_same_envelope"] == 2
    actions, checks = check_states("S1", sessions, games, roster)
    assert len(actions) == 60 and len({(r[0], r[5]) for r in actions}) == 60
    assert all(r["status"] == "PASS" for r in checks)
    assert any(r.get("prior_pick_overlap") for r in checks)
