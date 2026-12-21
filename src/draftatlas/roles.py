"""Validate dated public position evidence and leave unresolved roles unknown."""

import hashlib
import io
import json
from collections import defaultdict
from datetime import UTC, datetime

import pandas as pd

from .clean import ROLE_DEFAULTS
from .config import FOCAL, ROOT, ROLES, RULES, utc
from .ddragon import normalize
from .io import parquet, parse_bool, put, read_csv
from .role_sources import split_sources

EVIDENCE_TEMPLATE = ROOT / "config/role_evidence.template.csv"
OE = {
    2025: "https://github.com/cbplexiglass/LoL-Esports-Regional-Analyses/blob/main/2025_LoL_esports_match_data_from_OraclesElixir.csv",
    2026: "https://github.com/twodotone/finalLOL/blob/main/2026_LoL_esports_match_data_from_OraclesElixir.csv",
}
ROLE_ALIASES = {"jng": "JUNGLE", "jgl": "JUNGLE", "adc": "BOT", "adcarry": "BOT", "bottom": "BOT", "sup": "SUPPORT"}


def role_name(value):
    return ROLE_ALIASES.get(normalize(value), str(value).strip().upper())


def lineup_signature(rows, player_col, champion_col):
    return tuple(sorted((normalize(r.side), normalize(getattr(r, player_col)), normalize(getattr(r, champion_col)))
                        for r in rows.itertuples()))


def public_evidence(players, teams, external):
    """Locally align a dated public match or split to a uniquely identified GRID assignment."""
    evidence = []
    attempts = defaultdict(set)
    accessed = None
    team_aliases = {
        row.team_id: {normalize(row.name), *[normalize(n) for n in str(getattr(row, "other_names", "")).split(";")]}
        for row in teams.itertuples()
    }

    def evidence_row(p, role, url, title, dated, detail, game_key="", first="", end="", event=""):
        material = "|".join((p.team_id, p.player_id, game_key, first, end, role, url, event))
        evidence.append({"evidence_id": "public-" + hashlib.sha256(material.encode()).hexdigest()[:24],
                         "player_id": p.player_id, "team_id": p.team_id, "role": role,
                         "scope": "GAME" if game_key else "TEAM_DATE_RANGE", "game_key": game_key,
                         "valid_from_utc": first, "valid_to_utc": end,
                         "source_url": url, "source_title": title, "source_date": dated,
                         "accessed_at_utc": accessed, "evidence_summary": detail, "source_tier": "2",
                         "role_verified": "true", "review_status": "approved", "event": event})

    for year, url in OE.items():
        path = external / "oracle" / f"{year}.csv"
        sample = players.loc[players.started_at.dt.year.eq(year)]
        fields = ["gameid", "date", "game", "side", "position", "playername", "champion", "teamname"]
        if not path.is_file():
            for p in sample.drop_duplicates(["team_id", "player_id", "event", "stage"]).itertuples():
                attempts[(p.team_id, p.player_id, p.event, p.stage)].add((url, "BLOCKED", "Public export unavailable"))
            continue
        accessed = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
        public = pd.read_csv(path, usecols=fields, dtype="string", keep_default_na=False)
        public["position"] = public.position.map(role_name)
        public = public.loc[public.position.isin(ROLES) & public.playername.ne("") & public.champion.ne("")]
        public["time"] = utc(public.date)
        public["game_number"] = pd.to_numeric(public.game, errors="coerce")
        index = defaultdict(list)
        for _, group in public.groupby("gameid", sort=False):
            if len(group) == 10 and group.time.nunique() == group.game_number.nunique() == 1:
                index[(group.game_number.iloc[0], lineup_signature(group, "playername", "champion"))].append(group)
        for game_key, game in sample.groupby("game_key", sort=False):
            first = game.iloc[0]
            signature = lineup_signature(game, "player_name", "champion_name")
            candidates = index.get((first.game_number, signature), [])
            matches = []
            for public_game in candidates:
                timestamp = public_game.time.iloc[0]
                if abs(timestamp - first.started_at) > pd.Timedelta(hours=6):
                    continue
                identity = {(normalize(r.side), normalize(r.playername)): r for r in public_game.itertuples()}
                pairs = [(r, identity[(normalize(r.side), normalize(r.player_name))]) for r in game.itertuples()]
                # Sponsor suffixes commonly appear in the historical GRID display alias.
                def team_matches(gr, pr):
                    aliases = (team_aliases.get(gr.team_id, set()) |
                               {normalize(gr.team_name), normalize(gr.team_alias)})
                    name = normalize(pr.teamname)
                    sponsor_suffixes = ("kia", "alienware", "visa", "starforge", "mercedesbenz", "vitality")
                    return name in aliases or any(name + suffix in aliases for suffix in sponsor_suffixes)

                if all(team_matches(gr, pr) for gr, pr in pairs):
                    matches.append((timestamp, pairs))
            if len(matches) != 1:
                continue
            timestamp, pairs = matches[0]
            for p, published in pairs:
                evidence_row(p, published.position, url, f"Oracle's Elixir {year} published match export",
                             timestamp.date().isoformat(),
                             f"Explicit position for the matching dated match, team, and handle (public game {published.gameid}).",
                             game_key=game_key)
        for p in sample.drop_duplicates(["team_id", "player_id", "event", "stage"]).itertuples():
            attempts[(p.team_id, p.player_id, p.event, p.stage)].add((url, "SEARCHED", "Dated match export checked locally"))

    split_file = external / "public_role_splits.json"
    sources = list(split_sources(external))
    if split_file.is_file():
        sources.extend({**source, "accessed_at": datetime.fromtimestamp(split_file.stat().st_mtime, UTC).isoformat()}
                       for source in json.loads(split_file.read_text()))
    for source in sources:
        accessed = source["accessed_at"]
        rows = players.loc[players.event.eq(source["event"]) &
                           players.started_at.ge(utc(source["start"])) & players.started_at.lt(utc(source["end"]))]
        for (team, handle), block in rows.groupby(["team_id", rows.player_name.map(normalize)]):
            representative = next(block.itertuples())
            for stage in block.stage.unique():
                attempts[(team, representative.player_id, source["event"], stage)].add(
                    (source["url"], "SEARCHED", "Explicit split roster checked locally"))
            names = set(block.team_name.map(normalize)) | team_aliases.get(team, set())
            candidates = {role_name(entry["role"]) for entry in source["roles"]
                          if normalize(entry["handle"]) == handle and normalize(entry["team"]) in names}
            if len(candidates) == 1 and block.player_id.nunique() == 1:
                # Also reject a handle shared by two GRID IDs within this team and split.
                role = next(iter(candidates))
                evidence_row(representative, role, source["url"], source["title"], source["source_date"],
                             "The dated split roster explicitly lists this handle, team and position.",
                             first=source["start"], end=source["end"], event=source["event"])
    return evidence, attempts


def resolve(players, evidence):
    groups = defaultdict(list)
    rejects = 0
    evidence = evidence.drop_duplicates()
    ambiguous_ids = set(evidence.loc[evidence.evidence_id.duplicated(keep=False), "evidence_id"])
    for item in evidence.itertuples(index=False):
        role = role_name(item.role)
        tier = str(item.source_tier)
        start, end = utc(item.valid_from_utc), utc(item.valid_to_utc)
        complete = (role in ROLES and tier in {"1", "2", "3"} and item.evidence_id not in ambiguous_ids and
                    all(str(x).strip() for x in (item.evidence_id, item.player_id, item.team_id, item.source_title,
                                                  item.evidence_summary)) and str(item.source_url).startswith("https://") and
                    pd.notna(utc(item.source_date)) and pd.notna(utc(item.accessed_at_utc)))
        exact = item.scope == "GAME" and bool(item.game_key)
        ranged = item.scope == "TEAM_DATE_RANGE" and pd.notna(start) and pd.notna(end) and start < end
        if not complete or not (exact or ranged):
            rejects += 1
            continue
        priority = 0 if tier == "1" and exact else 1 if tier == "1" else 2
        approved = (parse_bool(item.role_verified) is True and item.review_status.strip().casefold() == "approved"
                    and tier in {"1", "2"})
        groups[item.player_id, item.team_id].append((item, role, priority, exact, start, end, approved))
    output = []
    for p in players.itertuples():
        applicable = [r for r in groups[p.player_id, p.team_id] if
                      (r[0].game_key == p.game_key if r[3] else r[4] <= p.started_at < r[5]
                       and (not getattr(r[0], "event", "") or getattr(r[0], "event") == p.event))]
        verified = [r for r in applicable if r[6]]
        result = ROLE_DEFAULTS.copy()
        if verified:
            best_priority = min(row[2] for row in verified)
            best = [r for r in verified if r[2] == best_priority]
            exact_roles = {r[1] for r in verified if r[3]}
            range_roles = {r[1] for r in verified if not r[3]}
            conflict = len({r[1] for r in best}) > 1 or bool(exact_roles and range_roles and exact_roles != range_roles)
            if conflict:
                result.update(role_conflict=True, evidence_id=";".join(sorted({r[0].evidence_id for r in verified})))
            else:
                item, role, priority, *_ = min(best, key=lambda r: r[0].evidence_id)
                result.update(role=role, role_verified=True, role_source=item.source_url, evidence_id=item.evidence_id,
                              role_scope=item.scope, role_confidence="HIGH" if priority == 0 else "MEDIUM")
        elif len({r[1] for r in applicable}) == 1:
            result.update(role_candidate=applicable[0][1], role_confidence="LOW")
        output.append(result)
    mapped = players.drop(columns=list(ROLE_DEFAULTS), errors="ignore").join(pd.DataFrame(output, index=players.index))
    dups = mapped.role_verified & mapped.duplicated(["game_key", "team_id", "role"], keep=False)
    mapped.loc[dups, "role_conflict"] = True
    for col, value in ROLE_DEFAULTS.items():
        if col not in ("role_conflict", "evidence_id"):
            mapped.loc[dups, col] = value
    for column in set(ROLE_DEFAULTS) - {"role_conflict", "role_verified"}:
        mapped[column] = mapped[column].astype("string")
    return mapped, rejects


def coverage(players):
    tagged = players.assign(season=players.started_at.dt.year)
    verified = tagged.loc[tagged.role_verified & ~tagged.role_conflict]
    complete = int(verified.groupby(["game_key", "team_id"]).size().eq(5).sum())
    positions = verified.groupby(["game_key", "role"]).team_id.nunique()
    paired = int(positions.eq(2).sum())
    n = len(players)
    rows = [{"grouping": "ALL", "group": "ALL", "verified": len(verified), "total": n},
            {"grouping": "same_position_pairs", "group": "ALL", "verified": paired,
             "total": 5 * players.game_key.nunique()},
            {"grouping": "complete_team_games", "group": "ALL", "verified": complete,
             "total": players[["game_key", "team_id"]].drop_duplicates().shape[0]}]
    for column in ("season", "team_id", "patch"):
        for name, frame in tagged.groupby(column):
            rows.append({"grouping": column, "group": str(name),
                         "verified": int(frame.role_verified.sum()), "total": len(frame)})
    for team in FOCAL:
        frame = tagged.loc[tagged.team_id.eq(team) & tagged.season.eq(2026)]
        rows.append({"grouping": "focal_2026", "group": team,
                     "verified": int(frame.role_verified.sum()), "total": len(frame)})
    totals = pd.DataFrame(rows)
    totals["coverage"] = totals.verified / totals.total.where(totals.total.gt(0))
    return totals


def run(paths):
    output = paths.output
    players = parquet(output, "player_game")
    teams = parquet(output, "team_game")
    external = output / "external"
    fields = list(read_csv(EVIDENCE_TEMPLATE).columns)
    local = external / "role_evidence.reviewed.csv"
    manual = read_csv(local, fields) if local.is_file() else read_csv(EVIDENCE_TEMPLATE)
    generated, attempts = public_evidence(players, parquet(output, "teams_clean"), external) if not paths.synthetic else ([], {})
    evidence = pd.concat([manual, pd.DataFrame(generated, columns=[*fields, "event"])], ignore_index=True).fillna("")
    string = io.StringIO()
    evidence.to_csv(string, index=False)
    put(external / "role_evidence.csv", string.getvalue())
    mapped, rejected = resolve(players, evidence)
    verified = mapped.loc[mapped.role_verified]
    slots = verified.pivot(index=["game_key", "team_id"], columns="role", values="champion_id").reindex(columns=ROLES)
    slots["role_coverage"] = slots.notna().sum(axis=1) / 5
    slots = slots.rename(columns={role: f"{role.lower()}_champion_id" for role in ROLES}).reset_index()
    teams = teams.drop(columns=["role_coverage", *[f"{role.lower()}_champion_id" for role in ROLES]]).merge(
        slots, on=["game_key", "team_id"], how="left", validate="one_to_one")
    teams["role_coverage"] = teams.role_coverage.fillna(0.0)
    for role in ROLES:
        col = f"{role.lower()}_champion_id"
        teams[col] = teams[col].astype("string")
    totals = coverage(mapped)
    queue = (mapped.assign(season=mapped.started_at.dt.year)
             .groupby(["team_id", "player_id", "event", "stage", "season"], dropna=False)
             .agg(player_name=("player_name", "last"), team_name=("team_name", "last"), player_games=("won", "size"),
                  verified=("role_verified", "sum"), first_seen=("started_at", "min"), last_seen=("started_at", "max"))
             .reset_index())
    queue["priority"] = 2
    queue.loc[queue.team_id.isin(FOCAL), "priority"] = 1
    queue.loc[queue.team_id.isin(FOCAL) & queue.season.eq(2026), "priority"] = 0
    queue["lookup_log"] = [json.dumps(sorted(attempts.get((r.team_id, r.player_id, r.event, r.stage), {
        ("", "BLOCKED", "No public match or split export configured for this combination")}))) for r in queue.itertuples()]
    queue["lookup_status"] = ["VERIFIED" if v == n else "PARTIAL" if v else "UNRESOLVED"
                              for v, n in zip(queue.verified, queue.player_games)]
    queue = queue.sort_values(["priority", "player_games", "team_id", "player_id", "event", "stage"],
                              ascending=[True, False, True, True, True, True])
    for name, frame in (("role_coverage", totals), ("role_lookup_queue", queue),
                        ("role_conflicts", mapped.loc[mapped.role_conflict, ["game_key", "team_id", "player_id", "evidence_id"]]),
                        ("role_mapping", mapped[["game_key", "team_id", "player_id", *ROLE_DEFAULTS]]),
                        ("player_game", mapped), ("team_game", teams)):
        put(output / "processed" / f"{name}.parquet", frame)
    gates = totals.loc[totals.grouping.isin(["ALL", "focal_2026"])].copy()
    gates["minimum"] = [RULES["role_overall_min"], *([RULES["role_focal_min"]] * len(FOCAL))]
    gates["passed"] = gates.coverage.ge(gates.minimum)
    status = "PASS" if gates.passed.all() else "PARTIAL" if len(verified) else "BLOCKED"
    return status, {"gates": json.loads(gates.to_json(orient="records")), "invalid_evidence": rejected,
                    "verified_player_games": len(verified), "player_games": len(mapped),
                    "complete_team_games": int(totals.loc[totals.grouping.eq("complete_team_games"), "verified"].iloc[0]),
                    "same_position_pairs": int(totals.loc[totals.grouping.eq("same_position_pairs"), "verified"].iloc[0])}
