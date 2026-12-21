"""Exact-version Riot enrichment and a public-URL-only cache."""

import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from urllib.parse import urlsplit

import pandas as pd
import requests

from .config import ROOT, RULES, Blocked
from .io import digest, parquet, put, read_csv

BASE = "https://ddragon.leagueoflegends.com"
VERSIONS = f"{BASE}/api/versions.json"
CDN = f"{BASE}/cdn"
PUBLIC_PATH = re.compile(r"/(?:api/versions\.json|cdn/\d+\.\d+\.\d+/data/en_US/champion(?:/[A-Za-z0-9]+)?\.json)")


def normalize(value):
    return "".join(ch for ch in unicodedata.normalize("NFKC", str(value)).casefold() if ch.isalnum())


def select_version(patch, versions):
    candidates = [v for v in versions if re.fullmatch(r"\d+\.\d+\.\d+", v) and v.rsplit(".", 1)[0] == patch]
    return max(candidates, key=lambda v: tuple(map(int, v.split("."))), default=None)


def cache_path(root, url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc != "ddragon.leagueoflegends.com"
            or parsed.query or parsed.fragment or not PUBLIC_PATH.fullmatch(parsed.path)):
        raise ValueError("Only static Data Dragon URLs are allowed")
    return root / parsed.path.lstrip("/")


def cached(root, url, fetch=True):
    path = cache_path(root, url)
    info = path.with_suffix(".manifest.json")
    if path.is_file() and info.is_file():
        metadata = json.loads(info.read_text())
        if metadata["url"] == url and metadata["sha256"] == digest(path):
            return json.loads(path.read_text())
    if not fetch:
        raise Blocked("Official Data Dragon cache entry unavailable")
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=20, allow_redirects=False)
            if response.status_code != 200:
                raise requests.HTTPError(f"HTTP {response.status_code}")
            data = response.json()
            put(path, response.content)
            put(info, {"url": url, "utc": datetime.now(UTC).isoformat(), "sha256": digest(path)})
            return data
        except (requests.RequestException, ValueError) as exc:
            if attempt == 2:
                raise Blocked(f"Official Data Dragon unavailable: {type(exc).__name__}") from exc
            time.sleep(2 ** attempt)


def prefetch(root, urls, fetch=True):
    def one(url):
        try:
            return url, cached(root, url, fetch)
        except Blocked:
            return url, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(one, sorted(set(urls))))


def match(grid_name, index, aliases, patch):
    direct = index.get(normalize(grid_name), [])
    if len(direct) == 1:
        return direct[0], "EXACT_NORMALIZED"
    if len(direct) > 1:
        return None, "AMBIGUOUS"
    candidates = aliases.loc[
        aliases.grid_name.map(normalize).eq(normalize(grid_name)) &
        aliases.patch.eq(patch) & aliases.review_status.str.casefold().eq("approved") &
        aliases.source_url.str.startswith("https://") & aliases.reason.str.strip().ne("")]
    names = set(candidates.riot_name.map(normalize))
    if len(names) == 1:
        choices = index.get(next(iter(names)), [])
        if len(choices) == 1:
            return choices[0], "REVIEWED_ALIAS"
        if len(choices) > 1:
            return None, "AMBIGUOUS"
    return None, "AMBIGUOUS_ALIAS" if len(names) > 1 else "UNMATCHED"


def run(paths, offline=False):
    players = parquet(paths.output, "player_game")
    out = paths.output / "processed"
    cache = paths.output / "external/ddragon"
    fetch = not (paths.synthetic or offline)
    aliases = read_csv(ROOT / "config/champion_aliases.csv")
    local_aliases = paths.output / "external/champion_aliases.csv"
    if local_aliases.is_file():
        aliases = pd.concat([aliases, read_csv(local_aliases, aliases.columns)], ignore_index=True)
    versions = prefetch(cache, [VERSIONS], fetch)[VERSIONS] or []
    patch_rows = []
    for patch in sorted(players.patch.unique()):
        version = select_version(patch, versions)
        patch_rows.append({"patch": patch, "version": version,
                           "source_url": f"{CDN}/{version}/data/en_US/champion.json" if version else None})
    catalog = prefetch(cache, [r["source_url"] for r in patch_rows if r["source_url"]], fetch)
    for r in patch_rows:
        payload = catalog.get(r["source_url"])
        if payload and payload.get("version") != r["version"]:
            catalog[r["source_url"]] = None
        r["status"] = ("AVAILABLE" if catalog.get(r["source_url"]) else
                       "UNAVAILABLE" if r["version"] else "UNRESOLVED")
    patches = pd.DataFrame(patch_rows)
    usage = players.groupby(["patch", "champion_id"]).agg(
        player_games=("won", "size"), historical_names=("champion_name", lambda s: sorted(set(s.dropna()))),
        champion_name=("champion_name", "last")).reset_index().merge(patches, on="patch", validate="many_to_one")
    ranked = players.groupby("champion_id").size().rename("picks").reset_index()
    top = ranked.sort_values(["picks", "champion_id"], ascending=[False, True]).head(50)
    priority = set(top.champion_id)
    indexes = {}
    for url, payload in catalog.items():
        index = {}
        for champion in (payload or {}).get("data", {}).values():
            index.setdefault(normalize(champion["name"]), []).append(champion)
        indexes[url] = index
    mapped = []
    details = {}
    for row in usage.itertuples(index=False):
        candidates = [match(name, indexes.get(row.source_url, {}), aliases, row.patch)
                      for name in row.historical_names] if row.status == "AVAILABLE" else []
        hits = {champion["id"]: (champion, method) for champion, method in candidates if champion}
        champion, method = None, row.status
        if row.status == "AVAILABLE":
            if len(hits) == 1 and all(champ for champ, _ in candidates):
                champion, method = next(iter(hits.values()))
                if any(how == "REVIEWED_ALIAS" for _, how in candidates):
                    method = "REVIEWED_ALIAS"
            else:
                method = "AMBIGUOUS" if len(hits) > 1 or any("AMBIGUOUS" in how for _, how in candidates) else "UNMATCHED"
        detail = (f"{CDN}/{row.version}/data/en_US/champion/{champion['id']}.json"
                  if champion and row.champion_id in priority else None)
        if detail:
            details[detail] = (row.version, champion["id"])
        mapped.append({"champion_id": row.champion_id, "champion_name": row.champion_name,
                       "patch": row.patch, "version": row.version, "source_url": row.source_url,
                       "player_games": row.player_games, "mapping_method": method,
                       "mapping_status": "MATCHED" if champion else "UNKNOWN",
                       "riot_id": champion["id"] if champion else None,
                       "riot_key": champion["key"] if champion else None,
                       "riot_name": champion["name"] if champion else None,
                       "tags": sorted(champion["tags"]) if champion else None,
                       "base_stats_json": json.dumps(champion["stats"], sort_keys=True) if champion else None,
                       "detail_url": detail})
    mapping = pd.DataFrame(mapped)
    detail_data = prefetch(cache, details, fetch)
    detail_rows = {}
    for url, (version, riot_id) in details.items():
        payload = detail_data.get(url) or {}
        entry = payload.get("data", {}).get(riot_id, {})
        detail_rows[url] = (json.dumps({"spells": entry.get("spells", []), "passive": entry.get("passive")},
                                       sort_keys=True) if payload.get("version") == version and entry else None)
    facts = mapping.loc[mapping.mapping_status.eq("MATCHED")].copy()
    facts["ability_details_json"] = facts.detail_url.map(detail_rows)
    facts["detail_status"] = facts.detail_url.notna().map({True: "UNAVAILABLE", False: "OUTSIDE_TOP50"})
    facts.loc[facts.ability_details_json.notna(), "detail_status"] = "AVAILABLE"
    coverage = []
    for patch, frame in [("ALL", mapping), *mapping.groupby("patch")]:
        matched = frame.loc[frame.mapping_status.eq("MATCHED")]
        coverage.append({"patch": patch, "player_games": int(frame.player_games.sum()),
                         "matched_player_games": int(matched.player_games.sum()),
                         "used_keys": len(frame), "matched_keys": len(matched)})
    coverage = pd.DataFrame(coverage)
    coverage["player_game_coverage"] = coverage.matched_player_games / coverage.player_games
    coverage["distinct_key_coverage"] = coverage.matched_keys / coverage.used_keys
    for name, frame in (("champion_mapping", mapping), ("champion_ddragon", facts),
                        ("patch_mapping", patches), ("ddragon_coverage", coverage)):
        put(out / f"{name}.parquet", frame)
    first = coverage.iloc[0].to_dict()
    first.update(detail_requested=len(details), detail_available=sum(value is not None for value in detail_rows.values()))
    gates = first["player_game_coverage"] >= RULES["ddragon_rows_min"] and first["distinct_key_coverage"] >= RULES["ddragon_keys_min"]
    first["factual_coverage_gate"] = bool(gates)
    status = "BLOCKED" if not len(facts) else "PASS" if gates and first["detail_requested"] == first["detail_available"] else "PARTIAL"
    return status, first
