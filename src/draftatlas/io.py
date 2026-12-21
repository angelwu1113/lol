"""Typed input and atomic local persistence."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from .config import Blocked

REQUIRED = {
    "meta/games.csv": "title series_id game_id game_number map patch started_at finished winner_team_id team1_id team1_name team1_side team1_score team2_id team2_name team2_side team2_score session session_valid",
    "meta/rosters.csv": "title series_id game_id game_number team_id team_name side player_id player_name character_id character_name participation_status session",
    "meta/players.csv": "title player_id name",
    "meta/teams.csv": "title team_id name",
    "meta/characters.csv": "title character_id name",
    "lol/series.csv": "series_id event stage scheduled_start teams file",
}
GAME_IDS = ["title", "series_id", "session", "game_id"]
SETUP = "git clone https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git ../stl-hackathon-2026-grid-starter"


def read_csv(path, required=()):
    if not path.is_file():
        raise Blocked(f"Missing input {path.name}. Setup: {SETUP}" if required else f"Missing {path.name}")
    try:
        frame = pd.read_csv(path, dtype="string", keep_default_na=False, encoding="utf-8-sig")
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise Blocked(f"Unreadable CSV {path.name}: {type(exc).__name__}") from exc
    missing = sorted(set(required) - set(frame))
    if missing:
        raise Blocked(f"{path.name} missing columns: {', '.join(missing)}")
    return frame


def inputs(root):
    return {Path(name).stem: read_csv(root / name, cols.split()) for name, cols in REQUIRED.items()}


def key(*parts):
    if any(not isinstance(part, str) or not part.strip() or "|" in part for part in parts):
        return None
    return "|".join(parts)


def parse_bool(value):
    return {"true": True, "false": False, "1": True, "0": False}.get(str(value).strip().casefold())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        if isinstance(value, pd.DataFrame):
            value.to_parquet(tmp, index=False)
        elif isinstance(value, bytes):
            tmp.write_bytes(value)
        elif isinstance(value, str):
            tmp.write_text(value, encoding="utf-8")
        else:
            tmp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def parquet(output, name, area="processed"):
    path = output / area / f"{name}.parquet"
    if not path.is_file():
        raise Blocked(f"Missing prerequisite artifact {area}/{name}.parquet")
    return pd.read_parquet(path)
