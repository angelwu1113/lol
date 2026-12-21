"""Local run configuration and grain-aware filters."""

import os
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RULES = tomllib.loads((ROOT / "config/config.toml").read_text())
FOCAL = tuple(RULES["focal_ids"])
ROLES = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
SCOPES = ("ALL", "GAME1", "RECENT_2026", "RECENT_2026_GAME1")


class Blocked(RuntimeError):
    """A required input or prerequisite is unavailable."""


@dataclass(frozen=True)
class Paths:
    source: Path
    output: Path
    synthetic: bool = False

    @classmethod
    def load(cls, synthetic=False):
        root = Path(os.getenv("STL_OUTPUT_DIR", ROOT / "data")).resolve()
        if synthetic:
            return cls(ROOT / "tests/fixtures/grid", root / "synthetic", True)
        source = Path(os.getenv("STL_DATA_DIR", ROOT.parent / "stl-hackathon-2026-grid-starter"))
        return cls(source.resolve(), root)

    def guard(self):
        if self.output == self.source or self.output.is_relative_to(self.source):
            raise Blocked("STL_OUTPUT_DIR must be outside the input dataset")
        if not self.synthetic and self.source.is_relative_to(ROOT):
            raise Blocked("STL_DATA_DIR must be outside the project")
        if self.output.is_relative_to(ROOT):
            args = ["git", "check-ignore", "--quiet", "--", str(self.output / "reports/validation.json")]
            if subprocess.run(args, cwd=ROOT).returncode:
                raise Blocked("STL_OUTPUT_DIR must be Git-ignored")
        if not self.synthetic and "synthetic" in self.output.parts:
            raise Blocked("Use a real output directory for a real run")


def utc(values):
    return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")


@dataclass(frozen=True)
class FilterSpec:
    scope: str = "ALL"
    start: str | None = None
    end: str | None = None
    patch: str | None = None
    side: str | None = None
    game_number: int | None = None
    team_id: str | None = None
    player_id: str | None = None
    role: str | None = None

    def apply(self, frame):
        if self.scope not in SCOPES or self.role not in (*ROLES, None) or self.side not in ("blue", "red", None):
            raise ValueError("Unsupported scope, side or verified role")
        if self.patch is not None and not isinstance(self.patch, str):
            raise ValueError("Patch equality requires a string")
        mask = pd.Series(True, index=frame.index)
        if "GAME1" in self.scope:
            mask &= frame.is_game1
        if self.scope.startswith("RECENT"):
            mask &= frame.is_recent_2026
        for name in ("patch", "side", "game_number", "team_id", "player_id", "role"):
            value = getattr(self, name)
            if value is not None:
                if name not in frame or (name == "role" and "role_verified" not in frame):
                    raise ValueError(f"{name} filter is unsupported at this grain")
                mask &= frame[name].eq(value)
        if self.role is not None:
            mask &= frame.role_verified
        for date, compare in ((self.start, "ge"), (self.end, "lt")):
            if date is not None:
                boundary = utc(date)
                if pd.isna(boundary):
                    raise ValueError("Invalid date filter")
                mask &= getattr(frame.started_at, compare)(boundary)
        return frame.loc[mask.fillna(False)]
