import pandas as pd
import pytest

from draftatlas.clean import clean_tables
from draftatlas.config import ROOT, ROLES
from draftatlas.io import inputs


@pytest.fixture
def fixture_root():
    return ROOT / "tests/fixtures/grid"


@pytest.fixture
def raw(fixture_root):
    return inputs(fixture_root)


@pytest.fixture
def tables(raw):
    return clean_tables(raw)[0]


@pytest.fixture
def verified(tables):
    players = tables["player_game"].copy()
    players["role"] = players.groupby(["game_key", "team_id"]).cumcount().map(dict(enumerate(ROLES)))
    players["role_verified"] = True
    return players


@pytest.fixture
def evidence():
    def row(player="011", team="01", role="TOP", scope="TEAM_DATE_RANGE", game_key="",
            start="2025-01-01", end="2026-01-01", tier="1", identity="e1"):
        return {"evidence_id": identity, "player_id": player, "team_id": team, "role": role, "scope": scope,
                "game_key": game_key, "valid_from_utc": start, "valid_to_utc": end,
                "source_url": "https://example.org/trial-roster", "source_title": "Fictional dated roster",
                "source_date": "2025-01-01", "accessed_at_utc": "2026-01-01T01:00:00Z",
                "evidence_summary": "Synthetic team, handle, position and dates", "source_tier": tier,
                "role_verified": "true", "review_status": "approved"}
    return row
