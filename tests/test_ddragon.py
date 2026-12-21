from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from draftatlas.config import Blocked
from draftatlas.ddragon import VERSIONS, cached, match, select_version


def test_exact_numeric_patch():
    versions = ["15.1.1", "15.10.1", "15.1.10", "15.1.2"]
    assert select_version("15.1", versions) == "15.1.10"
    assert select_version("15.10", versions) == "15.10.1"
    assert select_version("15.11", versions) is None


def test_collision_unknown_alias_and_review():
    aliases = pd.DataFrame([{"grid_name": "Old", "riot_name": "Real", "patch": "15.1",
                             "source_url": "https://example.org/name", "reason": "verified spelling",
                             "review_status": "pending"}])
    index = {"real": [{"id": "Real"}], "ab": [{"id": "A B"}, {"id": "AB"}]}
    assert match("Ａ B", index, aliases, "15.1") == (None, "AMBIGUOUS")
    assert match("Old", index, aliases, "15.1") == (None, "UNMATCHED")
    aliases.loc[0, "review_status"] = "approved"
    assert match("Old", index, aliases, "15.10") == (None, "UNMATCHED")
    assert match("Old", index, aliases, "15.1")[1] == "REVIEWED_ALIAS"


def test_cache_and_network_failure(tmp_path, monkeypatch):
    response = Mock(status_code=200, content=b'["15.1.1","15.10.1"]')
    response.json.return_value = ["15.1.1", "15.10.1"]
    http = Mock(return_value=response)
    monkeypatch.setattr("draftatlas.ddragon.requests.get", http)
    assert cached(tmp_path, VERSIONS) == ["15.1.1", "15.10.1"]
    http.assert_called_once_with(VERSIONS, timeout=20, allow_redirects=False)
    assert cached(tmp_path, VERSIONS, fetch=False) == ["15.1.1", "15.10.1"]
    with pytest.raises(Blocked):
        cached(tmp_path / "uncached", VERSIONS, fetch=False)
    http.side_effect = requests.ConnectionError
    pauses = Mock()
    monkeypatch.setattr("draftatlas.ddragon.time.sleep", pauses)
    with pytest.raises(Blocked):
        cached(tmp_path / "uncached", VERSIONS)
    assert [call.args for call in pauses.call_args_list] == [(1,), (2,)]
