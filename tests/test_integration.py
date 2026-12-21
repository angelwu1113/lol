import json
import os
import subprocess
import sys

import nbformat

from draftatlas.config import ROOT, Paths
from draftatlas.io import digest
from draftatlas.reporting import NOTEBOOKS


def call(tmp_path, *args, source=None):
    env = {**os.environ, "STL_OUTPUT_DIR": str(tmp_path)}
    if source is not None:
        env["STL_DATA_DIR"] = str(source)
    return subprocess.run([sys.executable, "-m", "draftatlas.cli", *args], cwd=ROOT,
                          capture_output=True, text=True, env=env, timeout=180)


def test_run_all_synthetic_isolated_and_deterministic(tmp_path):
    first = call(tmp_path, "run-all", "--synthetic", "--offline")
    out = tmp_path / "synthetic"
    report = json.loads((out / "reports/validation.json").read_text())
    assert first.returncode == 1
    assert report["mode"] == "synthetic"
    assert report["stages"]["clean"]["status"] == "PASS"
    assert report["stages"]["enrich"]["status"] == "BLOCKED"
    assert report["stages"]["events-smoke"]["status"] == "BLOCKED"
    assert report["stages"]["analyze"]["status"] == "PARTIAL", first.stdout
    assert report["stages"]["notebooks"]["status"] == "PASS", first.stdout
    assert not (tmp_path / "processed").exists()
    paths = [*out.glob("processed/*.parquet"), *out.glob("matrices/*.parquet")]
    original = {p.name: digest(p) for p in paths}
    for cmd in ("clean", "roles", "enrich", "analyze"):
        result = call(tmp_path, cmd, "--synthetic", "--offline")
        assert "FAIL" not in result.stdout
    assert original == {p.name: digest(p) for p in paths}
    for name in NOTEBOOKS:
        book = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
        assert all(not c.outputs and c.execution_count is None for c in book.cells if c.cell_type == "code")


def test_unavailable_and_corrupt_schema(tmp_path):
    result = call(tmp_path / "missing-out", "clean", source=tmp_path / "missing")
    assert result.returncode and "BLOCKED" in result.stdout and "git clone" in result.stdout
    target = tmp_path / "bad-data/meta"
    target.mkdir(parents=True)
    (target / "games.csv").write_text("title,game_id\nlol,missing-columns\n")
    result = call(tmp_path / "bad-out", "audit", source=target.parent)
    assert result.returncode and "missing columns" in result.stdout


def test_notebook_error_is_a_failure(tmp_path, monkeypatch):
    import draftatlas.reporting as reporting

    project = tmp_path / "project"
    source = project / "notebooks"
    source.mkdir(parents=True)
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("raise RuntimeError('test failure')")]),
                   source / "broken.ipynb")
    monkeypatch.setattr(reporting, "ROOT", project)
    monkeypatch.setattr(reporting, "NOTEBOOKS", ("broken",))
    status, results = reporting.execute_notebooks(Paths(tmp_path / "unused", tmp_path / "output", True))
    assert status == "FAIL"
    log = tmp_path / "output" / results["notebooks"][0]["log"]
    assert "RuntimeError: test failure" in log.read_text()
