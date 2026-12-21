"""Reproducible local entry points and completion status."""

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime

from .config import ROOT, RULES, Blocked, Paths
from .io import REQUIRED, digest, put, read_csv

ORDER = ("audit", "clean", "roles", "enrich", "analyze", "events-smoke", "notebooks")
MODULES = {"audit": "audit", "clean": "clean", "roles": "roles", "enrich": "ddragon",
           "analyze": "analysis", "events-smoke": "events", "notebooks": "reporting"}


def git(path, *args):
    result = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def source_fingerprints(paths):
    files = set(REQUIRED)
    if (paths.source / "meta/tournaments.csv").is_file():
        files.add("meta/tournaments.csv")
    index = paths.source / "lol/series.csv"
    if index.is_file():
        try:
            from .events import SAMPLES

            data = read_csv(index, ("series_id", "file"))
            for name in data.loc[data.series_id.isin(SAMPLES), "file"]:
                if (paths.source / name).resolve().is_relative_to(paths.source):
                    files.add(name)
        except Blocked:
            pass
    results = {}
    for name in sorted(files):
        file = paths.source / name
        if file.is_file():
            results[name] = {"sha256": digest(file), "size_bytes": file.stat().st_size}
            if file.suffix == ".csv":
                results[name]["git_blob"] = git(paths.source, "hash-object", str(file))
                try:
                    with file.open(encoding="utf-8-sig", newline="") as stream:
                        rows = csv.reader(stream)
                        next(rows, None)
                        results[name]["rows"] = sum(1 for _ in rows)
                except (UnicodeError, csv.Error):
                    results[name]["rows"] = None
    return results


def provenance(paths, source):
    rules = {str(f.relative_to(ROOT)): digest(f) for f in sorted((ROOT / "config").glob("*")) if f.is_file()}
    externals = ("role_evidence.reviewed.csv", "public_role_splits.json", "champion_features.csv",
                 "oracle/2025.csv", "oracle/2026.csv", "champion_aliases.csv",
                 "oracle/lcs-lock-in.html", "oracle/lcs-spring.html", "oracle/lcs-summer.html",
                 "oracle/lec-spring.html", "oracle/lec-versus.html")
    for name in externals:
        path = paths.output / "external" / name
        if path.is_file():
            rules["external/" + name] = digest(path)
    for file in sorted([*(ROOT / "src/draftatlas").glob("*.py"), *(ROOT / "notebooks").glob("*.ipynb"),
                        *(ROOT / "tests").glob("*.py"), ROOT / "pyproject.toml", ROOT / "requirements.lock.txt"]):
        rules[str(file.relative_to(ROOT))] = digest(file)
    packages = {name: importlib.metadata.version(name) for name in
                ("pandas", "numpy", "pyarrow", "scipy", "scikit-learn", "matplotlib", "nbclient",
                 "nbformat", "pytest", "requests", "zstandard")}
    material = {"mode": "synthetic" if paths.synthetic else "real", "sources": source, "configuration": RULES,
                "title": "lol", "project_commit": git(ROOT, "rev-parse", "HEAD"),
                "source_commit": git(paths.source, "rev-parse", "HEAD") if (paths.source / ".git").exists() else None,
                "runtime": {"python": platform.python_version(), "packages": packages}, "configuration_and_code": rules}
    material["manifest_id"] = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()
    return material


def assemble(paths, manifest, stages, unchanged):
    from .reporting import validate

    status, results = validate(paths, stages, unchanged, manifest)
    stages["validate"] = {"status": status, "details": results, "command": "python -m draftatlas.cli validate"}
    manifest["stages"] = stages
    put(paths.output / "manifests/run_manifest.json", manifest)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*ORDER, "validate", "run-all"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Read only verified static cache entries")
    args = parser.parse_args(argv)
    paths = Paths.load(args.synthetic)
    if args.synthetic and os.environ.get("STL_NOTEBOOK_SYNTHETIC") == "1":
        raise ValueError("Set synthetic mode through the CLI once")
    try:
        paths.guard()
    except Blocked as exc:
        print(f"BLOCKED: {exc}")
        return 1
    before = source_fingerprints(paths)
    manifest = provenance(paths, before)
    manifest["started_at_utc"] = datetime.now(UTC).isoformat()
    manifest_path = paths.output / "manifests/run_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    stages = previous.get("stages", {}) if previous.get("manifest_id") == manifest["manifest_id"] else {}
    if args.stage == "run-all":
        stages = {}
    # Keep the input manifest visible to the kernel, including fresh prerequisite statuses.
    put(manifest_path, {**manifest, "stages": stages})
    selected = ORDER if args.stage == "run-all" else () if args.stage == "validate" else (args.stage,)
    for stage in selected:
        started = datetime.now(UTC).isoformat()
        try:
            if args.stage == "run-all" and stage in ("roles", "enrich", "analyze") and stages["clean"]["status"] != "PASS":
                raise Blocked("Current run did not produce a valid clean layer")
            module = importlib.import_module(f".{MODULES[stage]}", __package__)
            if stage == "analyze":
                status, details = module.run(paths, manifest["manifest_id"])
            elif stage == "enrich":
                status, details = module.run(paths, offline=args.offline)
            else:
                status, details = module.run(paths) if stage != "notebooks" else module.execute_notebooks(paths)
        except Blocked as exc:
            status, details = "BLOCKED", {"reason": str(exc)}
        except Exception as exc:
            from traceback import format_exc

            log = f"reports/{stage}_error.log"
            put(paths.output / log, format_exc())
            status, details = "FAIL", {"reason": type(exc).__name__, "log": log}
        suffix = (" --synthetic" if args.synthetic else "") + (" --offline" if args.offline else "")
        stages[stage] = {"status": status, "details": details, "command": f"python -m draftatlas.cli {stage}{suffix}",
                         "invoked_by": f"python -m draftatlas.cli {args.stage}{suffix}",
                         "started_at_utc": started, "ended_at_utc": datetime.now(UTC).isoformat()}
        print(f"{stage}: {status}" + (f" ({details['reason']})" if "reason" in details else ""), flush=True)
        put(manifest_path, {**manifest, "stages": stages})
    unchanged = before == source_fingerprints(paths)
    manifest["source_unchanged"] = unchanged
    manifest["ended_at_utc"] = datetime.now(UTC).isoformat()
    if args.stage in ("run-all", "validate"):
        status = assemble(paths, manifest, stages, unchanged)
        print(f"validate: {status}", flush=True)
    else:
        status = stages[args.stage]["status"]
        put(manifest_path, {**manifest, "stages": stages})
    return int(not unchanged or status != "PASS")


if __name__ == "__main__":
    sys.exit(main())
