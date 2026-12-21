"""Local visual diagnostics, executed notebook copies, and validation reports."""

import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from xml.etree import ElementTree

import nbformat
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

from .config import FOCAL, ROOT, RULES, Blocked
from .io import digest, parquet, put
from .metrics import ranked
from .synergy import combinations_for

NOTEBOOKS = ("01_data_audit", "02_player_pool", "03_champion_stats", "04_champion_synergy",
             "05_champion_counter", "06_team_composition")
TEAM_LABELS = {FOCAL[0]: "Cloud9", FOCAL[1]: "LYON"}


def json_file(output, name, default=None):
    path = output / "reports" / f"{name}.json"
    return json.loads(path.read_text()) if path.is_file() else default


def notebook_context():
    from .config import Paths

    output = Path(os.environ.get("STL_NOTEBOOK_OUTPUT", Paths.load().output))
    path = output / "manifests/run_manifest.json"
    if not path.is_file():
        raise Blocked("Pipeline input manifest unavailable. Run the prerequisite CLI stages.")
    manifest = json.loads(path.read_text())
    print(f"Input manifest {manifest['manifest_id']} | mode: {manifest['mode']} | title: LoL")
    print("UTC scopes: ALL, GAME1, RECENT_2026, RECENT_2026_GAME1. Default visual support is N ≥ 10.")
    return output


def matrix(output, name, scope="ALL", team="GLOBAL", grain="scope"):
    frame = parquet(output, name, "matrices")
    return frame.loc[frame.scope.eq(scope) & frame.focal_team.eq(team) & frame.filter_grain.eq(grain)].copy()


def unavailable(ax, message):
    ax.set_axis_off()
    ax.text(.5, .5, message, transform=ax.transAxes, ha="center", va="center", wrap=True, color="#465477")


def bars(ax, labels, values, title, axis=None):
    ax.set_title(title, loc="left")
    if len(labels) == 0:
        unavailable(ax, "Unavailable · no eligible observations")
        return
    y = np.arange(len(labels))
    ax.barh(y, values, color="#386894")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    if axis:
        ax.set_xlabel(axis)


def rates(ax, frame, labels, title):
    ax.set_title(title, loc="left")
    if frame.empty:
        unavailable(ax, "Unavailable · no eligible observations")
        return
    y = np.arange(len(frame))
    raw = frame.raw_win_rate.to_numpy()
    interval = np.maximum(0, [raw - frame.wilson_low.to_numpy(), frame.wilson_high.to_numpy() - raw])
    ax.errorbar(raw, y, xerr=interval, fmt="o", color="#386894", capsize=2, label="Raw and Wilson 95%")
    ax.scatter(frame.beta_smoothed_win_rate, y, marker="D", s=15, color="#c25238", label="Beta(2,2)")
    ax.set_yticks(y, [f"{name} · {n}" for name, n in zip(labels, frame.n)])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.legend(fontsize=8, loc="lower right")


def heatmap(ax, table, title, *, low=0, high=None, reverse=False):
    ax.set_title(title, loc="left")
    if table.empty or not table.notna().to_numpy().any():
        unavailable(ax, "Unavailable · no eligible cells at the display threshold")
        return
    image = ax.imshow(table.to_numpy(dtype=float), aspect="auto", interpolation="nearest",
                      cmap="BrBG" if reverse else "Blues", vmin=low, vmax=high)
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(table.index)), table.index, fontsize=8)
    ax.figure.colorbar(image, ax=ax, shrink=.75)


def patch_key(value):
    return tuple(int(x) if x.isdecimal() else -1 for x in str(value).split("."))


def chart_audit(output, axes):
    audit = json_file(output, "audit_summary") or {}
    clean = json_file(output, "clean_summary") or {}
    labels = ["LoL game rows", "Eligible games", "Clean games"]
    counts = [clean.get(k, 0) for k in ("raw_lol_games", "eligible_games", "clean_games")]
    bars(axes[0], labels, counts, f"Cleaning funnel · N={counts[0]}")
    issues = parquet(output, "audit_issue_counts", "reports").query("count > 0").nlargest(9, "count")
    columns = parquet(output, "audit_columns", "reports")
    issue_labels = issues.table.str.cat(issues.reason_code, sep=" · ").tolist()
    issue_labels += ["Missing field cells"]
    bars(axes[1], issue_labels, [*issues["count"], columns.missing.sum()], "Source issues · all available rows")
    patches = sorted(audit.get("patch_counts", {}), key=patch_key)
    bars(axes[2], patches, [audit["patch_counts"][p] for p in patches], "Raw patch counts · all LoL rows")
    game_counts = audit.get("game_number_counts", {})
    years = audit.get("year_counts", {})
    bars(axes[3], [f"Game {x}" for x in sorted(game_counts)] + list(years),
         [game_counts[x] for x in sorted(game_counts)] + list(years.values()), "Game number and UTC year · counts")
    role = parquet(output, "role_coverage")
    dd = parquet(output, "ddragon_coverage").iloc[0]
    role = role.loc[role.grouping.isin(["ALL", "focal_2026", "same_position_pairs"])]
    names = [f"{TEAM_LABELS.get(r.group, r.grouping)} ({r.verified}/{r.total})" for r in role.itertuples()]
    bars(axes[4], [*names, f"Riot ({dd.matched_player_games}/{dd.player_games})"],
         [*role.coverage, dd.player_game_coverage], "Evidence and mapping coverage")
    axes[4].set_xlim(0, 1)
    diagnostic = json_file(output, "baseline_diagnostics") or {}
    values = [diagnostic.get(k) for k in ("model_brier", "constant_brier", "model_log_loss", "constant_log_loss")]
    present = [(k, v) for k, v in zip(("Model Brier", "Past mean Brier", "Model log loss", "Past mean log loss"), values) if v is not None]
    bars(axes[5], [k for k, _ in present], [v for _, v in present],
         f"Baseline diagnostics · {diagnostic.get('scored_games', 0)}/{diagnostic.get('total_games', 0)} scored")
    print("Cleaning funnel:", dict(zip(labels, counts)))
    print("Reference and source fingerprints are reconciled by the real-data tests.")


def chart_player(output, axes):
    players = parquet(output, "player_game")
    for index, (team, handle) in enumerate(zip(FOCAL, ("Blaber", "Inspired"))):
        label = TEAM_LABELS[team]
        scoped = players.loc[players.team_id.eq(team)]
        pids = scoped.loc[scoped.player_name.fillna("").str.casefold().eq(handle.casefold()), "player_id"].unique()
        if len(pids) != 1:
            unavailable(axes[index], f"{handle} · unique historical ID unavailable")
            unavailable(axes[index + 2], f"{label} · named player comparison unavailable")
            continue
        pid = pids[0]
        rows = matrix(output, "player_champion_matrix", team=team).query("player_id == @pid").head(8)
        rates(axes[index], rows, rows.champion_name,
              f"{label} · {handle} wins and N by pick · ALL (top eight)")
        scopes = ("ALL", "GAME1", "RECENT_2026", "RECENT_2026_GAME1")
        names, sums = [], []
        for scope in scopes:
            pools = matrix(output, "player_pool_summary", scope=scope, team=team).query("player_id == @pid")
            if len(pools):
                row = pools.iloc[0]
                names.append(f"{scope} · N={row.player_total_games}")
                sums.append(row.top3_share)
        bars(axes[index + 2], names, sums, f"{handle} · top-three pick share", "Share of player games")
    all_pools = matrix(output, "player_pool_summary")
    supported = all_pools.loc[all_pools.player_total_games.ge(10)]
    axes[4].hist(supported.hhi, bins=14, color="#386894")
    axes[4].set_title(f"Player concentration · N={len(supported)} players with ≥10 games", loc="left")
    axes[4].set_xlabel("HHI")
    records = players.loc[players.team_id.isin(FOCAL)].groupby("team_id").role_verified.agg(["sum", "size"])
    bars(axes[5], [f"{TEAM_LABELS[i]} · {r['sum']}/{r['size']}" for i, r in records.iterrows()],
         records["sum"] / records["size"], "Verified position source coverage · ALL")
    axes[5].set_xlim(0, 1)
    print("Named player IDs are resolved by team and archived handle; career totals may include other teams.")
    from IPython.display import display

    columns = ["player_name", "player_total_games", "unique_champions", "top3_share", "hhi", "effective_pool"]
    for team, label in TEAM_LABELS.items():
        for scope in ("ALL", "GAME1", "RECENT_2026"):
            pool = matrix(output, "player_pool_summary", scope=scope, team=team)
            if len(pool):
                print(f"{label} player pools · {scope}")
                display(pool[columns])


def chart_champion(output, axes):
    summary = matrix(output, "champion_summary").head(15)
    bars(axes[0], summary.champion_name, summary.n, f"Top 15 champions · {summary.n.sum()} listed picks")
    rates(axes[1], summary, summary.champion_name, "Win rate and uncertainty · N shown by champion")
    patches = matrix(output, "champion_patch_matrix")
    patches = patches.loc[patches.champion_id.isin(summary.champion_id) & patches.n.ge(10)]
    patch_table = patches.pivot(index="champion_name", columns="patch", values="beta_smoothed_win_rate")
    patch_table = patch_table.reindex(columns=sorted(patch_table.columns, key=patch_key))
    heatmap(axes[2], patch_table, "Patch win rates · cells N≥10", high=1)
    sides = matrix(output, "champion_side_matrix")
    sides = sides.loc[sides.n.ge(10) & sides.champion_id.isin(summary.champion_id)]
    heatmap(axes[3], sides.pivot(index="champion_name", columns="side", values="team_pick_share"),
            "Side pick share · eligible team-games")
    roles = matrix(output, "champion_role_matrix")
    top_roles = roles.loc[roles.champion_id.isin(summary.champion_id) & roles.n.ge(10)]
    heatmap(axes[4], top_roles.pivot(index="champion_name", columns="role", values="role_share"),
            f"Verified-role distribution · {roles.n.sum()} verified picks", high=1)
    flex = roles.loc[roles.historical_flex_candidate & roles.n.ge(RULES["support_thresholds"][0])]
    flex = flex.groupby("champion_name").n.sum().sort_values(ascending=False).head(10)
    bars(axes[5], flex.index, flex, "Historical flex candidates · verified support")
    print("Global pick presence counts picks per game. Side share uses eligible team-games. No corpus-wide ban denominator.")


def chart_synergy(output, axes):
    pairs = matrix(output, "champion_synergy_matrix")
    labels = lambda frame: frame.champion_a_name.fillna("?") + " + " + frame.champion_b_name.fillna("?")
    top = pairs.head(15)
    bars(axes[0], labels(top), top.n, f"Top 15 allied pairs · {int(pairs.n.sum())} pair observations")
    frequent = pairs.loc[pairs.n.ge(10)].nlargest(15, "synergy_lift")
    bars(axes[1], [f"{label} · N={n}" for label, n in zip(labels(frequent), frequent.n)],
         frequent.synergy_lift, "Observed / expected co-picks · N≥10")
    visible = pairs.loc[pairs.n.ge(10)]
    axes[2].scatter(visible.n, visible.synergy_lift, s=8, alpha=.5, color="#386894")
    axes[2].set(title=f"Pair lift vs support · {len(visible)} qualifying cells", xlabel="Co-picks (N)", ylabel="Lift")
    champions = matrix(output, "champion_summary").head(15)
    within = visible.loc[visible.champion_a_id.isin(champions.champion_id) & visible.champion_b_id.isin(champions.champion_id)]
    reverse = within.rename(columns={"champion_a_name": "champion_b_name", "champion_b_name": "champion_a_name"})
    pair_table = pd.concat([within, reverse]).pivot_table(index="champion_a_name", columns="champion_b_name", values="synergy_lift")
    heatmap(axes[3], pair_table, "Top-15 champion pair lift · cells N≥10")
    scored = pairs.loc[pairs.n_scored.ge(10)]
    axes[4].scatter(scored.observed_win_rate_oof, scored.synergy_advantage, s=9, alpha=.5, color="#386894")
    axes[4].axhline(0, color="#777777", lw=.8)
    axes[4].set(title=f"Baseline residual · {len(scored)} cells with scored N≥10",
                xlabel="Observed win rate on scored subset", ylabel="Observed minus expected")
    if scored.empty:
        unavailable(axes[4], "Unavailable · baseline support below display threshold")
    triples = matrix(output, "champion_triple_matrix")
    triples = triples.loc[triples.n.ge(RULES["triple_report_min"])].head(12)
    bars(axes[5], labels(triples) + " + " + triples.champion_c_name.fillna("?"), triples.n,
         "Allied triples · reported cells N≥5")
    print("Synthetic enumeration [A, B, C, D, E]:", list(combinations_for("ABCDE", 2)))
    for scope in ("ALL", "GAME1"):
        data = pairs if scope == "ALL" else matrix(output, "champion_synergy_matrix", scope)
        example = data.loc[labels(data).isin(["Xayah + Rakan", "Rakan + Xayah"])]
        for row in example.itertuples():
            print(f"{scope} Xayah–Rakan: {row.wins}/{row.n} wins; eligible team-games {row.n_team_games}; lift {row.synergy_lift:.2f}.")
    print("Lift compares co-occurrence with marginal independence. Team, patch and series selection can affect both statistics.")


def reciprocal(frame, role_columns=()):
    keys = ["self_champion_id", "enemy_champion_id", *role_columns]
    swaps = {keys[0]: keys[1], keys[1]: keys[0]}
    if len(role_columns) == 2:
        swaps.update({role_columns[0]: role_columns[1], role_columns[1]: role_columns[0]})
    reverse = frame.rename(columns=swaps)[[*keys, "n", "wins"]]
    both = frame.merge(reverse, on=keys, how="outer", suffixes=("", "_other"), validate="one_to_one")
    return bool(len(frame) and both.n.eq(both.n_other).all() and both.wins.add(both.wins_other).eq(both.n).all())


def chart_counter(output, axes):
    for index, (name, label, role_columns) in enumerate((
            ("opposed_champion_matrix", "Unrestricted opposition", ()),
            ("lane_counter_matrix", "Same position", ("role",)),
            ("cross_role_counter_matrix", "Cross-role", ("self_role", "enemy_role")))):
        frame = matrix(output, name)
        support = frame.loc[frame.n.ge(10)].head(9)
        labels = support.self_champion_name.fillna("?") + " → " + support.enemy_champion_name.fillna("?")
        if role_columns:
            positions = support[role_columns[0]]
            if len(role_columns) == 2:
                positions = positions + "/" + support[role_columns[1]]
            labels = labels + " · " + positions
        rates(axes[index], support, labels, f"{label} · {frame.n.sum()} directed pairs")
        cover = frame.pair_coverage.iloc[0] if len(frame) else None
        print(f"{label}: reciprocal check {reciprocal(frame, role_columns) if len(frame) else 'unavailable'}; coverage {cover}.")
    opposed = matrix(output, "opposed_champion_matrix")
    top = matrix(output, "champion_summary").head(12).champion_id
    visual = opposed.loc[opposed.n.ge(10) & opposed.self_champion_id.isin(top) & opposed.enemy_champion_id.isin(top)]
    heatmap(axes[3], visual.pivot_table(index="self_champion_name", columns="enemy_champion_name", values="raw_win_rate"),
            "Self vs enemy champion · raw win rate · cells N≥10", high=1, reverse=True)
    coverage = parquet(output, "role_coverage")
    role_pairs = coverage.loc[coverage.grouping.eq("same_position_pairs")]
    bars(axes[4], [f"{r.verified}/{r.total}" for r in role_pairs.itertuples()], role_pairs.coverage,
         "Verified same-position pairs · eligible non-directional share")
    axes[4].set_xlim(0, 1)
    verified = matrix(output, "lane_counter_matrix")
    plot = verified.loc[verified.n.ge(10)].groupby("role").n.sum().sort_values(ascending=False)
    bars(axes[5], plot.index, plot, "Supported directed matchup observations by position")
    print("Same position describes dated assignments. Lane gold, CS and XP differentials require future telemetry.")


def chart_composition(output, axes):
    from .composition import TAGS, TRAITS

    teams = parquet(output, "team_composition_features")
    dd = parquet(output, "ddragon_coverage").iloc[0]
    labels = ["Player-games", "Used champion/patch keys"]
    fractions = [dd.player_game_coverage, dd.distinct_key_coverage]
    bars(axes[0], labels, fractions, f"Exact-patch mapping · {dd.matched_keys}/{dd.used_keys} used keys")
    axes[0].set_xlim(0, 1)
    complete = teams.loc[teams.mapped_count.eq(5)]
    tags = [f"tag_{tag.lower()}" for tag in TAGS]
    for team, label in TEAM_LABELS.items():
        selected = complete.loc[complete.team_id.eq(team)]
        if len(selected):
            axes[1].plot(TAGS, selected[tags].mean(), "o-", label=f"{label} · N={len(selected)}")
    axes[1].set(title="Official Riot tags · mapped team-games", ylabel="Mean counts per lineup")
    if axes[1].lines:
        axes[1].legend()
    else:
        unavailable(axes[1], "Unavailable · no fully mapped team-games")
    signatures = matrix(output, "composition_summary").head(10)
    bars(axes[2], signatures.tag_signature.str.replace("|", " ", regex=False), signatures.n,
         f"Tag signatures · {len(teams) - len(complete)} partial exclusions")
    coverage = parquet(output, "feature_coverage")
    tactics = coverage.loc[coverage.feature.isin(TRAITS)]
    if not tactics.known.any():
        unavailable(axes[3], "Reviewed tactical traits unavailable · annotations remain null")
    else:
        bars(axes[3], tactics.feature, tactics.coverage, "Reviewed tactical trait coverage")
    queue = parquet(output, "feature_review_queue")
    queued = queue.review_status.value_counts()
    bars(axes[4], queued.index, queued, f"Top-50 trait review queue · N={len(queue)} patch/champion rows")
    mapped = teams.mapped_count.value_counts().sort_index(ascending=False)
    bars(axes[5], [str(i) for i in mapped.index], mapped, f"Mapping completeness · N={len(teams)} team-games")
    print("Riot classes can overlap and do not assign player positions. Tactical ratings and phase scores require review.")


CHARTS = (chart_audit, chart_player, chart_champion, chart_synergy, chart_counter, chart_composition)


def render_notebook(output, number):
    os.environ.setdefault("MPLCONFIGDIR", str(output / "external/matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from IPython.display import Image, display

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figure, grid = plt.subplots(3, 2, figsize=(19, 16), layout="constrained")
    axes = list(grid.flat)
    name = NOTEBOOKS[number - 1]
    audit = json_file(output, "audit_summary", {})
    clean = json_file(output, "clean_summary", {})
    caption = (f"LoL · ALL unless panel labels say otherwise · UTC "
               f"{audit.get('utc_start', 'unavailable')} to {audit.get('utc_end', 'unavailable')}\n"
               f"All observed patches unless panel labels say otherwise · "
               f"Clean games {clean.get('clean_games', 'unavailable')}/{clean.get('raw_lol_games', 'unavailable')} raw rows")
    try:
        CHARTS[number - 1](output, axes)
    except Blocked as exc:
        for ax in axes:
            ax.clear()
            unavailable(ax, str(exc))
        print(f"BLOCKED: {exc}")
    figure.suptitle(name[3:].replace("_", " ").title() + "\n" + caption, fontsize=14)
    image = io.BytesIO()
    figure.savefig(image, dpi=120, format="png")
    plt.close(figure)
    path = output / "reports" / f"{name}.png"
    put(path, image.getvalue())
    display(Image(filename=str(path)))
    return path.name


def execute_notebooks(paths):
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    output = paths.output
    records = []
    (output / "executed_notebooks").mkdir(parents=True, exist_ok=True)
    for name in ("ipython", "jupyter-runtime"):
        (output / "external" / name).mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=output / "executed_notebooks"))
        if os.name == "nt":
            transport = {"transport": "tcp", "ip": "127.0.0.1"}
        else:
            # Unix socket paths are length-limited, so use a short, private temp directory.
            sockets = stack.enter_context(tempfile.TemporaryDirectory(prefix="da-", dir="/tmp"))
            transport = {"transport": "ipc", "ip": str(Path(sockets) / "kernel")}
        kernel_dir = Path(tmp) / "draftatlas"
        put(kernel_dir / "kernel.json", {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                         "display_name": "DraftAtlas local Python", "language": "python"})
        for name in NOTEBOOKS:
            source = ROOT / "notebooks" / f"{name}.ipynb"
            record = {"name": name, "status": "BLOCKED"}
            executed = output / "executed_notebooks" / source.name
            plot = output / "reports" / f"{name}.png"
            try:
                if not source.is_file():
                    raise Blocked("Source notebook missing")
                book = nbformat.read(source, as_version=4)
                if any(c.get("outputs") or c.get("execution_count") is not None for c in book.cells if c.cell_type == "code"):
                    raise ValueError("Source notebook contains execution output")
                if not any(c.cell_type == "code" for c in book.cells):
                    raise ValueError("Source notebook has no code cells")
                # Expose only the current interpreter kernel regardless of system Jupyter kernels.
                manager = KernelManager(kernel_name="draftatlas", connection_file=str(Path(tmp) / "connection.json"),
                                        kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]), **transport)
                client = NotebookClient(book, km=manager, timeout=600, allow_errors=False,
                                        resources={"metadata": {"path": str(ROOT)}})
                client.execute(cleanup_kc=True, env={
                    **os.environ, "STL_NOTEBOOK_OUTPUT": str(output), "MPLBACKEND": "Agg",
                    "IPYTHONDIR": str(output / "external/ipython"),
                    "JUPYTER_RUNTIME_DIR": str(output / "external/jupyter-runtime"),
                })
                put(executed, nbformat.writes(book))
                if not plot.is_file() or not plot.stat().st_size:
                    raise ValueError("Notebook did not generate its required chart")
                blocked = any("BLOCKED:" in str(o.get("text", "")) for c in book.cells for o in c.get("outputs", []))
                record = {"name": name, "status": "BLOCKED" if blocked else "PASS",
                          "executed": str(executed.relative_to(output)), "figure": str(plot.relative_to(output)),
                          "code_cells": sum(c.cell_type == "code" for c in book.cells)}
            except Blocked as exc:
                record["reason"] = str(exc)
            except Exception as exc:
                from traceback import format_exc

                log = output / "reports" / f"{name}_execution_error.log"
                cause = f"{exc.ename}: {exc.evalue}\n\n" if isinstance(exc, CellExecutionError) else ""
                put(log, cause + format_exc())
                record.update(status="FAIL", reason=type(exc).__name__, log=str(log.relative_to(output)))
            records.append(record)
    put(output / "reports/notebook_execution.json", records)
    statuses = {row["status"] for row in records}
    return ("FAIL" if "FAIL" in statuses else "BLOCKED" if "BLOCKED" in statuses else "PASS"), {"notebooks": records}


def security(paths):
    # Check the index for prohibited artifacts and keep the exact probe local.
    args = ["git", "-C", str(ROOT)]
    samples = ["data/processed/player_game.parquet", "data/reports/FINAL_VALIDATION.md",
               "data/executed_notebooks/01.ipynb", "data/external/role_evidence.csv",
               "data/manifests/run_manifest.json", "meta/games.csv", "cache.sqlite", "source.zst", ".env"]
    ignored = subprocess.run([*args, "check-ignore", "--", *samples], text=True, capture_output=True)
    indexed = subprocess.run([*args, "ls-files", "-ci", "--exclude-standard"], text=True, capture_output=True)
    staged = subprocess.run([*args, "diff", "--cached", "--name-only"], text=True, capture_output=True)
    safe = ignored.returncode == 0 and set(ignored.stdout.splitlines()) == set(samples) and not indexed.stdout.strip()
    return {"passed": safe, "probe_paths": len(samples), "indexed_ignored_files": indexed.stdout.splitlines(),
            "staged_paths": staged.stdout.splitlines()}


def xml_results(output, name):
    file = output / "reports" / f"{name}.xml"
    metadata = json_file(output, name + "_command", {})
    if not file.is_file():
        return {"status": "BLOCKED", "reason": "JUnit XML missing", **metadata}
    root = ElementTree.parse(file).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    counts = {key: sum(int(s.get(key, "0")) for s in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    counts["passed"] = counts["tests"] - sum(counts[k] for k in ("failures", "errors", "skipped"))
    counts.update(metadata)
    counts["status"] = "PASS" if counts["passed"] and not any(counts[k] for k in ("failures", "errors", "skipped")) and \
        counts.get("exit_code", 0) == 0 else "FAIL"
    return counts


def artifact_inventory(output):
    result = {}
    for folder in ("processed", "matrices", "reports", "executed_notebooks"):
        for file in sorted((output / folder).glob("*")):
            if not file.is_file() or file.name in ("validation.json", "FINAL_VALIDATION.md"):
                continue
            record = {"sha256": digest(file), "size_bytes": file.stat().st_size}
            if file.suffix == ".parquet":
                table = pq.ParquetFile(file)
                record.update(rows=table.metadata.num_rows,
                              fields={field.name: str(field.type) for field in table.schema_arrow})
            result[str(file.relative_to(output))] = record
    return result


def findings(output):
    result = []
    try:
        for team, handle in zip(FOCAL, ("Blaber", "Inspired")):
            pool = matrix(output, "player_champion_matrix", team=team)
            pool = pool.loc[pool.player_name.str.casefold().eq(handle.casefold())]
            if handle == "Blaber" and pool.champion_name.str.casefold().eq("vi").any():
                pool = pool.loc[pool.champion_name.str.casefold().eq("vi")]
            if len(pool):
                r = pool.iloc[0]
                result.append(f"{TEAM_LABELS[team]} {handle} played {r.champion_name} in {r.n}/{r.player_total_games} "
                              f"player-games and won {r.wins}/{r.n} (ALL observed patches). Historical pick preference.")
        pairs = matrix(output, "champion_synergy_matrix")
        classic = pairs.loc[((pairs.champion_a_name == "Xayah") & (pairs.champion_b_name == "Rakan")) |
                            ((pairs.champion_b_name == "Xayah") & (pairs.champion_a_name == "Rakan"))]
        examples = pd.concat([classic, pairs.drop(index=classic.index).head(1)])
        for r in examples.itertuples():
            result.append(f"{r.champion_a_name} + {r.champion_b_name}: {r.n}/{r.n_team_games} allied co-picks, "
                          f"{r.wins}/{r.n} wins, lift {r.synergy_lift:.2f} (ALL observed patches). Historical association.")
        lanes = matrix(output, "lane_counter_matrix")
        if len(lanes):
            r = lanes.iloc[0]
            result.append(f"{r.self_champion_name} vs {r.enemy_champion_name}, {r.role}: {r.wins}/{r.n} wins "
                          f"(ALL verified positions and available patches). Assignment-based matchup outcome.")
        else:
            result.append("Same-position example unavailable because there were no verified pairs.")
        teams = parquet(output, "team_composition_features")
        tags = [col for col in teams if col.startswith("tag_") and col != "tag_signature"]
        for team, label in TEAM_LABELS.items():
            full = teams.loc[teams.team_id.eq(team) & teams.mapped_count.eq(5)]
            if len(full):
                values = ", ".join(f"{col[4:]} {full[col].mean():.2f}" for col in tags)
                result.append(f"{label} Riot class mix (ALL observed patches, {len(full)} fully mapped team-games). "
                              f"Mean tags per lineup: {values}. Multi-tag counts overlap.")
    except Blocked as exc:
        result.append(str(exc))
    return result


def validate(paths, stages, unchanged, manifest):
    output = paths.output
    tests = {name: xml_results(output, name) for name in ("pytest_unit", "pytest_real")}
    safe = security(paths)
    inventory = artifact_inventory(output)
    missing = [name for name in ("README.md", "docs/DATA_DICTIONARY.md", "docs/METHODOLOGY.md",
                                 "docs/ROLE_EVIDENCE_GUIDE.md", "docs/TEST_PLAN.md", "requirements.lock.txt")
               if not (ROOT / name).is_file() or not (ROOT / name).stat().st_size]
    gates = [stages.get(name, {}).get("status", "BLOCKED")
             for name in ("audit", "clean", "roles", "enrich", "analyze", "events-smoke", "notebooks")]
    applicable = gates + [tests["pytest_unit"]["status"]] + ([] if paths.synthetic else [tests["pytest_real"]["status"]])
    status = ("FAIL" if not unchanged or not safe["passed"] or "FAIL" in applicable else
              "BLOCKED" if missing or "BLOCKED" in applicable else "PARTIAL" if "PARTIAL" in applicable else "PASS")
    evidence = json_file(output, "matrix_spot_checks", {})
    required_artifacts = {
        *[f"processed/{name}.parquet" for name in (
            "games_clean", "player_game", "team_game", "players_clean", "teams_clean", "champions_clean",
            "exclusions", "role_coverage", "role_lookup_queue", "role_conflicts", "role_mapping",
            "champion_ddragon", "champion_mapping", "patch_mapping", "ddragon_coverage", "baseline_oof",
            "baseline_folds", "champion_features", "team_composition_features", "feature_coverage", "feature_review_queue")],
        *[f"matrices/{name}.parquet" for name in (
            "player_champion_matrix", "player_pool_summary", "champion_summary", "champion_patch_matrix",
            "champion_side_matrix", "champion_role_matrix", "champion_synergy_matrix", "champion_triple_matrix",
            "opposed_champion_matrix", "lane_counter_matrix", "cross_role_counter_matrix", "composition_summary")],
        *[f"reports/{name}" for name in (
            "audit_summary.json", "audit_columns.parquet", "audit_issue_counts.parquet", "clean_summary.json",
            "baseline_diagnostics.json", "draft_actions_sample.parquet", "event_counts_sample.parquet",
            "event_schema_audit.json", "draft_sample_validation.json", "notebook_execution.json")],
        *[f"executed_notebooks/{name}.ipynb" for name in NOTEBOOKS],
        *[f"reports/{name}.png" for name in NOTEBOOKS],
    }
    missing_artifacts = sorted(required_artifacts - set(inventory))
    if missing_artifacts and status == "PASS":
        status = "BLOCKED"
    data = {"mode": manifest["mode"], "manifest_id": manifest["manifest_id"], "status": status,
            "run_started_utc": manifest["started_at_utc"], "run_ended_utc": manifest["ended_at_utc"],
            "source_commit": manifest["source_commit"], "source_unchanged": unchanged,
            "sources": manifest["sources"], "stages": dict(stages), "tests": tests, "security": safe,
            "artifacts": inventory, "missing_docs": missing, "missing_artifacts": missing_artifacts,
            "matrix_spot_checks": evidence,
            "run_all": json_file(output, "run_all_command", {}),
            "reconciliation": json_file(output, "reference_reconciliation", {}),
            "findings": findings(output)}
    put(output / "reports/cross_matrix_report.md", "# Local cross-matrix findings\n\n" +
        "\n".join(f"- {item}" for item in data["findings"]) + "\n")
    inventory["reports/cross_matrix_report.md"] = {
        "sha256": digest(output / "reports/cross_matrix_report.md"),
        "size_bytes": (output / "reports/cross_matrix_report.md").stat().st_size,
    }
    put(output / "reports/validation.json", data)
    lines = [f"# DraftAtlas final validation · {status}", "", f"Mode: {manifest['mode']}",
             f"Manifest: `{manifest['manifest_id']}`", f"UTC: {data['run_started_utc']} → {data['run_ended_utc']}",
             f"GRID revision: {manifest['source_commit']}", f"Source fingerprints unchanged: {unchanged}",
             "", "## Stages", "",
             "| Stage | Status | Command |", "|---|---|---|"]
    lines.extend(f"| {name} | {stage['status']} | `{stage['command']}` |"
                 for name, stage in stages.items() if name != "validate")
    lines.extend(["", "## Pytest", ""])
    for name, test in tests.items():
        lines.append(f"- {name} ({test['status']}): {test.get('passed', 0)} passed, {test.get('failures', 0)} failed, "
                     f"{test.get('errors', 0)} errors, {test.get('skipped', 0)} skipped. "
                     f"Exit {test.get('exit_code', 'unrecorded')}. `{test.get('command', 'command not recorded')}`")
    if data["run_all"]:
        run = data["run_all"]
        lines.extend(["", f"Pipeline exit {run.get('exit_code')} for `{run.get('command')}`. Log: `{run.get('log')}`."])
    lines.extend(["", "## Notebook execution", ""])
    for record in stages.get("notebooks", {}).get("details", {}).get("notebooks", []):
        lines.append(f"- {record['name']} · {record['status']} · "
                     f"`{record.get('executed', 'no executed copy')}` · `{record.get('figure', 'no figure')}`")
    lines.extend(["", "## Coverage and reconciliation", ""])
    details = {name: stages.get(name, {}).get("details") for name in ("clean", "roles", "enrich", "analyze", "events-smoke")}
    lines.extend(["```json", json.dumps(details, indent=2, default=str), "```", "", "## Findings", ""])
    lines.extend(f"- {item}" for item in data["findings"])
    lines.extend(["", "## Local evidence", "", f"- Git exclusion and index check: {safe['passed']}.",
                  "- See `validation.json` for the source SHA-256 values, artifact row counts and Arrow schemas, "
                  "notebook execution paths, reference comparison and independent matrix checks.",
                  "- Reports, charts, cache and executed notebooks are stored under the ignored output root."])
    put(output / "reports/FINAL_VALIDATION.md", "\n".join(lines) + "\n")
    return status, {"tests": tests, "security": safe, "missing_docs": missing,
                    "missing_artifacts": missing_artifacts, "artifact_count": len(inventory)}
