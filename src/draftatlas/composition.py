"""M8 Riot class mix and missing-safe human-reviewed tactical features."""

import numpy as np
import pandas as pd

from .config import ROOT
from .io import put, read_csv
from .metrics import ranked, win_metrics

TAGS = ("Tank", "Fighter", "Mage", "Assassin", "Marksman", "Support")
TRAITS = ("engage", "disengage", "peel", "crowd_control", "frontline", "mobility", "poke",
          "burst", "sustained_damage", "wave_clear", "split_push", "physical_damage",
          "magic_damage", "early_strength", "mid_strength", "late_strength")


def features(mapping, annotations):
    cols = ["grid_champion_id", "riot_champion_id", "patch", "feature_name"]
    reviewed = annotations.loc[
        annotations.review_status.str.casefold().eq("approved") & annotations.reviewed_by.str.strip().ne("") &
        annotations.source_url.str.startswith("https://") & annotations.evidence_summary.str.strip().ne("") &
        pd.to_datetime(annotations.source_date, utc=True, errors="coerce", format="mixed").notna() &
        annotations.feature_name.isin(TRAITS) & annotations.value.isin(["0", "1", "2", "3"])]
    accepted = reviewed.groupby(cols).value.agg(lambda s: int(s.iloc[0]) if s.nunique() == 1 else np.nan)
    result = mapping.copy()
    for name in TRAITS:
        result[name] = [accepted.get((r.champion_id, r.riot_id, r.patch, name), np.nan)
                        if r.mapping_status == "MATCHED" else np.nan for r in result.itertuples()]
    return result


def compute(teams, facts):
    indexed = facts.set_index(["patch", "champion_id"]).to_dict("index")
    output = []
    for team in teams.itertuples(index=False):
        champions = [indexed.get((team.patch, champ), {}) for champ in team.champion_ids]
        mapped = sum(c.get("mapping_status") == "MATCHED" for c in champions)
        tags = {tag: sum(tag in (() if c.get("tags") is None else c["tags"]) for c in champions) for tag in TAGS}
        row = {**team._asdict(), "mapped_count": mapped, "mapping_coverage": mapped / 5,
               "unknown_count": 5 - mapped, **{f"tag_{tag.lower()}": count for tag, count in tags.items()},
               "tag_signature": "|".join(f"{tag}:{count}" for tag, count in tags.items()) if mapped == 5 else None}
        for trait in TRAITS:
            known = [c[trait] for c in champions if pd.notna(c.get(trait))]
            row.update({f"{trait}_count_known": len(known), f"{trait}_sum_known": sum(known) if known else None,
                        f"{trait}_mean_known": sum(known) / len(known) if known else None,
                        f"{trait}_coverage": len(known) / 5, f"{trait}_total": sum(known) if len(known) == 5 else None})
        output.append(row)
    return pd.DataFrame(output)


def summarize(frame):
    complete = frame.loc[frame.mapped_count.eq(5)]
    signature = complete.groupby("tag_signature").agg(n=("won", "size"), wins=("won", "sum")).reset_index()
    signature["eligible_team_games"] = len(complete)
    signature["excluded_partial_team_games"] = len(frame) - len(complete)
    return ranked(win_metrics(signature), "n", ["tag_signature"])


def run(paths, teams, mapping, manifest_id):
    path = paths.output / "external/champion_features.csv"
    template = ROOT / "config/champion_features.template.csv"
    annotations = read_csv(path if path.is_file() else template, read_csv(template).columns)
    facts = features(mapping, annotations)
    counts = facts.groupby("champion_id").player_games.sum().rename("picks").reset_index()
    priority = counts.sort_values(["picks", "champion_id"], ascending=[False, True]).head(50)
    queue = facts.merge(priority, on="champion_id", validate="many_to_one").sort_values(
        ["picks", "champion_id", "patch"], ascending=[False, True, True])
    queue["traits_reviewed"] = queue[list(TRAITS)].notna().sum(axis=1)
    queue["review_status"] = np.where(queue.traits_reviewed.eq(len(TRAITS)), "COMPLETE", "NEEDS_REVIEW")
    table = compute(teams, facts)
    coverage = pd.DataFrame([{"feature": "riot_tags", "known": int(table.mapped_count.sum()), "possible": len(table) * 5},
                             *({"feature": trait, "known": int(table[f"{trait}_count_known"].sum()),
                                "possible": len(table) * 5} for trait in TRAITS)])
    coverage["coverage"] = coverage.known / coverage.possible
    for name, frame in (("champion_features", facts), ("team_composition_features", table),
                        ("feature_coverage", coverage), ("feature_review_queue", queue)):
        put(paths.output / "processed" / f"{name}.parquet", frame.assign(manifest_id=manifest_id))
    return table, coverage
