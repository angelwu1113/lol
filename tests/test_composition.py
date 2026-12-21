import pandas as pd

from draftatlas.composition import compute, features


def test_multiple_tags_review_scope_and_unknown_totals(tables):
    team = tables["team_game"].query("team_id == '01'").iloc[:1]
    facts = [
        {"patch": team.patch.iloc[0], "champion_id": "A", "riot_id": "AAA", "mapping_status": "MATCHED",
         "tags": ["Tank", "Fighter"]},
        {"patch": team.patch.iloc[0], "champion_id": "B", "riot_id": "BBB", "mapping_status": "MATCHED",
         "tags": ["Mage"]}]
    reviews = [{"grid_champion_id": c, "riot_champion_id": c * 3, "patch": team.patch.iloc[0],
                "feature_name": "engage", "value": "0", "source_url": "https://example.org/reference",
                "evidence_summary": "Synthetic explicit evidence", "source_date": "2025-01-01",
                "reviewed_by": "Example reviewer", "review_status": state}
               for c, state in [("A", "approved"), ("B", "pending")]]
    annotated = features(pd.DataFrame(facts), pd.DataFrame(reviews))
    assert annotated.engage.iloc[0] == 0
    assert pd.isna(annotated.engage.iloc[1])
    result = compute(team, annotated).iloc[0]
    assert result.tag_tank == result.tag_fighter == result.tag_mage == 1
    assert result.mapping_coverage == .4
    assert result.engage_count_known == 1 and result.engage_sum_known == 0
    assert pd.isna(result.engage_total) and pd.isna(result.peel_sum_known)
    assert pd.isna(result.tag_signature)


def test_conflicting_approved_annotation_stays_unknown():
    facts = pd.DataFrame([{"patch": "15.1", "champion_id": "A", "riot_id": "AAA", "mapping_status": "MATCHED"}])
    review = {"grid_champion_id": "A", "riot_champion_id": "AAA", "patch": "15.1", "feature_name": "engage",
              "source_url": "https://example.org/reference", "evidence_summary": "Synthetic conflict",
              "source_date": "2025-01-01", "reviewed_by": "Example reviewer", "review_status": "approved"}
    result = features(facts, pd.DataFrame([{**review, "value": "0"}, {**review, "value": "3"}]))
    assert pd.isna(result.engage.item())
