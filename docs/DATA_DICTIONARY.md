# Data dictionary

All CSV identifiers and patches are parsed as strings. Game numbers and count fields are integers. Timestamps are UTC, percentages are fractions in [0,1], and metric columns are numeric or nullable. Source Booleans accept case-insensitive true/false and 1/0. `game_key` serializes the full key with a vertical bar and rejects missing values or embedded delimiters. Tables are Parquet unless named otherwise. Output paths are relative to `STL_OUTPUT_DIR`.

## Inputs and normalized tables

| Path | Grain and fields |
|---|---|
| GRID `lol/series.csv` | series_id within LoL, event, stage, scheduled_start, teams, relative file |
| GRID `meta/games.csv` | title/series/session/game ID, game_number, map, patch, time, finished/session validity, winner, team IDs/names/sides/scores |
| GRID `meta/rosters.csv` | same full game key, team/player IDs and original names, side, game_number, champion identifier/name and participation |
| GRID `meta/{players,teams,characters}.csv` | title and respective stable ID with current aliases and source attributes. Tournaments are optional. |
| `processed/games_clean` | game_key, original fields and typed UTC start, scheduled UTC, event/stage, is_game1, is_recent_2026, quality_flags |
| `processed/player_game` | game/time/scope fields, team/opponent/player/champion IDs, side, won, archived names, nullable aliases and verified role fields |
| `processed/team_game` | game/time/scope fields, team/opponent, side, won, archived name and alias, sorted string lists champion_ids/player_ids, nullable five role champion slots and fractional role_coverage |
| `processed/{players,teams,champions}_clean` | lookup grain filtered to LoL. Character ID and name become champion_id and champion_name. |
| `processed/exclusions` | game_key when available, source_row_key, reason_code, stage, first_failed_step, severity and source table |
| `reports/audit_{columns,issue_counts}` | source table/column and dtype, missing cells and rows; source table/reason and occurrence count |
| `processed/role_mapping` | game/team/player IDs, role, role_source HTTPS URL, role_confidence, role_verified, role_scope, evidence_id, role_conflict, role_candidate |
| `processed/role_lookup_queue` | team/player/event/stage/year, verified and total usage, observed UTC bounds, priority, JSON lookup log and status |
| `processed/role_coverage` | grouping and group, verified numerator, total denominator, coverage; includes complete team-games and non-directional same-position pairs |
| `processed/role_conflicts` | game/team/player, evidence references, affected assignments remain unknown |
| `processed/baseline_oof` | game key, series, start, blue_win, p_blue, p_red, historical p_constant, nullable fold |
| `processed/baseline_folds` | expanding fold number, train/test game and series counts, purge count, time bounds, unseen categories and status |
| `processed/patch_mapping` | GRID patch, exact Riot version, champion catalog URL and status |
| `processed/champion_mapping` | GRID patch/champion with historical display, player-game count, mapping method/status, nullable Riot ID/key/name/version, tag list, JSON base stats and detail URL |
| `processed/champion_ddragon` | matched mappings plus ability/passive JSON and detail status |
| `processed/ddragon_coverage` | overall/patch scopes, matched/total player-games and distinct used keys, coverage fractions |
| `reports/draft_actions_sample` | game_key/action_order, series/session/game number, action ID/type, drafter team and draftable champion |
| `reports/event_counts_sample` | series/session/type, event count |

## Matrix columns

Scope matrices live in `matrices/`. All carry scope, focal_team (GLOBAL or team ID), filter_grain, manifest_id. Explicit patch, side and position columns further specify grouping. The common metrics are `n`, `wins`, `sample_count`, `raw_win_rate`, `beta_smoothed_win_rate`, `wilson_low`, `wilson_high` and `support_level`. Scored tables add `n_scored`, `wins_scored`, `expected_win_rate`, `observed_win_rate_oof`, `adjusted_residual`, `scored_coverage`, `baseline_insufficient`. Unscored and zero-support metrics are nullable.

| Table | Remaining columns and denominator |
|---|---|
| player_champion_matrix | player/champion IDs and names, last_played_at, player_total_games, pick_share; patch at patch grain |
| player_pool_summary | player ID/name, player_total_games, unique_champions, top1_share, top3_share, hhi, effective_pool; patch at patch grain |
| champion_summary, champion_patch_matrix, champion_side_matrix | champion ID/name, patch or side when applicable, n_games, n_team_games, team_pick_share, game_pick_presence (complete global game view), denominator_grain |
| champion_role_matrix | champion ID/name, role, verified_champion_picks, role_share, historical_flex_candidate |
| champion_synergy_matrix, champion_triple_matrix | canonical champion a/b[/c] IDs/names, n_team_games, n_a/n_b[/n_c], p_a/p_b[/p_c], games_together, wins_together, co_pick_rate, expected_co_pick_count, synergy_lift, synergy_advantage; pairs also conditional_b_given_a and conditional_a_given_b |
| opposed_champion_matrix, lane_counter_matrix, cross_role_counter_matrix | ordered self/enemy champion IDs and names, self_eligible_team_games, exposure_share, eligible_directed_pairs, possible_directed_pairs, pair_coverage; role for M6 or self_role/enemy_role for M7 |
| composition_summary | tag_signature, eligible_team_games, excluded_partial_team_games, common win metrics |
| processed/champion_features | mapping fields and one nullable reviewed 0–3 column per tactical trait |
| processed/team_composition_features | team-game fields, baseline probabilities, mapped_count, mapping_coverage, unknown_count, count for each tag, complete tag_signature, each trait's count_known/sum_known/mean_known/coverage/total |
| processed/feature_review_queue | top-50 champion/patch features plus global picks, traits_reviewed, review_status |
| processed/feature_coverage | feature, known, possible and coverage |

Details of the actual run, artifact schema and SHA-256 fingerprints are in ignored `reports/validation.json`. The executed notebooks contain observed results. Public source notebooks have cleared outputs.
