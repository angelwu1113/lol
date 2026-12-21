# Test plan

Run from the root, with the PyCharm project interpreter and configured local paths. Write JUnit and terminal logs beneath the ignored output directory.

| Requirement | Check | Evidence |
|---|---|---|
| Source schema, keys, active rosters, duplicates, wins, scopes and stable output | synthetic cleaning tests and independent real CSV reconciliation | audit and clean reports, exclusions, clean Parquet |
| Evidence priority, historical boundaries, ambiguity and coverage | role unit cases and real evidence/gate checks | role_mapping, role_lookup_queue, role_coverage, role_conflicts |
| Exact Riot versions, collisions, aliases, offline behavior | mocked static HTTP and real cache/mapping tests | patch_mapping, champion_mapping, ddragon_coverage |
| Winning rates, Wilson intervals and low support | hand-calculated tests and fixed-seed independent real cells | M1–M8 Parquet and matrix spot-check report |
| Chronological grouped baseline and same sample residual | baseline and residual unit tests, independent real fold chronology | baseline_oof, baseline_folds, baseline_diagnostics |
| Streaming, sessions, suppression of partial snapshots, draft reconciliation | synthetic compressed envelopes and two required real feed checks | draft and event sample reports |
| Clean notebook inputs and genuine execution | nbformat checks, nbclient kernel output, figure files | source notebooks, notebook_execution.json, executed copies and PNG figures |
| End-to-end failure handling, deterministic outputs, source immutability | synthetic subprocess and real source hashes | manifests and JUnit logs |
| Documentation and data protection | root docs and Git index checks | FINAL_VALIDATION.md and validation.json |

```bash
python -m pytest -q -m "not real_data" --junitxml=data/reports/pytest_unit.xml
python -m pytest -q -m real_data --junitxml=data/reports/pytest_real.xml
python -m draftatlas.cli validate
```
