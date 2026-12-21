# Methodology

## Eligibility and scope

Use title LoL and the full title, series, session and game key. Audit before filtering. Keep valid, finished sessions with two distinct blue/red teams, a member winner, a positive game number, patch and UTC start. Keep only active participation and require ten distinct players and champions, five per expected team, with matching side and game number. Retain otherwise valid rows with missing display lookups. Quarantine conflicting keys and log exact duplicate copies. The team labels used in a match are historical, and lookup names are display aliases.

ALL includes all eligible games. GAME1 selects number 1. RECENT_2026 uses UTC `[2026-01-01, 2027-01-01)`. RECENT_2026_GAME1 intersects them. Game 1 is a proxy for starting a series without prior picks. Later selection is affected by format, team preferences and which series reach later games. Observations within the same series may be dependent.

## Rates and support

Let `w` be wins among `n` eligible observations. Raw rate is `p=w/n` and Beta(2,2) smoothing is `(w+2)/(n+4)`. At `n=0`, rates and intervals are null. Wilson 95% is

```text
(p + z²/(2n) ± z × sqrt(p(1−p)/n + z²/(4n²))) / (1 + z²/n), z=1.959963984540054
```

Support bands are insufficient (0–4), low (5–9), moderate (10–29), and higher (30+). These are screening bands. A missing sparse cell has zero observations and null rates. Pick share divides picks by the player's games in the filter. HHI sums squared champion shares and effective pool is its reciprocal. For all teams across complete games, champion presence is picks per game and sums to ten. Champion team pick share is picks per team-game and sums to five.

## Allied and opposing champions

A five-champion lineup yields ten canonical unordered pairs and ten triples. With `N` eligible lineups and marginal counts `n_A,n_B,n_C`, pair expectation is `n_A*n_B/N` and triple expectation is `n_A*n_B*n_C/N²`. Lift is observed count divided by expectation. Co-pick frequency is observed count divided by `N`. The conditional probabilities divide observed pair count by the appropriate marginal. A triple appears in ranked reporting at N≥5.

Each game yields 25 blue-to-red and 25 red-to-blue opposition observations. Same-position and cross-role require both assignments to be verified and nonconflicting. A fully verified game produces ten same-position and forty cross-role observations. Opposition exposure divides by eligible team-games containing the self champion at the corresponding grain. Focal filters keep the self perspective with its actual opposing lineup. Pair counts and wins complement on reversal for the global scope.

## Additive baseline

Fit one blue-oriented row per game. Signed champion and team indicators, categorical patch and a blue intercept enter a sparse DictVectorizer and fixed L2 logistic regression with C=1, liblinear, max_iter=2000 and seed 42. The installed API expresses L2 as l1_ratio=0 and C=1 through its default. Sort series by earliest UTC game then ID. Use the first 40% for warmup and boundaries at 55%, 70%, 85% and 100%, with timestamp ties kept in the later window. Purge any training series ending at or after the first evaluation game. Each fold needs at least 100 training games and both outcomes. Unknown categories are ignored by the training vocabulary, with counts recorded. Diagnostics compare Brier and log loss against the past blue win rate on the same scored sample.

For a scored subgroup, observed OOF rate is scored wins/scored games. Expected rate averages the relevant blue probability or its red complement. Adjusted residual subtracts that expectation from the same scored subset's observed rate. Expected and residual are null below five scored observations. These historical diagnostics remain confounded by tournament selection, patch, team strength and series rules.

## Features and gaps

Riot Data Dragon exact-patch tags and base stats are factual. Matching uses Unicode NFKC, casefold and alphanumerics, then a reviewed patch-specific alias if authorized. An ambiguous name or absent version stays unknown. Team tag counts can exceed five because tags overlap. Signature summaries use fully mapped lineups. Tactical features use documented zero, one (limited), two (reliable), three (core) and null (unknown). Partial lineups retain known-value sums and means. The full total requires every rating.

The rubric covers engage, disengage, peel, crowd control, frontline durability, mobility, poke, burst, sustained damage, wave clear, side-lane pressure, physical and magic damage potential, and early/mid/late strength. Later expert profiles could distinguish dive (initiation and backline pressure), poke (ranged attrition), front-to-back (layered frontline), pick (isolating a target), split push (side-lane pressure), scaling (later strength), early aggression (earlier pressure) and wombo combo (coordinated area effects). Assigning those labels requires reviewed profiles or telemetry.
