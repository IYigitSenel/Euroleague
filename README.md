# EuroLeague Injury Risk Analysis

Does recent workload predict a coming multi-game absence in EuroLeague players,
beyond what a player's role already tells us? Case study on Fenerbahçe Beko and
Anadolu Efes, seasons 2021-22 to 2025-26, using EuroLeague **and** domestic
(Basketbol Süper Ligi, BSL) games. Designed to extend to other clubs by adding
one entry to `TEAM_CODES` / `TEAM_KEYS`.

**Short answer: no robust signal.** Workload does not improve the overall ranking
of risky players (AUC). A small gain in top-of-ranking precision appeared in
cross-validation but did not replicate on a held-out later period. Unlike the
NBA, neither league publishes an injury report, so injuries are approximated
from box scores and checked by hand against public news.

## Results

Target: the player misses >= 3 consecutive games of his club's combined
EuroLeague + BSL schedule after a game he played (proxy for injury). Main
sample: rotation players (>= 10 min in that game), 6,547 player-games,
**170 events**. Folds are grouped by player; 95% CIs come from a paired
player-level bootstrap.

| Features (logistic regression)          | AUC (95% CI)        | AUC gain vs. role only (95% CI) |
|-----------------------------------------|---------------------|----------------------------------|
| role only (minutes, starter, home, competition, game no.) | 0.649 (0.598-0.695) | — |
| + workload, EuroLeague games only       | 0.643 (0.595-0.690) | -0.006 (-0.029, +0.018) |
| + workload, EuroLeague + BSL            | 0.641 (0.594-0.689) | -0.008 (-0.031, +0.015) |
| + history (games just missed, recent absences) | 0.642 (0.592-0.691) | -0.007 (-0.034, +0.017) |

- Adding domestic load changes nothing: all-competition vs. EuroLeague-only
  workload, AUC gain -0.002 (-0.020, +0.017). A random forest agrees (0.640 -> 0.640).
- The CI on the gain is about +/-0.025 AUC, so a workload effect larger than
  roughly 0.03 AUC is unlikely in this data; smaller ones cannot be excluded.
- **A small gain in average precision did appear in cross-validation**
  (logistic regression +0.018, CI +0.005 to +0.039; forest +0.030, CI +0.005 to
  +0.071; base rate 0.026). It was not the primary metric (AUC was; AP was
  examined afterwards because it moved), and on a temporal hold-out (train
  <= 2023, test >= 2024, 61 test events) it did not replicate: logistic 0.047 ->
  0.047, forest +0.015 (CI -0.011 to +0.075). Treat it as suggestive at best.
- Role is real signal (shuffled labels give AUC 0.50 +/- 0.03; none of 30
  shuffles reached 0.649): fewer minutes means a higher chance of vanishing
  from the lineup, which fits coach decisions more than injuries. Including all
  players raises AUC to 0.74 for that reason, with workload adding +0.005
  (-0.005, +0.016).
- Looking only at absences of >= 5 games (80 events) gives the same picture.

For the earlier EuroLeague-only version (56 events, EuroLeague schedule only),
the result was the same: role only AUC 0.653, workload +0.003 (-0.037, +0.050).
See `models/results.json` and `models/results_combined.json`; figures in `figures/`.

## Limitations (read before trusting any number)

1. **The target is a proxy.** A long absence can be a coach's decision, a
   suspension, a foreign-player quota in BSL or national-team duty. Of 15
   absences checked by hand against public news (the longest ones, not a random
   sample), 12 had a public injury report and 3 did not. Counting domestic games
   made the label cleaner: 11 of the 12 verified injuries are still absences of
   >= 3 combined games (and longer: for example Larkin 24 -> 42 games), while 2
   of the 3 unverified ones disappear because the player was playing in the
   league. Precision on shorter absences is unknown.
2. **Censoring.** Players who never return in the same season (season-ending
   injury, release, transfer) cannot be told apart and are excluded: 74 such
   cases plus 114 end-of-season rows. This removes the most severe injuries.
3. **Load is still incomplete.** Turkish Cup, Presidential Cup, national-team
   windows and preseason are not included. Even with BSL, no player appears in
   games on consecutive days (minimum rest is 2 days), so back-to-back effects
   cannot be studied here.
4. **Small sample:** two clubs, 102 players, 170 events. Beşiktaş has no data
   until it returns to EuroLeague (2026-27).
5. **Name matching.** TBF and EuroLeague use different player IDs and spellings.
   Players are matched by name tokens within club-season, plus 6 reviewed manual
   aliases; >= 99.3% of domestic minutes map to EuroLeague players. Two
   EuroLeague players (Antetokounmpo, Bango) have no domestic games.
6. **Injury log:** `data/raw/injury_log_web_researched.csv` (15 rows) was built
   by web search; some rows are flagged VERIFY / UNCONFIRMED. It is used only to
   validate the label, never for training.

## Data notes

- **Team codes.** The pipeline and processed tables use EuroLeague's official
  codes: `ULK` = Fenerbahçe Beko (kept from the former sponsor name Ülker),
  `IST` = Anadolu Efes. The hand-checked injury log is meant to be read by people,
  so it uses `FEN` / `EFS` plus a `team_name` column; no script depends on it.
- **Sizes:** 102 players, 4,043 EuroLeague and 4,107 BSL appearances over five
  seasons. The injury log is deliberately small: 15 hand-checked absences, not a
  player list.

## Pipeline

Run in order from the repo root (`pip install -r requirements.txt` first):

1. `src/01_explore_api.py` — lists the real `euroleague_api` classes/methods and
   columns (a cleaned copy of its output is in `explore_output.txt`; the raw log
   was mostly HTTP 429 errors from the bulk endpoints).
2. `src/02_fetch_season_data.py` — EuroLeague schedules and per-game box scores
   into `data/raw/`. Game by game with exponential backoff and a resumable cache,
   because the bulk `*_single_season` endpoints hit HTTP 429.
3. `src/03_build_features.py` — EuroLeague-only workload features into
   `data/processed/player_games.csv`.
4. `src/04_build_labels.py` — EuroLeague-only target, censoring and features into
   `data/processed/model_table.csv`.
5. `src/05_train_model.py` — nested feature sets, grouped CV, bootstrap CIs,
   temporal hold-out, label-shuffle check, sensitivity runs (EuroLeague-only).
6. `src/06_fetch_domestic_data.py` — BSL schedules and box scores from the public
   JSON API of the Turkish Basketball Federation site (robots.txt allows it).
7. `src/07_build_combined_table.py` — player-name mapping, one calendar per
   club-season, features for all competitions and EuroLeague-only, target on the
   combined calendar, and the check against the hand-verified log.
8. `src/08_train_combined.py` — the main analysis above.

Raw API data and processed tables are not committed (regenerable, and the
source data is not ours to redistribute).

## Folder structure

```
data/raw/          — API pulls and the hand-checked injury log (API pulls not committed)
data/processed/    — engineered features and model tables (not committed)
src/               — numbered pipeline scripts
models/            — results*.json, fitted logistic regressions
figures/           — ROC curves, coefficient plots
```
