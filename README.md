# EuroLeague Injury Risk Analysis

Does recent workload predict a coming multi-game absence in EuroLeague, beyond
what a player's role already tells us? Case study on Fenerbahçe Beko and Anadolu
Efes, seasons 2021-22 to 2025-26. Designed to extend to other clubs by adding
one entry to `TEAM_CODES`.

**Short answer: no detectable signal — but the study is underpowered, and the
reasons are documented below.** Unlike the NBA, EuroLeague publishes no injury
report, so injuries have to be approximated from box scores and checked by hand
against public news.

## Results

Target: the player misses >= 3 consecutive team games after a game he played
(proxy for injury). Main sample: rotation players (>= 10 min in the game),
3,121 player-games, **56 events**. Folds are grouped by player; 95% CIs come
from a player-level bootstrap.

| Features (logistic regression)  | AUC (95% CI)        | Gain vs. role only (95% CI) |
|---------------------------------|---------------------|------------------------------|
| role only (minutes, starter, home, game no.) | 0.653 (0.578-0.722) | — |
| + workload (7/14/28-day minutes, games, ACWR, rest) | 0.656 (0.588-0.726) | +0.003 (-0.037, +0.050) |
| + history (games just missed, recent absences) | 0.647 (0.579-0.717) | -0.006 (-0.050, +0.042) |

- Workload adds nothing detectable on top of role. A random forest does worse
  (it overfits 56 events). A temporal hold-out (train <= 2023, test >= 2024,
  23 test events) shows the same pattern: 0.68 -> 0.67 -> 0.65.
- Role itself is real signal (shuffled labels give AUC 0.50 +/- 0.04; none of
  30 shuffles reached 0.653); fewer minutes means a higher chance of vanishing
  from the lineup, which fits coach decisions more than injuries. Including all
  players pushes AUC to 0.78, while workload still adds +0.001 (-0.011, +0.011).
- **This does not show workload is irrelevant.** The CI on the gain spans about
  +/-0.04 AUC, so smaller effects cannot be excluded. It also does not
  contradict the NBA result, because the data below is missing most of the load.

Figures: `figures/roc_oof.png`, `figures/coefficients.png`. Full numbers:
`models/results.json`.

## Limitations (read before trusting any number)

1. **The target is a proxy.** A long absence can be a coach's decision, a
   suspension or national-team duty. Of 15 absences checked by hand against
   public news (the longest ones, not a random sample), 12 had a public injury
   report, 3 had none. Precision on shorter absences is unknown. Of 140 absences
   overall, 84 followed a game of < 10 minutes, so the rotation filter matters.
2. **Censoring.** Players who never return in the same season (season-ending
   injury, release, transfer) cannot be told apart and are excluded: 49 such
   cases plus 123 end-of-season rows. This removes the most severe injuries.
3. **EuroLeague games only.** Domestic league, cup and national-team games are
   not in the data, so load is understated: the minimum rest in the data is 2
   days and there are no back-to-backs. The multi-competition load that
   motivated the project is exactly what is missing. Adding domestic-league box
   scores is the most valuable next step.
4. **Small sample:** two clubs, 105 players, 56 events. Beşiktaş has no data
   until it returns to EuroLeague (2026-27).
5. **Injury log:** `data/raw/injury_log_web_researched.csv` (15 rows) was built
   by web search; some rows are flagged VERIFY / UNCONFIRMED. It is used only to
   validate the proxy, never for training.

## Pipeline

Run in order from the repo root (`pip install -r requirements.txt` first):

1. `src/01_explore_api.py` — lists the real `euroleague_api` classes/methods and
   columns (the original output is in `explore_output.txt`, UTF-16).
2. `src/02_fetch_season_data.py` — season schedules and per-game box scores for
   the configured teams into `data/raw/`. Fetches game by game with exponential
   backoff and a resumable disk cache, because the bulk `*_single_season`
   endpoints hit HTTP 429.
3. `src/03_build_features.py` — per player-game workload features from past games
   only (trailing 7/14/28-day minutes, games, ACWR, rest days, games just missed)
   into `data/processed/player_games.csv`.
4. `src/04_build_labels.py` — target, censoring, the features as known right
   after each game, and the check against the hand-checked log, into
   `data/processed/model_table.csv`.
5. `src/05_train_model.py` — nested feature sets, grouped CV, bootstrap CIs,
   temporal hold-out, label-shuffle check, sensitivity runs.

## Folder structure

```
data/raw/          — API pulls (schedules, box scores) + hand-checked injury log
data/processed/    — engineered features and the model table
src/               — numbered pipeline scripts
models/            — results.json, fitted logistic regression
figures/           — ROC curve, coefficient plot
```
