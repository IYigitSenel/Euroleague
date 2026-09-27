# EuroLeague Injury Risk Analysis

## Goal

A published NBA study used player stats + workload + injury history to
predict next-season injury-report risk, and found: **workload and injury
history are the strongest signal, but clean "risk profiles" are hard to get.**

This project asks the same question for **EuroLeague**, starting with the
Turkish clubs (Fenerbahçe Beko, Anadolu Efes, Beşiktaş) and designed to be
easy to extend to any other EuroLeague team later. Unlike the NBA, there is
no official, public "injury report" in EuroLeague, so part of the dataset
has to be built by hand — that's the main challenge and the main value of
this project.

Beşiktaş returned to EuroLeague in the 2026-27 season after 13 seasons away,
so it will only have one season of data; Fenerbahçe and Efes can have
multiple seasons. This gets called out explicitly in the analysis rather
than glossed over.

## Why this is worth doing even if the NBA result is already known

- EuroLeague players compete in their domestic league + EuroLeague + cups +
  FIBA windows in the same season — the NBA has no equivalent "multi-competition
  load." Whether the workload signal is as strong here, stronger, or doesn't
  hold at all is genuinely unknown.
- There's no ready-made dataset; injury data is hand-labeled from news
  sources. That's a harder and more revealing data-engineering exercise than
  downloading a Kaggle dataset.
- An honest "this is hard, and here's why" result is more valuable and more
  credible on a CV than an inflated accuracy claim.

## A note on how this was built

This repo was scaffolded in a cloud environment that had restricted internet
access this session (pip / PyPI / GitHub access was blocked by an
organization policy). Because of that, the scripts here were **written but
not run or tested**. You need to run them in Kaggle Notebooks (or your own
machine) to actually verify and use them.

Some exact method names in the `euroleague_api` package (particularly on the
`Schedule` and `BoxscoreData` classes) could not be confirmed from official
docs — the GitHub source files weren't reachable from this session. So
`src/01_explore_api.py` is deliberately an "explore first" step: it prints
the real method names via `dir()` so you can verify them on Kaggle rather
than trust a guess. That's also a good general habit — introspecting an
unfamiliar library before relying on it.

## Steps

1. **`src/01_explore_api.py`** — run this in Kaggle first. It installs
   `euroleague_api`, lists the real methods on the `Schedule`, `GameStats`,
   `BoxscoreData`, and `PlayerStats` classes, and prints team codes for the
   2025-26 season (Fenerbahçe's code may historically be "ULK" from a past
   sponsor name — verify from the script's output, don't assume).
2. **`src/02_fetch_season_data.py`** — update the method names/team codes
   based on step 1's output, then run it. Pulls the season schedule, box
   scores (minutes, points, etc. — for workload), and shot data for the
   configured teams, saving CSVs to `data/raw/`.
3. **`data/raw/injury_log_template.csv`** — the template you'll fill in by
   hand. Source suggestions below.
4. Feature engineering and modeling come after the data is collected.

## Adding more teams later

`TEAM_CODES` in `src/02_fetch_season_data.py` is a plain dict — adding
another EuroLeague team (or a non-Turkish one, if you want to compare
against the wider league later) is just adding one more entry once you've
confirmed its team code from the `Schedule` output in step 1. Nothing else
in the pipeline assumes exactly three teams.

## Where to find injury data

There's no official API, so this means manual news tracking. Suggested
sources:

- Club official sites (Fenerbahçe Basketbol, Anadolu Efes, Beşiktaş
  Basketbol) — injury updates are often posted as official statements,
  including on their social accounts.
- Turkish sports outlets (Sporx, NTV Spor, Fanatik, A Spor) — search
  "[club name] sakatlık".
- [Eurohoops.net](https://www.eurohoops.net) — English-language, EuroLeague-
  focused, tracks transfer/injury news regularly.
- Cross-checking box scores across the season is an indirect signal too: if
  a player is missing from the roster for consecutive games, confirm with a
  news search and add it to the injury log.

This is manual, unglamorous work — but that's exactly where this dataset's
originality comes from.

## Folder structure

```
data/raw/          — raw, unprocessed CSVs (pulled from the API + the injury log)
data/processed/    — cleaned data with engineered features
notebooks/         — exploratory analysis / modeling notebooks (download from Kaggle and keep copies here)
src/               — reusable Python scripts
models/            — trained model files
figures/           — visualizations (shot charts, workload plots, etc.)
```
