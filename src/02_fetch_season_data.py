"""
DATA FETCHING STEP — verify/fix the method names and team codes below based
on 01_explore_api.py's output, then run this.

For each configured team, this script pulls:
  - the season schedule
  - box scores for each game (minutes, points, etc. — for workload)
  - shot data (optional, for shot charts / other analysis later)
and saves them as CSVs under data/raw/.

Same note as the other script: this was written but NOT RUN, since this
cloud environment had no internet access this session. Run it in Kaggle.
"""

import time
import pandas as pd
from pathlib import Path

from euroleague_api.schedule import Schedule
from euroleague_api.boxscore_data import BoxScoreData
from euroleague_api.shot_data import ShotData

COMPETITION_CODE = "E"

# Multiple past seasons are possible for Fenerbahce and Efes; Besiktas will
# only have data for 2025 (the 2025-26 season) since it just returned to
# EuroLeague after 13 seasons away.
SEASONS = [2021, 2022, 2023, 2024, 2025]

# TODO (fill in from step 1's output):
# Check the team-code column in the Schedule dataframe and verify these.
# Fenerbahce's code may historically be "ULK" (from a past sponsor name,
# Fenerbahce Ulker) — don't assume, copy the actual code from step 1's output.
#
# This dict is meant to grow: adding another EuroLeague team later is just
# adding one more "Display Name": "CODE" entry here, once you've confirmed
# its code the same way.
TEAM_CODES = {
    "Fenerbahce Beko": "ULK",   # <- VERIFY
    "Anadolu Efes": "IST",      # <- VERIFY
    "Besiktas": "BES",          # <- VERIFY (will only have games in the 2025 season)
}

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def get_season_schedule(season: int) -> pd.DataFrame:
    """Fetches the full season schedule. Fix the method name based on step 1's output."""
    schedule = Schedule(COMPETITION_CODE)
    df = schedule.get_game_schedule(season)  # <- VERIFY
    return df


def filter_team_games(df_schedule: pd.DataFrame, team_code: str) -> pd.DataFrame:
    """
    Filters the schedule down to games involving the given team.
    Column names may differ from these guesses — check the real columns
    from step 1's output (e.g. 'hometeam'/'homecode', 'awayteam'/'awaycode').
    """
    # TODO: fix based on the real column names
    home_col = "homecode"  # <- VERIFY
    away_col = "awaycode"  # <- VERIFY
    mask = (df_schedule[home_col] == team_code) | (df_schedule[away_col] == team_code)
    return df_schedule[mask].copy()


def fetch_boxscores(season: int, game_codes: list[int]) -> pd.DataFrame:
    """Fetches box scores (including minutes played) for the given games."""
    boxscore = BoxScoreData(COMPETITION_CODE)
    all_rows = []
    for gc in game_codes:
        try:
            df = boxscore.get_game_boxscore_quarter_data(season, gc)  # <- VERIFY (guessed method name)
            df["game_code"] = gc
            df["season"] = season
            all_rows.append(df)
        except Exception as e:
            print(f"Could not fetch boxscore for game {season}-{gc}: {e}")
        time.sleep(0.5)  # small delay to be polite to the API
    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


def fetch_shots(season: int, game_codes: list[int]) -> pd.DataFrame:
    """Fetches shot data for the given games (verified pattern)."""
    shot_data = ShotData(COMPETITION_CODE)
    all_rows = []
    for gc in game_codes:
        try:
            df = shot_data.get_game_shot_data(season, gc)
            df["game_code"] = gc
            df["season"] = season
            all_rows.append(df)
        except Exception as e:
            print(f"Could not fetch shot data for game {season}-{gc}: {e}")
        time.sleep(0.5)
    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


def main():
    for season in SEASONS:
        print(f"\n=== Season {season} ===")
        df_schedule = get_season_schedule(season)
        df_schedule.to_csv(RAW_DIR / f"schedule_{season}.csv", index=False)

        for team_name, team_code in TEAM_CODES.items():
            df_team_games = filter_team_games(df_schedule, team_code)
            if df_team_games.empty:
                print(f"No games found for {team_name} ({team_code}) in {season} — "
                      f"expected for Besiktas outside of 2025.")
                continue

            game_codes = df_team_games["game_code"].tolist()  # <- verify column name
            print(f"{team_name}: found {len(game_codes)} games.")

            df_box = fetch_boxscores(season, game_codes)
            if not df_box.empty:
                df_box.to_csv(
                    RAW_DIR / f"boxscore_{team_code}_{season}.csv", index=False
                )

            df_shots = fetch_shots(season, game_codes)
            if not df_shots.empty:
                df_shots.to_csv(
                    RAW_DIR / f"shots_{team_code}_{season}.csv", index=False
                )

    print("\nDone. Check the data/raw/ folder.")


if __name__ == "__main__":
    main()
