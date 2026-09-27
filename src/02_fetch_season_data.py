"""
DATA FETCHING STEP — pulls schedule, player box scores and (optionally) shot
data for the configured teams and saves CSVs under data/raw/.

Verified from 01_explore_api.py's live run:
  - Schedule.get_schedule(season) returns columns 'gamecode', 'homecode',
    'awaycode', 'played' (strings "true"/"false"), 'round', 'gameday', 'date'.
  - Team codes: Fenerbahce = "ULK", Anadolu Efes = "IST".
  - The *_single_season bulk endpoints fire hundreds of requests at once and
    hit HTTP 429 (Too Many Requests). So we go game by game, only for the
    games our teams played, with retry/backoff and a per-game cache so a
    re-run resumes instead of starting over.
"""

import time
from pathlib import Path

import pandas as pd

from euroleague_api.schedule import Schedule
from euroleague_api.boxscore_data import BoxScoreData
from euroleague_api.shot_data import ShotData

COMPETITION_CODE = "E"
SEASONS = [2021, 2022, 2023, 2024, 2025]
FETCH_SHOTS = False  # shots are big and not needed for the workload features

# Beşiktaş has no games before its return; "BES" is unverified — check the
# 2026 schedule's homecode/awaycode once it is published.
TEAM_CODES = {
    "Fenerbahce Beko": "ULK",
    "Anadolu Efes": "IST",
    "Besiktas": "BES",  # <- VERIFY
}

SLEEP = 1.0          # seconds between successful requests
MAX_RETRIES = 6
BACKOFF = 5.0        # seconds, doubled on every retry

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CACHE_DIR = RAW_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def with_retry(fn, *args):
    """Calls fn(*args); on failure (e.g. 429) waits with exponential backoff."""
    wait = BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = fn(*args)
            if df is not None and len(df) > 0:
                return df
            raise ValueError("empty response")
        except Exception as e:
            if attempt == MAX_RETRIES:
                print(f"  giving up on {args}: {e}")
                return None
            time.sleep(wait)
            wait *= 2


def played_team_games(df_schedule: pd.DataFrame, team_code: str) -> list[int]:
    mask = (df_schedule["homecode"].str.strip() == team_code) | (
        df_schedule["awaycode"].str.strip() == team_code
    )
    played = df_schedule["played"].astype(str).str.lower() == "true"
    # schedule gamecodes look like "E2025_8"; the box/shot endpoints want 8
    codes = df_schedule[mask & played]["gamecode"].astype(str).str.split("_").str[-1]
    return sorted(codes.astype(int).unique())


def fetch_games(kind: str, fn, season: int, game_codes: list[int]) -> pd.DataFrame:
    """Fetches one dataframe per game, caching each to disk. Resumable."""
    frames = []
    for gc in game_codes:
        cache_file = CACHE_DIR / f"{kind}_{season}_{gc}.csv"
        if cache_file.exists():
            frames.append(pd.read_csv(cache_file))
            continue
        df = with_retry(fn, season, gc)
        if df is None:
            continue
        df = df.copy()
        df["game_code"] = gc
        df["season"] = season
        df.to_csv(cache_file, index=False)
        frames.append(df)
        time.sleep(SLEEP)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    schedule = Schedule(COMPETITION_CODE)
    boxscore = BoxScoreData(COMPETITION_CODE)
    shots = ShotData(COMPETITION_CODE)

    for season in SEASONS:
        print(f"\n=== Season {season} ===")
        df_schedule = with_retry(schedule.get_schedule, season)
        if df_schedule is None:
            print("Could not fetch schedule, skipping season.")
            continue
        df_schedule.to_csv(RAW_DIR / f"schedule_{season}.csv", index=False)

        for team_name, team_code in TEAM_CODES.items():
            game_codes = played_team_games(df_schedule, team_code)
            if not game_codes:
                print(f"{team_name} ({team_code}): no played games in {season}.")
                continue
            print(f"{team_name} ({team_code}): {len(game_codes)} played games.")

            df_box = fetch_games(
                "box", boxscore.get_players_boxscore_stats, season, game_codes
            )
            if not df_box.empty:
                # endpoint returns both teams; keep only ours
                df_box = df_box[df_box["Team"].str.strip() == team_code]
                df_box.to_csv(RAW_DIR / f"boxscore_{team_code}_{season}.csv", index=False)

            if FETCH_SHOTS:
                df_shots = fetch_games(
                    "shots", shots.get_game_shot_data, season, game_codes
                )
                if not df_shots.empty:
                    df_shots.to_csv(RAW_DIR / f"shots_{team_code}_{season}.csv", index=False)

    print("\nDone. Check data/raw/.")


if __name__ == "__main__":
    main()
