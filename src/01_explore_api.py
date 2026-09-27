"""
EXPLORATION STEP — run this first.

This script was WRITTEN but NOT RUN, because this (cloud) environment had
restricted internet access this session. Run it in a Kaggle Notebook and use
its output to verify/fix the method names and team codes used in
02_fetch_season_data.py.

Goal: discover the real class/method names in the euroleague_api package and
the 2025-26 season's team codes (for Fenerbahce, Anadolu Efes, Besiktas, and
any other team you add later). Verify, don't guess.

In Kaggle, put this in the first cell:
    !pip install euroleague-api
then paste this script's contents into the next cell.
"""

from euroleague_api.schedule import Schedule
from euroleague_api.game_stats import GameStats
from euroleague_api.boxscore_data import BoxScoreData
from euroleague_api.player_stats import PlayerStats
from euroleague_api.shot_data import ShotData

COMPETITION_CODE = "E"  # EuroLeague. EuroCup may be "U" per the docs.
SEASON = 2025  # Start year of the 2025-26 season — euroleague_api seems to label seasons this way.


def list_public_methods(obj, name):
    methods = [m for m in dir(obj) if not m.startswith("_")]
    print(f"\n--- {name} methods ---")
    for m in methods:
        print(f"  {m}")


def main():
    schedule = Schedule(COMPETITION_CODE)
    game_stats = GameStats(COMPETITION_CODE)
    boxscore = BoxScoreData(COMPETITION_CODE)
    player_stats = PlayerStats(COMPETITION_CODE)
    shot_data = ShotData(COMPETITION_CODE)

    # 1) Print the real method names for each class.
    #    These weren't clearly documented (especially for Schedule and
    #    BoxScoreData) — the calls attempted below are GUESSES, unverified.
    list_public_methods(schedule, "Schedule")
    list_public_methods(game_stats, "GameStats")
    list_public_methods(boxscore, "BoxScoreData")
    list_public_methods(player_stats, "PlayerStats")
    list_public_methods(shot_data, "ShotData")

    # 2) Try to pull the season schedule / team list.
    #    The method is probably get_game_schedule or get_season_schedule —
    #    use whichever actually shows up in the list above.
    print("\n--- Trying to fetch season data (fix the method name based on the list above) ---")
    try:
        df_schedule = schedule.get_game_schedule(SEASON)  # <- VERIFY
        print(df_schedule.head(20))
        print("\nColumn names (look for team code / team name columns):")
        print(df_schedule.columns.tolist())
    except AttributeError as e:
        print(f"Expected failure if the method name is wrong: {e}")
        print("Check the 'Schedule methods' list above and find the right one.")

    # 3) Confirmed pattern (the one call clearly verified from the README/PyPI page):
    #    ShotData.get_game_shot_data(season, game_code)
    print("\n--- Shot data for a single game (verified pattern) ---")
    try:
        df_shots = shot_data.get_game_shot_data(SEASON, 1)
        print(df_shots.head())
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
