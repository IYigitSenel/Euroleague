"""
EXPLORATION STEP — run this first.

Goal: discover the real class/method names in the euroleague_api package,
the 2025-26 season's team codes, and the exact dataframe columns returned
by the season-level bulk endpoints (schedule, shot data, box score stats).

Confirmed so far (from a live run):
  - Schedule's real method is get_schedule(season), not get_game_schedule.
  - BoxScoreData's real class name is BoxScoreData (capital S), not
    BoxscoreData.
  - ShotData.get_game_shot_data(season, game_code) works and confirms
    team code "IST" = Anadolu Efes.
  - Both ShotData and BoxScoreData expose "_single_season" bulk methods
    that pull a whole season in one call — much better than looping over
    every game_code one by one.
"""

from euroleague_api.schedule import Schedule
from euroleague_api.game_stats import GameStats
from euroleague_api.boxscore_data import BoxScoreData
from euroleague_api.player_stats import PlayerStats
from euroleague_api.shot_data import ShotData

COMPETITION_CODE = "E"  # EuroLeague. EuroCup may be "U" per the docs.
SEASON = 2025  # Start year of the 2025-26 season.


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

    # 1) Print the real method names for each class (already mostly confirmed).
    list_public_methods(schedule, "Schedule")
    list_public_methods(game_stats, "GameStats")
    list_public_methods(boxscore, "BoxScoreData")
    list_public_methods(player_stats, "PlayerStats")
    list_public_methods(shot_data, "ShotData")

    # 2) Season schedule — confirmed method name is get_schedule.
    print("\n--- Season schedule ---")
    try:
        df_schedule = schedule.get_schedule(SEASON)
        print("Columns:", df_schedule.columns.tolist())
        print(df_schedule.head(10))
        team_cols = [c for c in df_schedule.columns if "team" in c.lower()]
        print("\nTeam-related columns:", team_cols)
        if team_cols:
            print(df_schedule[team_cols].drop_duplicates().head(40))
    except Exception as e:
        print(f"Error fetching schedule: {e}")

    # 3) Full-season shot data (bulk endpoint, no need to loop per game).
    print("\n--- Full season shot data (single_season) ---")
    try:
        df_shots_season = shot_data.get_game_shot_data_single_season(SEASON)
        print("Columns:", df_shots_season.columns.tolist())
        print(df_shots_season.head(5))
        print("\nUnique TEAM values seen this season:", df_shots_season["TEAM"].unique())
    except Exception as e:
        print(f"Error fetching full-season shot data: {e}")

    # 4) Full-season player boxscore stats (bulk endpoint — includes minutes played,
    #    which is what we need for workload).
    print("\n--- Full season player boxscore stats (single_season) ---")
    try:
        df_box_season = boxscore.get_players_boxscore_stats_single_season(SEASON)
        print("Columns:", df_box_season.columns.tolist())
        print(df_box_season.head(5))
    except Exception as e:
        print(f"Error fetching full-season boxscore stats: {e}")


if __name__ == "__main__":
    main()