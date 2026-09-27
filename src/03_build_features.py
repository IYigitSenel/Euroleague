"""
FEATURE ENGINEERING STEP — turns raw box scores into per-player-game workload
features and saves data/processed/player_games.csv.

Features (all computed using only *past* games, so they are safe to use for
prediction later):
  - minutes            : minutes played in the game (float)
  - days_rest          : days since the player's previous game
  - min_last7d/14d/28d : total minutes in the trailing N days (excluding today)
  - games_last7d/14d   : games played in the trailing N days
  - acwr               : acute (7d) / chronic (28d weekly-average) workload ratio
  - back_to_back       : 1 if days_rest <= 1
  - missed_prev_team_games : consecutive team games missed just before this one
                             (within a season; a proxy for injury/absence — confirm via news)
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_minutes(s) -> float:
    """'13:59' -> 13.98; DNP / '' / NaN -> 0.0"""
    if pd.isna(s):
        return 0.0
    s = str(s).strip()
    if ":" not in s:
        return 0.0
    m, sec = s.split(":")
    return int(m) + int(sec) / 60


def load_schedule_dates() -> pd.DataFrame:
    frames = []
    for f in RAW_DIR.glob("schedule_*.csv"):
        df = pd.read_csv(f)
        df["season"] = int(f.stem.split("_")[1])
        df["game_code"] = df["gamecode"].astype(str).str.split("_").str[-1].astype(int)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        frames.append(df[["season", "game_code", "date", "round"]])
    return pd.concat(frames, ignore_index=True)


def load_boxscores() -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in RAW_DIR.glob("boxscore_*.csv")]
    df = pd.concat(frames, ignore_index=True)
    df["Team"] = df["Team"].str.strip()
    # drop the "Team" / "Total" summary rows the endpoint appends per game
    df = df[~df["Player_ID"].isin(["Team", "Total"])].copy()
    df["minutes"] = df["Minutes"].map(parse_minutes)
    return df


def add_workload(g: pd.DataFrame) -> pd.DataFrame:
    """g = one player's games (only games where he was on the roster), sorted by date."""
    g = g.sort_values("date").copy()
    played = g[g["minutes"] > 0]
    s = played.set_index("date")["minutes"]

    def trailing(days, how):
        out = []
        for d in g["date"]:
            w = s[(s.index < d) & (s.index >= d - pd.Timedelta(days=days))]
            out.append(w.sum() if how == "sum" else len(w))
        return out

    g["min_last7d"] = trailing(7, "sum")
    g["min_last14d"] = trailing(14, "sum")
    g["min_last28d"] = trailing(28, "sum")
    g["games_last7d"] = trailing(7, "count")
    g["games_last14d"] = trailing(14, "count")

    chronic_weekly = g["min_last28d"] / 4
    g["acwr"] = np.where(chronic_weekly > 0, g["min_last7d"] / chronic_weekly, np.nan)

    prev_date = played["date"].shift(1)
    rest = (played["date"] - prev_date).dt.days
    g["days_rest"] = rest.reindex(g.index)
    g["back_to_back"] = (g["days_rest"] <= 1).astype(float).where(g["days_rest"].notna())
    return g


def add_absence_streaks(df: pd.DataFrame) -> pd.DataFrame:
    """Consecutive team games a player missed right before each game he played."""
    team_games = (
        df[["season", "Team", "game_code", "date"]]
        .drop_duplicates()
        .sort_values(["Team", "date"])
    )
    team_games["team_idx"] = team_games.groupby(["Team", "season"]).cumcount()
    df = df.merge(team_games[["season", "Team", "game_code", "team_idx"]],
                  on=["season", "Team", "game_code"])
    df = df.sort_values(["Player_ID", "Team", "season", "date"])
    played = df["minutes"] > 0
    idx = df["team_idx"].where(played)
    prev_idx = idx.groupby([df["Player_ID"], df["Team"], df["season"]]).shift(1)
    prev_idx = prev_idx.groupby([df["Player_ID"], df["Team"], df["season"]]).ffill()
    df["missed_prev_team_games"] = (df["team_idx"] - prev_idx - 1).clip(lower=0)
    return df


def main():
    box = load_boxscores()
    sched = load_schedule_dates()
    df = box.merge(sched, on=["season", "game_code"], how="left")
    df = df.dropna(subset=["date"])

    df = pd.concat(
        [add_workload(g) for _, g in df.groupby("Player_ID")], ignore_index=True
    )
    df = add_absence_streaks(df)

    out = OUT_DIR / "player_games.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} player-game rows -> {out}")
    print(df[["Player", "date", "minutes", "days_rest", "min_last7d",
              "acwr", "missed_prev_team_games"]].tail(10))


if __name__ == "__main__":
    main()
