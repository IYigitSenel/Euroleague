"""
LABEL STEP — builds the supervised table data/processed/model_table.csv.

Unit of observation: one player-game in which the player actually played
(minutes > 0). All features describe what was known right after that game.

Target (proxy for injury, since no official injury report exists):
  absence_3 = 1 if the player then misses >= 3 consecutive team games
              (his next appearance is >= 4 team games later), else 0.
  absence_5 = same with >= 5 games.

Why a proxy: only ~a dozen absences are hand-verified as injuries (see
data/raw/injury_log_web_researched.csv). A long absence can also be a
coach's decision, a suspension, or national-team duty, so the target is
noisy. The hand-checked log is used below to estimate how noisy.

Censoring (rows where the label is unknown are kept but labelled NaN):
  - end_of_season : fewer than 3 team games left, so the window is unobservable
  - no_return     : player never plays again this season despite >= 3 team games
                    left (season-ending injury, release, or transfer — the data
                    cannot tell these apart, so they are excluded, not guessed)
This excludes the most severe injuries; it is a known limitation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_FILE = ROOT / "data" / "processed" / "player_games.csv"
LOG_FILE = ROOT / "data" / "raw" / "injury_log_web_researched.csv"
OUT_FILE = ROOT / "data" / "processed" / "model_table.csv"

MIN_GAP = 3          # consecutive team games missed that count as an "absence"
ROTATION_MINUTES = 10  # a "rotation" game: player got at least this many minutes
REST_CAP_DAYS = 14   # rest gaps longer than this (e.g. summer) are treated alike


def build_table(df: pd.DataFrame) -> pd.DataFrame:
    key = ["Player_ID", "Team", "season"]
    df = df.sort_values(key + ["team_idx"]).copy()

    n_team_games = (df.groupby(["Team", "season"])["team_idx"].max() + 1).rename("n_team_games")
    played = df[df["minutes"] > 0].join(n_team_games, on=["Team", "season"]).copy()

    # ---- target -----------------------------------------------------------
    played["next_idx"] = played.groupby(key)["team_idx"].shift(-1)
    played["gap"] = played["next_idx"] - played["team_idx"] - 1
    remaining = played["n_team_games"] - 1 - played["team_idx"]

    played["censored_reason"] = np.select(
        [played["gap"].isna() & (remaining < MIN_GAP), played["gap"].isna()],
        ["end_of_season", "no_return"],
        default="",
    )
    labelled = played["gap"].notna()
    played["absence_3"] = np.where(labelled, (played["gap"] >= 3).astype(float), np.nan)
    played["absence_5"] = np.where(labelled, (played["gap"] >= 5).astype(float), np.nan)

    # ---- features known right after the game ------------------------------
    f = pd.DataFrame(index=played.index)
    f["minutes"] = played["minutes"]
    for w in (7, 14, 28):  # trailing windows from 03 exclude today's game; add it back
        f[f"min_{w}d"] = played[f"min_last{w}d"] + played["minutes"]
    f["games_7d"] = played["games_last7d"] + 1
    f["games_14d"] = played["games_last14d"] + 1
    f["acwr"] = f["min_7d"] / (f["min_28d"] / 4)
    f["days_rest"] = played["days_rest"].clip(upper=REST_CAP_DAYS).fillna(REST_CAP_DAYS)
    # EuroLeague never schedules back-to-backs (minimum rest in this data is 2 days),
    # so the closest meaningful "short rest" indicator is rest <= 2 days.
    f["short_rest"] = (played["days_rest"] <= 2).astype(int)
    f["season_game_no"] = played.groupby(key).cumcount() + 1
    f["season_min_cum"] = played.groupby(key)["minutes"].cumsum()
    f["missed_prev_games"] = played["missed_prev_team_games"].fillna(0).clip(upper=20)
    f["is_starter"] = played["IsStarter"].fillna(0)
    f["is_home"] = played["Home"].fillna(0)

    # injury-history proxy: absences that ended in the last 365 days (known by now)
    ev = played[played["missed_prev_team_games"] >= MIN_GAP][["Player_ID", "date"]]
    ev_dates = {pid: g["date"].to_numpy() for pid, g in ev.groupby("Player_ID")}
    prior = []
    for pid, d in zip(played["Player_ID"], played["date"]):
        dates = ev_dates.get(pid)
        if dates is None:
            prior.append(0)
            continue
        prior.append(int(((dates <= np.datetime64(d)) & (dates > np.datetime64(d - pd.Timedelta(days=365)))).sum()))
    f["abs_events_365d"] = prior

    ids = played[["Player_ID", "Player", "Team", "season", "date", "team_idx", "gap",
                  "censored_reason", "absence_3", "absence_5"]]
    out = pd.concat([ids, f], axis=1)
    out["rotation"] = (out["minutes"] >= ROTATION_MINUTES).astype(int)
    return out.sort_values(["date", "Team", "Player_ID"]).reset_index(drop=True)


def check_against_hand_log(df: pd.DataFrame, table: pd.DataFrame) -> None:
    """How many of the proxy events we hand-checked turned out to be injuries?"""
    if not LOG_FILE.exists():
        return
    log = pd.read_csv(LOG_FILE)
    log["key"] = log["player_name"].str.upper().str.strip()
    log["return_date"] = pd.to_datetime(log["return_date"], errors="coerce")
    ev = df[(df["missed_prev_team_games"] >= MIN_GAP) & (df["minutes"] > 0)].copy()
    ev["key"] = ev["Player"].str.upper().str.strip()
    m = log.merge(ev[["key", "season", "date", "missed_prev_team_games"]],
                  left_on=["key", "season", "return_date"], right_on=["key", "season", "date"],
                  how="left")
    unconfirmed = m["injury_type_public"].str.contains("UNCONFIRMED", na=False)
    print("\n--- Proxy vs. hand-checked log ---")
    print(f"log rows: {len(m)}  | matched to a proxy event: {m['date'].notna().sum()}")
    print(f"public injury report found: {(~unconfirmed).sum()}  | none found: {unconfirmed.sum()}")
    print("(these are the LONGEST absences, not a random sample — precision on short"
          " absences is likely lower)")


def main():
    df = pd.read_csv(IN_FILE, parse_dates=["date"])
    table = build_table(df)
    table.to_csv(OUT_FILE, index=False)

    lab = table[table["absence_3"].notna()]
    rot = lab[lab["rotation"] == 1]
    print(f"Saved {len(table)} player-games -> {OUT_FILE}")
    print("\nCensoring:", table["censored_reason"].replace("", "labelled").value_counts().to_dict())
    print(f"Labelled rows: {len(lab)} | absence_3 prevalence: {lab['absence_3'].mean():.3%}"
          f" ({int(lab['absence_3'].sum())} events)")
    print(f"Rotation rows (>= {ROTATION_MINUTES} min): {len(rot)} | absence_3 prevalence: "
          f"{rot['absence_3'].mean():.3%} ({int(rot['absence_3'].sum())} events)")
    print(f"absence_5 prevalence (rotation): {rot['absence_5'].mean():.3%} ({int(rot['absence_5'].sum())} events)")
    print("\nabsence_3 events by team/season (rotation rows):")
    print(rot.groupby(["Team", "season"])["absence_3"].agg(["sum", "count"]).unstack(0))
    check_against_hand_log(df, table)


if __name__ == "__main__":
    main()
