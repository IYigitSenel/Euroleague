"""
COMBINE STEP — merges EuroLeague and domestic (BSL) appearances into one
calendar per club-season, then rebuilds features and labels on it.

Why it matters: the EuroLeague-only table (04) could not see domestic load and
labelled a player "absent" whenever he sat out EuroLeague games, even if he
played in the league that week. Here a player counts as absent only when he
misses >= 3 consecutive games of the COMBINED schedule.

Steps
  1. Map TBF players to EuroLeague Player_IDs by name (within club-season, then
     by ID across seasons). Wrong matches would create fake absences, so the
     script reports coverage and every unmatched player with real minutes.
     Confirmed fixes go into MANUAL_IDS.
  2. Build one calendar per (club, season) from both competitions.
  3. Features known right after each appearance, computed for all competitions
     and, for comparison, for EuroLeague only (suffix _el).
  4. Target (absence_3 / absence_5) and censoring as in 04, on the combined
     calendar. Output: data/processed/model_table_combined.csv
"""

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT_FILE = PROC / "model_table_combined.csv"
LOG_FILE = RAW / "injury_log_web_researched.csv"

MIN_GAP = 3
ROTATION_MINUTES = 10
REST_CAP_DAYS = 14
MATCH_THRESHOLD = 0.5   # Jaccard similarity of name tokens needed to accept a match
REVIEW_MINUTES = 60     # unmatched TBF players above this many minutes get reported

# tbf_player_id -> EuroLeague player name, for the same people whose names differ too
# much for the token heuristic (nicknames, spacing). Added after reviewing the
# "unmatched" report below; each pair is obviously the same player.
MANUAL_ALIASES = {
    609094: "OTURU, DAN",          # DANIEL AKINFAYOSHE OTURU
    358829: "CALATHES, NICK",      # NICHOLAS WILLIAM CALATHES
    472674: "SINGLETON, CHRIS",    # CHRISTOPHER SINGLETON JR
    137459: "YILDIZLI, BURAKCAN",  # Burak Can Yıldızlı
    227653: "ILYASOGLU, OMERCAN",  # Ömer Can İlyasoğlu
    623525: "DAUM, MIKE",          # MICHAEL ALAN DAUM
}

_TR = str.maketrans({"ı": "i", "İ": "I", "ß": "ss"})
_SUFFIX = {"JR", "SR", "II", "III", "IV", "V"}


def fold(s: str) -> str:
    s = (s or "").translate(_TR)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).upper().strip()


def name_tokens(name: str) -> frozenset:
    n = fold(name)
    for ch in "-,.'":
        n = n.replace(ch, " ")
    return frozenset(t for t in n.split() if t and t not in _SUFFIX)


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


# --------------------------------------------------------------------------
# 1. player mapping
# --------------------------------------------------------------------------
def map_players(el_players: pd.DataFrame, tbf_players: pd.DataFrame) -> dict:
    """Returns {tbf_player_id: EuroLeague Player_ID}."""
    by_name = {fold(n): pid for pid, n in el_players.drop_duplicates("Player_ID")
               .set_index("Player_ID")["Player"].items()}
    mapping, scores = {tid: by_name[fold(n)] for tid, n in MANUAL_ALIASES.items()}, {}
    for (team, season), tbf in tbf_players.groupby(["team", "season"]):
        el = el_players[(el_players["Team"] == team) & (el_players["season"] == season)]
        pairs = []
        for _, e in el.iterrows():
            et = name_tokens(e["Player"])
            for _, t in tbf.iterrows():
                s = jaccard(et, name_tokens(t["player_name"]))
                if s >= MATCH_THRESHOLD:
                    pairs.append((s, e["Player_ID"], t["tbf_player_id"]))
        used_el, used_tbf = set(), set()
        for s, eid, tid in sorted(pairs, key=lambda x: -x[0]):  # greedy one-to-one, best first
            if eid in used_el or tid in used_tbf or tid in mapping:
                continue
            mapping[tid] = eid
            scores[tid] = s
            used_el.add(eid)
            used_tbf.add(tid)
    # same TBF id in another season/club inherits its mapping automatically (ids are global)
    return mapping


def mapping_report(el_players, tbf_app, mapping):
    tbf_app = tbf_app.copy()
    tbf_app["el_id"] = tbf_app["tbf_player_id"].map(mapping)
    cov = tbf_app.assign(mapped=tbf_app["el_id"].notna()).groupby(["team", "season"]).apply(
        lambda g: g.loc[g["mapped"], "minutes"].sum() / g["minutes"].sum(), include_groups=False)
    print("\n--- Domestic minutes attributed to EuroLeague-mapped players ---")
    print(cov.unstack(0).round(3))
    un = (tbf_app[tbf_app["el_id"].isna()].groupby(["team", "tbf_player_id", "player_name"])["minutes"]
          .sum().reset_index().query("minutes >= @REVIEW_MINUTES").sort_values("minutes", ascending=False))
    print(f"\n--- Unmatched TBF players with >= {REVIEW_MINUTES} domestic minutes (review; "
          f"youth players are expected, EuroLeague players are not) ---")
    print(un.to_string(index=False) if len(un) else "none")
    seen = set(tbf_app["el_id"].dropna())
    el_gp = el_players.drop_duplicates("Player_ID")
    no_dom = el_gp[~el_gp["Player_ID"].isin(seen)]
    print(f"\n--- EuroLeague players with NO domestic appearance found: {len(no_dom)} of {len(el_gp)} ---")
    print(no_dom[["Player", "Team"]].drop_duplicates().to_string(index=False))


# --------------------------------------------------------------------------
# 3. features
# --------------------------------------------------------------------------
def trailing_sum(d, vals, days):
    """Sum of vals over appearances in [d - days, d), i.e. strictly before today."""
    csum = np.concatenate([[0.0], np.cumsum(vals)])
    lo = np.searchsorted(d, d - np.timedelta64(days, "D"), side="left")
    hi = np.searchsorted(d, d, side="left")
    return csum[hi] - csum[lo]


def player_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values(["date", "idx"]).copy()
    d = g["date"].to_numpy("datetime64[D]")
    m = g["minutes"].to_numpy(float)
    is_el = (g["comp"] == "EL").to_numpy()
    n = len(g)
    out = {}
    for tag, mask in (("", np.ones(n, bool)), ("_el", is_el)):
        mm, gg = np.where(mask, m, 0.0), mask.astype(float)
        for w in (7, 14, 28):  # add today's game back, as in 04
            out[f"min_{w}d{tag}"] = trailing_sum(d, mm, w) + mm
        for w in (7, 14):
            out[f"games_{w}d{tag}"] = trailing_sum(d, gg, w) + gg
        chronic = out[f"min_28d{tag}"] / 4
        # no load at all in the chronic window (possible for the _el variant): neutral ratio
        out[f"acwr{tag}"] = np.divide(out[f"min_7d{tag}"], chronic,
                                      out=np.ones_like(chronic), where=chronic > 0)
        last = np.maximum.accumulate(np.where(mask, np.arange(n), -1))
        prev = np.concatenate([[-1], last[:-1]])
        rest = np.where(prev >= 0, (d - d[np.maximum(prev, 0)]).astype(float), np.nan)
        out[f"days_rest{tag}"] = pd.Series(rest).clip(upper=REST_CAP_DAYS).fillna(REST_CAP_DAYS).to_numpy()
    out["short_rest"] = (out["days_rest"] <= 2).astype(int)
    out["back_to_back"] = (out["days_rest"] <= 1).astype(int)
    out["short_rest_el"] = (out["days_rest_el"] <= 2).astype(int)
    return pd.concat([g.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# --------------------------------------------------------------------------
# main build
# --------------------------------------------------------------------------
def build():
    pg = pd.read_csv(PROC / "player_games.csv", parse_dates=["date"])
    dm = pd.read_csv(RAW / "domestic_matches.csv", parse_dates=["date"])
    dp = pd.read_csv(RAW / "domestic_boxscores.csv", parse_dates=["date"])

    # calendars ------------------------------------------------------------
    el_cal = pg[["Team", "season", "game_code", "date"]].drop_duplicates()
    el_cal = el_cal.assign(game_key="EL" + el_cal["game_code"].astype(str), comp="EL")
    el_cal = el_cal[["Team", "season", "game_key", "date", "comp"]]
    rows = []
    for _, m in dm.iterrows():
        for code in (m["home_code"], m["away_code"]):
            if isinstance(code, str):
                rows.append({"Team": code, "season": m["season"], "game_key": f"BSL{m['match_id']}",
                             "date": m["date"], "comp": "BSL"})
    cal = pd.concat([el_cal, pd.DataFrame(rows)], ignore_index=True)
    cal = cal.sort_values(["Team", "season", "date", "comp"]).reset_index(drop=True)
    cal["idx"] = cal.groupby(["Team", "season"]).cumcount()
    n_games = cal.groupby(["Team", "season"])["idx"].max().add(1).rename("n_team_games")

    # appearances ----------------------------------------------------------
    el_app = pg[pg["minutes"] > 0].assign(game_key=lambda x: "EL" + x["game_code"].astype(str), comp="EL")
    el_app = el_app.rename(columns={"IsStarter": "is_starter", "Home": "is_home"})
    el_app = el_app[["Player_ID", "Player", "Team", "season", "game_key", "date", "minutes",
                     "is_starter", "is_home", "comp"]]

    el_players = pg[["Player_ID", "Player", "Team", "season"]].drop_duplicates()
    tbf_players = dp[["team", "season", "tbf_player_id", "player_name"]].drop_duplicates()
    mapping = map_players(el_players, tbf_players)
    mapping_report(el_players, dp, mapping)

    names = el_players.drop_duplicates("Player_ID").set_index("Player_ID")["Player"]
    home_lookup = {}
    for _, m in dm.iterrows():
        for side in ("home", "away"):
            if isinstance(m[f"{side}_code"], str):
                home_lookup[(m[f"{side}_code"], m["match_id"])] = int(side == "home")
    bsl = dp.assign(Player_ID=dp["tbf_player_id"].map(mapping)).dropna(subset=["Player_ID"])
    bsl = bsl.assign(
        Player=bsl["Player_ID"].map(names), Team=bsl["team"], game_key="BSL" + bsl["match_id"].astype(str),
        is_home=[home_lookup.get((t, mid), np.nan) for t, mid in zip(bsl["team"], bsl["match_id"])],
        comp="BSL")
    bsl = bsl[["Player_ID", "Player", "Team", "season", "game_key", "date", "minutes",
               "is_starter", "is_home", "comp"]]

    app = pd.concat([el_app, bsl], ignore_index=True)
    app = app.merge(cal[["Team", "season", "game_key", "idx"]], on=["Team", "season", "game_key"], how="left")
    assert app["idx"].notna().all(), "appearance without a calendar slot"
    app["idx"] = app["idx"].astype(int)

    # features --------------------------------------------------------------
    app = pd.concat([player_features(g) for _, g in app.groupby("Player_ID")], ignore_index=True)
    key = ["Player_ID", "Team", "season"]
    app = app.sort_values(key + ["idx"]).reset_index(drop=True)
    app["season_game_no"] = app.groupby(key).cumcount() + 1
    app["season_min_cum"] = app.groupby(key)["minutes"].cumsum()
    app["season_min_cum_el"] = (app["minutes"].where(app["comp"] == "EL", 0.0)
                                .groupby([app["Player_ID"], app["Team"], app["season"]]).cumsum())
    app["missed_prev_raw"] = app["idx"] - app.groupby(key)["idx"].shift(1) - 1
    app["missed_prev_games"] = app["missed_prev_raw"].fillna(0).clip(upper=20)
    app["is_domestic"] = (app["comp"] == "BSL").astype(int)
    app["is_starter"] = app["is_starter"].fillna(0)
    app["is_home"] = app["is_home"].fillna(0)

    ev = app[app["missed_prev_raw"] >= MIN_GAP][["Player_ID", "date"]]
    ev_dates = {pid: g["date"].to_numpy() for pid, g in ev.groupby("Player_ID")}
    prior = []
    for pid, d in zip(app["Player_ID"], app["date"]):
        dates = ev_dates.get(pid)
        prior.append(0 if dates is None else int(((dates <= np.datetime64(d)) &
                     (dates > np.datetime64(d - pd.Timedelta(days=365)))).sum()))
    app["abs_events_365d"] = prior

    # target ----------------------------------------------------------------
    app = app.join(n_games, on=["Team", "season"])
    app["next_idx"] = app.groupby(key)["idx"].shift(-1)
    app["gap"] = app["next_idx"] - app["idx"] - 1
    remaining = app["n_team_games"] - 1 - app["idx"]
    app["censored_reason"] = np.select(
        [app["gap"].isna() & (remaining < MIN_GAP), app["gap"].isna()], ["end_of_season", "no_return"], "")
    lab = app["gap"].notna()
    app["absence_3"] = np.where(lab, (app["gap"] >= 3).astype(float), np.nan)
    app["absence_5"] = np.where(lab, (app["gap"] >= 5).astype(float), np.nan)
    app["rotation"] = (app["minutes"] >= ROTATION_MINUTES).astype(int)
    return app.sort_values(["date", "Team", "Player_ID"]).reset_index(drop=True)


def check_against_hand_log(app: pd.DataFrame) -> None:
    """Do the hand-checked absences survive once domestic games count?"""
    if not LOG_FILE.exists():
        return
    log = pd.read_csv(LOG_FILE)
    log["key"] = log["player_name"].map(fold)
    log["return_date"] = pd.to_datetime(log["return_date"], errors="coerce")
    a = app.assign(key=app["Player"].map(fold))
    # A player may have returned in the league before his EuroLeague return, so look
    # for the longest absence that ended in the 28 days up to the EuroLeague return.
    longest = []
    for _, r in log.iterrows():
        w = a[(a["key"] == r["key"]) & (a["season"] == r["season"])
              & (a["date"] <= r["return_date"]) & (a["date"] >= r["return_date"] - pd.Timedelta(days=28))]
        longest.append(w["missed_prev_raw"].max() if len(w) else np.nan)
    m = log.assign(missed_prev_raw=longest)
    m["still_absence"] = m["missed_prev_raw"] >= MIN_GAP
    m["unconfirmed"] = m["injury_type_public"].str.contains("UNCONFIRMED", na=False)
    print("\n--- Hand-checked absences on the combined calendar ---")
    print(m[["player_name", "season", "games_missed", "missed_prev_raw", "still_absence", "unconfirmed"]]
          .rename(columns={"games_missed": "el_only_missed", "missed_prev_raw": "combined_missed"})
          .to_string(index=False))
    print(f"\nconfirmed-injury rows still an absence: "
          f"{int(m.loc[~m['unconfirmed'], 'still_absence'].sum())} of {int((~m['unconfirmed']).sum())}")
    print(f"unconfirmed rows still an absence:      "
          f"{int(m.loc[m['unconfirmed'], 'still_absence'].sum())} of {int(m['unconfirmed'].sum())}")


def main():
    app = build()
    app.to_csv(OUT_FILE, index=False)
    lab = app[app["absence_3"].notna()]
    rot = lab[lab["rotation"] == 1]
    print(f"\nSaved {len(app)} appearances -> {OUT_FILE}")
    print("Appearances by competition:", app["comp"].value_counts().to_dict())
    print("Censoring:", app["censored_reason"].replace("", "labelled").value_counts().to_dict())
    print(f"Labelled: {len(lab)} | absence_3: {int(lab['absence_3'].sum())} events "
          f"({lab['absence_3'].mean():.2%})")
    print(f"Rotation (>= {ROTATION_MINUTES} min): {len(rot)} rows | absence_3: {int(rot['absence_3'].sum())} events "
          f"({rot['absence_3'].mean():.2%}) | absence_5: {int(rot['absence_5'].sum())} events")
    print("back_to_back rows:", int(app["back_to_back"].sum()), "| short_rest rows:", int(app["short_rest"].sum()))
    check_against_hand_log(app)


if __name__ == "__main__":
    main()
