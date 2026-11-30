"""
DOMESTIC DATA STEP — pulls Basketbol Süper Ligi (BSL) box scores for the
configured clubs from the Turkish Basketball Federation (TBF) site's public
JSON API, so workload can include domestic games, not just EuroLeague.

Endpoints (found by watching the site's own network calls; robots.txt allows all):
  League/get-league-weeks          season -> list of weeks (incl. playoff rounds)
  Match/get-all-matches-for-filter one week of matches (dates, teams, scores)
  Match/mac-istatistik             full box score of one match

Saves under data/raw/ (ignored by git — it is regenerable and not ours to redistribute):
  domestic_matches.csv      every BSL match of the configured clubs
  domestic_boxscores.csv    one row per player appearance (minutes > 0 only)

Not covered yet: Turkish Cup, Presidential Cup, national-team windows.
"""

import time
import unicodedata
from datetime import date
from pathlib import Path

import pandas as pd
import requests

BASE = "https://www.tbf.org.tr/api"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (EuroLeague injury-risk research project; github.com/IYigitSenel)",
    "Accept": "application/json",
}

# season (start year, same convention as the EuroLeague data) -> (ActivityId, seasonId)
SEASONS = {
    2021: (14919, 164),
    2022: (16354, 166),
    2023: (17820, 168),
    2024: (19284, 170),
    2025: (20728, 172),
}
# substring of the ASCII-folded TBF team name -> EuroLeague team code used elsewhere
TEAM_KEYS = {"FENERBAHCE": "ULK", "ANADOLU EFES": "IST"}

SLEEP = 0.4
MAX_RETRIES = 6
BACKOFF = 2.0

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CACHE_DIR = RAW_DIR / "cache_domestic"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_TR = str.maketrans({"ı": "i", "İ": "I", "ß": "ss"})


def fold(s: str) -> str:
    """ASCII-fold and upper-case, e.g. 'Fenerbahçe' -> 'FENERBAHCE'."""
    s = (s or "").translate(_TR)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).upper().strip()


def get_json(path: str, params: dict):
    wait = BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(f"{BASE}/{path}", params=params, headers=HEADERS, timeout=60)
            r.raise_for_status()
            j = r.json()
            if not j.get("isSuccess", True):
                raise ValueError(j.get("message"))
            return j["data"]
        except Exception as e:
            if attempt == MAX_RETRIES:
                print(f"  giving up on {path} {params}: {e}")
                return None
            time.sleep(wait)
            wait *= 2


def team_code(name: str):
    n = fold(name)
    for key, code in TEAM_KEYS.items():
        if key in n:
            return code
    return None


def fetch_season_matches(season: int) -> pd.DataFrame:
    activity, season_id = SEASONS[season]
    weeks = get_json("League/get-league-weeks", {"leagueId": activity, "seasonId": season_id}) or []
    rows = []
    for w in weeks:
        data = get_json("Match/get-all-matches-for-filter", {
            "ActivityId": activity, "Page": 1, "PageSize": -1,
            "WeekFilter": w["sezon_Hafta"], "HalfValue": w["devre_Deger"] or "",
        }) or []
        for m in data:
            rows.append({
                "season": season, "match_id": m["matchId"], "date": m["matchDateOnly"],
                "week": w["display_Text"], "home": m["homeTeam"]["name"], "away": m["awayTeam"]["name"],
                "home_code": team_code(m["homeTeam"]["name"]), "away_code": team_code(m["awayTeam"]["name"]),
                "home_score": m["homeTeam"]["score"], "away_score": m["awayTeam"]["score"],
            })
        time.sleep(SLEEP)
    df = pd.DataFrame(rows).drop_duplicates("match_id")
    ours = df["home_code"].notna() | df["away_code"].notna()
    scored = df["home_score"].astype(str).str.isdigit() & df["away_score"].astype(str).str.isdigit()
    df = df[ours & scored & (pd.to_datetime(df["date"]) <= pd.Timestamp(date.today()))]
    return df.sort_values("date").reset_index(drop=True)


def parse_minutes(s) -> float:
    """'7:09' -> 7.15, '21:34' -> 21.57, '00:26:02' -> 26.03; anything else -> 0."""
    parts = str(s or "").strip().split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return 0.0
    if len(nums) == 2:
        return nums[0] + nums[1] / 60
    if len(nums) == 3:
        return nums[0] * 60 + nums[1] + nums[2] / 60
    return 0.0


def fetch_match_players(match) -> pd.DataFrame:
    cache = CACHE_DIR / f"box_{match['match_id']}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    data = get_json("Match/mac-istatistik", {"matchId": int(match["match_id"])})
    if data is None:
        return pd.DataFrame()
    rows = []
    for side, code in (("home", match["home_code"]), ("away", match["away_code"])):
        if not isinstance(code, str):
            continue
        for p in data[f"{side}TopFive"] + data[f"{side}BenchPlayers"]:
            minutes = parse_minutes(p["minutesPlayed"])
            if minutes <= 0:
                continue
            try:
                plus_minus = float(p["plusMinus"])
            except (TypeError, ValueError):
                plus_minus = float("nan")
            rows.append({
                "season": match["season"], "match_id": match["match_id"], "date": match["date"],
                "team": code, "tbf_player_id": p["playerId"], "player_name": p["playerName"],
                "minutes": minutes, "is_starter": int(bool(p["isStarter"])),
                "points": p["points"], "plus_minus": plus_minus,
            })
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    time.sleep(SLEEP)
    return df


def main():
    all_matches, all_players = [], []
    for season in SEASONS:
        print(f"\n=== BSL {season}-{season + 1} ===")
        matches = fetch_season_matches(season)
        all_matches.append(matches)
        for code in TEAM_KEYS.values():
            n = ((matches["home_code"] == code) | (matches["away_code"] == code)).sum()
            print(f"  {code}: {n} played matches")
        for i, m in matches.iterrows():
            df = fetch_match_players(m)
            if not df.empty:
                all_players.append(df)
            if (i + 1) % 25 == 0:
                print(f"  ... {i + 1}/{len(matches)} box scores")

    matches = pd.concat(all_matches, ignore_index=True)
    players = pd.concat(all_players, ignore_index=True)
    matches.to_csv(RAW_DIR / "domestic_matches.csv", index=False)
    players.to_csv(RAW_DIR / "domestic_boxscores.csv", index=False)

    # completeness check: five players x 40 minutes = 200 minutes per team-game
    tot = players.groupby(["season", "team", "match_id"])["minutes"].sum()
    off = tot[(tot < 190) | (tot > 215)]
    print(f"\nSaved {len(matches)} matches, {len(players)} player appearances.")
    print(f"Team-games with total minutes outside 190-215 (overtime/missing data): {len(off)} of {len(tot)}")


if __name__ == "__main__":
    main()
