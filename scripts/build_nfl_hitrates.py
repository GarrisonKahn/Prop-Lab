"""
Prop Lab - NFL data builder
---------------------------
Builds data/nfl_hitrates.json for the website. Everything here is free:

  * Player game logs + schedules ... nflverse (no API key)
  * Injury report ................... ESPN's public injury feed (falls back to nflverse)
  * Game-day weather ................ Open-Meteo (no API key)

What it works out:
  * every player's full season game log for each prop (the website computes
    hit rates from it, so any line someone types in is exact)
  * defense vs. position ranks (1st = allows the least, 32nd = the most)
  * each team's next game, kickoff time and forecast
  * each player's last few games against his next opponent (last 3 seasons)
  * each team's key players and the weeks they played, so the website can
    show how a player does WITH vs. WITHOUT a teammate

Run locally:   python scripts/build_nfl_hitrates.py
Run on GitHub: .github/workflows/update-nfl.yml runs it on a schedule.

LINES: until real sportsbook lines are added, each player gets a placeholder
line (their last-10 median rounded to the next .5).
"""

from __future__ import annotations

import json
import math
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import nflreadpy as nfl

# ---------------------------------------------------------------- settings
OUTPUT_FILE = Path(__file__).resolve().parent.parent / "data" / "nfl_hitrates.json"

MIN_GAMES = 3            # skip players with fewer games than this
ACTIVE_WITHIN_WEEKS = 6  # list players who played in the last N weeks (keeps injured starters visible)
H2H_SEASONS_BACK = 3     # head-to-head looks back this many past seasons
H2H_MAX_GAMES = 5        # keep this many most-recent meetings
TEAMMATE_MIN_USAGE = 3   # teammates need this many (pass att + carries + targets) per game

# prop key: (label, stat columns added together, positions, fixed line or None)
PROPS = {
    "pass_yds":     ("Passing Yards",          ["passing_yards"],                     ["QB"],             None),
    "pass_tds":     ("Passing TDs",            ["passing_tds"],                       ["QB"],             1.5),
    "completions":  ("Completions",            ["completions"],                       ["QB"],             None),
    "pass_att":     ("Pass Attempts",          ["attempts"],                          ["QB"],             None),
    "rush_yds":     ("Rushing Yards",          ["rushing_yards"],                     ["QB", "RB"],       None),
    "rush_att":     ("Rush Attempts",          ["carries"],                           ["RB"],             None),
    "receptions":   ("Receptions",             ["receptions"],                        ["RB", "WR", "TE"], None),
    "rec_yds":      ("Receiving Yards",        ["receiving_yards"],                   ["RB", "WR", "TE"], None),
    "rush_rec_yds": ("Rush + Rec Yards",       ["rushing_yards", "receiving_yards"],  ["RB"],             None),
    "anytime_td":   ("Anytime TD (rush/rec)",  ["rushing_tds", "receiving_tds"],      ["RB", "WR", "TE"], 0.5),
}

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"

# Stadium locations by home team (for weather). Indoor / roofed stadiums are skipped.
STADIUMS = {
    "BAL": (39.278, -76.623), "BUF": (42.774, -78.787), "CAR": (35.226, -80.853),
    "CHI": (41.862, -87.617), "CIN": (39.095, -84.516), "CLE": (41.506, -81.700),
    "DEN": (39.744, -105.020), "GB": (44.501, -88.062), "JAX": (30.324, -81.637),
    "KC": (39.049, -94.484), "MIA": (25.958, -80.239), "NE": (42.091, -71.264),
    "NYG": (40.814, -74.074), "NYJ": (40.814, -74.074), "PHI": (39.901, -75.168),
    "PIT": (40.447, -80.016), "SF": (37.403, -121.970), "SEA": (47.595, -122.332),
    "TB": (27.976, -82.503), "TEN": (36.166, -86.771), "WAS": (38.908, -76.865),
}
INDOOR_TEAMS = {"ARI", "ATL", "DAL", "DET", "HOU", "IND", "LV", "LAC", "LA", "LAR", "MIN", "NO"}


# ---------------------------------------------------------------- helpers
def to_pandas(df) -> pd.DataFrame:
    """nflreadpy returns Polars tables; convert to pandas."""
    return df.to_pandas() if hasattr(df, "to_pandas") else pd.DataFrame(df)


def fetch_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (PropLab data bot)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def norm_name(name: str) -> str:
    """'D.J. Moore Jr.' -> 'dj moore' so names match across sources."""
    n = re.sub(r"[^a-z ]", "", str(name).lower().replace("-", " "))
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n)
    return " ".join(n.split())


def placeholder_line(values: list[float]) -> float:
    """Typical-looking line: median of the values, bumped to the next .5."""
    return math.floor(float(pd.Series(values).median())) + 0.5


def tidy(v: float):
    """Store 12.0 as 12 to keep the file small."""
    v = float(v)
    return int(v) if v.is_integer() else round(v, 1)


# ---------------------------------------------------------------- data pieces
def load_data(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats = to_pandas(nfl.load_player_stats(seasons=[season], summary_level="week"))
    sched = to_pandas(nfl.load_schedules(seasons=[season]))
    if "team" not in stats.columns and "recent_team" in stats.columns:
        stats = stats.rename(columns={"recent_team": "team"})
    return stats, sched


def add_home_away(stats: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Tag every player-game as home, away or neutral."""
    sched = sched.copy()
    neutral = sched.get("location", pd.Series("", index=sched.index)).eq("Neutral")
    home = sched.assign(team=sched["home_team"], venue="h")
    away = sched.assign(team=sched["away_team"], venue="a")
    home.loc[neutral, "venue"] = "n"
    away.loc[neutral, "venue"] = "n"
    keys = pd.concat([home, away])[["season", "week", "team", "venue"]]
    return stats.merge(keys, on=["season", "week", "team"], how="left")


def defense_vs_position(stats: pd.DataFrame) -> dict:
    """
    For every defense: how much it allows per game to each position for each prop,
    plus a rank. Rank 1 = allows the LEAST (toughest), last = allows the MOST (easiest).
    """
    games_per_def = stats.groupby("opponent_team")["week"].nunique()
    out: dict = {}
    for key, (label, cols, positions, _) in PROPS.items():
        if not all(c in stats.columns for c in cols):
            continue
        s = stats[stats["position"].isin(positions)]
        s = s.assign(value=s[cols].fillna(0).sum(axis=1))
        totals = (s.groupby(["opponent_team", "position"])["value"].sum()
                   .unstack(fill_value=0)
                   .reindex(games_per_def.index, fill_value=0))
        for pos in positions:
            if pos not in totals.columns:
                continue
            per_game = totals[pos] / games_per_def
            ranks = per_game.rank(method="min", ascending=True)
            for team, val in per_game.items():
                out.setdefault(team, {}).setdefault(pos, {})[key] = {
                    "avg": round(float(val), 1), "rank": int(ranks[team])}
    return out


def next_games(sched: pd.DataFrame, latest_week: int) -> dict:
    """Each team's next game that hasn't been played yet."""
    if "home_score" in sched.columns:
        upcoming = sched[sched["home_score"].isna()]
    else:
        upcoming = sched[sched["week"] > latest_week]
    nxt: dict = {}
    for r in upcoming.sort_values(["week", "gameday"]).itertuples():
        neutral = getattr(r, "location", "") == "Neutral"
        game = {"week": int(r.week), "date": str(r.gameday), "time": str(getattr(r, "gametime", "") or ""),
                "home_team": r.home_team, "neutral": bool(neutral),
                "roof": str(getattr(r, "roof", "") or "")}
        for team, opp, venue in [(r.home_team, r.away_team, "home"), (r.away_team, r.home_team, "away")]:
            if team not in nxt:
                nxt[team] = {**game, "opp": opp, "venue": "neutral" if neutral else venue}
    return nxt


def game_weather(game: dict) -> dict | None:
    """Forecast at kickoff from Open-Meteo. Returns None if not available yet."""
    home = game["home_team"]
    if game["neutral"]:
        return None
    if home in INDOOR_TEAMS or game["roof"] in ("dome", "closed"):
        return {"indoors": True}
    if home not in STADIUMS:
        return None
    lat, lon = STADIUMS[home]
    date = game["date"]
    try:
        kick_hour = int(game["time"].split(":")[0]) if game["time"] else 13
    except ValueError:
        kick_hour = 13
    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={lat}&longitude={lon}"
           "&hourly=temperature_2m,precipitation_probability,wind_speed_10m,weather_code"
           "&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=America%2FNew_York"
           f"&start_date={date}&end_date={date}")
    data = fetch_json(url)
    hourly = data["hourly"]
    i = min(kick_hour, len(hourly["time"]) - 1)
    return {
        "temp": round(hourly["temperature_2m"][i]),
        "wind": round(hourly["wind_speed_10m"][i]),
        "rain": hourly["precipitation_probability"][i],
        "code": hourly["weather_code"][i],
    }


def add_weather(upcoming: dict) -> None:
    done: dict = {}
    for team, game in upcoming.items():
        key = (game["home_team"], game["date"])
        if key not in done:
            try:
                done[key] = game_weather(game)
            except Exception as e:  # forecast too far out, site down, etc.
                print(f"  weather skipped for {key}: {e}")
                done[key] = None
        game["weather"] = done[key]


def load_injuries(season: int, current_week: int, name_to_id: dict) -> tuple[dict, str]:
    """
    Current injury statuses keyed by player_id.
    Tries ESPN first (updates daily); if that fails, uses nflverse's official reports.
    """
    out: dict = {}
    try:
        data = fetch_json(ESPN_INJURIES_URL)
        for team_block in data.get("injuries", []):
            for item in team_block.get("injuries", []):
                ath = item.get("athlete") or {}
                status = item.get("status") or (item.get("type") or {}).get("description")
                pid = name_to_id.get(norm_name(ath.get("displayName", "")))
                if pid and status:
                    details = item.get("details") or {}
                    out[pid] = {"status": status,
                                "detail": details.get("type") or item.get("shortComment", "")[:80]}
        if out:
            return out, "ESPN"
    except Exception as e:
        print(f"  ESPN injuries unavailable ({e}); trying nflverse")

    try:
        inj = to_pandas(nfl.load_injuries(seasons=[season]))
        inj = inj[inj["week"] >= current_week]
        for r in inj.itertuples():
            status = getattr(r, "report_status", None)
            if isinstance(status, str) and status:
                out[r.gsis_id] = {"status": status,
                                  "detail": getattr(r, "report_primary_injury", "") or ""}
        return out, "NFL injury report (nflverse)"
    except Exception as e:
        print(f"  nflverse injuries unavailable ({e})")
        return {}, ""


def load_past_stats(season: int) -> pd.DataFrame:
    """Previous seasons' weekly stats, used only for head-to-head history."""
    try:
        seasons = list(range(season - H2H_SEASONS_BACK, season))
        past = to_pandas(nfl.load_player_stats(seasons=seasons, summary_level="week"))
        if "team" not in past.columns and "recent_team" in past.columns:
            past = past.rename(columns={"recent_team": "team"})
        return past[past["season_type"].isin(["REG", "POST"])]
    except Exception as e:
        print(f"  past seasons unavailable ({e}); skipping head-to-head")
        return pd.DataFrame()


def head_to_head(pid: str, opp: str, current: pd.DataFrame, past: pd.DataFrame, prop_keys: list) -> list:
    """This player's most recent games against `opp` (this season + past seasons)."""
    frames = [current[current["opponent_team"] == opp]]
    if not past.empty:
        frames.insert(0, past[(past["player_id"] == pid) & (past["opponent_team"] == opp)])
    games = pd.concat(frames).sort_values(["season", "week"]).tail(H2H_MAX_GAMES)
    out = []
    for _, r in games.iterrows():
        vals = {}
        for key in prop_keys:
            cols = PROPS[key][1]
            if all(c in r.index for c in cols):
                vals[key] = tidy(sum(0 if pd.isna(r[c]) else r[c] for c in cols))
        out.append({"s": int(r["season"]), "w": int(r["week"]), "t": r["team"], "v": vals})
    return out


def build_teams(stats: pd.DataFrame, injuries: dict, name_col: str) -> dict:
    """
    For every team: its key skill players and which weeks they played.
    The website uses this for WITH vs. WITHOUT teammate splits.
    Includes players who are hurt now (so you can see life without them).
    """
    s = stats.copy()
    for c in ("attempts", "carries", "targets"):
        if c not in s.columns:
            s[c] = 0
    s["touches"] = s[["attempts", "carries", "targets"]].fillna(0).sum(axis=1)

    teams: dict = {}
    for (team, pid), g in s[s["position"].isin(["QB", "RB", "WR", "TE"])].groupby(["team", "player_id"]):
        hurt = pid in injuries
        if len(g) < 2 or (g["touches"].mean() < TEAMMATE_MIN_USAGE and not hurt):
            continue   # skip bench players, but always keep injured ones
        entry = {"n": g[name_col].iloc[-1], "p": g["position"].iloc[-1],
                 "w": sorted(int(w) for w in g["week"].unique()),
                 "u": round(float(g["touches"].mean()), 1)}
        if pid in injuries:
            entry["inj"] = injuries[pid]
        teams.setdefault(team, {})[pid] = entry
    return teams


# ---------------------------------------------------------------- main build
def build(stats: pd.DataFrame, sched: pd.DataFrame, season: int, fetch_extras: bool = True,
          past: pd.DataFrame | None = None) -> dict:
    past = past if past is not None else pd.DataFrame()
    stats = add_home_away(stats, sched)
    stats = stats[stats["season_type"].isin(["REG", "POST"])]
    stats = stats.sort_values(["player_id", "week"])

    latest_week = int(stats["week"].max())
    name_col = "player_display_name" if "player_display_name" in stats.columns else "player_name"

    defense = defense_vs_position(stats)
    upcoming = next_games(sched, latest_week)

    # most recent team for each player, and a name -> id lookup for matching injury names
    last_rows = stats.groupby("player_id").tail(1)
    name_to_id = {norm_name(n): pid for n, pid in zip(last_rows[name_col], last_rows["player_id"])}

    injuries, injury_source = ({}, "")
    if fetch_extras:
        print("Fetching injuries...")
        injuries, injury_source = load_injuries(season, latest_week + 1, name_to_id)
        print(f"  {len(injuries)} injured players ({injury_source or 'none'})")
        print("Fetching weather...")
        add_weather(upcoming)

    teams = build_teams(stats, injuries, name_col)

    players = []
    for pid, games in stats.groupby("player_id"):
        pos = games["position"].iloc[-1]
        if len(games) < MIN_GAMES or games["week"].max() < latest_week - ACTIVE_WITHIN_WEEKS + 1:
            continue

        props = {}
        for key, (label, cols, positions, fixed_line) in PROPS.items():
            if pos not in positions or not all(c in games.columns for c in cols):
                continue
            values = games[cols].fillna(0).sum(axis=1).tolist()
            if sum(values) == 0:      # e.g. a TE who never ran the ball
                continue
            line = fixed_line if fixed_line is not None else placeholder_line(values[-10:])
            props[key] = {"label": label, "line": line, "ph": fixed_line is None,
                          "values": [tidy(v) for v in values]}

        if props:
            team = games["team"].iloc[-1]
            nxt = upcoming.get(team)
            h2h = head_to_head(pid, nxt["opp"], games, past, list(props)) if nxt else []
            players.append({
                "id": pid,
                "name": games[name_col].iloc[-1],
                "team": team,
                "position": pos,
                "headshot": games["headshot_url"].iloc[-1] if "headshot_url" in games.columns else None,
                "injury": injuries.get(pid),
                "next": upcoming.get(team),
                # one entry per game: week, opponent, h/a/n (home, away, neutral)
                "log": [{"w": int(r.week), "o": r.opponent_team, "v": r.venue if isinstance(r.venue, str) else "n"}
                        for r in games.itertuples()],
                "props": props,
                "h2h": h2h,   # recent games vs. next opponent: season, week, his team then, stat values
            })

    players.sort(key=lambda p: (p["team"], p["position"], p["name"]))
    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "season": season,
        "through_week": latest_week,
        "source": "nflverse (nflverse.com)",
        "injury_source": injury_source,
        "num_teams": len(defense),
        "defense": defense,
        "teams": teams,
        "players": players,
    }


def main() -> int:
    season = nfl.get_current_season()
    print(f"Loading NFL {season} data from nflverse...")
    stats, sched = load_data(season)
    if stats.empty:
        print("No games yet this season - nothing to write.")
        return 0

    print("Loading past seasons for head-to-head...")
    past = load_past_stats(season)
    data = build(stats, sched, season, past=past)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(data, separators=(",", ":"), default=str))
    print(f"Wrote {len(data['players'])} players through week {data['through_week']} -> {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
