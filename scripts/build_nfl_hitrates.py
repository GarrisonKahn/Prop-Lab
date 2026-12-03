"""
Prop Lab - NFL hit-rate builder
--------------------------------
Pulls this season's weekly NFL player stats from nflverse (free, no API key),
works out prop hit rates (last 5, last 10, season, home, away) for each player,
ranks every defense by what it allows to each position, finds each team's next
opponent, and saves everything to data/nfl_hitrates.json for the website to read.

Run locally:   python scripts/build_nfl_hitrates.py
Run on GitHub: .github/workflows/update-nfl.yml runs it on a schedule.

LINES: until real sportsbook lines are added, each player gets a placeholder
line (their last-10 median rounded to the nearest .5 above it). The JSON also
stores each player's game-by-game values, so the website can re-check the hit
rate against any line someone types in.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import nflreadpy as nfl

# ---------------------------------------------------------------- settings
OUTPUT_FILE = Path(__file__).resolve().parent.parent / "data" / "nfl_hitrates.json"

MIN_GAMES = 3            # skip players with fewer games than this
ACTIVE_WITHIN_WEEKS = 3  # only keep players who played in the last N weeks
RECENT_GAMES_SAVED = 10  # how many recent games to store for the site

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


# ---------------------------------------------------------------- helpers
def to_pandas(df) -> pd.DataFrame:
    """nflreadpy returns Polars tables; convert to pandas."""
    return df.to_pandas() if hasattr(df, "to_pandas") else pd.DataFrame(df)


def placeholder_line(values: list[float]) -> float:
    """Typical-looking line: median of the values, bumped to the next .5."""
    med = float(pd.Series(values).median())
    return math.floor(med) + 0.5


def hit_rate(values: list[float], line: float) -> dict | None:
    if not values:
        return None
    hits = sum(v > line for v in values)
    return {"hits": hits, "games": len(values), "pct": round(100 * hits / len(values), 1)}


def avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


# ---------------------------------------------------------------- main
def load_data(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats = to_pandas(nfl.load_player_stats(seasons=[season], summary_level="week"))
    sched = to_pandas(nfl.load_schedules(seasons=[season]))
    return stats, sched


def add_home_away(stats: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Tag every player-game as home, away or neutral."""
    if "team" not in stats.columns and "recent_team" in stats.columns:
        stats = stats.rename(columns={"recent_team": "team"})

    sched = sched.copy()
    neutral = sched.get("location", pd.Series("", index=sched.index)).eq("Neutral")
    home = sched.assign(team=sched["home_team"], venue="home")
    away = sched.assign(team=sched["away_team"], venue="away")
    home.loc[neutral, "venue"] = "neutral"
    away.loc[neutral, "venue"] = "neutral"
    keys = pd.concat([home, away])[["season", "week", "team", "venue", "gameday", "roof"]]

    return stats.merge(keys, on=["season", "week", "team"], how="left")


def defense_vs_position(stats: pd.DataFrame) -> dict:
    """
    For every defense: how much it allows per game to each position for each prop,
    plus a rank. Rank 1 = allows the LEAST (toughest), last = allows the MOST (easiest).
    Result looks like: {"BUF": {"WR": {"rec_yds": {"avg": 142.3, "rank": 12}, ...}, ...}, ...}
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
    for r in upcoming.sort_values("week").itertuples():
        neutral = getattr(r, "location", "") == "Neutral"
        for team, opp, venue in [(r.home_team, r.away_team, "home"), (r.away_team, r.home_team, "away")]:
            if team not in nxt:
                nxt[team] = {"week": int(r.week), "opp": opp,
                             "venue": "neutral" if neutral else venue, "date": str(r.gameday)}
    return nxt


def build(stats: pd.DataFrame, sched: pd.DataFrame, season: int) -> dict:
    stats = add_home_away(stats, sched)
    stats = stats[stats["season_type"].isin(["REG", "POST"])]
    stats = stats.sort_values(["player_id", "week"])

    latest_week = int(stats["week"].max())
    defense = defense_vs_position(stats)
    upcoming = next_games(sched, latest_week)
    name_col = "player_display_name" if "player_display_name" in stats.columns else "player_name"

    players = []
    for pid, games in stats.groupby("player_id"):
        pos = games["position"].iloc[-1]
        if len(games) < MIN_GAMES or games["week"].max() < latest_week - ACTIVE_WITHIN_WEEKS + 1:
            continue

        props = {}
        for key, (label, cols, positions, fixed_line) in PROPS.items():
            if pos not in positions or not all(c in games.columns for c in cols):
                continue
            g = games.assign(value=games[cols].fillna(0).sum(axis=1))
            all_vals = g["value"].tolist()
            if sum(all_vals) == 0:      # e.g. a TE who never ran the ball
                continue

            line = fixed_line if fixed_line is not None else placeholder_line(all_vals[-10:])
            home_vals = g.loc[g["venue"] == "home", "value"].tolist()
            away_vals = g.loc[g["venue"] == "away", "value"].tolist()

            props[key] = {
                "label": label,
                "line": line,
                "line_is_placeholder": fixed_line is None,
                "avg": {"season": avg(all_vals), "l5": avg(all_vals[-5:]),
                        "home": avg(home_vals), "away": avg(away_vals)},
                "hit_rate": {
                    "l5": hit_rate(all_vals[-5:], line),
                    "l10": hit_rate(all_vals[-10:], line),
                    "season": hit_rate(all_vals, line),
                    "home": hit_rate(home_vals, line),
                    "away": hit_rate(away_vals, line),
                },
                "games": [
                    {"week": int(r.week), "opp": r.opponent_team, "venue": r.venue,
                     "value": float(r.value)}
                    for r in g.tail(RECENT_GAMES_SAVED).itertuples()
                ],
            }

        if props:
            players.append({
                "id": pid,
                "name": games[name_col].iloc[-1],
                "team": games["team"].iloc[-1],
                "position": pos,
                "games_played": len(games),
                "headshot": games["headshot_url"].iloc[-1] if "headshot_url" in games.columns else None,
                "next": upcoming.get(games["team"].iloc[-1]),
                "props": props,
            })

    players.sort(key=lambda p: (p["team"], p["position"], p["name"]))
    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "season": season,
        "through_week": latest_week,
        "source": "nflverse (nflverse.com)",
        "num_teams": len(defense),
        "defense": defense,
        "players": players,
    }


def main() -> int:
    season = nfl.get_current_season()
    print(f"Loading NFL {season} data from nflverse...")
    stats, sched = load_data(season)
    if stats.empty:
        print("No games yet this season - nothing to write.")
        return 0

    data = build(stats, sched, season)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(data, separators=(",", ":"), default=str))
    print(f"Wrote {len(data['players'])} players through week {data['through_week']} -> {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
