"""
Prop Lab - NFL sportsbook prop lines
------------------------------------
Pulls real player prop lines from The Odds API (free Starter plan: 500 credits/month)
and saves data/nfl_lines.json for the website.

Needs a GitHub secret named ODDS_API_KEY (Settings > Secrets and variables > Actions).

CREDITS: listing games is free. Each game's props cost about 1 credit per market that
the books have posted. With the 6 markets below, a full Sunday slate is roughly
80-90 credits, so one scheduled pull a week plus a few manual pulls fits in 500.
The script stops early if credits run low, and never deletes old lines.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUTPUT_FILE = Path(__file__).resolve().parent.parent / "data" / "nfl_lines.json"
API = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"

DAYS_AHEAD = 4          # only games starting within this many days
KEEP_CREDITS = 15       # stop if fewer than this many credits would be left

# The Odds API market -> our prop key on the website
MARKETS = {
    "player_pass_yds": "pass_yds",
    "player_pass_tds": "pass_tds",
    "player_rush_yds": "rush_yds",
    "player_receptions": "receptions",
    "player_reception_yds": "rec_yds",
    "player_anytime_td": "anytime_td",
}

BOOK_SHORT = {"draftkings": "DK", "fanduel": "FD", "betmgm": "MGM", "williamhill_us": "CZR",
              "espnbet": "ESPN", "betrivers": "BR", "fanatics": "FAN", "bovada": "BOV",
              "betonlineag": "BOL", "mybookieag": "MYB", "ballybet": "BALLY", "hardrockbet": "HR"}


def norm_name(name: str) -> str:
    """'D.J. Moore Jr.' -> 'dj moore' (must match the website + data script)."""
    n = re.sub(r"[^a-z ]", "", str(name).lower().replace("-", " "))
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n)
    return " ".join(n.split())


def get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "PropLab lines bot"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        remaining = resp.headers.get("x-requests-remaining")
        return json.loads(resp.read().decode("utf-8")), (int(float(remaining)) if remaining else None)


def better_price(a: int | None, b: int | None) -> bool:
    """Is American odds a better payout than b? (+150 beats +120, -105 beats -115)"""
    if b is None:
        return True
    return a is not None and a > b


def summarize(books: dict) -> dict:
    """Consensus line + the best book for the Over and for the Under."""
    lines = [b["line"] for b in books.values() if b.get("line") is not None]
    # consensus = the line most books are using (ties -> the middle one)
    modes = sorted(statistics.multimode(lines)) if lines else [0.5]
    consensus = modes[len(modes) // 2]

    best_over = best_under = None
    for name, b in books.items():
        line = b.get("line", 0.5)
        if b.get("over") is not None:
            # Over: lower line is better, then better price
            if (best_over is None or line < best_over["line"]
                    or (line == best_over["line"] and better_price(b["over"], best_over["price"]))):
                best_over = {"book": name, "line": line, "price": b["over"]}
        if b.get("under") is not None:
            # Under: higher line is better, then better price
            if (best_under is None or line > best_under["line"]
                    or (line == best_under["line"] and better_price(b["under"], best_under["price"]))):
                best_under = {"book": name, "line": line, "price": b["under"]}
    return {"consensus": consensus, "best_over": best_over, "best_under": best_under}


def main() -> int:
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key:
        print("No ODDS_API_KEY secret found - add it in GitHub Settings > Secrets and variables > Actions.")
        return 0

    # keep old lines for games that haven't started yet (in case today's pull is partial)
    old = {}
    if OUTPUT_FILE.exists():
        try:
            old = json.loads(OUTPUT_FILE.read_text()).get("lines", {})
        except ValueError:
            old = {}

    now = datetime.now(timezone.utc)
    events, remaining = get(f"{API}/events?apiKey={urllib.parse.quote(key)}")   # free call
    soon = [e for e in events
            if now < datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) < now + timedelta(days=DAYS_AHEAD)]
    print(f"{len(soon)} games in the next {DAYS_AHEAD} days. Credits left: {remaining}")

    lines: dict = {}
    pulled = 0
    for e in sorted(soon, key=lambda e: e["commence_time"]):
        if remaining is not None and remaining - len(MARKETS) < KEEP_CREDITS:
            print(f"Stopping early to save credits ({remaining} left).")
            break
        url = (f"{API}/events/{e['id']}/odds?apiKey={urllib.parse.quote(key)}&regions=us"
               f"&markets={','.join(MARKETS)}&oddsFormat=american")
        try:
            data, remaining = get(url)
        except urllib.error.HTTPError as err:
            print(f"  {e['away_team']} @ {e['home_team']}: error {err.code}")
            if err.code in (401, 429):
                break
            continue
        pulled += 1
        game = f"{e['away_team']} @ {e['home_team']}"

        # collect every book's line + prices for each player
        raw: dict = {}
        for bm in data.get("bookmakers", []):
            book = BOOK_SHORT.get(bm["key"], bm.get("title", bm["key"]))
            for m in bm.get("markets", []):
                prop = MARKETS.get(m["key"])
                if not prop:
                    continue
                for o in m.get("outcomes", []):
                    player = o.get("description")
                    if not player:
                        continue
                    side = o.get("name", "").lower()
                    entry = (raw.setdefault(prop, {}).setdefault(norm_name(player), {"name": player, "books": {}})
                             ["books"].setdefault(book, {}))
                    entry["line"] = o.get("point", 0.5)
                    if side in ("over", "yes"):
                        entry["over"] = o.get("price")
                    elif side in ("under", "no"):
                        entry["under"] = o.get("price")

        for prop, players in raw.items():
            for pname, info in players.items():
                lines.setdefault(prop, {})[pname] = {
                    "name": info["name"], "game": game, "commence": e["commence_time"],
                    "books": info["books"], **summarize(info["books"]),
                }
        n = sum(len(v) for v in raw.values())
        print(f"  {game}: {n} player lines. Credits left: {remaining}")

    # carry over old lines for games that are still upcoming and weren't re-pulled
    for prop, players in old.items():
        for pname, info in players.items():
            start = datetime.fromisoformat(info["commence"].replace("Z", "+00:00"))
            if start > now and pname not in lines.get(prop, {}):
                lines.setdefault(prop, {})[pname] = info

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps({
        "updated_utc": now.strftime("%Y-%m-%d %H:%M"),
        "credits_remaining": remaining,
        "source": "The Odds API",
        "lines": lines,
    }, separators=(",", ":")))
    total = sum(len(v) for v in lines.values())
    print(f"Saved {total} player lines from {pulled} games -> {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
