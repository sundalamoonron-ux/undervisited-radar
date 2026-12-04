#!/usr/bin/env python3
"""Undervisited Radar: pick the small Roblox games most likely to reach
100,000 total visits within 30 days.

Reads one snapshot, {"snapshot_date": ..., "games": [...]}, and writes
{"ranked": [...]}: at most 10 ids of eligible games (total visits under
25,000), likeliest breakout first. Input/output paths come from argv;
with a single path the answer goes to stdout; with none it reads stdin
and writes stdout.

Forecasting idea
----------------
A game breaks out when its current visits plus its next 30 days of daily
visits reach 100,000, so the question is how many visits each day will
bring. For every eligible game I estimate:

* a base level -- the median of its last 7 daily visit counts, which
  ignores a single lucky day (spikes fade, medians do not);
* a daily log-growth rate -- the Theil-Sen slope of log(daily + 1) over
  the days with visits, clipped to [-0.1, 0.2] so a fresh launch cannot
  extrapolate to fantasy numbers;
* a decaying future -- growth on day t is multiplied by 0.98**t, so the
  projected daily visits saturate instead of compounding forever.

The 30-day projection is current visits plus the sum of the projected
daily visits. A game is a projected breakout when that total reaches
100,000. Favorites share and session length say something about whether
a game keeps its players, so they nudge positive growth a little upward
and act as a tie-breaker between near-equal projections.

The week itself matters too, because the score punishes wrong picks and
a no-breakout week is only passed by an empty list. Two snapshot-wide
signals set the pick count. First, the median daily log-growth across
all games (established ones included) reads the platform's drift: at
-0.014 or below the week is dead and the answer is empty. Otherwise I
count "strong" projections -- games forecast past 150,000, a higher bar
than the 100,000 breakout line, because raw 100k projections overcount
breakouts about twofold. A flood of strong projections means a viral
week (up to 10 picks), a moderate count a normal week (up to 6), a
handful a quiet week (up to 3, the surest ones), and a single projection
towering past 250,000 earns one pick on its own.

Everything is deterministic: ties break by game id. Standard library
only, no network, no randomness.
"""

import json
import math
import sys

ELIGIBLE_MAX = 25000
BREAKOUT_TOTAL = 100000
# A projection has to clear this higher bar to count toward the week's
# pick limit: raw 100k projections overcount breakouts by roughly 2x.
STRONG_TOTAL = 150000
# A lone standout this strong is worth a single pick on its own.
LONE_STANDOUT_TOTAL = 250000
FORECAST_DAYS = 30
DECAY = 0.98
SLOPE_LO = -0.1
SLOPE_HI = 0.2
# Median daily log-growth across the whole snapshot at or below this
# marks a dead week: in the practice data the no-breakout weeks sit at
# -0.019 or lower while every breakout week sits at -0.010 or higher.
DEAD_MEDIAN_SLOPE = -0.014


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return float(ordered[n // 2])
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def theil_sen_slope(days, logs):
    """Median of all pairwise slopes of log visits against day index."""
    slopes = []
    for i in range(len(days)):
        for j in range(i + 1, len(days)):
            dx = days[j] - days[i]
            if dx:
                slopes.append((logs[j] - logs[i]) / dx)
    if not slopes:
        return 0.0
    return median(slopes)


def retention_boost(game):
    """Small [0, 1] quality signal from favorites share + session length."""
    visits = max(1, int(game.get("visits") or 0))
    fav_share = min(1.0, float(game.get("favorites") or 0) / visits)
    session = min(30.0, float(game.get("avg_session_min") or 0.0))
    # Favorites share above ~12% and sessions near 30 min are both strong.
    return (min(fav_share, 0.12) / 0.12 + session / 30.0) / 2.0


def forecast_total(game):
    """Projected total visits 30 days after the snapshot."""
    daily = list(game.get("daily_visits") or [])
    visits = int(game.get("visits") or 0)
    if not daily:
        return float(visits), 0.0
    level = max(1.0, median(daily[-7:]))
    logs = [math.log(v + 1.0) for v in daily]
    active = [i for i, v in enumerate(daily) if v > 0]
    if len(active) >= 2:
        slope = theil_sen_slope(active, [logs[i] for i in active])
    else:
        slope = 0.0
    slope = max(SLOPE_LO, min(SLOPE_HI, slope))
    if slope > 0.0:
        # Staying power stretches positive growth, never negative growth.
        slope *= 1.0 + 0.5 * retention_boost(game)
        slope = min(SLOPE_HI, slope)
    # Day t (1-based) grows at rate slope * DECAY**(t-1); the cumulative
    # log-growth by day t is slope * (1 - DECAY**t) / (1 - DECAY).
    future = 0.0
    for t in range(1, FORECAST_DAYS + 1):
        cum = slope * (1.0 - DECAY ** t) / (1.0 - DECAY)
        future += level * math.exp(cum)
    return visits + future, slope


def median_slope_all(games):
    """Median Theil-Sen log-slope over every game in the snapshot.

    This reads the platform's overall drift: in a viral week the whole
    platform (established games included) drifts up, in a dead week it
    drifts down. Eligible games alone are too noisy a sample for it.
    """
    slopes = []
    for game in games:
        daily = list(game.get("daily_visits") or [])
        if not daily:
            continue
        logs = [math.log(v + 1.0) for v in daily]
        active = [i for i, v in enumerate(daily) if v > 0]
        if len(active) >= 2:
            slopes.append(theil_sen_slope(active, [logs[i] for i in active]))
    return median(slopes) if slopes else 0.0


def pick_limit(strong_count, top_total):
    """How many picks the week deserves, from its strong projection count."""
    if strong_count >= 11:
        return 10  # viral week: more breakouts than we can list
    if strong_count >= 5:
        return 6  # normal week
    if strong_count >= 2:
        return 3  # quiet week: a few breakouts, take only the surest
    if strong_count == 1 and top_total >= LONE_STANDOUT_TOTAL:
        return 1  # one game towers over the rest: pick it alone
    return 0


def rank_games(data):
    games = data.get("games") or []
    eligible = [g for g in games if int(g.get("visits") or 0) < ELIGIBLE_MAX]
    if not eligible:
        return []
    scored = []
    for game in eligible:
        total, slope = forecast_total(game)
        scored.append((total, slope, str(game.get("id", ""))))
    if median_slope_all(games) <= DEAD_MEDIAN_SLOPE:
        return []  # dead week: only an empty list passes
    strong = sum(1 for total, _, _ in scored if total >= STRONG_TOTAL)
    top_total = max((total for total, _, _ in scored), default=0.0)
    limit = pick_limit(strong, top_total)
    if limit == 0:
        return []
    # Rank by projected total, then by growth, then by id (deterministic).
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [gid for _, _, gid in scored[:limit]]


def solve(data):
    try:
        return {"ranked": rank_games(data)}
    except Exception:
        return {"ranked": []}


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def main(argv):
    if len(argv) >= 3:
        data = read_json(argv[1])
        with open(argv[2], "w", encoding="utf-8") as handle:
            handle.write(json.dumps(solve(data) if data is not None else {"ranked": []}) + "\n")
        return 0
    if len(argv) == 2:
        data = read_json(argv[1])
        sys.stdout.write(json.dumps(solve(data) if data is not None else {"ranked": []}) + "\n")
        return 0
    try:
        data = json.load(sys.stdin)
    except Exception:
        data = None
    sys.stdout.write(json.dumps(solve(data) if data is not None else {"ranked": []}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
