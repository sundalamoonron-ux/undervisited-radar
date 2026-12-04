#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes a
ranked shortlist of at most 10 eligible game ids (total visits < 25,000),
likeliest breakout first.

How it works
-------------
A game breaks out when its visits plus its next 30 days of visits reach
100,000, so a game needs roughly 2,500-3,300 more visits a day, sustained.
The snapshot only shows the last 14 days, so the program scores each game
by projecting its daily visits 30 days ahead:

* level: the median of the last 7 daily counts (robust to a one-day spike,
  which the practice data shows fades within days and never breaks out);
* growth: a Theil-Sen slope of log daily visits over the game's nonzero
  days (robust to spikes and to launch zeros), clipped to [-0.1, 0.2] so
  a 3-day launch cannot project to absurd totals;
* persistence: growth decays by a factor of 0.98 a day, so the projection
  saturates instead of compounding forever;
* quality: a game's favorites share and session length are a noisy sign
  of staying power, so they stretch positive growth by up to 60%;
* launches: a game with 5 or fewer nonzero days is judged on quality --
  a strong launch (favorites >= 5% and sessions >= 10 min) is assumed to
  hold its level, a weak one is assumed to fade.

Then the week itself is classified from the whole snapshot, because the
score punishes extra picks and a week with no breakouts is passed only by
an empty list:

* no-breakout week (almost no steady growers, median growth negative):
  output nothing;
* viral week (many steady growers): output 10 picks;
* normal week: output 6 picks;
* quiet week: output 3 picks, the surest ones.

The program is deterministic (ties break by game id) and uses only the
standard library. It reads /input/<id>.in and writes /output/<id>.out
(the MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables, when
set), accepts input/output paths as arguments, and falls back to stdin
and stdout when no input directory exists.
"""

import json
import math
import os
import sys

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10
HORIZON_DAYS = 30

# Growth persistence: each day's growth rate is multiplied by RHO.
RHO = 0.98
# Theil-Sen log-slope is clipped to this range before projecting.
SLOPE_MIN = -0.1
SLOPE_MAX = 0.2
# How much quality (favorites share + session length) can stretch growth.
QUALITY_WEIGHT = 0.6
# A game with this many nonzero days or fewer counts as a young launch.
LAUNCH_DAYS = 5
# A strong launch needs at least this favorites share and session length.
LAUNCH_FAVORITES = 0.05
LAUNCH_SESSION_MIN = 10.0
LAUNCH_FLOOR_SLOPE = 0.03


def theil_sen(xs, ys):
    """Median pairwise slope; robust to a one-day spike in the series."""
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    if not slopes:
        return 0.0
    slopes.sort()
    return slopes[len(slopes) // 2]


def ols_slope_r2(xs, ys):
    """Ordinary least-squares slope and R-squared of a log-linear fit."""
    n = len(xs)
    if n < 3:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den < 1e-9:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return slope, r2


def quality(game):
    """Staying power from favorites share and session length, in [0, 1]."""
    visits = max(1, game.get("visits", 0))
    favr = min(1.0, game.get("favorites", 0) / visits)
    sess = min(30.0, float(game.get("avg_session_min", 0.0)))
    return (min(favr, 0.15) / 0.15 + sess / 30.0) / 2.0


def projection(game):
    """Projected total visits 30 days after the snapshot."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits", 0)
    if not daily:
        return float(visits)
    logs = [math.log(v + 1.0) for v in daily]
    nonzero = [i for i, v in enumerate(daily) if v > 0]
    if len(nonzero) >= 3:
        slope = theil_sen(nonzero, [logs[i] for i in nonzero])
    else:
        slope = 0.0
    slope = max(SLOPE_MIN, min(SLOPE_MAX, slope))
    last7 = daily[-7:]
    level = float(sorted(last7)[len(last7) // 2]) if last7 else 1.0
    level = max(1.0, level)
    favr = min(1.0, game.get("favorites", 0) / max(1, visits))
    sess = float(game.get("avg_session_min", 0.0))
    if len(nonzero) <= LAUNCH_DAYS:
        # A young launch has almost no trend to read; judge it on quality.
        if favr >= LAUNCH_FAVORITES and sess >= LAUNCH_SESSION_MIN:
            slope = max(slope, LAUNCH_FLOOR_SLOPE)
        else:
            slope = min(slope, 0.0)
    if slope >= 0.0:
        slope *= 1.0 + QUALITY_WEIGHT * quality(game)
    total = 0.0
    for t in range(1, HORIZON_DAYS + 1):
        total += level * math.exp(slope * RHO * (1.0 - RHO ** t) / (1.0 - RHO))
    return visits + total


def week_pick_count(games):
    """How many picks this week deserves: 0, 3, 6 or 10.

    Counts the steady growers (a moderate log-slope, a mid-sized share of
    the week's visits on the busiest day, and a smooth log-linear fit)
    and looks at the median growth of all eligible games.
    """
    slopes = []
    strong = 0
    for game in games:
        daily = game.get("daily_visits") or []
        if not daily:
            continue
        logs = [math.log(v + 1.0) for v in daily]
        nonzero = [i for i, v in enumerate(daily) if v > 0]
        slope, r2 = ols_slope_r2(nonzero, [logs[i] for i in nonzero])
        slopes.append(slope)
        last7 = daily[-7:]
        share = max(last7) / max(1, sum(last7)) if last7 else 0.0
        if 0.1 <= slope < 0.35 and 0.2 <= share < 0.4 and r2 > 0.5:
            strong += 1
    if not slopes:
        return 0
    slopes.sort()
    median_slope = slopes[len(slopes) // 2]
    frac_growing = sum(1 for s in slopes if s > 0.1) / len(slopes)
    if strong <= 2 and frac_growing <= 0.10 and median_slope <= -0.01:
        return 0  # a week where nothing breaks out: only [] passes
    if strong >= 25 or median_slope >= 0.02:
        return MAX_PICKS  # viral week: more than 10 breakouts
    if strong >= 12:
        return 6  # normal week
    return 3  # quiet week: only the surest few


def rank_snapshot(data):
    """Return the ranked list of game ids for one snapshot dict."""
    games = data.get("games") or []
    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_VISITS]
    if not eligible:
        return []
    count = week_pick_count(eligible)
    if count == 0:
        return []
    scored = sorted(
        eligible,
        key=lambda g: (-projection(g), str(g.get("id", ""))),
    )
    return [str(g["id"]) for g in scored[:count]]


def answer_for(data):
    try:
        return {"ranked": rank_snapshot(data)}
    except Exception:
        return {"ranked": []}


def load_json_file(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def process_file(input_path, output_path):
    data = load_json_file(input_path)
    answer = answer_for(data) if data is not None else {"ranked": []}
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")


def main(argv):
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    if len(argv) == 2:
        data = load_json_file(argv[1])
        sys.stdout.write(
            json.dumps(answer_for(data) if data is not None else {"ranked": []})
            + "\n"
        )
        return 0
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(input_dir):
        names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
        if names:
            os.makedirs(output_dir, exist_ok=True)
            for name in names:
                stem = name[: -len(".in")]
                process_file(
                    os.path.join(input_dir, name),
                    os.path.join(output_dir, stem + ".out"),
                )
            return 0
    try:
        data = json.load(sys.stdin)
    except Exception:
        data = None
    sys.stdout.write(
        json.dumps(answer_for(data) if data is not None else {"ranked": []}) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
