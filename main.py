"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records (JSON: snapshot_date + games, each with
id, name, creator, visits, favorites, avg_session_min, days_since_release,
daily_visits) and writes a ranked list of at most 10 eligible game ids
(visits < 25,000) expected to pass 100,000 visits within the 30 days after
the snapshot, likeliest first.

Method (from the brief's design):
- Forecast each game's 30-day future from its recent level and its growth
  slope, then rank by projected total (current visits + projected future).
- Slope is the Theil-Sen slope of log(daily visits + 1), taken as the min of
  the 14-day and 7-day windows so a one-day spike cannot inflate it.
- A momentum damp scales the slope down when the last 3 days collapsed
  against the prior 3 days (spikes fade, launches cool).
- Staying power (favorites share + session length) boosts the slope, since
  games that keep players are the ones that keep growing.
- A dead-week detector returns an empty list when the whole platform's
  median slope is deeply negative: in such a week nothing breaks out, and
  any pick scores 0 while an empty list scores 1.
- Picks are capped by how many games clear the strong-signal bar, so a
  quiet week lists few names and a viral week lists up to 10.
"""

import json
import math
import os
import statistics

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
STRONG_BAR = 150000
MAX_PICKS = 10
DEAD_WEEK_SLOPE = -0.014
DECAY = 0.98
FORECAST_DAYS = 30


def median(values):
    """Median of a list, 0.0 when empty."""
    return statistics.median(values) if values else 0.0


def theil_sen_slope(daily):
    """Theil-Sen slope of log(daily + 1) over days with visits > 0.

    The median of all pairwise log-growth rates. Robust to a single spike
    day and to zeros, which carry no growth information.
    """
    logs = [math.log(v + 1.0) for v in daily]
    active = [i for i, v in enumerate(daily) if v > 0]
    rates = []
    for a in range(len(active)):
        for b in range(a + 1, len(active)):
            step = active[b] - active[a]
            if step:
                rates.append((logs[active[b]] - logs[active[a]]) / step)
    return median(rates)


def project_future(level, slope, days=FORECAST_DAYS, decay=DECAY):
    """Projected visits over the next `days` days at a decaying growth rate.

    Day t grows at slope * decay^t, so the cumulative log-growth by day t
    is slope * (1 - decay**t) / (1 - decay); each day's visits are the
    current level times exp of that cumulative growth.
    """
    total = 0.0
    for t in range(1, days + 1):
        cum = slope * (1.0 - decay ** t) / (1.0 - decay)
        total += level * math.exp(cum)
    return total


def retention_boost(game):
    """Staying-power boost in [0, 1] from favorites share + session length.

    The brief: a game's staying power shows, noisily, in its share of
    visits that became favorites and in its session length. Both are
    normalised against typical breakout values (8% favorites, 20 minutes)
    and averaged, so a game strong on both gets the full boost and a game
    weak on both gets none.
    """
    visits = int(game.get("visits") or 0)
    fav_share = float(game.get("favorites") or 0) / max(1, visits)
    session = float(game.get("avg_session_min") or 0.0)
    fav_part = min(1.0, fav_share / 0.08)
    sess_part = min(1.0, session / 20.0)
    return 0.5 * fav_part + 0.5 * sess_part


def median_slope_all(games):
    """Median Theil-Sen slope across every game in the snapshot.

    The platform's drift: viral weeks drift up, quiet weeks drift down,
    no-breakout weeks drift down hardest. Measured on the practice weeks,
    breakout weeks sit at -0.009 or above and no-breakout weeks at -0.019
    or below, so -0.014 separates them.
    """
    slopes = []
    for game in games:
        daily = list(game.get("daily_visits") or [])
        slopes.append(theil_sen_slope(daily))
    return median(slopes)


def pick_limit(strong_count, top_total):
    """How many games to list, from how many clear the strong-signal bar.

    No game projected to break out (top under 100k) means the snapshot
    carries no signal worth naming: list nothing rather than noise. Above
    that, list the strong games, at least one, at most ten.
    """
    if top_total < BREAKOUT_VISITS:
        return 0
    return min(MAX_PICKS, max(1, strong_count))


def rank_games(snapshot):
    """Rank the snapshot's eligible games by projected 30-day total."""
    games = snapshot.get("games") or []
    eligible = [g for g in games if int(g.get("visits") or 0) < ELIGIBLE_VISITS]
    if not eligible:
        return []
    if median_slope_all(games) <= DEAD_WEEK_SLOPE:
        return []

    scored = []
    for game in eligible:
        daily = list(game.get("daily_visits") or [])
        visits = int(game.get("visits") or 0)
        level = max(1.0, median(daily[-7:])) if daily else 1.0
        slope14 = max(-0.1, min(0.2, theil_sen_slope(daily)))
        slope7 = (
            max(-0.1, min(0.2, theil_sen_slope(daily[-7:])))
            if len(daily) >= 7
            else slope14
        )
        last3 = sum(daily[-3:]) if daily else 0
        prev3 = sum(daily[-6:-3]) if len(daily) >= 6 else 0
        growth3 = (last3 + 1) / (prev3 + 1)
        # Min of the two windows: a spike that already faded in the last
        # 7 days must not set the forecast.
        slope = max(0.0, min(slope14, slope7))
        # Momentum damp: collapse in the last 3 days halves the slope.
        slope *= 0.5 + 0.5 * min(1.0, max(0.0, growth3))
        # Staying power lifts the slope by up to half again.
        slope = min(0.2, slope * (1.0 + 0.5 * retention_boost(game)))
        total = visits + project_future(level, slope)
        scored.append((total, slope7, str(game.get("id", ""))))

    strong_count = sum(1 for total, _, _ in scored if total >= STRONG_BAR)
    top_total = max((total for total, _, _ in scored), default=0.0)
    limit = pick_limit(strong_count, top_total)
    if limit == 0:
        return []
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [game_id for _, _, game_id in scored[:limit]]


def discover_case():
    """Run the no-arg entrypoint the grader uses.

    The grader launches `python3 main.py` with no argv. It mounts one
    snapshot per case as `<id>.in` in $MAKEFUN_INPUT_DIR (default /input)
    and expects the answer as `<id>.out` in $MAKEFUN_OUTPUT_DIR (default
    /output) — the same convention as the kit's own null-entry template.
    Every mounted case is answered, even when the answer is an empty list.
    """
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, case_id + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except (OSError, ValueError):
            snapshot = {"games": []}
        ranked = rank_games(snapshot)
        try:
            os.makedirs(output_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as handle:
                json.dump({"ranked": ranked}, handle)
            os.chmod(out_path, 0o644)
        except OSError:
            continue


def main():
    discover_case()


if __name__ == "__main__":
    main()
