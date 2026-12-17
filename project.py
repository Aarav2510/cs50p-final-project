"""F1 Race Strategy Simulator.

Finds the fastest tyre strategy for a race. Tyre pace and degradation can be
fitted from real race data (OpenF1 API) or taken from built-in defaults.
"""

import argparse
import json
import os
import re
import sys
from itertools import product
from statistics import StatisticsError, linear_regression, median

import requests

BASE_URL = "https://api.openf1.org/v1"
CACHE_DIR = "cache"

# Fallback tyre model: pace offset vs. medium (s) and degradation (s per lap)
FALLBACK_COMPOUNDS = {
    "soft": {"offset": -0.8, "deg": 0.10},
    "medium": {"offset": 0.0, "deg": 0.05},
    "hard": {"offset": 0.6, "deg": 0.02},
}
DEFAULT_BASE = 90.0  # seconds
PIT_LOSS = 21.0  # seconds lost per pit stop
MIN_STINT = 8  # shortest allowed stint, in laps
FUEL_EFFECT = 0.03  # seconds gained per lap as fuel burns (approximate)
OUTLIER_FACTOR = 1.05  # laps slower than median * this are ignored
MIN_POINTS = 15  # minimum laps per compound needed to fit a model


def main():
    args = parse_args()
    compounds = FALLBACK_COMPOUNDS
    base = args.base
    source = "built-in defaults"

    if args.session_key or args.year:
        try:
            session_key = args.session_key or find_race_session(args.year, args.country)
            compounds, fitted_base = model_from_session(session_key, args.fuel)
            source = f"OpenF1 session {session_key}"
            if base is None:
                base = fitted_base
        except (ConnectionError, ValueError) as e:
            print(f"Warning: {e}. Using built-in defaults instead.", file=sys.stderr)

    if base is None:
        base = DEFAULT_BASE

    strategies = generate_strategies(args.laps)
    ranked = rank_strategies(strategies, base, args.pit_loss, compounds, args.top)

    print_model(compounds, base, source)
    print_ranking(ranked, args.laps)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find the fastest F1 tyre strategy for a race."
    )
    parser.add_argument("--laps", type=int, default=57, help="race distance in laps")
    parser.add_argument("--base", type=float, help="base (medium, fresh) lap time in seconds")
    parser.add_argument("--pit-loss", type=float, default=PIT_LOSS, help="seconds lost per pit stop")
    parser.add_argument("--year", type=int, help="season, e.g. 2025 (use with --country)")
    parser.add_argument("--country", help='country name, e.g. "Bahrain" (use with --year)')
    parser.add_argument("--session-key", type=int, help="OpenF1 session key (alternative to --year/--country)")
    parser.add_argument("--fuel", type=float, default=FUEL_EFFECT, help="fuel burn effect in s/lap used to correct lap times")
    parser.add_argument("--top", type=int, default=3, help="how many strategies to show")
    args = parser.parse_args()

    if (args.year is None) != (args.country is None):
        parser.error("--year and --country must be used together")
    if args.laps < 2 * MIN_STINT:
        parser.error(f"--laps must be at least {2 * MIN_STINT}")
    if args.base is not None and args.base <= 0:
        parser.error("--base must be positive")
    if args.pit_loss < 0:
        parser.error("--pit-loss cannot be negative")
    if args.top < 1:
        parser.error("--top must be at least 1")
    return args


# ---------- Simulation ----------

def lap_time(compound, tyre_age, base, compounds=FALLBACK_COMPOUNDS):
    """Lap time in seconds for a given compound and tyre age (laps done on it)."""
    c = compounds[compound]
    return base + c["offset"] + c["deg"] * tyre_age


def stint_time(compound, laps, base, compounds=FALLBACK_COMPOUNDS):
    """Total time for a stint of `laps` laps on a fresh set of tyres."""
    return sum(lap_time(compound, age, base, compounds) for age in range(laps))


def total_time(strategy, base, pit_loss=PIT_LOSS, compounds=FALLBACK_COMPOUNDS):
    """Race time for a strategy: a list of (compound, laps) stints."""
    driving = sum(stint_time(c, laps, base, compounds) for c, laps in strategy)
    return driving + pit_loss * (len(strategy) - 1)


def generate_strategies(total_laps, min_stint=MIN_STINT, compounds=FALLBACK_COMPOUNDS):
    """All valid one- and two-stop strategies.

    Each stint is at least `min_stint` laps, stints add up to `total_laps`,
    and at least two different compounds are used.
    """
    names = list(compounds)
    strategies = []

    # One stop: two stints
    for first, second in product(names, repeat=2):
        if len({first, second}) < 2:
            continue
        for l1 in range(min_stint, total_laps - min_stint + 1):
            strategies.append([(first, l1), (second, total_laps - l1)])

    # Two stops: three stints
    for combo in product(names, repeat=3):
        if len(set(combo)) < 2:
            continue
        for l1 in range(min_stint, total_laps - 2 * min_stint + 1):
            for l2 in range(min_stint, total_laps - l1 - min_stint + 1):
                l3 = total_laps - l1 - l2
                strategies.append(list(zip(combo, (l1, l2, l3))))

    return strategies


def rank_strategies(strategies, base, pit_loss=PIT_LOSS, compounds=FALLBACK_COMPOUNDS, top=3):
    """Return the `top` fastest strategies as (race_time, strategy) pairs.

    Only the best stint split is kept for each compound order, so the results
    are genuinely different strategies rather than one-lap variations.
    """
    scored = [(total_time(s, base, pit_loss, compounds), s) for s in strategies]
    scored.sort(key=lambda item: item[0])

    ranked, seen = [], set()
    for time, strategy in scored:
        order = tuple(c for c, _ in strategy)
        if order in seen:
            continue
        seen.add(order)
        ranked.append((time, strategy))
        if len(ranked) == top:
            break
    return ranked


# ---------- Fitting a tyre model from OpenF1 data ----------

def fetch(endpoint, **params):
    """GET from OpenF1 with a simple on-disk cache. Returns parsed JSON."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    name = endpoint + "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    path = os.path.join(CACHE_DIR, re.sub(r"[^A-Za-z0-9_.-]", "-", name) + ".json")

    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    try:
        response = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=15)
        if response.status_code == 404:  # OpenF1 uses 404 for "no results"
            data = []
        else:
            response.raise_for_status()
            data = response.json()
    except requests.RequestException as e:
        raise ConnectionError(f"Could not reach OpenF1 ({e})")

    with open(path, "w") as f:
        json.dump(data, f)
    return data


def find_race_session(year, country):
    """Look up the OpenF1 session key of a race (not sprint) by year and country."""
    sessions = fetch("sessions", year=year, country_name=country, session_name="Race")
    if not sessions:
        raise ValueError(f"No race found for {country} {year}")
    return sessions[0]["session_key"]


def stint_points(stint, laps, fuel_effect=FUEL_EFFECT, drop_in_lap=True):
    """(tyre_age, fuel-corrected lap time) pairs for one stint of one driver.

    `laps` must be that driver's laps. Lap 1, out-laps, laps with no time and
    (optionally) the in-lap are skipped.
    """
    start, end = stint["lap_start"], stint["lap_end"]
    age_at_start = stint.get("tyre_age_at_start") or 0
    points = []
    for lap in laps:
        n = lap.get("lap_number")
        duration = lap.get("lap_duration")
        if n is None or duration is None or not start <= n <= end:
            continue
        if n == 1 or lap.get("is_pit_out_lap"):
            continue
        if drop_in_lap and n == end:
            continue
        # Add back the time gained from burning fuel, so only tyre effects remain
        points.append((age_at_start + n - start, duration + fuel_effect * n))
    return points


def collect_points(stints, laps, fuel_effect=FUEL_EFFECT):
    """Group (age, time) points by dry compound across all drivers."""
    points = {name: [] for name in FALLBACK_COMPOUNDS}

    laps_by_driver = {}
    for lap in laps:
        laps_by_driver.setdefault(lap.get("driver_number"), []).append(lap)

    stints_by_driver = {}
    for stint in stints:
        if stint.get("lap_start") is None or stint.get("lap_end") is None:
            continue
        stints_by_driver.setdefault(stint.get("driver_number"), []).append(stint)

    for driver, driver_stints in stints_by_driver.items():
        driver_stints.sort(key=lambda s: s["lap_start"])
        for i, stint in enumerate(driver_stints):
            compound = (stint.get("compound") or "").lower()
            if compound not in points:
                continue
            is_last = i == len(driver_stints) - 1
            points[compound] += stint_points(
                stint, laps_by_driver.get(driver, []), fuel_effect, drop_in_lap=not is_last
            )
    return points


def fit_degradation(points):
    """Fit lap time against tyre age. Returns (slope, intercept).

    Slope is degradation in seconds per lap; intercept is the fresh-tyre lap time.
    Very slow laps (safety cars, traffic, in-laps) are discarded first.
    """
    if len(points) < 2:
        raise ValueError("Not enough laps to fit a model")
    typical = median(t for _, t in points)
    kept = [(a, t) for a, t in points if t <= typical * OUTLIER_FACTOR]
    if len(kept) < 2:
        raise ValueError("Not enough usable laps to fit a model")
    ages, times = zip(*kept)
    try:
        slope, intercept = linear_regression(ages, times)
    except StatisticsError:
        raise ValueError("Lap data has no spread in tyre age")
    return slope, intercept


def build_compounds(points_by_compound):
    """Turn fitted points into a (compounds dict, base lap time) pair.

    Offsets are relative to the medium compound, whose fresh-tyre lap time
    becomes the base lap time. Negative degradation is clamped to zero.
    """
    fits = {}
    for name in FALLBACK_COMPOUNDS:
        points = points_by_compound.get(name, [])
        if len(points) < MIN_POINTS:
            raise ValueError(f"Not enough {name} laps ({len(points)}) to fit a model")
        fits[name] = fit_degradation(points)

    base = fits["medium"][1]
    compounds = {
        name: {"offset": intercept - base, "deg": max(slope, 0.0)}
        for name, (slope, intercept) in fits.items()
    }
    return compounds, base


def model_from_session(session_key, fuel_effect=FUEL_EFFECT):
    """Fetch a race from OpenF1 and fit a tyre model from it."""
    stints = fetch("stints", session_key=session_key)
    laps = fetch("laps", session_key=session_key)
    return build_compounds(collect_points(stints, laps, fuel_effect))


# ---------- Output ----------

def format_time(seconds):
    """Format seconds as h:mm:ss.mmm."""
    ms = round(seconds * 1000)
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    return f"{hours}:{minutes:02d}:{rest / 1000:06.3f}"


def format_strategy(strategy):
    """Format a strategy as e.g. 'SOFT 18 -> HARD 39'."""
    return " -> ".join(f"{c.upper()} {laps}" for c, laps in strategy)


def print_model(compounds, base, source):
    print(f"\nTyre model ({source}), base lap {base:.3f}s")
    print(f"{'Compound':<10}{'Offset (s)':>12}{'Deg (s/lap)':>14}")
    for name, c in compounds.items():
        print(f"{name.title():<10}{c['offset']:>12.3f}{c['deg']:>14.3f}")


def print_ranking(ranked, laps):
    print(f"\nFastest strategies over {laps} laps\n")
    print(f"{'#':<4}{'Strategy':<36}{'Stops':<7}{'Race time':<14}{'Gap'}")
    best = ranked[0][0]
    for i, (time, strategy) in enumerate(ranked, start=1):
        print(
            f"{i:<4}{format_strategy(strategy):<36}{len(strategy) - 1:<7}"
            f"{format_time(time):<14}+{time - best:.3f}s"
        )


if __name__ == "__main__":
    main()
