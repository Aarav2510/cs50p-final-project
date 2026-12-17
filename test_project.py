import pytest

from project import (
    FALLBACK_COMPOUNDS,
    build_compounds,
    fit_degradation,
    format_strategy,
    format_time,
    generate_strategies,
    lap_time,
    rank_strategies,
    stint_points,
    stint_time,
    total_time,
)


def test_lap_time():
    assert lap_time("medium", 0, 90) == pytest.approx(90)
    assert lap_time("soft", 5, 90) == pytest.approx(89.7)  # 90 - 0.8 + 5 * 0.10
    assert lap_time("hard", 10, 90) == pytest.approx(90.8)  # 90 + 0.6 + 10 * 0.02


def test_stint_time():
    # medium ages 0, 1, 2 -> 90 + 90.05 + 90.10
    assert stint_time("medium", 3, 90) == pytest.approx(270.15)
    assert stint_time("soft", 0, 90) == 0


def test_total_time():
    strategy = [("soft", 2), ("hard", 3)]
    # soft: 89.2 + 89.3, hard: 90.6 + 90.62 + 90.64, plus one 20s stop
    assert total_time(strategy, 90, pit_loss=20) == pytest.approx(470.36)
    # a single stint has no pit stop
    assert total_time([("medium", 3)], 90, pit_loss=20) == pytest.approx(270.15)


def test_generate_strategies():
    # 20 laps, min stint 8: only one-stops are possible (5 splits x 6 compound pairs)
    assert len(generate_strategies(20, min_stint=8)) == 30
    # 24 laps: 9 splits x 6 pairs + one (8, 8, 8) split x 24 triples
    strategies = generate_strategies(24, min_stint=8)
    assert len(strategies) == 78

    for strategy in strategies:
        assert sum(laps for _, laps in strategy) == 24
        assert all(laps >= 8 for _, laps in strategy)
        assert len({c for c, _ in strategy}) >= 2


def test_rank_strategies():
    slower = [("hard", 3), ("soft", 2)]  # 470.36
    faster = [("soft", 3), ("hard", 2)]  # 469.12
    same_order_worse = [("soft", 2), ("hard", 3)]  # same compounds as `faster`, 470.36
    ranked = rank_strategies([slower, same_order_worse, faster], 90, pit_loss=20, top=3)
    assert ranked[0][1] == faster
    assert ranked[0][0] == pytest.approx(469.12)
    assert ranked[1][1] == slower
    # the worse split of soft -> hard is dropped
    assert len(ranked) == 2
    assert len(rank_strategies([slower, faster], 90, top=1)) == 1


def test_stint_points():
    stint = {"lap_start": 2, "lap_end": 5, "tyre_age_at_start": 1, "compound": "SOFT"}
    laps = [
        {"lap_number": 1, "lap_duration": 99.0},
        {"lap_number": 2, "lap_duration": 95.0, "is_pit_out_lap": True},
        {"lap_number": 3, "lap_duration": 90.0},
        {"lap_number": 4, "lap_duration": 90.1},
        {"lap_number": 5, "lap_duration": 95.0},  # in-lap
        {"lap_number": 6, "lap_duration": 90.0},  # outside the stint
    ]
    assert stint_points(stint, laps, fuel_effect=0) == [(2, 90.0), (3, 90.1)]
    # keep the in-lap if this is the final stint
    assert len(stint_points(stint, laps, fuel_effect=0, drop_in_lap=False)) == 3

    corrected = stint_points(stint, laps, fuel_effect=0.03)
    assert corrected[0] == pytest.approx((2, 90.09))
    assert corrected[1] == pytest.approx((3, 90.22))

    # laps with no recorded time are ignored
    assert stint_points(stint, [{"lap_number": 3, "lap_duration": None}]) == []


def test_fit_degradation():
    points = [(0, 90.0), (1, 90.1), (2, 90.2), (3, 90.3)]
    slope, intercept = fit_degradation(points)
    assert slope == pytest.approx(0.1)
    assert intercept == pytest.approx(90.0)

    # a safety-car lap is discarded and does not change the fit
    slope, intercept = fit_degradation(points + [(4, 120.0)])
    assert slope == pytest.approx(0.1)
    assert intercept == pytest.approx(90.0)

    with pytest.raises(ValueError):
        fit_degradation([(0, 90.0)])
    with pytest.raises(ValueError):
        fit_degradation([(2, 90.0), (2, 90.1), (2, 90.2)])


def test_build_compounds():
    points = {
        "soft": [(a, 89.2 + 0.10 * a) for a in range(20)],
        "medium": [(a, 90.0 + 0.05 * a) for a in range(20)],
        "hard": [(a, 90.6 + 0.02 * a) for a in range(20)],
    }
    compounds, base = build_compounds(points)
    assert base == pytest.approx(90.0)
    assert compounds["medium"]["offset"] == pytest.approx(0)
    assert compounds["soft"]["offset"] == pytest.approx(-0.8)
    assert compounds["hard"]["deg"] == pytest.approx(0.02)

    # negative slopes are clamped to zero
    points["hard"] = [(a, 90.6 - 0.01 * a) for a in range(20)]
    compounds, _ = build_compounds(points)
    assert compounds["hard"]["deg"] == 0

    # a missing compound means the model can't be built
    del points["hard"]
    with pytest.raises(ValueError):
        build_compounds(points)


def test_format_time():
    assert format_time(5025.678) == "1:23:45.678"
    assert format_time(59.9996) == "0:01:00.000"


def test_format_strategy():
    assert format_strategy([("soft", 18), ("hard", 39)]) == "SOFT 18 -> HARD 39"
    assert set(FALLBACK_COMPOUNDS) == {"soft", "medium", "hard"}
