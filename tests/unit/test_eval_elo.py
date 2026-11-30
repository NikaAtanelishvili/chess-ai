"""Elo from match scores, and its 95% confidence interval."""

import math

import pytest

from chessnet.eval.elo import (
    MatchStats,
    elo_from_score,
    format_elo,
    format_elo_estimate,
    format_elo_interval,
    score_interval,
)


def test_elo_from_score() -> None:
    assert elo_from_score(0.5) == 0.0
    assert elo_from_score(0.75) == pytest.approx(190.85, abs=0.01)
    assert elo_from_score(0.25) == pytest.approx(-190.85, abs=0.01)
    assert elo_from_score(0.99) == pytest.approx(798.25, abs=0.01)
    assert elo_from_score(1.0) == math.inf
    assert elo_from_score(0.0) == -math.inf
    scores = [elo_from_score(s / 100) for s in range(1, 100)]
    assert scores == sorted(scores)
    with pytest.raises(ValueError, match="between 0 and 1"):
        elo_from_score(1.5)


def test_score_interval_contains_the_score_and_narrows_with_games() -> None:
    low, high = score_interval(60, 20, 20)
    assert low < 0.7 < high
    wide = score_interval(6, 2, 2)
    assert wide[1] - wide[0] > high - low
    assert score_interval(20, 20, 60) == pytest.approx((1 - high, 1 - low))  # symmetric


def test_a_clean_sweep_still_has_a_finite_lower_bound() -> None:
    low, high = score_interval(100, 0, 0)
    assert high == 1.0
    assert 0.95 < low < 0.97  # Wilson: n / (n + z**2) for a perfect score
    assert score_interval(0, 0, 100)[1] < 0.05
    assert score_interval(0, 50, 0) == pytest.approx(
        (score_interval(0, 50, 0)[0], score_interval(0, 50, 0)[1])
    )


def test_a_clean_sweep_has_an_unbounded_upper_end_for_every_number_of_games() -> None:
    """Regression: rounding put the Wilson bound of 50 wins in 50 games just below 1, which
    printed an Elo interval of '+446 to +6261' instead of '+446 to +inf'."""
    for games in range(1, 201):
        assert score_interval(games, 0, 0)[1] == 1.0, games
        assert score_interval(0, 0, games)[0] == 0.0, games
        assert MatchStats(games, 0, 0).elo_interval[1] == math.inf, games
        assert MatchStats(0, 0, games).elo_interval[0] == -math.inf, games


def test_match_stats() -> None:
    stats = MatchStats(wins=7, draws=2, losses=1)
    assert stats.games == 10
    assert stats.score == 0.8
    assert stats.elo == pytest.approx(240.8, abs=0.1)
    low, high = stats.elo_interval
    assert low < stats.elo < high
    sweep = MatchStats(10, 0, 0)
    assert sweep.elo == math.inf
    assert math.isfinite(sweep.elo_interval[0])
    assert format_elo(sweep.elo) == "+inf"
    assert format_elo(-35.4) == "-35"
    with pytest.raises(ValueError, match="no games"):
        score_interval(0, 0, 0)


@pytest.mark.parametrize(
    ("wins", "draws", "losses", "cell", "estimate"),
    [
        (95, 5, 0, "+636 (+525 to +975)", "+636"),
        (100, 0, 0, "≥ +566 (perfect score, upper bound undefined)", "≥ +566"),
        (0, 0, 100, "≤ -566 (zero score, lower bound undefined)", "≤ -566"),
        (37, 2, 1, "+512 (≥ +367, upper bound undefined)", "+512"),
        (0, 2, 18, "-512 (≤ -353, lower bound undefined)", "-512"),
    ],
)
def test_open_intervals_are_shown_in_words(
    wins: int, draws: int, losses: int, cell: str, estimate: str
) -> None:
    """Results files store an unbounded end as null; tables never print +inf or -inf."""
    stats = MatchStats(wins, draws, losses)

    def stored(value: float) -> float | None:
        return None if math.isinf(value) else value

    elo, interval = stored(stats.elo), [stored(end) for end in stats.elo_interval]
    assert format_elo_interval(elo, interval, stats.score) == cell
    assert format_elo_estimate(elo, interval, stats.score) == estimate
