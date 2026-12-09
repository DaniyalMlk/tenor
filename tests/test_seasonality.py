"""A seasonal pattern over the projected index: timing, never the annual rate.

Each test here names the substitution it would catch. The pattern read off the
payment month instead of the lagged reference month; a pattern that changes the
year's inflation as well as its timing; an estimate that pools the changes
before centring them and so lets the trend into the pattern; and a projection
that stops starting from the last known value once the pattern is applied.
"""

from __future__ import annotations

import itertools
import math
from datetime import date, timedelta

import pytest

from tenor import Basis, flat_curve
from tenor.inflation import (
    SEASONAL_SUM_TOLERANCE,
    BadIndex,
    IndexInterpolation,
    LinkedBond,
    ReferenceIndex,
    Seasonality,
    implied_inflation_from_price,
    index_accretion,
)
from tenor.schedule import Frequency

#: A pattern of the shape a consumer price index has: a strong spring, a soft
#: summer and a December that falls. Centred by construction below.
RAW = (0.0040, 0.0035, 0.0030, 0.0020, 0.0005, -0.0010,
       -0.0020, -0.0015, 0.0005, -0.0010, -0.0035, -0.0055)


def pattern() -> Seasonality:
    return Seasonality.centred(RAW)


def seasonal_series(
    adjustments: tuple[float, ...],
    *,
    start: tuple[int, int] = (2015, 1),
    months: int = 96,
    annual: float = 0.025,
) -> dict[tuple[int, int], float]:
    """A monthly index whose log change is the trend plus that month's adjustment."""
    trend = math.log1p(annual) / 12.0
    values: dict[tuple[int, int], float] = {}
    year, month = start
    log_level = math.log(100.0)
    for k in range(months):
        if k:
            log_level += trend + adjustments[month - 1]
        values[(year, month)] = math.exp(log_level)
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return values


def flat_index(*, months: int = 40, **kwargs: object) -> ReferenceIndex:
    zero = (0.0,) * 12
    return ReferenceIndex(seasonal_series(zero, months=months), **kwargs)  # type: ignore[arg-type]


def linker() -> LinkedBond:
    return LinkedBond(
        date(2016, 4, 1), date(2028, 4, 1), 0.015, 100.5, Frequency.SEMI_ANNUAL
    )


class TestRefusals:
    def test_eleven_adjustments(self) -> None:
        with pytest.raises(BadIndex, match="11 were given"):
            Seasonality((0.0,) * 11)

    def test_a_non_finite_adjustment_names_its_month(self) -> None:
        values = [0.0] * 12
        values[4] = math.nan
        with pytest.raises(BadIndex, match="month 5"):
            Seasonality(tuple(values))

    def test_a_pattern_that_changes_the_annual_rate(self) -> None:
        with pytest.raises(BadIndex, match=r"Seasonality\.centred"):
            Seasonality(RAW)

    def test_centring_needs_twelve_as_well(self) -> None:
        with pytest.raises(BadIndex, match="13 were given"):
            Seasonality.centred([0.0] * 13)

    def test_centring_leaves_a_residue_far_inside_the_tolerance(self) -> None:
        residue = abs(math.fsum(pattern().adjustments))
        assert residue < SEASONAL_SUM_TOLERANCE * 1e-3

    def test_centring_keeps_the_differences_between_months(self) -> None:
        centred = pattern().adjustments
        for k in range(11):
            assert centred[k + 1] - centred[k] == pytest.approx(
                RAW[k + 1] - RAW[k], rel=0.0, abs=1e-17
            )


class TestEstimate:
    @pytest.mark.parametrize("start", [(2015, 1), (2015, 3), (2014, 12)])
    @pytest.mark.parametrize("months", [13, 19, 96])
    def test_a_pattern_is_recovered_from_its_own_history(
        self, start: tuple[int, int], months: int
    ) -> None:
        # 19 months is the case that separates the two ways of centring: some
        # calendar months hold two changes and others one, so pooling the
        # changes first would weight the trend unevenly into the pattern.
        truth = pattern().adjustments
        index = ReferenceIndex(seasonal_series(truth, start=start, months=months))
        estimated = Seasonality.estimate(index).adjustments
        for got, want in zip(estimated, truth, strict=True):
            assert got == pytest.approx(want, rel=0.0, abs=1e-14)

    def test_pooling_before_centring_would_have_been_wrong(self) -> None:
        # The naive estimate, written out, on the 19-month history above:
        # demean every change together, then average by month. The months held
        # twice weigh more in that mean, so the twelve do not sum to zero and
        # the pattern would carry part of the annual rate.
        truth = pattern().adjustments
        values = seasonal_series(truth, start=(2015, 3), months=19)
        keys = sorted(values)
        changes = [
            (later[1], math.log(values[later] / values[earlier]))
            for earlier, later in itertools.pairwise(keys)
        ]
        mean = math.fsum(change for _, change in changes) / len(changes)
        pooled = {
            month: [change - mean for m, change in changes if m == month]
            for month in range(1, 13)
        }
        naive = [math.fsum(v) / len(v) for _, v in sorted(pooled.items())]
        assert abs(math.fsum(naive)) > 1e-5
        with pytest.raises(BadIndex, match="not zero"):
            Seasonality(tuple(naive))

    def test_twelve_figures_are_one_short(self) -> None:
        index = ReferenceIndex(seasonal_series(pattern().adjustments, months=12))
        with pytest.raises(BadIndex, match="thirteen"):
            Seasonality.estimate(index)

    def test_years_keeps_only_the_recent_changes(self) -> None:
        old = pattern().adjustments
        new = Seasonality.centred(tuple(reversed(RAW))).adjustments
        first = seasonal_series(old, months=72)
        # Continue the series from its last figure under the new pattern.
        later = seasonal_series(new, start=(2021, 1), months=25)
        scale = first[(2020, 12)] / later[(2021, 1)] * math.exp(
            math.log1p(0.025) / 12.0 + new[0]
        )
        values = dict(first)
        values.update({key: value * scale for key, value in later.items()})
        index = ReferenceIndex(values)
        recent = Seasonality.estimate(index, years=2).adjustments
        for got, want in zip(recent, new, strict=True):
            assert got == pytest.approx(want, rel=0.0, abs=1e-14)
        blended = Seasonality.estimate(index).adjustments
        assert max(abs(g - w) for g, w in zip(blended, new, strict=True)) > 1e-4

    def test_more_years_than_the_series_holds(self) -> None:
        index = ReferenceIndex(seasonal_series(pattern().adjustments, months=30))
        with pytest.raises(BadIndex, match="needs 37 consecutive figures"):
            Seasonality.estimate(index, years=3)

    def test_no_years_at_all(self) -> None:
        index = ReferenceIndex(seasonal_series(pattern().adjustments, months=30))
        with pytest.raises(BadIndex, match="at least one"):
            Seasonality.estimate(index, years=0)


class TestProjection:
    def test_no_pattern_is_the_flat_path_exactly(self) -> None:
        index = flat_index()
        day = index.last_known_date() + timedelta(days=200)
        flat = index.projected(day, rate=0.03)
        assert index.projected(day, rate=0.03, seasonality=None) == flat
        assert index.projected(day, rate=0.03, seasonality=Seasonality((0.0,) * 12)) == flat

    def test_the_path_starts_from_the_last_known_value(self) -> None:
        index = flat_index()
        known = index.last_known_date()
        assert index.projected(known, rate=0.03, seasonality=pattern()) == index.reference(known)
        # One day on, the path has moved by one day's trend and a thirtieth of
        # one month's adjustment, and not by a jump to wherever the pattern
        # happens to stand.
        step = index.projected(known + timedelta(days=1), rate=0.03, seasonality=pattern())
        assert abs(step / index.reference(known) - 1.0) < 5e-4

    @pytest.mark.parametrize("day_of_month", [1, 9, 15, 28])
    @pytest.mark.parametrize("years", [1, 2, 5])
    def test_a_year_on_year_growth_is_the_flat_growth(
        self, day_of_month: int, years: int
    ) -> None:
        index = flat_index()
        known = index.last_known_date()
        for offset in range(1, 13):
            month = (known.month - 1 + offset) % 12 + 1
            if month == 2:
                continue  # a leap February is a different month length
            year = known.year + (known.month - 1 + offset) // 12
            start = date(year, month, day_of_month)
            end = date(year + years, month, day_of_month)
            flat = index.projected(end, rate=0.03) / index.projected(start, rate=0.03)
            seasonal = index.projected(
                end, rate=0.03, seasonality=pattern()
            ) / index.projected(start, rate=0.03, seasonality=pattern())
            assert seasonal == pytest.approx(flat, rel=1e-14, abs=0.0)

    def test_within_a_year_the_pattern_moves_the_path(self) -> None:
        index = flat_index()
        known = index.last_known_date()
        days = [date(known.year + 1, month, 1) for month in range(1, 13)]
        gaps = [
            abs(
                index.projected(day, rate=0.03, seasonality=pattern())
                / index.projected(day, rate=0.03)
                - 1.0
            )
            for day in days
        ]
        assert max(gaps) > 5e-3

    @pytest.mark.parametrize("lag", [3, 8])
    def test_the_pattern_belongs_to_the_reference_month(self, lag: int) -> None:
        # One month carries the whole season. A payment is indexed `lag` months
        # back, so the step shows `lag` months after April, between the first of
        # one month and the first of the next — and nowhere else.
        spike = Seasonality.centred([0.012 if month == 4 else 0.0 for month in range(1, 13)])
        index = flat_index(lag_months=lag)
        known = index.last_known_date()
        year = known.year + 1
        rate = 0.03
        steps = {}
        for month in range(1, 13):
            start = date(year, month, 1)
            end = date(year + (month == 12), month % 12 + 1, 1)
            seasonal = index.projected(end, rate=rate, seasonality=spike) / index.projected(
                start, rate=rate, seasonality=spike
            )
            flat = index.projected(end, rate=rate) / index.projected(start, rate=rate)
            steps[month] = math.log(seasonal / flat)
        # The step into the month whose reference second month is April.
        payment = (4 - 1 + lag - 1) % 12 + 1
        assert steps[payment] == pytest.approx(spike.adjustments[3], rel=1e-12)
        for month, step in steps.items():
            if month != payment:
                assert step == pytest.approx(spike.adjustments[0], rel=1e-12)

    def test_a_monthly_index_steps_once_a_month(self) -> None:
        index = flat_index(interpolation=IndexInterpolation.MONTHLY)
        known = index.last_known_date()
        first = date(known.year + 1, 5, 1)
        flat = [index.projected(first + timedelta(days=d), rate=0.03) for d in (0, 10, 25)]
        seasonal = [
            index.projected(first + timedelta(days=d), rate=0.03, seasonality=pattern())
            for d in (0, 10, 25)
        ]
        ratios = [s / f for s, f in zip(seasonal, flat, strict=True)]
        assert ratios[1] == pytest.approx(ratios[0], rel=1e-15)
        assert ratios[2] == pytest.approx(ratios[0], rel=1e-15)


class TestHeldOutYear:
    """Project a year the series already holds, and compare with what it held."""

    def measure(self, annual: float) -> tuple[float, float]:
        """Worst relative error over the held-out year: flat, then seasonal."""
        truth = pattern().adjustments
        full = ReferenceIndex(seasonal_series(truth, months=96, annual=annual))
        history = ReferenceIndex(
            {key: value for key, value in full.values.items() if key <= (2020, 12)}
        )
        seasonality = Seasonality.estimate(history)
        known = history.last_known_date()
        days = [known + timedelta(days=7 * k) for k in range(1, 53)]
        flat = max(
            abs(history.projected(day, rate=annual) / full.reference(day) - 1.0)
            for day in days
        )
        seasonal = max(
            abs(
                history.projected(day, rate=annual, seasonality=seasonality)
                / full.reference(day)
                - 1.0
            )
            for day in days
        )
        return flat, seasonal

    def test_without_a_trend_the_held_out_year_is_reproduced(self) -> None:
        flat, seasonal = self.measure(0.0)
        assert 1e-2 < flat < 2e-2
        assert seasonal < 1e-14

    def test_with_a_trend_what_is_left_is_the_flat_paths_day_count(self) -> None:
        # The series compounds by month and the projection by ACT/365, which
        # differ by a day or two's trend; the zero-trend case above shows the
        # pattern itself contributes nothing.
        flat, seasonal = self.measure(0.025)
        assert 1e-2 < flat < 2e-2
        assert 5e-5 < seasonal < 3e-4


class TestLinker:
    def setup_method(self) -> None:
        self.index = ReferenceIndex(seasonal_series(pattern().adjustments, months=96))
        self.settlement = date(2023, 2, 15)
        self.bond = linker()
        self.curve = flat_curve(
            self.settlement, date(2030, 1, 1), 0.042, basis=Basis.ACT_365F
        )

    def test_published_flows_do_not_move_and_projected_ones_do(self) -> None:
        flat = self.bond.nominal_cashflows(self.index, self.settlement, projection=0.025)
        seasonal = self.bond.nominal_cashflows(
            self.index, self.settlement, projection=0.025, seasonality=pattern()
        )
        assert [f.projected for f in flat] == [f.projected for f in seasonal]
        moved = 0
        for a, b in zip(flat, seasonal, strict=True):
            if not a.projected:
                assert a.index_ratio == b.index_ratio
            elif a.index_ratio != b.index_ratio:
                moved += 1
        assert moved > 5

    def test_the_redemption_ratio_takes_the_pattern(self) -> None:
        flat, _ = self.bond.redemption_ratio(self.index, projection=0.025)
        seasonal, _ = self.bond.redemption_ratio(
            self.index, projection=0.025, seasonality=pattern()
        )
        assert seasonal != flat
        assert seasonal == pytest.approx(flat, rel=1e-2)

    def test_the_implied_rate_is_the_annual_rate_under_the_pattern(self) -> None:
        price = self.bond.nominal_price_from_curve(
            self.curve, self.index, self.settlement, projection=0.023, seasonality=pattern()
        )
        root = implied_inflation_from_price(
            self.bond,
            self.curve,
            self.index,
            self.settlement,
            nominal_price=price,
            seasonality=pattern(),
        )
        assert root.converged
        assert root.value == pytest.approx(0.023, abs=1e-8)
        blind = implied_inflation_from_price(
            self.bond, self.curve, self.index, self.settlement, nominal_price=price
        )
        assert abs(blind.value - 0.023) > 1e-5

    def test_the_pattern_never_moves_the_published_accretion(self) -> None:
        horizon = date(2024, 2, 15)
        flat = index_accretion(self.index, self.settlement, horizon, 100.5, projection=0.025)
        seasonal = index_accretion(
            self.index,
            self.settlement,
            horizon,
            100.5,
            projection=0.025,
            seasonality=pattern(),
        )
        assert seasonal.known_ratio == flat.known_ratio
        assert seasonal.start_ratio == flat.start_ratio
        # The projected part runs from the last known date, the 1st of March,
        # to the 15th of February, which is not a whole year, so it moves.
        assert seasonal.end_ratio != flat.end_ratio
