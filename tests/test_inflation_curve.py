"""Zero-coupon inflation rates by horizon, and the projection they drive.

The substitutions these catch: a curve that does not reprice its own pillars;
zero rates interpolated linearly, which makes the forward rate drift between
pillars; a curve extended past its last quote; horizons measured from the
wrong date; and a seasonal pattern that stops cancelling once the path under
it is no longer flat.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import pytest

from tenor import InflationCurve
from tenor.inflation import BadIndex, LinkedBond, ReferenceIndex, Seasonality, index_accretion
from tenor.schedule import Frequency

QUOTES = ((1.0, 0.031), (2.0, 0.028), (5.0, 0.025), (10.0, 0.0245))
CURVE = InflationCurve(QUOTES)


def series(months: int = 40, annual: float = 0.02) -> ReferenceIndex:
    values: dict[tuple[int, int], float] = {}
    level = 100.0
    for k in range(months):
        values[(2020 + k // 12, k % 12 + 1)] = level
        level *= (1.0 + annual) ** (1.0 / 12.0)
    return ReferenceIndex(values)


class TestRefusals:
    def test_no_pillars(self) -> None:
        with pytest.raises(BadIndex, match="at least one pillar"):
            InflationCurve(())

    @pytest.mark.parametrize("years", [0.0, -1.0, math.inf, math.nan])
    def test_a_horizon_that_is_not_one(self, years: float) -> None:
        with pytest.raises(BadIndex, match="positive and finite"):
            InflationCurve(((years, 0.02),))

    @pytest.mark.parametrize("rate", [-1.0, -2.0, math.nan])
    def test_a_rate_at_or_below_minus_one_hundred_per_cent(self, rate: float) -> None:
        with pytest.raises(BadIndex, match="above -100%"):
            InflationCurve(((1.0, rate),))

    def test_horizons_out_of_order(self) -> None:
        with pytest.raises(BadIndex, match="strictly increase"):
            InflationCurve(((2.0, 0.02), (1.0, 0.02)))

    def test_past_the_last_pillar(self) -> None:
        with pytest.raises(BadIndex, match=r"past the last pillar at 10\.0"):
            CURVE.growth(10.5)

    def test_before_the_anchor(self) -> None:
        with pytest.raises(BadIndex, match="before the anchor"):
            CURVE.growth(-0.1)

    def test_a_forward_needs_an_interval(self) -> None:
        with pytest.raises(BadIndex, match="no forward rate"):
            CURVE.forward(2.0, 2.0)


class TestTheCurve:
    @pytest.mark.parametrize(("years", "rate"), QUOTES)
    def test_each_pillar_is_repriced(self, years: float, rate: float) -> None:
        assert CURVE.growth(years) == pytest.approx((1.0 + rate) ** years, rel=1e-14, abs=0.0)
        assert CURVE.zero_rate(years) == pytest.approx(rate, rel=1e-13, abs=0.0)

    def test_before_the_first_pillar_the_first_rate_applies(self) -> None:
        for years in (0.1, 0.5, 0.99):
            assert CURVE.zero_rate(years) == pytest.approx(0.031, rel=1e-13, abs=0.0)
        assert CURVE.growth(0.0) == 1.0

    @pytest.mark.parametrize(("start", "end"), [(1.0, 2.0), (2.0, 5.0), (5.0, 10.0)])
    def test_the_forward_is_flat_between_pillars(self, start: float, end: float) -> None:
        whole = CURVE.forward(start, end)
        third = (end - start) / 3.0
        for k in range(3):
            piece = CURVE.forward(start + k * third, start + (k + 1) * third)
            assert piece == pytest.approx(whole, rel=1e-11, abs=0.0)

    def test_the_forward_is_what_the_two_pillars_imply(self) -> None:
        # Two years at 2.8% are one year at 3.1% and a second at the forward.
        expected = 1.028**2 / 1.031 - 1.0
        assert CURVE.forward(1.0, 2.0) == pytest.approx(expected, rel=1e-12, abs=0.0)
        assert CURVE.forward(1.0, 2.0) < 0.028 < 0.031

    def test_linear_zero_rates_would_have_moved_the_forward(self) -> None:
        # The alternative interpolation, written out: zero rates linear between
        # the 2- and 5-year pillars. Its one-year forwards in that interval are
        # not equal, which is the drift the curve does not have.
        def zero(years: float) -> float:
            return 0.028 + (years - 2.0) / 3.0 * (0.025 - 0.028)

        forwards = [
            (1.0 + zero(t + 1.0)) ** (t + 1.0) / (1.0 + zero(t)) ** t - 1.0 for t in (2.0, 3.0, 4.0)
        ]
        assert max(forwards) - min(forwards) > 1e-4

    def test_the_flat_constructor_is_one_pillar(self) -> None:
        assert InflationCurve.flat(0.02, 30.0) == InflationCurve(((30.0, 0.02),))
        assert InflationCurve.flat(0.02, 30.0).last == 30.0


class TestProjection:
    def test_a_flat_curve_is_the_flat_projection(self) -> None:
        index = series()
        known = index.last_known_date()
        flat = InflationCurve.flat(0.025, 20.0)
        for days in (1, 45, 400, 3_000):
            day = known + timedelta(days=days)
            assert index.projected(day, rate=flat) == pytest.approx(
                index.projected(day, rate=0.025), rel=1e-14, abs=0.0
            )

    def test_horizons_run_from_the_anchor(self) -> None:
        index = series()
        known = index.last_known_date()
        base = index.reference(known)
        # 730 days is exactly two ACT/365 years.
        assert index.projected(known + timedelta(days=730), rate=CURVE) == pytest.approx(
            base * 1.028**2, rel=1e-14, abs=0.0
        )

    def test_each_year_grows_at_its_own_forward(self) -> None:
        index = series()
        known = index.last_known_date()
        rates = []
        for year in range(9):
            start = known + timedelta(days=365 * year)
            end = start + timedelta(days=365)
            growth = index.projected(end, rate=CURVE) / index.projected(start, rate=CURVE)
            assert growth - 1.0 == pytest.approx(
                CURVE.forward(year, year + 1.0), rel=1e-11, abs=0.0
            )
            rates.append(growth - 1.0)
        assert rates[0] > rates[1] > rates[4]

    def test_past_the_curve_the_projection_is_refused(self) -> None:
        index = series()
        with pytest.raises(BadIndex, match="past the last pillar"):
            index.projected(index.last_known_date() + timedelta(days=3_700), rate=CURVE)

    @pytest.mark.parametrize("years", [1, 3])
    def test_a_seasonal_pattern_still_cancels_over_a_year(self, years: int) -> None:
        index = series()
        shape = Seasonality.centred(
            [0.004 if month in (3, 4) else -0.0008 for month in range(1, 13)]
        )
        known = index.last_known_date()
        for month in (5, 7, 10):
            start = date(known.year + 1, month, 15)
            end = date(start.year + years, month, 15)
            plain = index.projected(end, rate=CURVE) / index.projected(start, rate=CURVE)
            shaped = index.projected(
                end, rate=CURVE, seasonality=shape
            ) / index.projected(start, rate=CURVE, seasonality=shape)
            assert shaped == pytest.approx(plain, rel=1e-14, abs=0.0)


class TestLinker:
    def test_a_projected_flow_is_indexed_off_the_curve(self) -> None:
        index = series()
        settlement = date(2023, 2, 10)
        bond = LinkedBond(date(2020, 4, 1), date(2030, 4, 1), 0.01, 100.0, Frequency.SEMI_ANNUAL)
        known = index.last_known_date()
        base = index.reference(known)
        flows = bond.nominal_cashflows(index, settlement, projection=CURVE)
        projected = [flow for flow in flows if flow.projected]
        assert len(projected) > 10
        for flow in projected:
            years = (flow.day - known).days / 365.0
            assert flow.index_ratio * 100.0 == pytest.approx(
                base * CURVE.growth(years), rel=1e-12, abs=0.0
            )

    def test_a_bond_past_the_curve_is_refused_by_date(self) -> None:
        index = series()
        bond = LinkedBond(date(2020, 4, 1), date(2040, 4, 1), 0.01, 100.0, Frequency.SEMI_ANNUAL)
        with pytest.raises(BadIndex, match="past the last pillar"):
            bond.nominal_cashflows(index, date(2023, 2, 10), projection=CURVE)

    def test_the_published_accretion_does_not_read_the_curve(self) -> None:
        index = series()
        start, end = date(2023, 2, 10), date(2024, 2, 10)
        flat = index_accretion(index, start, end, 100.0, projection=0.025)
        curved = index_accretion(index, start, end, 100.0, projection=CURVE)
        assert curved.known_ratio == flat.known_ratio
        assert curved.end_ratio > flat.end_ratio


class TestTheFrontPage:
    """The figures the README quotes for this curve are the curve's own."""

    README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")

    def test_the_second_years_forward(self) -> None:
        figure = f"{CURVE.forward(1.0, 2.0):.6f}"
        assert figure == "0.025009"
        assert f"curve.forward(1.0, 2.0)                      # {figure}," in self.README
        assert "the second year\nruns at 2.50% after a first year at 3.10%" in self.README
        assert f"{CURVE.forward(1.0, 2.0):.2%}" == "2.50%"
        assert f"{CURVE.forward(0.0, 1.0):.2%}" == "3.10%"

    def test_the_curve_on_the_page_is_this_one(self) -> None:
        assert f"curve = InflationCurve({QUOTES!r})" in self.README
