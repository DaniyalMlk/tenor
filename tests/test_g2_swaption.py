"""European swaptions under G2++: two routes, one other module, and an identity.

Every check here is chosen so that it can fail for a reason the others cannot.

:class:`TestCollapsesToHullWhite` crosses modules. With equal speeds the model
*is* Hull-White at the effective volatility, and with one volatility at zero it
is Hull-White in the factor that is left -- the second case is the one that
forces the integration to swap which factor it conditions on, so it is the only
test that reaches that branch.

:class:`TestIdentities` holds what is exact for any parameters: the forward
measure's means reprice every bond on the curve, a payer less a receiver is the
forward swap, and a one-flow bond option is :func:`tenor.g2.bond_option`'s
closed form, which shares no code with either route.

:class:`TestTwoRoutes` compares the closed-form-in-one-factor route with the
plane integral of the payoff, including the mid-curve swaps that only became
priceable by the first route once the crossing was counted rather than assumed.

:class:`TestWhatTheSwaptionSees` is the reason the function exists: the cap is
held fixed to rounding across the driver correlation and the swaption is not.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import asdict
from datetime import date

import pytest

from tenor.curve import DiscountCurve, Interpolation
from tenor.daycount import Basis
from tenor.g2 import (
    G2,
    CorrelationFit,
    G2Swaption,
    _by_conditioning,
    _by_plane,
    _reach_edge,
    bond_option,
    cap_price,
    factor_moments,
    fit_correlation,
    fit_fast_volatility,
    forward_factor_means,
    g2_swaption,
)
from tenor.hullwhite import (
    BadModel,
    CouponBondOption,
    Flow,
    HullWhite,
    _crossing,
    swaption_price,
)
from tenor.options import Payoff, Swaption
from tenor.solve import NoRoot

REFERENCE = date(2026, 1, 2)
BASIS = Basis.ACT_365F

# The humped seventeen-pillar curve of test_g2 and test_hullwhite, so that a
# disagreement between the models is about the models.
ZEROS = [
    (0.08, 0.0310),
    (0.25, 0.0318),
    (0.5, 0.0329),
    (0.75, 0.0338),
    (1.0, 0.0345),
    (1.5, 0.0356),
    (2.0, 0.0364),
    (3.0, 0.0374),
    (4.0, 0.0379),
    (5.0, 0.0381),
    (7.0, 0.0380),
    (10.0, 0.0374),
    (12.0, 0.0369),
    (15.0, 0.0362),
    (20.0, 0.0352),
    (25.0, 0.0345),
    (30.0, 0.0340),
]

MODEL = G2(a=0.50, sigma=0.011, b=0.05, eta=0.007, rho=-0.90)

TWINS = [
    G2(a=0.08, sigma=0.006, b=0.08, eta=0.005, rho=-0.3),
    G2(a=0.30, sigma=0.010, b=0.30, eta=0.012, rho=0.5),
]

STRIKES = (0.02, 0.0375, 0.06)


def at(years: float) -> date:
    return REFERENCE + datetime.timedelta(days=round(years * 365.0))


@pytest.fixture(scope="module")
def curve() -> DiscountCurve:
    return DiscountCurve.from_zeros(
        REFERENCE,
        [(at(years), rate) for years, rate in ZEROS],
        basis=BASIS,
        interpolation=Interpolation.LOG_LINEAR_DISCOUNT,
    )


def spot(strike: float, payoff: Payoff, expiry: int = 2031, end: int = 2041) -> Swaption:
    """A swaption whose swap starts at the expiry."""
    return Swaption(
        expiry=date(expiry, 1, 3),
        effective=date(expiry, 1, 3),
        maturity=date(end, 1, 3),
        strike=strike,
        payoff=payoff,
    )


def mid_curve(strike: float, payoff: Payoff) -> Swaption:
    """A two-year option on a ten-year swap starting two years after it."""
    return Swaption(
        expiry=date(2028, 1, 3),
        effective=date(2030, 1, 3),
        maturity=date(2040, 1, 3),
        strike=strike,
        payoff=payoff,
    )


def forward_value(curve: DiscountCurve, bond: CouponBondOption) -> float:
    """The bond less the strike, today: what a payer less a receiver must be."""
    flows = sum(flow.amount * curve.discount_at(flow.time) for flow in bond.flows)
    return bond.strike * curve.discount_at(bond.expiry) - flows


# --------------------------------------------------------------------------- #


class TestCollapsesToHullWhite:
    """Another module's swaption pricer, reached two ways."""

    @pytest.mark.parametrize("twin", TWINS)
    @pytest.mark.parametrize("strike", STRIKES)
    @pytest.mark.parametrize("payoff", list(Payoff))
    def test_equal_speeds_price_as_hull_white(
        self, curve: DiscountCurve, twin: G2, strike: float, payoff: Payoff
    ) -> None:
        option = spot(strike, payoff)
        expected = swaption_price(
            curve, HullWhite(a=twin.a, sigma=twin.effective_volatility), option, REFERENCE
        ).price
        got = g2_swaption(curve, twin, option, REFERENCE)
        assert got.integral is not None
        # Measured at 3e-15; the bound leaves room for platform libm and no
        # more, because a model error here would be orders larger.
        assert got.integral == pytest.approx(expected, rel=1e-12, abs=0.0)
        assert got.quadrature == pytest.approx(expected, rel=1e-12, abs=0.0)

    @pytest.mark.parametrize("twin", TWINS)
    @pytest.mark.parametrize("strike", STRIKES)
    @pytest.mark.parametrize("payoff", list(Payoff))
    def test_equal_speeds_price_a_mid_curve_swaption_as_hull_white(
        self, curve: DiscountCurve, twin: G2, strike: float, payoff: Payoff
    ) -> None:
        """Both models' integrals, both split at the notional's crossing.

        Before Hull-White's quadrature split there, this failed by up to 2e-4:
        the G2 routes agreed with each other to 3e-14 and Hull-White disagreed
        with both, which is how the unsplit kink was found.
        """
        option = mid_curve(strike, payoff)
        expected = swaption_price(
            curve, HullWhite(a=twin.a, sigma=twin.effective_volatility), option, REFERENCE
        )
        assert expected.jamshidian is None
        got = g2_swaption(curve, twin, option, REFERENCE)
        assert got.price == pytest.approx(expected.price, rel=1e-12, abs=1e-20)
        assert got.quadrature == pytest.approx(expected.price, rel=1e-12, abs=1e-20)

    @pytest.mark.parametrize("strike", (0.02, 0.045))
    def test_no_second_volatility_is_hull_white_in_the_first_factor(
        self, curve: DiscountCurve, strike: float
    ) -> None:
        model = G2(a=0.10, sigma=0.010, b=0.40, eta=0.0, rho=0.3)
        option = spot(strike, Payoff.PAYER)
        expected = swaption_price(curve, HullWhite(a=0.10, sigma=0.010), option, REFERENCE)
        got = g2_swaption(curve, model, option, REFERENCE)
        assert got.price == pytest.approx(expected.price, rel=1e-12, abs=0.0)
        assert got.quadrature == pytest.approx(expected.price, rel=1e-12, abs=0.0)

    @pytest.mark.parametrize("strike", (0.02, 0.045))
    def test_no_first_volatility_is_hull_white_in_the_second_factor(
        self, curve: DiscountCurve, strike: float
    ) -> None:
        """The case that makes the integration condition on the other factor."""
        model = G2(a=0.10, sigma=0.0, b=0.40, eta=0.010, rho=0.3)
        option = spot(strike, Payoff.PAYER)
        expected = swaption_price(curve, HullWhite(a=0.40, sigma=0.010), option, REFERENCE)
        got = g2_swaption(curve, model, option, REFERENCE)
        # 2e-13 measured on the conditional route at the higher strike: the
        # second factor reverts fast, so the option is far from the money.
        assert got.price == pytest.approx(expected.price, rel=1e-11, abs=0.0)
        assert got.quadrature == pytest.approx(expected.price, rel=1e-11, abs=0.0)


class TestIdentities:
    @pytest.mark.parametrize("model", [MODEL, *TWINS])
    @pytest.mark.parametrize("expiry", (0.25, 1.0, 5.0, 12.0))
    @pytest.mark.parametrize("tenor", (0.5, 3.0, 10.0))
    def test_forward_means_reprice_every_bond(
        self, curve: DiscountCurve, model: G2, expiry: float, tenor: float
    ) -> None:
        """``P(0,T) E_T[P(T,S)] = P(0,S)``, the martingale the means exist for.

        ``log P(T, S)`` is affine in jointly normal factors, so its expectation
        is a lognormal moment: no integration rule is involved, and a sign or
        a missing cross term in either mean breaks it by the size of that term.
        """
        maturity = expiry + tenor
        mean_x, mean_y = forward_factor_means(model, expiry)
        moments = factor_moments(model, expiry)
        fast = model.b_factor(model.a, tenor)
        slow = model.b_factor(model.b, tenor)
        variance = (
            fast * fast * moments.variance_x
            + slow * slow * moments.variance_y
            + 2.0 * fast * slow * moments.covariance
        )
        level = model.bond_price(curve, expiry, maturity, 0.0, 0.0)
        expected = level * math.exp(-fast * mean_x - slow * mean_y + 0.5 * variance)
        assert curve.discount_at(expiry) * expected == pytest.approx(
            curve.discount_at(maturity), rel=1e-13, abs=0.0
        )

    def test_the_means_are_not_zero(self) -> None:
        """A centred factor would pass the bond check only at zero volatility."""
        mean_x, mean_y = forward_factor_means(MODEL, 5.0)
        assert mean_x < 0.0
        # rho = -0.9 pulls the slow factor's mean up through the cross term,
        # past its own pull down, which is why the cross term is tested at all.
        assert mean_y != 0.0
        assert forward_factor_means(MODEL, 0.0) == (0.0, 0.0)

    @pytest.mark.parametrize("make", [spot, mid_curve], ids=["spot", "mid-curve"])
    @pytest.mark.parametrize("strike", STRIKES)
    def test_payer_less_receiver_is_the_forward_swap(
        self, curve: DiscountCurve, make: object, strike: float
    ) -> None:
        build = make  # a module-level function, typed loosely for parametrize
        assert callable(build)
        payer = g2_swaption(curve, MODEL, build(strike, Payoff.PAYER), REFERENCE)
        receiver = g2_swaption(curve, MODEL, build(strike, Payoff.RECEIVER), REFERENCE)
        swap = forward_value(curve, payer.option)
        assert payer.integral is not None
        assert receiver.integral is not None
        # Measured at 3e-16 against swaps worth up to 0.15.
        assert payer.integral - receiver.integral == pytest.approx(swap, abs=1e-14, rel=0.0)
        assert payer.quadrature - receiver.quadrature == pytest.approx(
            swap, abs=1e-14, rel=0.0
        )

    @pytest.mark.parametrize("strike", (0.70, 0.86, 0.95))
    @pytest.mark.parametrize("payoff", list(Payoff))
    def test_one_flow_is_the_closed_form_bond_option(
        self, curve: DiscountCurve, strike: float, payoff: Payoff
    ) -> None:
        bond = CouponBondOption(
            expiry=5.0, flows=(Flow(12.0, 1.0),), strike=strike, payoff=payoff
        )
        closed = bond_option(
            curve, MODEL, expiry=5.0, maturity=12.0, strike=strike, payoff=payoff
        )
        conditional = _by_conditioning(curve, MODEL, bond)
        assert conditional is not None
        assert conditional == pytest.approx(closed, rel=1e-12, abs=0.0)
        assert _by_plane(curve, MODEL, bond) == pytest.approx(closed, rel=1e-12, abs=0.0)

    def test_no_volatility_is_intrinsic(self, curve: DiscountCurve) -> None:
        still = G2(a=0.5, sigma=0.0, b=0.05, eta=0.0, rho=0.0)
        payer = g2_swaption(curve, still, spot(0.02, Payoff.PAYER), REFERENCE)
        receiver = g2_swaption(curve, still, spot(0.02, Payoff.RECEIVER), REFERENCE)
        swap = forward_value(curve, payer.option)
        assert swap > 0.0
        assert payer.price == pytest.approx(swap, rel=1e-14)
        assert payer.quadrature == pytest.approx(swap, rel=1e-14)
        assert receiver.price == 0.0
        assert receiver.quadrature == 0.0


class TestTwoRoutes:
    @pytest.mark.parametrize("make", [spot, mid_curve], ids=["spot", "mid-curve"])
    @pytest.mark.parametrize("strike", (0.0, 0.005, 0.02, 0.0375, 0.06, 0.12))
    @pytest.mark.parametrize("payoff", list(Payoff))
    def test_the_routes_agree(
        self, curve: DiscountCurve, make: object, strike: float, payoff: Payoff
    ) -> None:
        build = make
        assert callable(build)
        got = g2_swaption(curve, MODEL, build(strike, payoff), REFERENCE)
        assert got.integral is not None
        # Relative where the price is a price; absolute below 1e-12, where a
        # deep out-of-the-money option is worth less than the rounding of the
        # bond it is struck on and a relative gap of 1e-8 is 1e-26 of money.
        assert got.integral == pytest.approx(got.quadrature, rel=1e-11, abs=1e-20)

    def test_a_mid_curve_swap_has_a_negative_flow_and_both_routes(
        self, curve: DiscountCurve
    ) -> None:
        got = g2_swaption(curve, MODEL, mid_curve(0.0375, Payoff.PAYER), REFERENCE)
        assert got.option.strike == 0.0
        assert not got.option.is_monotone
        assert got.integral is not None
        assert abs(got.gap) < 1e-12

    def test_price_prefers_the_conditional_route(self, curve: DiscountCurve) -> None:
        got = g2_swaption(curve, MODEL, spot(0.0375, Payoff.PAYER), REFERENCE)
        assert got.price == got.integral
        alone = G2Swaption(option=got.option, integral=None, quadrature=0.5)
        assert alone.price == 0.5
        assert alone.gap == 0.0


class TestCrossing:
    """Descartes' rule, as the predicate that decides where the payoff kinks."""

    def test_a_positive_bond_against_a_strike_crosses_once_falling(self) -> None:
        crossing = _crossing([0.5, 0.6], [1.0, 3.0], 1.0, 0.0, 0.1)
        assert crossing is not None
        assert not crossing.rising
        value = 0.5 * math.exp(-crossing.edge) + 0.6 * math.exp(-3.0 * crossing.edge)
        assert value == pytest.approx(1.0, rel=1e-13)

    def test_a_negative_first_flow_crosses_once_falling(self) -> None:
        """The mid-curve shape: the notional paid at the start, flows after.

        No strike, and still falling: the notional is the shortest-dated term,
        so it dominates once rates are high and the swap is worth less than
        nothing there. Which side is "above" comes from the coefficients, not
        from whether there is a strike.
        """
        crossing = _crossing([-1.0, 0.04, 1.04], [0.5, 1.0, 2.0], 0.0, 0.0, 0.2)
        assert crossing is not None
        assert not crossing.rising
        value = (
            -math.exp(-0.5 * crossing.edge)
            + 0.04 * math.exp(-crossing.edge)
            + 1.04 * math.exp(-2.0 * crossing.edge)
        )
        assert value == pytest.approx(0.0, abs=1e-14)

    def test_a_negative_last_flow_crosses_once_rising(self) -> None:
        crossing = _crossing([1.0, -1.5], [0.5, 2.0], 0.0, 0.0, 0.2)
        assert crossing is not None
        assert crossing.rising
        assert math.exp(-0.5 * crossing.edge) == pytest.approx(
            1.5 * math.exp(-2.0 * crossing.edge), rel=1e-13
        )

    def test_two_sign_changes_are_refused_rather_than_guessed(self) -> None:
        assert _crossing([1.0, -3.0, 2.5], [0.5, 1.0, 2.0], 0.0, 0.0, 0.1) is None

    def test_no_change_has_no_crossing_and_one_sign(self) -> None:
        crossing = _crossing([0.5, 0.6], [1.0, 3.0], 0.0, 0.0, 0.1)
        assert crossing is not None
        assert crossing.rising
        assert crossing.edge == pytest.approx(-4.0)

    @pytest.mark.parametrize("strike, below", [(1e-9, False), (50.0, True)])
    def test_a_crossing_outside_the_range_is_put_far_beyond_it(
        self, strike: float, below: bool
    ) -> None:
        """The window ends straddle nothing, so the edge goes to the side the root is on."""
        crossing = _crossing([0.5, 0.6], [1.0, 3.0], strike, 0.0, 0.01)
        assert crossing is not None
        assert crossing.edge == pytest.approx(-0.4 if below else 0.4)


class TestWhatTheSwaptionSees:
    def test_the_cap_holds_still_and_the_swaption_does_not(
        self, curve: DiscountCurve
    ) -> None:
        """Seven calibrations a cap cannot tell apart, priced on a swaption."""
        dates = [1.0 + 0.5 * index for index in range(19)]
        base = G2(a=0.5, sigma=0.011, b=0.05, eta=0.007, rho=0.0)
        target = cap_price(curve, base, dates=dates, strike=0.038)
        option = spot(0.038, Payoff.PAYER, expiry=2027, end=2036)
        prices = []
        for rho in (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9):
            template = G2(a=0.5, sigma=0.011, b=0.05, eta=0.007, rho=rho)
            sigma = fit_fast_volatility(
                curve, template, dates=dates, strike=0.038, target=target
            ).value
            fitted = G2(a=0.5, sigma=sigma, b=0.05, eta=0.007, rho=rho)
            assert cap_price(curve, fitted, dates=dates, strike=0.038) == pytest.approx(
                target, rel=1e-13, abs=0.0
            )
            prices.append(g2_swaption(curve, fitted, option, REFERENCE).price)
        # Measured 0.00833 at rho = -0.9 and 0.01967 at 0.9, rising throughout.
        assert prices == sorted(prices)
        assert prices[-1] / prices[0] > 2.0


class TestRefusals:
    def test_a_hull_white_model_is_refused_by_name(self, curve: DiscountCurve) -> None:
        with pytest.raises(BadModel, match="two-factor"):
            g2_swaption(
                curve,
                HullWhite(a=0.1, sigma=0.01),  # type: ignore[arg-type]
                spot(0.03, Payoff.PAYER),
                REFERENCE,
            )

    def test_an_expired_option_is_refused(self, curve: DiscountCurve) -> None:
        with pytest.raises(BadModel, match="on or before the valuation date"):
            g2_swaption(curve, MODEL, spot(0.03, Payoff.PAYER), date(2031, 1, 3))

    def test_a_negative_expiry_has_no_forward_measure(self) -> None:
        with pytest.raises(BadModel, match="non-negative"):
            forward_factor_means(MODEL, -1.0)

    def test_the_result_is_plain_data(self, curve: DiscountCurve) -> None:
        got = g2_swaption(curve, MODEL, spot(0.03, Payoff.RECEIVER), REFERENCE)
        payload = asdict(got)
        payload["option"]["payoff"] = got.option.payoff.value
        assert json.loads(json.dumps(payload, allow_nan=False))["quadrature"] > 0.0


# --------------------------------------------------------------------------- #
# Calibrating the correlation: a cap and a swaption together.

CAP_DATES = [1.0 + 0.5 * index for index in range(19)]
TRUTHS = {-0.8: 0.020, -0.5: 0.015, 0.6: 0.004}

#: A cap below the slow factor's own price: it can be reached only up to a
#: correlation between the scan's nodes at -0.8 and -0.64, and this model's
#: correlation lies in that last stretch.
EDGE_TRUTH = G2(a=0.5, sigma=0.012, b=0.05, eta=0.007, rho=-0.7)


def coterminal() -> Swaption:
    return Swaption(
        expiry=at(1.0),
        effective=at(1.0),
        maturity=at(10.0),
        strike=0.038,
        payoff=Payoff.PAYER,
    )


def quotes(curve: DiscountCurve, truth: G2) -> tuple[float, float]:
    cap = cap_price(curve, truth, dates=CAP_DATES, strike=0.038)
    return cap, g2_swaption(curve, truth, coterminal(), REFERENCE).price


@pytest.fixture(scope="module")
def fits(curve: DiscountCurve) -> dict[float, CorrelationFit]:
    """One fit per known model, shared: each runs about thirty refits."""
    found = {}
    for rho, sigma in TRUTHS.items():
        cap, premium = quotes(curve, G2(a=0.5, sigma=sigma, b=0.05, eta=0.007, rho=rho))
        found[rho] = fit_correlation(
            curve,
            G2(a=0.5, sigma=0.01, b=0.05, eta=0.007),
            dates=CAP_DATES,
            strike=0.038,
            cap_target=cap,
            swaption=coterminal(),
            premium=premium,
            reference=REFERENCE,
        )
    return found


class TestCalibration:
    @pytest.mark.parametrize("rho", sorted(TRUTHS))
    def test_a_known_model_comes_back(
        self, curve: DiscountCurve, fits: dict[float, CorrelationFit], rho: float
    ) -> None:
        """Measured: rho to 1.1e-13 at the worst, sigma to 3.2e-16."""
        fit = fits[rho]
        assert fit.model.rho == pytest.approx(rho, abs=1e-10)
        assert fit.model.sigma == pytest.approx(TRUTHS[rho], abs=1e-12)
        cap, premium = quotes(curve, G2(a=0.5, sigma=TRUTHS[rho], b=0.05, eta=0.007, rho=rho))
        assert fit.cap == pytest.approx(cap, rel=1e-12, abs=0.0)
        assert fit.swaption == pytest.approx(premium, rel=1e-12, abs=0.0)
        assert fit.crossings == 1
        assert fit.root.converged

    def test_a_negative_correlation_is_identified_far_better_than_a_positive_one(
        self, fits: dict[float, CorrelationFit]
    ) -> None:
        """Measured: 0.0207 per unit of rho at -0.8, 0.000404 at 0.6."""
        assert all(fit.slope > 0.0 for fit in fits.values())
        assert fits[-0.8].slope > fits[-0.5].slope > fits[0.6].slope
        assert fits[-0.8].slope / fits[0.6].slope > 20.0

    def test_the_slope_is_what_a_premium_error_costs_in_rho(
        self, curve: DiscountCurve, fits: dict[float, CorrelationFit]
    ) -> None:
        """Nudge the premium and refit: rho moves by the nudge over the slope.

        This is what the slope is for, checked by doing it rather than by
        comparing slopes with one another -- a slope wrong by the same factor
        everywhere keeps every ordering and every sign.
        """
        truth = G2(a=0.5, sigma=0.015, b=0.05, eta=0.007, rho=-0.5)
        cap, premium = quotes(curve, truth)
        nudge = 1e-6
        moved = fit_correlation(
            curve,
            G2(a=0.5, sigma=0.01, b=0.05, eta=0.007),
            dates=CAP_DATES,
            strike=0.038,
            cap_target=cap,
            swaption=coterminal(),
            premium=premium + nudge,
            reference=REFERENCE,
        )
        shift = moved.model.rho - fits[-0.5].model.rho
        assert shift * fits[-0.5].slope == pytest.approx(nudge, rel=1e-2)

    def test_every_choice_reaches_the_calculation(self, curve: DiscountCurve) -> None:
        """A floor, explicit accruals, another day count, a coarser scan.

        The quotes are made with the same choices, so the truth comes back only
        if each one is passed through rather than dropped for its default. The
        accruals are deliberately not the date gaps, so passing ``None`` in
        their place would fit a different floor.
        """
        truth = G2(a=0.5, sigma=0.015, b=0.05, eta=0.007, rho=-0.5)
        accruals = [0.5 * 365.0 / 360.0] * (len(CAP_DATES) - 1)
        floor = cap_price(
            curve, truth, dates=CAP_DATES, strike=0.038, accruals=accruals, floor=True
        )
        receiver = Swaption(
            expiry=at(1.0),
            effective=at(1.0),
            maturity=at(10.0),
            strike=0.038,
            payoff=Payoff.RECEIVER,
        )
        premium = g2_swaption(curve, truth, receiver, REFERENCE, Basis.ACT_360).price
        fit = fit_correlation(
            curve,
            G2(a=0.5, sigma=0.01, b=0.05, eta=0.007),
            dates=CAP_DATES,
            strike=0.038,
            cap_target=floor,
            swaption=receiver,
            premium=premium,
            reference=REFERENCE,
            accruals=accruals,
            floor=True,
            basis=Basis.ACT_360,
            nodes=7,
        )
        assert fit.model.rho == pytest.approx(-0.5, abs=1e-10)
        assert fit.model.sigma == pytest.approx(0.015, abs=1e-12)

    def test_a_premium_on_a_grid_point_is_found_there(self, curve: DiscountCurve) -> None:
        """The root is exactly a scanned correlation, which a strict sign test misses.

        Built the way the scan builds it, so the premium equals the scanned
        price to the last bit and neither neighbouring product is negative.
        """
        nodes = 13
        rho = -0.96 + 2.0 * 0.96 * 1 / (nodes - 1)
        base = G2(a=0.5, sigma=0.015, b=0.05, eta=0.007, rho=-0.5)
        cap, _ = quotes(curve, base)
        template = G2(a=0.5, sigma=0.01, b=0.05, eta=0.007, rho=rho)
        sigma = fit_fast_volatility(curve, template, dates=CAP_DATES, strike=0.038, target=cap)
        on_grid = G2(a=0.5, sigma=sigma.value, b=0.05, eta=0.007, rho=rho)
        premium = g2_swaption(curve, on_grid, coterminal(), REFERENCE).price
        fit = fit_correlation(
            curve,
            template,
            dates=CAP_DATES,
            strike=0.038,
            cap_target=cap,
            swaption=coterminal(),
            premium=premium,
            reference=REFERENCE,
        )
        assert fit.model.rho == rho
        assert fit.root.iterations == 0
        assert fit.crossings == 1

    def test_a_premium_no_fit_reaches_is_refused_with_the_range(
        self, curve: DiscountCurve
    ) -> None:
        cap, _ = quotes(curve, G2(a=0.5, sigma=0.015, b=0.05, eta=0.007, rho=-0.5))
        with pytest.raises(NoRoot, match="they attain") as refused:
            fit_correlation(
                curve,
                MODEL,
                dates=CAP_DATES,
                strike=0.038,
                cap_target=cap,
                swaption=coterminal(),
                premium=0.05,
                reference=REFERENCE,
            )

        # This cap is dearer than the slow factor alone, so every correlation
        # reaches it with one volatility and there is no lower branch to name.
        assert "lower branch" not in str(refused.value)

    def test_the_cap_is_out_of_reach_at_part_of_the_scan(self, curve: DiscountCurve) -> None:
        """The fixture the next tests need: a cap the scan cannot reach everywhere.

        Below the slow factor's own price the cap can only be reached where a
        negative correlation lets the fast factor cancel some of the slow
        one's variance, so the reachable correlations end inside the scan.
        """
        cap, _ = quotes(curve, EDGE_TRUTH)
        slow = cap_price(
            curve, G2(a=0.5, sigma=0.0, b=0.05, eta=0.007), dates=CAP_DATES, strike=0.038
        )
        assert cap < slow
        reach = [
            fit_fast_volatility(
                curve,
                G2(a=0.5, sigma=0.01, b=0.05, eta=0.007, rho=rho),
                dates=CAP_DATES,
                strike=0.038,
                target=cap,
            )
            for rho in (-0.96, -0.8)
        ]
        assert all(root.converged for root in reach)
        with pytest.raises(NoRoot):
            fit_fast_volatility(
                curve,
                G2(a=0.5, sigma=0.01, b=0.05, eta=0.007, rho=-0.64),
                dates=CAP_DATES,
                strike=0.038,
                target=cap,
            )

    def test_a_root_past_the_last_reachable_node_is_found(self, curve: DiscountCurve) -> None:
        """The truth sits between the node at -0.8 and the edge of reach.

        No scanned node on its far side can bracket it, which is what the
        scan once refused with "no correlation reaches" while the truth
        repriced both quotes. The truth is on the upper branch, so it is the
        answer the function is documented to return. Measured: rho to 4e-15,
        sigma to 3.5e-16.
        """
        cap, premium = quotes(curve, EDGE_TRUTH)
        fit = fit_correlation(
            curve,
            G2(a=0.5, sigma=0.01, b=0.05, eta=0.007),
            dates=CAP_DATES,
            strike=0.038,
            cap_target=cap,
            swaption=coterminal(),
            premium=premium,
            reference=REFERENCE,
        )
        assert fit.model.rho == pytest.approx(EDGE_TRUTH.rho, abs=1e-10)
        assert fit.model.sigma == pytest.approx(EDGE_TRUTH.sigma, abs=1e-12)
        assert fit.crossings == 1
        assert fit.slope > 0.0

    def test_the_slope_does_not_step_past_the_edge(self, curve: DiscountCurve) -> None:
        """An answer closer to the edge than the slope's step still has a slope.

        A centred difference of half-width 1e-4 asks for a fit past the edge,
        where the cap cannot be reached; the difference is one-sided there
        instead. The premium is made at a correlation 5e-5 inside the edge.
        """
        cap, _ = quotes(curve, EDGE_TRUTH)

        def reached(rho: float) -> float | None:
            template = G2(a=0.5, sigma=0.01, b=0.05, eta=0.007, rho=rho)
            try:
                sigma = fit_fast_volatility(
                    curve, template, dates=CAP_DATES, strike=0.038, target=cap
                ).value
            except NoRoot:
                return None
            model = G2(a=0.5, sigma=sigma, b=0.05, eta=0.007, rho=rho)
            return g2_swaption(curve, model, coterminal(), REFERENCE).price

        edge, _ = _reach_edge(reached, inside=-0.8, outside=-0.64)
        near = reached(edge - 5e-5)
        assert near is not None
        fit = fit_correlation(
            curve,
            G2(a=0.5, sigma=0.01, b=0.05, eta=0.007),
            dates=CAP_DATES,
            strike=0.038,
            cap_target=cap,
            swaption=coterminal(),
            premium=near,
            reference=REFERENCE,
        )
        assert edge - fit.model.rho < 1e-4
        assert fit.model.rho == pytest.approx(edge - 5e-5, abs=1e-9)
        assert math.isfinite(fit.slope)
        assert fit.slope > 0.0

    def test_a_lower_branch_model_is_refused_and_named(self, curve: DiscountCurve) -> None:
        """A model below the cap's cheapest volatility reprices both quotes.

        Every refit takes the upper volatility, so this one is not found, and
        the refusal must not say no correlation reprices both: the truth
        below does. It says which branch was searched and which was not.
        """
        truth = G2(a=0.5, sigma=0.004, b=0.05, eta=0.007, rho=-0.9)
        cap, premium = quotes(curve, truth)
        with pytest.raises(NoRoot, match="upper of the volatilities") as refused:
            fit_correlation(
                curve,
                G2(a=0.5, sigma=0.01, b=0.05, eta=0.007),
                dates=CAP_DATES,
                strike=0.038,
                cap_target=cap,
                swaption=coterminal(),
                premium=premium,
                reference=REFERENCE,
            )
        assert "lower branch are not searched" in str(refused.value)

    @pytest.mark.parametrize(
        ("premium", "nodes", "match"),
        [(0.0, 13, "positive"), (math.nan, 13, "positive"), (0.01, 2, "at least 3")],
    )
    def test_nonsense_is_refused_before_any_fitting(
        self, curve: DiscountCurve, premium: float, nodes: int, match: str
    ) -> None:
        with pytest.raises(BadModel, match=match):
            fit_correlation(
                curve,
                MODEL,
                dates=CAP_DATES,
                strike=0.038,
                cap_target=0.04,
                swaption=coterminal(),
                premium=premium,
                reference=REFERENCE,
                nodes=nodes,
            )

    def test_a_hull_white_model_is_refused(self, curve: DiscountCurve) -> None:
        with pytest.raises(BadModel, match="two-factor"):
            fit_correlation(
                curve,
                HullWhite(a=0.1, sigma=0.01),  # type: ignore[arg-type]
                dates=CAP_DATES,
                strike=0.038,
                cap_target=0.04,
                swaption=coterminal(),
                premium=0.01,
                reference=REFERENCE,
            )
