"""Two Gaussian factors, because one cannot decorrelate two rates.

:mod:`tenor.hullwhite` is a real model and has one limitation that calibration
cannot touch. With a single factor every bond price is an affine function of
the same scalar, so ``log P(t, T1)`` and ``log P(t, T2)`` are affine in one
Gaussian and their correlation is **exactly one** for every pair of maturities,
at every parameter setting. The short end and the long end move together,
always. For anything whose value depends on the shape of the curve rather than
its level, that is not a small approximation.

The additive two-factor Gaussian model — G2++ — fixes it without giving up a
single closed form::

    r(t) = x(t) + y(t) + phi(t)
    dx = -a x dt + sigma dW1,   x(0) = 0
    dy = -b y dt + eta dW2,     y(0) = 0
    dW1 dW2 = rho dt

``phi`` never has to be written down, for the same reason ``theta`` never does
in the one-factor case: the whole of the initial curve enters through the bond
price, as a ratio of the curve's own discount factors times a correction that
vanishes at ``t = 0``. So :meth:`G2.curve_error` is **identically** zero rather
than zero to a tolerance — there is nothing being fitted.

**Equal mean reversions collapse the model to Hull-White, exactly.** If
``a == b`` then both factors have the same ``B``, the bond price depends on
``x + y`` alone, and ``x + y`` is itself an Ornstein-Uhlenbeck process with
speed ``a`` and volatility ``sqrt(sigma**2 + eta**2 + 2 rho sigma eta)``. So
the model *is* the one-factor model there, with that effective volatility, and
every formula here must reduce to the corresponding one in
:mod:`tenor.hullwhite`. That is the strongest check available for this module
and it crosses modules rather than checking the algebra against itself; the
tests assert the bond price, the option price and the implied correlation all
reduce, to rounding.

It is also the reason ``a == b`` is allowed rather than refused. A caller who
reaches it has written a one-factor model in two-factor notation, which is a
waste rather than an error, and refusing it would remove the test.

**What the second factor is worth, measured.** At a 0.50 fast speed, a 0.05
slow speed and a correlation of -0.9 between the drivers — an ordinary shape
for a fitted set — the one-year and ten-year zero rates come out correlated
**0.3592** at a one-year horizon, against the one factor's forced 1.0. Further
apart is weaker still: 0.1549 for the six-month against the ten-year.

The decorrelation is the work of the *gap* between the two speeds rather than
of the second factor's existence, and it closes as they meet: holding
everything else, moving the slow speed from 0.05 up towards the fast 0.50 gives
0.3592, 0.3387, 0.4255, 0.8862, 0.9999 and finally exactly 1.0000 at 0.50. Not
monotone — there is a shallow minimum near 0.1 — and the endpoint is the
collapse described above, arrived at numerically rather than assumed.

**And a cap cannot see any of it, exactly rather than approximately.** The
reason is structural: a cap is a strip of options on *single* bonds, so its
price depends only on each :meth:`G2.bond_option_volatility`, which is the
variance of one log bond price. The joint law of two maturities never enters,
so no cap or floor in this module carries information about it.

Measured, that is not a small effect. Refitting ``sigma`` so that a one-year to
ten-year semi-annual cap struck at 3.8% reprices to the same number, seven
values of ``rho`` from -0.9 to 0.9 give cap prices equal to within **2.4e-15
relative** — the same number, to rounding — while the one-year-to-ten-year
zero-rate correlation moves from **0.0674 to 0.9965**. Seven calibrations a cap
market cannot distinguish, describing curves that bend in completely different
ways. That is the quantitative form of the usual advice that caps calibrate
volatility and swaptions calibrate correlation.

**A swaption can see it, because it is an option on a coupon bond**: a sum of
bonds of several maturities, whose variance carries every cross term the cap's
single bonds leave out. :func:`g2_swaption` prices one. Holding a one-year to
ten-year cap at 3.8% fixed to rounding by refitting ``sigma``, as above but
from ``rho = 0``, the payer swaption into the nine-year swap at the same strike
goes from 0.00833 at ``rho = -0.9`` to 0.01967 at ``rho = 0.9``, rising
throughout: more than a factor of two that the cap does not see.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise

from .curve import DiscountCurve
from .daycount import Basis
from .hullwhite import (
    _PANEL_NODES,
    _PANEL_WEIGHTS,
    BadModel,
    CouponBondOption,
    _crossing,
    _swaption_bond,
)
from .options import Payoff, Swaption
from .solve import NoRoot, Root, brent

__all__ = [
    "G2",
    "Correlation",
    "CorrelationFit",
    "FactorMoments",
    "G2Swaption",
    "bond_option",
    "cap_price",
    "caplet",
    "factor_moments",
    "fit_correlation",
    "fit_fast_volatility",
    "forward_factor_means",
    "g2_swaption",
    "simulate_factors",
    "zero_rate_correlation",
]


def _norm_cdf(x: float) -> float:
    """The standard normal distribution function, through ``erfc``."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@dataclass(frozen=True, slots=True)
class FactorMoments:
    """The joint law of ``(x(t), y(t))``, which is all the randomness there is.

    Both factors start at zero and are driven by correlated Brownian motions,
    so each is a centred Gaussian and the pair is jointly normal. Everything
    else in this module is a function of these three numbers.

    Attributes:
        variance_x: ``Var(x(t))``.
        variance_y: ``Var(y(t))``.
        covariance: ``Cov(x(t), y(t))``.
    """

    variance_x: float
    variance_y: float
    covariance: float

    @property
    def correlation(self) -> float:
        """``Corr(x(t), y(t))``, which is ``rho`` only in the long run.

        The instantaneous drivers are correlated at ``rho``, and the integrated
        factors are not: the two mean reversions weight the same history
        differently, so the correlation of the levels is strictly inside
        ``rho`` in absolute value for every finite horizon and approaches a
        limit set by the two speeds rather than reaching ``rho``.
        """
        spread = math.sqrt(self.variance_x * self.variance_y)
        if spread == 0.0:
            return 0.0
        return self.covariance / spread


@dataclass(frozen=True, slots=True)
class G2:
    """The five parameters of the two-factor additive Gaussian model.

    Attributes:
        a: Mean reversion of the first factor, in reciprocal years. Positive.
        sigma: Volatility of the first factor. Non-negative.
        b: Mean reversion of the second factor. Positive.
        eta: Volatility of the second factor. Non-negative.
        rho: Correlation between the two drivers, strictly inside ``(-1, 1)``.

    Raises:
        BadModel: If a speed is not positive, a volatility is negative, or
            ``rho`` is outside the open interval. Note that ``a == b`` is
            permitted: it is the one-factor model written in two-factor
            notation, which is a waste rather than an error, and the tests use
            it to check this module against :mod:`tenor.hullwhite`.
    """

    a: float
    sigma: float
    b: float
    eta: float
    rho: float = 0.0

    def __post_init__(self) -> None:
        for name in ("a", "b"):
            speed = float(getattr(self, name))
            if not math.isfinite(speed) or speed <= 0.0:
                raise BadModel(
                    f"mean reversion {name} must be a positive finite number, got "
                    f"{speed!r}. The zero-reversion limit has a different B(t, T)."
                )
        for name in ("sigma", "eta"):
            volatility = float(getattr(self, name))
            if not math.isfinite(volatility) or volatility < 0.0:
                raise BadModel(
                    f"volatility {name} must be a non-negative finite number, got "
                    f"{volatility!r}"
                )
        if not math.isfinite(self.rho) or not -1.0 < self.rho < 1.0:
            raise BadModel(
                f"rho must lie strictly inside (-1, 1), got {self.rho!r}. At the "
                "endpoints the two drivers are the same Brownian motion up to sign "
                "and the covariance matrix is singular."
            )

    @property
    def effective_volatility(self) -> float:
        """The one-factor volatility this model equals when ``a == b``.

        ``sqrt(sigma**2 + eta**2 + 2 rho sigma eta)``, the volatility of the
        sum of the two drivers. Meaningless unless the speeds agree, and
        exposed because that case is this module's cross-check against
        :mod:`tenor.hullwhite`.
        """
        return math.sqrt(
            self.sigma**2 + self.eta**2 + 2.0 * self.rho * self.sigma * self.eta
        )

    def b_factor(self, speed: float, tenor: float) -> float:
        """``(1 - e**(-speed * tenor)) / speed``, the loading on one factor."""
        if tenor < 0.0:
            raise BadModel(f"a bond tenor cannot be negative, got {tenor!r}")
        return -math.expm1(-speed * tenor) / speed

    def variance_term(self, tenor: float) -> float:
        """``V(t, T)``, the model's own variance of the integrated short rate.

        A function of ``T - t`` alone, which is why the bond price's correction
        term can be written with three evaluations of one function. The three
        pieces are the two factors' own contributions and their cross term, and
        the cross term is the only place ``rho`` appears in a bond price.
        """
        if tenor < 0.0:
            raise BadModel(f"a tenor cannot be negative, got {tenor!r}")
        if tenor == 0.0:
            return 0.0
        a, b, sigma, eta, rho = self.a, self.b, self.sigma, self.eta, self.rho
        first = (sigma * sigma / (a * a)) * (
            tenor
            + (2.0 / a) * math.exp(-a * tenor)
            - (1.0 / (2.0 * a)) * math.exp(-2.0 * a * tenor)
            - 1.5 / a
        )
        second = (eta * eta / (b * b)) * (
            tenor
            + (2.0 / b) * math.exp(-b * tenor)
            - (1.0 / (2.0 * b)) * math.exp(-2.0 * b * tenor)
            - 1.5 / b
        )
        cross = (2.0 * rho * sigma * eta / (a * b)) * (
            tenor
            + math.expm1(-a * tenor) / a
            + math.expm1(-b * tenor) / b
            - math.expm1(-(a + b) * tenor) / (a + b)
        )
        return first + second + cross

    def short_rate_mean(self, curve: DiscountCurve, time: float) -> float:
        """``phi(t)``, the deterministic shift that makes the fit exact.

        Never needed to price anything — the whole initial curve enters
        :meth:`bond_price` as a ratio of discount factors, which is the point
        of writing the model this way — and worth having anyway, because
        ``r(t) = x(t) + y(t) + phi(t)`` is the only sentence that connects the
        two factors to a short rate somebody might want to look at.

        It is the curve's own instantaneous forward plus a convexity term, and
        the convexity term is where the correlation shows up: at a negative
        ``rho`` the shift sits *below* the sum of what the two factors would
        contribute separately.

        Raises:
            BadModel: If ``time`` is negative.
        """
        if not math.isfinite(time) or time < 0.0:
            raise BadModel(f"time must be a non-negative finite number, got {time!r}")
        fast = self.b_factor(self.a, time) * self.a
        slow = self.b_factor(self.b, time) * self.b
        return (
            curve.instantaneous_forward(time)
            + (self.sigma**2 / (2.0 * self.a**2)) * fast * fast
            + (self.eta**2 / (2.0 * self.b**2)) * slow * slow
            + (self.rho * self.sigma * self.eta / (self.a * self.b)) * fast * slow
        )

    def bond_price(
        self,
        curve: DiscountCurve,
        valuation: float,
        maturity: float,
        factor_x: float,
        factor_y: float,
    ) -> float:
        """``P(t, S)`` given both factors at ``t``.

        The curve enters as the ratio of its own discount factors, so at
        ``t = 0`` — where both factors are zero and the variance correction
        telescopes to nothing — this returns the curve's discount factor with
        no error at all. :meth:`curve_error` is the assertion of that.

        Raises:
            BadModel: If ``maturity`` precedes ``valuation`` or either is
                negative.
        """
        if valuation < 0.0:
            raise BadModel(f"the valuation time cannot be negative, got {valuation!r}")
        if maturity < valuation:
            raise BadModel(
                f"a bond maturing at {maturity!r} cannot be priced at {valuation!r}"
            )
        gap = maturity - valuation
        correction = 0.5 * (
            self.variance_term(gap)
            - self.variance_term(maturity)
            + self.variance_term(valuation)
        )
        exponent = (
            correction
            - self.b_factor(self.a, gap) * factor_x
            - self.b_factor(self.b, gap) * factor_y
        )
        ratio = curve.discount_at(maturity) / curve.discount_at(valuation)
        return ratio * math.exp(exponent)

    def curve_error(self, curve: DiscountCurve) -> float:
        """The worst relative error in repricing the curve's own pillars at ``t = 0``.

        Expected to be exactly 0.0, and it is: at ``t = 0`` both factors are
        zero by construction and the three variance terms cancel identically,
        leaving the curve's discount factor multiplied by one. Nothing is
        fitted. A non-zero answer here means the curve's interpolation is not
        what the formula assumes, which is a finding about the curve.
        """
        worst = 0.0
        for time in curve.times:
            if time <= 0.0:
                continue
            expected = curve.discount_at(time)
            got = self.bond_price(curve, 0.0, time, 0.0, 0.0)
            worst = max(worst, abs(got / expected - 1.0))
        return worst

    def bond_option_volatility(self, expiry: float, maturity: float) -> float:
        """``Sigma(T, S)``, the total volatility of the forward bond price.

        The one place the model's randomness enters a bond option, and the one
        place to look when comparing this model with the one-factor one: with
        ``a == b`` this is exactly
        ``HullWhite(a, effective_volatility).bond_volatility(T, S)``, which the
        tests assert.

        Raises:
            BadModel: If either argument is negative or ``maturity`` precedes
                ``expiry``.
        """
        if expiry < 0.0:
            raise BadModel(f"an expiry cannot be negative, got {expiry!r}")
        if maturity < expiry:
            raise BadModel(
                f"a bond maturing at {maturity!r} cannot underlie an option expiring "
                f"at {expiry!r}"
            )
        a, b, sigma, eta, rho = self.a, self.b, self.sigma, self.eta, self.rho
        gap = maturity - expiry
        fast = -math.expm1(-a * gap)
        slow = -math.expm1(-b * gap)
        total = (
            (sigma * sigma / (2.0 * a**3)) * fast * fast * -math.expm1(-2.0 * a * expiry)
            + (eta * eta / (2.0 * b**3)) * slow * slow * -math.expm1(-2.0 * b * expiry)
            + (2.0 * rho * sigma * eta / (a * b * (a + b)))
            * fast
            * slow
            * -math.expm1(-(a + b) * expiry)
        )
        # Non-negative as algebra -- it is a variance -- but the cross term is
        # negative whenever rho is, and a sum of three doubles can land a few
        # units of the last place below zero when the first two are tiny.
        return math.sqrt(max(total, 0.0))


def _two_factor(model: object, calculation: str) -> None:
    """Refuse anything but a :class:`G2` before an attribute is read."""
    if not isinstance(model, G2):
        raise BadModel(
            f"{calculation} is a two-factor G2++ calculation and was given "
            f"a {type(model).__name__}; build a G2(a, sigma, b, eta, rho) for it"
        )


def factor_moments(model: G2, time: float) -> FactorMoments:
    """The joint law of the two factors at ``time``.

    Raises:
        BadModel: If ``time`` is negative.
    """
    _two_factor(model, "factor_moments")
    if not math.isfinite(time) or time < 0.0:
        raise BadModel(f"time must be a non-negative finite number, got {time!r}")
    a, b, sigma, eta, rho = model.a, model.b, model.sigma, model.eta, model.rho
    return FactorMoments(
        variance_x=-sigma * sigma * math.expm1(-2.0 * a * time) / (2.0 * a),
        variance_y=-eta * eta * math.expm1(-2.0 * b * time) / (2.0 * b),
        covariance=-rho * sigma * eta * math.expm1(-(a + b) * time) / (a + b),
    )


@dataclass(frozen=True, slots=True)
class Correlation:
    """The correlation between two zero rates, with the pieces it came from.

    Attributes:
        value: ``Corr(log P(t, T1), log P(t, T2))``, which is also the
            correlation of the two continuously compounded zero rates over
            those spans, since each is the log price divided by a constant.
        horizon: The ``t`` it was measured at.
        first: The earlier maturity.
        second: The later one.
        moments: The factor law at ``t``.
    """

    value: float
    horizon: float
    first: float
    second: float
    moments: FactorMoments


def zero_rate_correlation(
    model: G2, horizon: float, first: float, second: float
) -> Correlation:
    """How correlated two zero rates are at a future date.

    ``log P(t, T)`` is affine in the two factors with maturity-dependent
    loadings, so two maturities give two different linear combinations of the
    same correlated pair, and the correlation between them follows. It does not
    depend on the curve: the curve sets the level of the bond price and the
    factors set every bit of its variation.

    **One factor cannot produce anything but one here.** With a single factor
    both loadings are scalars times the same Gaussian, so the correlation is
    the ratio of a product to the product of absolute values, which is one.
    That is the limitation this model exists to remove, and it is why the only
    honest way to report a number from this function is beside that one.

    Args:
        model: The parameters.
        horizon: When the correlation is measured. Positive; at zero there is
            no randomness yet and no correlation to report.
        first: Maturity of the first bond, after ``horizon``.
        second: Maturity of the second, after ``horizon``.

    Returns:
        A :class:`Correlation`.

    Raises:
        BadModel: If ``horizon`` is not positive, either maturity precedes it,
            or the model has no volatility at all.
    """
    _two_factor(model, "zero_rate_correlation")
    if not math.isfinite(horizon) or horizon <= 0.0:
        raise BadModel(
            f"the horizon must be positive, got {horizon!r}: at zero neither factor "
            "has moved and there is no correlation to report"
        )
    for name, maturity in (("first", first), ("second", second)):
        if not math.isfinite(maturity) or maturity < horizon:
            raise BadModel(
                f"{name} maturity {maturity!r} must be finite and at or after the "
                f"horizon {horizon!r}"
            )
    moments = factor_moments(model, horizon)
    loadings = [
        (
            model.b_factor(model.a, maturity - horizon),
            model.b_factor(model.b, maturity - horizon),
        )
        for maturity in (first, second)
    ]
    variance_x, variance_y, covariance = (
        moments.variance_x,
        moments.variance_y,
        moments.covariance,
    )

    def quadratic(p: tuple[float, float], q: tuple[float, float]) -> float:
        return (
            p[0] * q[0] * variance_x
            + p[1] * q[1] * variance_y
            + (p[0] * q[1] + p[1] * q[0]) * covariance
        )

    spread = math.sqrt(quadratic(loadings[0], loadings[0]) * quadratic(loadings[1], loadings[1]))
    if spread == 0.0:
        raise BadModel(
            "both bonds have zero variance at this horizon, which means both "
            "volatilities are zero or both maturities equal the horizon; there is "
            "no correlation to report"
        )
    value = quadratic(loadings[0], loadings[1]) / spread
    return Correlation(
        value=min(max(value, -1.0), 1.0),
        horizon=horizon,
        first=first,
        second=second,
        moments=moments,
    )


def bond_option(
    curve: DiscountCurve,
    model: G2,
    *,
    expiry: float,
    maturity: float,
    strike: float,
    payoff: Payoff = Payoff.PAYER,
) -> float:
    """A European option on a zero-coupon bond, in closed form.

    The forward bond price is lognormal under the ``T``-forward measure with a
    total volatility of :meth:`G2.bond_option_volatility`, so this is Black's
    formula on it.

    The ``payoff`` convention is :func:`tenor.hullwhite.zero_bond_option`'s,
    deliberately: :attr:`~tenor.options.Payoff.PAYER` is the *put* on the bond,
    because that is what a payer swaption decomposes into. Writing this
    function with its own more obvious ``call``/``put`` flag was the first
    version, and it meant the same call against the two models in this package
    returned opposite options — which the cross-check caught by disagreeing
    with Hull-White by exactly the parity amount at every parameter setting.
    One convention per package is worth more than a readable argument name.

    Put-call parity is an identity in the model's algebra —
    ``call - put = P(0,S) - K P(0,T)`` — which makes it the cheapest check that
    both branches share the same volatility, and it is asserted in the tests.

    Args:
        curve: The initial curve.
        model: The parameters.
        expiry: Option expiry, in years. Non-negative.
        maturity: Bond maturity, at or after ``expiry``.
        strike: Strike *bond price*. Positive.
        payoff: ``PAYER`` for the put on the bond, ``RECEIVER`` for the call.

    Returns:
        The present value, per unit of notional.

    Raises:
        BadModel: If the dates are out of order or the strike is not positive.
    """
    _two_factor(model, "bond_option")
    if not math.isfinite(strike) or strike <= 0.0:
        raise BadModel(f"a bond option strike must be positive, got {strike!r}")
    total = model.bond_option_volatility(expiry, maturity)
    near = curve.discount_at(expiry)
    far = curve.discount_at(maturity)
    call = payoff is Payoff.RECEIVER
    if total == 0.0:
        # No randomness: the forward bond price is known and the option is
        # worth its discounted intrinsic value. Reached by a zero-volatility
        # model and by a zero expiry, and both are the same statement.
        intrinsic = far - strike * near
        return max(intrinsic, 0.0) if call else max(-intrinsic, 0.0)
    moneyness = math.log(far / (strike * near)) / total + 0.5 * total
    if call:
        return far * _norm_cdf(moneyness) - strike * near * _norm_cdf(moneyness - total)
    return strike * near * _norm_cdf(total - moneyness) - far * _norm_cdf(-moneyness)


def caplet(
    curve: DiscountCurve,
    model: G2,
    *,
    start: float,
    end: float,
    strike: float,
    accrual: float | None = None,
    floor: bool = False,
) -> float:
    """A caplet or floorlet, as the bond option it is.

    A caplet on the simple rate over ``[start, end]`` pays
    ``accrual * max(L - K, 0)`` at ``end``, and
    ``(1 + accrual K) max(1 / (1 + accrual K) - P(start, end), 0)`` is the same
    payoff seen at ``start``. So a caplet is a *put* on the zero-coupon bond
    maturing at ``end``, struck at ``1 / (1 + accrual K)``, in a quantity of
    ``1 + accrual K`` — exact, not an approximation, and the reason this model
    prices caps in closed form while a swaption still needs an integral.

    Args:
        curve: The initial curve.
        model: The parameters.
        start: When the rate is fixed and the bond option expires.
        end: When the rate pays.
        strike: The cap rate, as a simple rate.
        accrual: Year fraction of the period. Defaults to ``end - start``,
            which is the right default only for an actual/actual-like
            convention; pass the day count's own figure otherwise.
        floor: Price the floorlet instead.

    Returns:
        The present value, per unit of notional.

    Raises:
        BadModel: If the dates are out of order, or the strike makes the
            equivalent bond strike non-positive.
    """
    _two_factor(model, "caplet")
    if end <= start:
        raise BadModel(f"a caplet's period must have positive length, got [{start}, {end}]")
    span = (end - start) if accrual is None else float(accrual)
    if not math.isfinite(span) or span <= 0.0:
        raise BadModel(f"the accrual factor must be positive, got {span!r}")
    quantity = 1.0 + span * strike
    if quantity <= 0.0:
        raise BadModel(
            f"a strike of {strike!r} over an accrual of {span!r} gives 1 + accrual * "
            f"strike = {quantity!r}; the equivalent bond strike is undefined there"
        )
    equivalent = 1.0 / quantity
    return quantity * bond_option(
        curve,
        model,
        expiry=start,
        maturity=end,
        strike=equivalent,
        payoff=Payoff.RECEIVER if floor else Payoff.PAYER,
    )


def cap_price(
    curve: DiscountCurve,
    model: G2,
    *,
    dates: Sequence[float],
    strike: float,
    accruals: Sequence[float] | None = None,
    floor: bool = False,
) -> float:
    """A cap or floor, as the strip of caplets it is.

    Args:
        curve: The initial curve.
        model: The parameters.
        dates: Period boundaries, ascending, at least two. The first period
            runs from ``dates[0]`` to ``dates[1]``.
        strike: The cap rate.
        accruals: Year fractions, one per period. Defaults to the date gaps.
        floor: Price the floor instead.

    Returns:
        The present value, per unit of notional.

    Raises:
        BadModel: If fewer than two dates are given, the dates are not
            ascending, or the accrual count does not match.
    """
    _two_factor(model, "cap_price")
    if len(dates) < 2:
        raise BadModel(f"a cap needs at least two dates, got {len(dates)}")
    spans: Sequence[float] | None = accruals
    if spans is not None and len(spans) != len(dates) - 1:
        raise BadModel(
            f"{len(dates)} dates make {len(dates) - 1} periods but {len(spans)} "
            "accrual factors were given"
        )
    total = 0.0
    for index in range(len(dates) - 1):
        total += caplet(
            curve,
            model,
            start=dates[index],
            end=dates[index + 1],
            strike=strike,
            accrual=None if spans is None else spans[index],
            floor=floor,
        )
    return total


def simulate_factors(
    model: G2, horizon: float, *, paths: int, seed: int = 0
) -> list[tuple[float, float]]:
    """Draw ``(x(T), y(T))`` exactly, from the terminal law rather than a scheme.

    The pair is jointly normal with known moments, so there is no discretisation
    to get wrong and no step count to choose: a Cholesky factor of the exact
    covariance applied to independent standard normals is the terminal law, not
    an approximation to it. That is what makes this usable as an independent
    check on the closed forms — a simulation that shared their algebra would
    only confirm the arithmetic.

    The normals come from the standard library's Mersenne Twister through
    ``random.Random``, seeded, so a disagreement is reproducible.

    Args:
        model: The parameters.
        horizon: When to draw. Non-negative.
        paths: How many draws. Positive.
        seed: Seed for the generator.

    Returns:
        One ``(x, y)`` pair per path.

    Raises:
        BadModel: If ``paths`` is not positive, or ``horizon`` is negative.
    """
    _two_factor(model, "simulate_factors")
    if paths <= 0:
        raise BadModel(f"paths must be a positive number of draws, got {paths!r}")
    moments = factor_moments(model, horizon)
    generator = random.Random(seed)
    first_scale = math.sqrt(moments.variance_x)
    if first_scale == 0.0:
        # No first factor at all, so nothing to condition on; the second is
        # independent of it by construction.
        second_scale = math.sqrt(moments.variance_y)
        return [(0.0, second_scale * generator.gauss(0.0, 1.0)) for _ in range(paths)]
    loading = moments.covariance / first_scale
    residual = moments.variance_y - loading * loading
    # Negative only by rounding, and only when the pair is near-singular.
    residual_scale = math.sqrt(max(residual, 0.0))
    draws = []
    for _ in range(paths):
        first = generator.gauss(0.0, 1.0)
        second = generator.gauss(0.0, 1.0)
        draws.append((first_scale * first, loading * first + residual_scale * second))
    return draws


def fit_fast_volatility(
    curve: DiscountCurve,
    model: G2,
    *,
    dates: Sequence[float],
    strike: float,
    target: float,
    accruals: Sequence[float] | None = None,
    floor: bool = False,
    upper: float = 1.0,
    nodes: int = 80,
) -> Root:
    """Solve for the fast factor's ``sigma`` that reprices a cap to ``target``.

    Everything else in ``model`` is held, including ``rho``, which is what
    makes this the tool for the identification question: run it across ``rho``
    and the cap price stays put while the correlation structure does not.

    **A cap price is not monotone in ``sigma``, and a bisection that assumes it
    is will fail silently.** The bond option variance is
    ``sigma**2 A + eta**2 B + 2 rho sigma eta C`` with ``A``, ``B``, ``C``
    positive, so at a negative ``rho`` it is a parabola in ``sigma`` with a
    minimum at ``-rho eta C / A``, strictly inside the domain. Raising
    ``sigma`` from zero there *lowers* the cap. A plain bisection from a floor
    to a ceiling then converges to the floor and returns a price a third away
    from the target while reporting success, which is how this was found.

    So the bracket is searched for rather than assumed: the price is evaluated
    on a geometric grid and the first interval where it crosses ``target`` from
    below is handed to Brent. That picks the upper branch, which is the
    economically sensible root — the one where more volatility means a dearer
    cap.

    Args:
        curve: The initial curve.
        model: The parameters, whose ``sigma`` is replaced by the answer.
        dates: Period boundaries, as for :func:`cap_price`.
        strike: The cap rate.
        target: The price to match.
        accruals: Year fractions, as for :func:`cap_price`.
        floor: Fit a floor instead.
        upper: Largest ``sigma`` to consider.
        nodes: Grid resolution for the bracket search.

    Returns:
        A :class:`~tenor.solve.Root`, whose ``value`` is the fitted ``sigma``.

    Raises:
        NoRoot: If the price never reaches ``target`` from below on
            ``(0, upper]``. The message carries the cheapest price available,
            because an unreachable target is a statement about the quote.
        BadModel: If ``upper`` or ``nodes`` are out of range.
    """
    _two_factor(model, "fit_fast_volatility")
    if not math.isfinite(upper) or upper <= 0.0:
        raise BadModel(f"upper must be finite and positive, got {upper!r}")
    if nodes < 3:
        raise BadModel(f"nodes must be at least 3, got {nodes!r}")

    def price_at(sigma: float) -> float:
        trial = G2(a=model.a, sigma=sigma, b=model.b, eta=model.eta, rho=model.rho)
        return cap_price(
            curve, trial, dates=dates, strike=strike, accruals=accruals, floor=floor
        )

    floor_sigma = upper * 1e-9
    grid = [
        floor_sigma * (upper / floor_sigma) ** (index / (nodes - 1)) for index in range(nodes)
    ]
    prices = [price_at(sigma) for sigma in grid]
    for index in range(nodes - 1):
        if prices[index] < target <= prices[index + 1]:
            return brent(lambda sigma: price_at(sigma) - target, grid[index], grid[index + 1])
    raise NoRoot(
        f"no fast volatility in (0, {upper!r}] reprices this to {target!r} from below. "
        f"The cheapest price on the grid is {min(prices)!r} and the dearest is "
        f"{max(prices)!r}. A cap price is not monotone in sigma at a negative rho, "
        "so a target below the cheapest attainable price is unreachable however the "
        "search is widened."
    )


# -- European swaptions --------------------------------------------------------

#: Standard deviations either side of the mean that the integrals cover. The
#: Gaussian mass outside ten is below 1e-23, far under anything a price can
#: carry.
_WIDTH = 10.0

#: Panels of the composite Gauss-Legendre rule over the conditioning factor.
_OUTER_PANELS = 24

#: Panels of the plane route's inner rule, before the exercise boundary is
#: added as one more edge.
_INNER_PANELS = 16


def forward_factor_means(model: G2, expiry: float) -> tuple[float, float]:
    """``E[x(T)]`` and ``E[y(T)]`` under the measure whose numeraire pays at ``T``.

    Both factors are centred under the risk-neutral measure and are not under
    this one: taking the bond maturing at ``T`` as numeraire adds to each
    factor's drift its covariance with that bond's log price, which pulls both
    means below zero. Each mean has an own term and a cross term, and the cross
    term is the only place ``rho`` enters; the variances are unchanged by the
    change of measure, so :func:`factor_moments` still gives them.

    These two numbers are the whole of what makes a swaption priced on this
    measure consistent with the curve: with them,
    ``P(0, T) E[P(T, S)] = P(0, S)`` for every ``S``, which the tests assert by
    integration rather than by algebra.

    Raises:
        BadModel: If ``expiry`` is negative or not finite.
    """
    _two_factor(model, "forward_factor_means")
    if not math.isfinite(expiry) or expiry < 0.0:
        raise BadModel(f"an expiry must be a non-negative finite number, got {expiry!r}")
    a, b, sigma, eta, rho = model.a, model.b, model.sigma, model.eta, model.rho

    def own(speed: float) -> float:
        # int_0^T e^(-k v) (1 - e^(-k v)) / k dv, times k
        return -math.expm1(-speed * expiry) / speed + math.expm1(-2.0 * speed * expiry) / (
            2.0 * speed
        )

    def cross(speed: float, other: float) -> float:
        # int_0^T e^(-k v) (1 - e^(-m v)) dv
        return -math.expm1(-speed * expiry) / speed + math.expm1(
            -(speed + other) * expiry
        ) / (speed + other)

    mean_x = -(sigma * sigma / a) * own(a) - (rho * sigma * eta / b) * cross(a, b)
    mean_y = -(eta * eta / b) * own(b) - (rho * sigma * eta / a) * cross(b, a)
    return mean_x, mean_y


@dataclass(frozen=True, slots=True)
class G2Swaption:
    """A swaption as G2++ sees it, and the price both routes give.

    Attributes:
        option: The coupon bond option the swaption is equivalent to, built by
            the same code :func:`tenor.hullwhite.swaption_price` uses, so the
            two models cannot disagree about the dates.
        integral: The conditional route: closed form in one factor given the
            other, integrated over the other. ``None`` where the bond has a
            negative flow, because the closed form needs one exercise boundary
            per conditioning value and a mid-curve swap does not promise one.
        quadrature: The two-dimensional integral of the payoff itself.
    """

    option: CouponBondOption
    integral: float | None
    quadrature: float

    @property
    def price(self) -> float:
        """The conditional route where it applies, the plane integral otherwise."""
        return self.quadrature if self.integral is None else self.integral

    @property
    def gap(self) -> float:
        """Relative disagreement between the two routes, or 0.0 with only one."""
        if self.integral is None or self.quadrature == 0.0:
            return 0.0
        return self.integral / self.quadrature - 1.0


@dataclass(frozen=True, slots=True)
class _Layout:
    """The bond at expiry as an affine-exponential function of the two factors.

    ``P(T, t_i) = A_i exp(-B_a(t_i - T) x - B_b(t_i - T) y)``, so the bond is
    ``sum(weights[i] * exp(-outer_loads[i] u - inner_loads[i] w))`` once the
    factors are relabelled: the *inner* one is integrated in closed form or
    split at the exercise boundary, and must have variance; the *outer* one is
    integrated numerically and may have none.
    """

    discount: float
    weights: tuple[float, ...]
    outer_loads: tuple[float, ...]
    inner_loads: tuple[float, ...]
    outer_mean: float
    outer_deviation: float
    inner_mean: float
    slope: float
    inner_deviation: float


def _layout(curve: DiscountCurve, model: G2, bond: CouponBondOption) -> _Layout | None:
    """Arrange the bond for integration, or ``None`` if nothing is random."""
    expiry = bond.expiry
    weights = tuple(
        flow.amount * model.bond_price(curve, expiry, flow.time, 0.0, 0.0)
        for flow in bond.flows
    )
    fast = tuple(model.b_factor(model.a, flow.time - expiry) for flow in bond.flows)
    slow = tuple(model.b_factor(model.b, flow.time - expiry) for flow in bond.flows)
    moments = factor_moments(model, expiry)
    mean_x, mean_y = forward_factor_means(model, expiry)
    # The second factor is the inner one whenever it moves at all; otherwise
    # the roles swap, so a model with eta = 0 still has an inner factor with a
    # density and a kink that can be split at.
    if moments.variance_y > 0.0:
        outer = (mean_x, moments.variance_x, fast)
        inner = (mean_y, moments.variance_y, slow)
    elif moments.variance_x > 0.0:
        outer = (mean_y, moments.variance_y, slow)
        inner = (mean_x, moments.variance_x, fast)
    else:
        return None
    outer_mean, outer_variance, outer_loads = outer
    inner_mean, inner_variance, inner_loads = inner
    if outer_variance > 0.0:
        slope = moments.covariance / outer_variance
        conditional = inner_variance - moments.covariance * slope
    else:
        slope = 0.0
        conditional = inner_variance
    return _Layout(
        discount=curve.discount_at(expiry),
        weights=weights,
        outer_loads=outer_loads,
        inner_loads=inner_loads,
        outer_mean=outer_mean,
        outer_deviation=math.sqrt(outer_variance),
        inner_mean=inner_mean,
        slope=slope,
        # Positive as algebra -- |Corr(x(T), y(T))| < |rho| < 1 -- and guarded
        # only against the last-place residue of the subtraction.
        inner_deviation=math.sqrt(max(conditional, 0.0)),
    )


def _intrinsic(curve: DiscountCurve, model: G2, bond: CouponBondOption) -> float:
    """The option's value when neither factor moves: its discounted intrinsic."""
    value = sum(
        flow.amount * model.bond_price(curve, bond.expiry, flow.time, 0.0, 0.0)
        for flow in bond.flows
    )
    sign = -1.0 if bond.payoff is Payoff.PAYER else 1.0
    return curve.discount_at(bond.expiry) * max(sign * (value - bond.strike), 0.0)


def _by_conditioning(curve: DiscountCurve, model: G2, bond: CouponBondOption) -> float | None:
    """Closed form in the inner factor given the outer, integrated over the outer.

    Given the outer factor at ``u``, the inner one is Gaussian with mean
    ``m(u)`` and deviation ``s``, and the bond is a sum of exponentials in it,
    which crosses the strike at most once for a swaption (see
    :func:`_crossing`). The exercise region is then a half-line, each term's
    truncated exponential moment is a normal distribution function, and what
    is left is one integral over ``u`` of a conditional expectation -- smooth,
    because the payoff's kink has been integrated away exactly, so a Gauss rule
    converges on it.

    ``None`` where some conditioning value admits more than one crossing.
    """
    layout = _layout(curve, model, bond)
    if layout is None:
        return _intrinsic(curve, model, bond)
    deviation = layout.inner_deviation
    if deviation == 0.0:
        return None
    strike = bond.strike
    call = bond.payoff is Payoff.RECEIVER
    loads = layout.inner_loads
    shifts = [load * deviation * deviation for load in loads]

    def conditional(outer: float) -> float | None:
        mean = layout.inner_mean + layout.slope * (outer - layout.outer_mean)
        coefficients = [
            weight * math.exp(-load * outer)
            for weight, load in zip(layout.weights, layout.outer_loads, strict=True)
        ]
        crossing = _crossing(coefficients, loads, strike, mean, deviation)
        if crossing is None:
            return None
        edge = crossing.edge
        # The call is exercised where bond - strike is positive, the put where
        # it is negative; either way the region is one side of the edge.
        upper = crossing.rising == call
        total = 0.0
        for coefficient, load, shift in zip(coefficients, loads, shifts, strict=True):
            moment = coefficient * math.exp(-load * mean + 0.5 * load * shift)
            if upper:
                total += moment * _norm_cdf((mean - shift - edge) / deviation)
            else:
                total += moment * _norm_cdf((edge - mean + shift) / deviation)
        mass = _norm_cdf((mean - edge) / deviation if upper else (edge - mean) / deviation)
        expected = total - strike * mass
        return expected if call else -expected

    spread = layout.outer_deviation
    if spread == 0.0:
        single = conditional(layout.outer_mean)
        return None if single is None else layout.discount * single
    total = 0.0
    for left, right in pairwise(
        -_WIDTH + 2.0 * _WIDTH * index / _OUTER_PANELS for index in range(_OUTER_PANELS + 1)
    ):
        half, middle = 0.5 * (right - left), 0.5 * (right + left)
        for node, weight in zip(_PANEL_NODES, _PANEL_WEIGHTS, strict=True):
            standard = middle + half * node
            value = conditional(layout.outer_mean + spread * standard)
            if value is None:
                return None
            density = math.exp(-0.5 * standard * standard) / math.sqrt(2.0 * math.pi)
            total += weight * half * density * value
    return layout.discount * total


def _by_plane(curve: DiscountCurve, model: G2, bond: CouponBondOption) -> float:
    """The payoff itself, integrated over both factors.

    No closed form anywhere: at each node of the outer rule the bond is
    evaluated on an inner rule and the payoff taken there, so the only things
    this shares with :func:`_by_conditioning` are the factor law and the
    location of the crossing. The crossing is added to the inner rule as a
    panel edge, because a Gauss rule straddling the kink of a payoff converges
    slowly: without it a mid-curve price was 8.8e-05 relative from its
    converged value at this mesh, and refining the mesh closed that only
    erratically.
    """
    layout = _layout(curve, model, bond)
    if layout is None:
        return _intrinsic(curve, model, bond)
    sign = -1.0 if bond.payoff is Payoff.PAYER else 1.0
    strike = bond.strike
    deviation = layout.inner_deviation
    inner_edges = [
        -_WIDTH + 2.0 * _WIDTH * index / _INNER_PANELS for index in range(_INNER_PANELS + 1)
    ]
    root_two_pi = math.sqrt(2.0 * math.pi)

    def inner(outer: float) -> float:
        mean = layout.inner_mean + layout.slope * (outer - layout.outer_mean)
        coefficients = [
            weight * math.exp(-load * outer)
            for weight, load in zip(layout.weights, layout.outer_loads, strict=True)
        ]
        edges = inner_edges
        if deviation > 0.0:
            crossing = _crossing(coefficients, layout.inner_loads, strike, mean, deviation)
            if crossing is not None:
                kink = (crossing.edge - mean) / deviation
                if -_WIDTH < kink < _WIDTH:
                    edges = sorted([*inner_edges, kink])
        total = 0.0
        for left, right in pairwise(edges):
            half, middle = 0.5 * (right - left), 0.5 * (right + left)
            if half == 0.0:
                continue
            for node, weight in zip(_PANEL_NODES, _PANEL_WEIGHTS, strict=True):
                standard = middle + half * node
                level = mean + deviation * standard
                value = sum(
                    c * math.exp(-load * level)
                    for c, load in zip(coefficients, layout.inner_loads, strict=True)
                )
                payoff = max(sign * (value - strike), 0.0)
                if payoff:
                    total += weight * half * payoff * math.exp(-0.5 * standard * standard)
        return total / root_two_pi

    spread = layout.outer_deviation
    if spread == 0.0:
        return layout.discount * inner(layout.outer_mean)
    total = 0.0
    for left, right in pairwise(
        -_WIDTH + 2.0 * _WIDTH * index / _OUTER_PANELS for index in range(_OUTER_PANELS + 1)
    ):
        half, middle = 0.5 * (right - left), 0.5 * (right + left)
        for node, weight in zip(_PANEL_NODES, _PANEL_WEIGHTS, strict=True):
            standard = middle + half * node
            density = math.exp(-0.5 * standard * standard) / root_two_pi
            total += weight * half * density * inner(layout.outer_mean + spread * standard)
    return layout.discount * total


def g2_swaption(
    curve: DiscountCurve,
    model: G2,
    option: Swaption,
    reference: date,
    basis: Basis = Basis.ACT_365F,
) -> G2Swaption:
    """Price a European swaption under G2++, by both routes where both apply.

    The instrument that a cap is not. A swaption is an option on a *coupon*
    bond, a weighted sum of bonds of different maturities, so its price depends
    on how those maturities move together, and that is the one thing the
    second factor changes. Every cap in this module is blind to ``rho`` once
    ``sigma`` is refitted; a swaption on the same dates is not.

    The swap is read off the option's own schedule by the same code Hull-White
    uses, so the frequency, basis, calendar, rolling rule and the treatment of
    a forward-starting swap are identical in both models. Only the single-curve
    case is modelled, as there.

    **Two routes.** The conditional route integrates one factor in closed form
    given the other, solving the exercise boundary at each conditioning value;
    it needs a bond with positive flows. The plane route integrates the payoff
    over both factors with no closed form at all, and is the only route for a
    mid-curve swap, whose notional exchange is a negative flow.

    **With equal speeds this is Hull-White exactly**, at
    :attr:`G2.effective_volatility`, and the tests hold it to that for payers
    and receivers in and out of the money -- a check against another module,
    which is worth more than any check of this one against itself.

    Args:
        curve: The initial curve, used for discounting and for the drift fit.
        model: The parameters.
        option: The swaption.
        reference: Valuation date. Times are measured from here.
        basis: Day count for converting dates to times.

    Returns:
        A :class:`G2Swaption` carrying both prices.

    Raises:
        BadModel: If ``model`` is not a :class:`G2`, the expiry is not after the
            reference date, or the swap's last payment does not outlive it.
    """
    _two_factor(model, "g2_swaption")
    bond = _swaption_bond(option, reference, basis)
    return G2Swaption(
        option=bond,
        integral=_by_conditioning(curve, model, bond),
        quadrature=_by_plane(curve, model, bond),
    )


# -- calibrating the correlation -----------------------------------------------

#: The driver correlations the scan for a bracket covers. Strictly inside the
#: open interval the model allows, and far enough from its ends that the
#: covariance matrix of the drivers is not near singular.
_RHO_LIMIT = 0.96

#: Half-width of the central difference for the identification slope. The
#: fitted volatility is solved to 1e-14, so the noise this divides is ~1e-10
#: of the slope, and the curvature error is below that at this width.
_SLOPE_STEP = 1e-4

#: Halvings when locating the edge of the correlations at which a cap can be
#: reached. Forty takes a grid interval of 0.16 below 1.5e-13.
_EDGE_HALVINGS = 40


@dataclass(frozen=True, slots=True)
class CorrelationFit:
    """A two-factor model fitted to a cap and a swaption together.

    Attributes:
        model: The fit: ``rho`` solved, ``sigma`` refitted to the cap at that
            ``rho``, and ``a``, ``b``, ``eta`` as given.
        cap: The cap's price under :attr:`model`.
        swaption: The swaption's price under :attr:`model`.
        slope: How much the premium moves per unit of ``rho`` along the set of
            models that all reprice the cap, at the answer. The measure of how
            well the premium identifies the correlation there: a small slope
            means a small premium error is a large ``rho`` error.
        crossings: How many times the scan saw the premium crossed. One means
            the answer is unique on the scan's grid; more means the first was
            taken and others exist.
        root: The solve for ``rho``.
    """

    model: G2
    cap: float
    swaption: float
    slope: float
    crossings: int
    root: Root


def _reach_edge(
    reached: Callable[[float], float | None], *, inside: float, outside: float
) -> tuple[float, float]:
    """The reachable correlation nearest the edge between ``inside`` and ``outside``.

    Bisects on whether the cap can be reached, and returns the last point at
    which it could, with the premium there. At the edge the cap target is the
    cheapest price that correlation attains, so the two volatilities that
    reach it have met and the premium is continuous up to it.
    """
    value = reached(inside)
    if value is None:
        raise ValueError(f"the cap must be reachable at rho {inside!r}")
    for _ in range(_EDGE_HALVINGS):
        if inside == outside:
            break
        middle = 0.5 * (inside + outside)
        if middle in (inside, outside):
            break
        trial = reached(middle)
        if trial is None:
            outside = middle
        else:
            inside, value = middle, trial
    return inside, value


def _lower_branch_note(
    cap_target: float, slow: float, runs: list[list[tuple[float, float]]]
) -> str:
    """What the refusal did not search, said only where there is something there."""
    if cap_target >= slow:
        return ""
    return (
        f". The cap is below the slow factor's own price of {slow!r}, so wherever it "
        "can be reached at a negative rho a smaller fast volatility reprices it too; "
        "models on that lower branch are not searched, and a premium one of them "
        "produces is refused here"
    )


def fit_correlation(
    curve: DiscountCurve,
    model: G2,
    *,
    dates: Sequence[float],
    strike: float,
    cap_target: float,
    swaption: Swaption,
    premium: float,
    reference: date,
    accruals: Sequence[float] | None = None,
    floor: bool = False,
    basis: Basis = Basis.ACT_365F,
    nodes: int = 13,
) -> CorrelationFit:
    """Solve for ``rho`` so that a cap and a swaption both reprice.

    Every trial correlation is paired with the fast volatility that reprices
    the cap there, so the search runs along the set of models the cap cannot
    tell apart and asks the swaption to choose among them. That set is where
    the module's own measurement says the cap leaves the freedom, so the
    division of labour is the one the market practice describes: the cap
    fixes the volatility, the swaption the correlation.

    **The swaption identifies a negative correlation far better than a
    positive one.** As ``rho`` rises along the ridge the refitted fast
    volatility falls towards nothing and the slow factor carries the cap
    alone, so the swaption's price flattens out: on the test curve the premium
    moves about 540 times less between 0.8 and 0.96 than between -0.96 and
    -0.8. :attr:`CorrelationFit.slope` reports this at the answer rather than
    leaving the caller to find out from a fit that will not hold still.

    The bracket is found by scanning ``nodes`` correlations across
    ``[-0.96, 0.96]``. A correlation at which the cap cannot be reached is
    skipped rather than treated as an error, because a cap price is not
    monotone in ``sigma`` at a negative ``rho`` and some targets are below
    the cheapest attainable price there; that is a fact about the quote.

    **Where the reachable correlations end between two nodes, the end is
    scanned too.** A cap below the slow factor's own price can be reached
    only up to some correlation, which almost never falls on a node, and a
    root between the last reachable node and that end has nothing on its far
    side to bracket it. So the end is located by bisection and added to the
    scan, and no bracket spans a correlation the cap cannot be reached at.
    The slope at an answer near the end is taken on one side rather than
    asking for a fit beyond it.

    **Only the upper branch is searched.** Every refit takes the larger of the
    volatilities that reprice the cap, as :func:`fit_fast_volatility` does.
    Below the slow factor's price a smaller one reprices it as well, and a
    model on that lower branch is not returned; when the cap is in that
    region the refusal says so rather than claiming no model fits.

    Args:
        curve: The initial curve.
        model: The parameters; ``a``, ``b`` and ``eta`` are held, and ``sigma``
            and ``rho`` are what is fitted.
        dates: The cap's period boundaries, as for :func:`cap_price`.
        strike: The cap rate.
        cap_target: The cap's price.
        swaption: The swaption.
        premium: Its price.
        reference: Valuation date for the swaption.
        accruals: The cap's year fractions, as for :func:`cap_price`.
        floor: The target is a floor's price rather than a cap's.
        basis: Day count for the swaption's times.
        nodes: Correlations in the bracket scan, at least 3.

    Returns:
        A :class:`CorrelationFit`.

    Raises:
        BadModel: If ``premium`` is not a positive finite number, ``nodes``
            is below 3, or ``model`` is not a :class:`G2`.
        NoRoot: If no correlation on the scan reaches the premium along the
            upper branch. The message carries the range those fits do attain,
            and names the lower branch when the cap is cheap enough to have
            one.
    """
    _two_factor(model, "fit_correlation")
    if not math.isfinite(premium) or premium <= 0.0:
        raise BadModel(f"a swaption premium must be positive and finite, got {premium!r}")
    if nodes < 3:
        raise BadModel(f"nodes must be at least 3, got {nodes!r}")

    def fitted(rho: float) -> G2:
        template = G2(a=model.a, sigma=model.sigma, b=model.b, eta=model.eta, rho=rho)
        sigma = fit_fast_volatility(
            curve,
            template,
            dates=dates,
            strike=strike,
            target=cap_target,
            accruals=accruals,
            floor=floor,
        ).value
        return G2(a=model.a, sigma=sigma, b=model.b, eta=model.eta, rho=rho)

    def price(rho: float) -> float:
        return g2_swaption(curve, fitted(rho), swaption, reference, basis).price

    def reached(rho: float) -> float | None:
        try:
            return price(rho)
        except NoRoot:
            return None

    grid = [-_RHO_LIMIT + 2.0 * _RHO_LIMIT * index / (nodes - 1) for index in range(nodes)]
    values = [reached(rho) for rho in grid]
    if all(value is None for value in values):
        raise NoRoot(
            f"the cap price {cap_target!r} is not reachable from below at any of "
            f"{nodes} correlations in [-{_RHO_LIMIT}, {_RHO_LIMIT}], so there is no "
            "set of fits for the swaption to choose among"
        )

    # The correlations at which the cap can be reached form runs of grid
    # points. A run ends somewhere between its last node and the first node
    # that cannot be reached, and a root in that stretch has no node on its
    # far side to bracket it, so each end is located and scanned as a point of
    # its own.
    runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for index, (rho, value) in enumerate(zip(grid, values, strict=True)):
        if value is None:
            if current:
                current.append(_reach_edge(reached, inside=current[-1][0], outside=rho))
                runs.append(current)
                current = []
            continue
        if not current and index > 0:
            current.append(_reach_edge(reached, inside=rho, outside=grid[index - 1]))
        current.append((rho, value))
    if current:
        runs.append(current)

    # A grid point that hits the premium exactly is a crossing on its own; a
    # pairwise scan that only looks for a strict sign change cannot see it.
    # No pair spans two runs: between them lies a correlation at which the cap
    # cannot be reached and the premium is not defined.
    brackets: list[tuple[float, float, float, float]] = []
    for run in runs:
        start, end = run[0][0], run[-1][0]
        brackets.extend((rho, rho, start, end) for rho, value in run if value == premium)
        for (left, low), (right, high) in pairwise(run):
            if (low - premium) * (high - premium) < 0.0:
                brackets.append((left, right, start, end))
    if not brackets:
        attained = [value for run in runs for _, value in run]
        slow = cap_price(
            curve,
            G2(a=model.a, sigma=0.0, b=model.b, eta=model.eta, rho=0.0),
            dates=dates,
            strike=strike,
            accruals=accruals,
            floor=floor,
        )
        raise NoRoot(
            f"no correlation reaches a premium of {premium!r} along the fits that take "
            f"the upper of the volatilities repricing the cap: they attain "
            f"{min(attained)!r} to {max(attained)!r} across rho in "
            f"[{runs[0][0][0]:.6g}, {runs[-1][-1][0]:.6g}]"
            + _lower_branch_note(cap_target, slow, runs)
        )
    brackets.sort()
    left, right, start, end = brackets[0]
    if left == right:
        root = Root(left, 0.0, 0, (left, right))
    else:
        root = brent(lambda rho: price(rho) - premium, left, right, tolerance=1e-12)
    answer = fitted(root.value)
    # The difference stays inside the run, so it never asks for a fit at a
    # correlation the cap cannot be reached at.
    low = max(root.value - _SLOPE_STEP, start)
    high = min(root.value + _SLOPE_STEP, end)
    slope = (price(high) - price(low)) / (high - low)
    return CorrelationFit(
        model=answer,
        cap=cap_price(curve, answer, dates=dates, strike=strike, accruals=accruals, floor=floor),
        swaption=g2_swaption(curve, answer, swaption, reference, basis).price,
        slope=slope,
        crossings=len(brackets),
        root=root,
    )
