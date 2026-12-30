"""A command line over a file of quotes.

Every convention in this library is an argument with a name rather than a
default, and a command line that quietly picked one would undo six phases of
being careful about exactly that. So ``--basis`` is required wherever a day
count decides the answer, and a quote file line that omits a convention is
rejected rather than filled in.

The quote file is one instrument per line, whitespace separated, ``#`` starting
a comment:

    deposit  2021-07-05  0.0035  ACT/360
    future   2021-09-15  2021-12-15  99.55  ACT/360  [convexity]
    swap     2031-01-06  0.0195    [frequency]  [basis]

Dates are ISO. The start date of a deposit or a swap is the curve's reference
date; a future carries both of its own, since it does not start today.

``multicurve`` takes a second file in the same shape, of quotes on the index
being forecast rather than on the curve being discounted:

    forward  2026-01-15  2026-04-15  0.0330   [basis]
    swap     2036-01-15  0.0390
    basis    2031-01-15  0.0008    [flat frequency]

A ``forward`` is one period of the index. A ``swap`` is a par rate on it,
discounted off the curve the first file built. A ``basis`` is a tenor basis
spread quoted on the index against a longer one paying flat, and it solves the
*longer* tenor's curve, so a file mixing ``swap`` and ``basis`` lines is asking
for two different curves at once and is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from . import __version__
from .assetswap import (
    Quotation,
    asset_swap_leg,
    asset_swap_spread,
    compare_spreads,
    leg_sensitivity,
)
from .bermudan import BermudanSwaption, bermudan_swaption, coterminal_europeans
from .bond import Accrual, Bond
from .bootstrap import Bootstrapped, bootstrap
from .calendar import WEEKENDS_ONLY, Calendar, Rolling
from .cms import (
    BadConvexity,
    ConstantMaturity,
    ConstantMaturityLeg,
    Quadrature,
    Strike,
    measure_error,
)
from .convexity import (
    Settlement,
    continuous_forward_rate,
    convexity_adjustment,
)
from .credit import (
    CreditDefaultSwap,
    bootstrap_hazards,
    risky_bond_price,
    triangle_hazard,
)
from .curve import DiscountCurve, Interpolation, OffCurve
from .daycount import Basis, year_fraction
from .floating import FloatingNote
from .futures import (
    DEFAULT_DIGITS,
    DEFAULT_NOTIONAL_COUPON,
    BondFuture,
    cheapest_to_deliver,
    delivery_option,
    delivery_switch,
)
from .fx import (
    FxForward,
    basis_curve,
    forward_outright,
    forward_points,
    implied_curve,
    par_basis_spread,
)
from .g2 import (
    G2,
    cap_price,
    caplet,
    factor_moments,
    fit_correlation,
    fit_fast_volatility,
    g2_swaption,
    zero_rate_correlation,
)
from .g2tree import g2_bermudan_swaption
from .holidays import federal_reserve, target
from .horizon import horizon_return
from .hullwhite import (
    Calibration,
    HullWhite,
    Method,
    Quote,
    calibrate,
    forward_measure,
    reprices_curve,
    swaption_price,
)
from .inflation import (
    InflationCurve,
    LinkedBond,
    ReferenceIndex,
    Seasonality,
    breakeven_inflation,
    implied_inflation_from_price,
    index_accretion,
)
from .instruments import Deposit, Future, Instrument, Swap, ho_lee_convexity
from .lattice import (
    Exercise,
    Lattice,
    lattice_price,
    option_adjusted_spread,
    option_cost,
    steps_between,
)
from .multicurve import (
    BasisSwap,
    DualSwap,
    FlatLegOf,
    ForecastIndex,
    ForecastQuote,
    IndexForward,
    bootstrap_forecast,
    projected_forward,
    shifted_forecast,
    split_risk,
)
from .options import (
    Cap,
    Convention,
    Payoff,
    Swaption,
    implied_volatility,
)
from .overnight import (
    Averaging,
    Observation,
    OvernightIndex,
    OvernightLeg,
    compounded_rate,
    convention_margin,
    replication_factor,
)
from .parametric import (
    CurveFit,
    Family,
    Weighting,
    fit_bonds,
)
from .rates import Compounding
from .risk import buckets_from, instrument_risk, key_rates, level, shape_duration
from .schedule import Frequency, add_months, generate
from .solve import NoRoot
from .spread import i_spread, z_spread
from .stripping import CapQuote, flat_volatility, strip_caplets


class BadInput(ValueError):
    """Something the command line was given that it cannot use."""


def _date(arguments: argparse.Namespace, option: str) -> date:
    """Read one option's value as an ISO date, saying which option if it is not.

    ``option`` is the long option as a user types it, without the dashes, and
    the attribute it was stored under is that with the dashes turned back into
    underscores — argparse's own convention, which every date option here
    follows.

    The standard library's message for a bad date names the value and not where
    it came from: ``Invalid isoformat string: 'next-march'``. Several commands
    take four or five dates, so that leaves a user who has mistyped one of
    ``--expiry``, ``--effective`` and ``--swap-maturity`` being told that one of
    them is wrong. Naming the option is the whole of the difference.
    """
    text = getattr(arguments, option.replace("-", "_"))
    try:
        return date.fromisoformat(text)
    except ValueError as bad:
        raise BadInput(
            f"--{option} is {text!r}, which is not a date. Dates here are ISO, "
            "as in 2026-06-15."
        ) from bad


def _basis(text: str) -> Basis:
    """A day count, by its name or by how the market spells it.

    The market's spelling has spaces in it - "30/360 Bond Basis" - which is
    fine in a docstring and hostile on a command line and in a whitespace
    separated file. So the enum's own name is accepted too, and is what the
    examples use. Both resolve to the same convention; neither is a default.
    """
    try:
        return Basis[text.upper().replace("/", "_").replace("-", "_")]
    except KeyError:
        pass
    try:
        return Basis(text)
    except ValueError:
        raise BadInput(
            f"{text!r} is not a day count. Use one of: " + ", ".join(one.name for one in Basis)
        ) from None


def _interpolation(text: str) -> Interpolation:
    try:
        return Interpolation[text.upper().replace("-", "_")]
    except KeyError:
        pass
    try:
        return Interpolation(text)
    except ValueError:
        raise BadInput(
            f"{text!r} is not an interpolation. Use one of: "
            + ", ".join(one.name for one in Interpolation)
        ) from None


def parse_quotes(text: str, reference: date) -> list[Instrument]:
    """Read a quote file into instruments, refusing anything ambiguous."""
    quotes: list[Instrument] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        kind = fields[0].lower()
        try:
            quotes.append(_one(kind, fields[1:], reference))
        except (ValueError, IndexError, KeyError) as bad:
            raise BadInput(f"line {number}: {raw.strip()!r}: {bad}") from bad
    if not quotes:
        raise BadInput("the quote file has no instruments in it")
    return quotes


def _one(kind: str, fields: Sequence[str], reference: date) -> Instrument:
    if kind == "deposit":
        maturity, rate, basis = fields[0], fields[1], fields[2]
        return Deposit(reference, date.fromisoformat(maturity), float(rate), _basis(basis))
    if kind == "future":
        start, end, price, basis = fields[0], fields[1], fields[2], fields[3]
        convexity = float(fields[4]) if len(fields) > 4 else 0.0
        return Future(
            date.fromisoformat(start),
            date.fromisoformat(end),
            float(price),
            _basis(basis),
            convexity=convexity,
        )
    if kind == "swap":
        maturity, rate = fields[0], fields[1]
        frequency = Frequency[fields[2].upper()] if len(fields) > 2 else Frequency.SEMI_ANNUAL
        basis = _basis(fields[3]) if len(fields) > 3 else Basis.THIRTY_360_BOND
        return Swap(
            reference,
            date.fromisoformat(maturity),
            float(rate),
            frequency,
            basis,
        )
    raise BadInput(f"{kind!r} is not an instrument. Known kinds are deposit, future and swap.")


def build(arguments: argparse.Namespace) -> Bootstrapped:
    reference = _date(arguments, "reference")
    quotes = parse_quotes(Path(arguments.quotes).read_text(), reference)
    return bootstrap(
        reference,
        quotes,
        basis=_basis(arguments.basis),
        interpolation=_interpolation(arguments.interpolation),
    )


def parse_index(text: str) -> ReferenceIndex:
    """Parse a published index series: one ``YYYY-MM level`` per line.

    Errors name the line, for the same reason the quote parser does: a series of
    price levels is the kind of file that gets pasted together by hand, and "line
    14 is not a month" is a different piece of information from a traceback out of
    a dataclass.
    """
    values: dict[tuple[int, int], float] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(
                f"line {number} has {len(fields)} fields; an index line is a "
                f"month and a level: 2025-08 132.4"
            )
        month, level = fields
        parts = month.split("-")
        if len(parts) != 2:
            raise ValueError(f"line {number}: {month!r} is not a month; write it as 2025-08")
        try:
            year, month_number = int(parts[0]), int(parts[1])
        except ValueError:
            raise ValueError(
                f"line {number}: {month!r} is not a month; write it as 2025-08"
            ) from None
        if not 1 <= month_number <= 12:
            raise ValueError(f"line {number}: there is no month {month_number}")
        try:
            value = float(level)
        except ValueError:
            raise ValueError(f"line {number}: {level!r} is not an index level") from None
        if (year, month_number) in values:
            raise ValueError(f"line {number}: {year}-{month_number:02d} appears twice")
        values[(year, month_number)] = value
    if not values:
        raise ValueError("the index file has no figures in it")
    return ReferenceIndex(values)


def _inflation_curve(text: str) -> InflationCurve:
    """``1:0.031,2:0.028`` as an inflation curve, for argparse to report on."""
    pillars = []
    for item in text.split(","):
        years, separator, rate = item.partition(":")
        if not separator:
            raise argparse.ArgumentTypeError(f"{item!r} is not YEARS:RATE")
        try:
            pillars.append((float(years), float(rate)))
        except ValueError:
            raise argparse.ArgumentTypeError(f"{item!r} is not YEARS:RATE") from None
    try:
        return InflationCurve(tuple(pillars))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _linker(arguments: argparse.Namespace, reference: date) -> LinkedBond:
    return LinkedBond(
        _date(arguments, "issued") if arguments.issued else reference,
        _date(arguments, "maturity"),
        arguments.coupon,
        arguments.base_index,
        Frequency[arguments.frequency.upper()],
        _basis(arguments.linker_basis),
        deflation_floor=not arguments.no_floor,
    )


def _bond(arguments: argparse.Namespace, reference: date) -> Bond:
    return Bond(
        reference,
        _date(arguments, "maturity"),
        arguments.coupon,
        Frequency[arguments.frequency.upper()],
        _basis(arguments.bond_basis),
    )


def _note(arguments: argparse.Namespace, reference: date) -> FloatingNote:
    return FloatingNote(
        _date(arguments, "issued") if arguments.issued else reference,
        _date(arguments, "maturity"),
        arguments.quoted_margin,
        Frequency[arguments.frequency.upper()],
        _basis(arguments.note_basis),
    )


def run_cms(arguments: argparse.Namespace) -> dict[str, object]:
    """A CMS fixing, its convexity adjustment, and the two things that move it.

    The adjustment is the point of the report and the two tables beside it are
    the reason it is not a single number. One walks the payment date: the
    adjustment falls as the payment moves later, through zero at the annuity's
    own weighted mean payment time, which is the opposite of what a reading of
    "convexity grows with time" would suggest. The other walks the skew with
    the at-the-money volatility held fixed, so every row prices the same
    at-the-money swaption and none of them agrees about the CMS.

    The truncation column is there because a replication against a surface
    sloping up in strike does not converge, and the number it returns in that
    case is a function of the ceiling rather than of the market.
    """
    reference = _date(arguments, "reference")
    discounting = build(arguments)
    index = ForecastIndex(
        tenor=Frequency[arguments.index_tenor.upper()],
        basis=_basis(arguments.index_basis),
    )
    quotes, spreads = parse_forecast_quotes(Path(arguments.forecast).read_text(), reference, index)
    if spreads:
        raise BadInput(
            "a CMS needs a projection curve for its own index, and a file of "
            "tenor basis spreads solves a different index's curve. Build the "
            "index curve from forward or swap quotes instead."
        )
    forecast = bootstrap_forecast(
        reference,
        quotes,
        discount=discounting.curve,
        basis=_basis(arguments.basis),
        interpolation=_interpolation(arguments.interpolation),
    )
    curve = discounting.curve
    projection = forecast.curve

    expiry = _date(arguments, "expiry")
    maturity = add_months(expiry, 12 * arguments.tenor_years, keep_end_of_month=True)
    payment = (
        _date(arguments, "payment")
        if arguments.payment
        else add_months(expiry, arguments.delay_months, keep_end_of_month=True)
    )
    quadrature = Quadrature(
        convention=Convention.NORMAL if arguments.normal else Convention.LOGNORMAL,
        vol_basis=_basis(arguments.vol_basis),
        width=arguments.width,
        panels=arguments.panels,
        nodes=arguments.nodes,
    )

    def fixing(pays: date) -> ConstantMaturity:
        return ConstantMaturity(
            expiry=expiry,
            effective=expiry,
            maturity=maturity,
            payment=pays,
            index=index,
            frequency=Frequency[arguments.fixed_frequency.upper()],
            basis=_basis(arguments.fixed_basis),
        )

    here = fixing(payment)
    swaplet = here.swaplet(curve, projection, arguments.volatility, quadrature=quadrature)
    mapping = here.mapping(curve, projection)
    fixed = here.swaption(0.0).swap.fixed_schedule()
    weighted = 0.0
    total = 0.0
    for period in fixed:
        weight = year_fraction(
            period.start, period.end, _basis(arguments.fixed_basis)
        ) * curve.discount(period.payment)
        weighted += weight * year_fraction(expiry, period.payment, _basis(arguments.fixed_basis))
        total += weight

    payload: dict[str, object] = {
        "reference": reference.isoformat(),
        "expiry": expiry.isoformat(),
        "swap_maturity": maturity.isoformat(),
        "payment": payment.isoformat(),
        "volatility": arguments.volatility,
        "convention": quadrature.convention.value,
        "forward_swap_rate": swaplet.forward,
        "cms_rate": swaplet.rate,
        "adjustment": swaplet.adjustment,
        "adjustment_basis_points": swaplet.basis_points,
        "value": swaplet.value,
        "discount": swaplet.discount,
        "mapping": {
            "scale": mapping.scale,
            "alpha": mapping.value(swaplet.forward),
            "slope": mapping.slope(swaplet.forward),
            "curvature": mapping.curvature(swaplet.forward),
            "annuity_mean_payment_years": weighted / total,
        },
        "replication": {
            "lower_strike": swaplet.replication.lower,
            "upper_strike": swaplet.replication.upper,
            "point_mass": swaplet.replication.mass,
            "payer_leg": swaplet.replication.above,
            "receiver_leg": swaplet.replication.below,
            "truncation": swaplet.replication.truncation,
            "model_arbitrage": measure_error(
                here, curve, projection, arguments.volatility, quadrature=quadrature
            ),
            "panels": swaplet.replication.panels,
            "nodes": swaplet.replication.nodes,
        },
    }

    # What the payment date is worth, which is where the sign lives.
    if arguments.delays:
        walk: list[dict[str, float]] = []
        for months in arguments.delays:
            later = fixing(add_months(expiry, months, keep_end_of_month=True))
            moved = later.swaplet(curve, projection, arguments.volatility, quadrature=quadrature)
            walk.append(
                {
                    "delay_months": float(months),
                    "adjustment_basis_points": moved.basis_points,
                    "alpha_slope": later.mapping(curve, projection).slope(moved.forward),
                }
            )
        payload["payment_delay"] = walk

    # And what the skew is worth, holding the at-the-money volatility fixed.
    if arguments.skews:
        tilted: list[dict[str, object]] = []
        for slope in arguments.skews:

            def surface(strike: float, slope: float = slope) -> float:
                level = float(arguments.volatility) + slope * (strike - swaplet.forward)
                return min(max(level, 0.02), 2.0)

            try:
                skewed = here.swaplet(curve, projection, surface, quadrature=quadrature)
            except BadConvexity as problem:
                tilted.append({"skew": slope, "unreachable": str(problem)})
                continue
            tilted.append(
                {
                    "skew": slope,
                    "adjustment_basis_points": skewed.basis_points,
                    "share_of_flat": (
                        skewed.adjustment / swaplet.adjustment if swaplet.adjustment != 0.0 else 0.0
                    ),
                    "truncation": skewed.replication.truncation,
                }
            )
        payload["skew"] = tilted

    # The strip, when a leg was asked for rather than one fixing.
    if arguments.leg_maturity:
        leg = ConstantMaturityLeg(
            effective=expiry,
            maturity=_date(arguments, "leg-maturity"),
            tenor_years=arguments.tenor_years,
            index=index,
            frequency=Frequency[arguments.fixed_frequency.upper()],
            basis=_basis(arguments.fixed_basis),
        )
        strike = arguments.strike if arguments.strike is not None else swaplet.forward
        payload["leg"] = {
            "maturity": leg.maturity.isoformat(),
            "fixings": len(leg.fixings(reference)),
            "swaplets": leg.value(curve, projection, arguments.volatility, quadrature=quadrature),
            "strike": strike,
            "cap": leg.value(
                curve,
                projection,
                arguments.volatility,
                strike=strike,
                side=Strike.ABOVE,
                quadrature=quadrature,
            ),
            "floor": leg.value(
                curve,
                projection,
                arguments.volatility,
                strike=strike,
                side=Strike.BELOW,
                quadrature=quadrature,
            ),
        }
    return payload


def run_g2(arguments: argparse.Namespace) -> dict[str, object]:
    """A cap under the two-factor model, the parameter it cannot identify, and one that can.

    The cap price is the easy half. The half worth printing is the correlation
    table and what follows it: refitting the fast factor's volatility so that
    this very cap reprices to the same number, the driver correlation can be
    moved across its whole range and the cap will not notice. The report puts
    the resulting zero-rate correlations beside the cap prices so that the two
    columns can be read together -- identical to rounding on the left, spanning
    almost the whole interval on the right.

    A cap is a strip of options on single bonds, so this is structural rather
    than a numerical accident: no cap price depends on the joint law of two
    maturities. A swaption's does, because it is an option on a coupon bond,
    so the report prices the co-terminal one -- exercised into the swap that
    runs over the cap's own dates, at the cap's strike, a payer beside a cap
    and a receiver beside a floor -- and puts it in each row of the table too.
    That is the column that moves.

    A cap whose first fixing is the valuation date has no co-terminal swaption
    to price, since the option would expire today, and the report says so
    rather than refusing the cap.
    """
    reference = _date(arguments, "reference")
    discounting = build(arguments)
    curve = discounting.curve
    basis = _basis(arguments.time_basis)
    model = G2(
        a=arguments.mean_reversion,
        sigma=arguments.volatility,
        b=arguments.slow_mean_reversion,
        eta=arguments.slow_volatility,
        rho=arguments.correlation,
    )

    start = _date(arguments, "start")
    end = _date(arguments, "end")
    if end <= start:
        raise BadInput(f"the cap ends at {arguments.end} and starts at {arguments.start}")
    frequency = Frequency[arguments.frequency.upper()]
    # Through the package's own schedule generator rather than by adding months
    # here: the rolling convention, the end-of-month rule and the stub
    # placement are decisions this file has no business making again, and
    # `Rolling.MODIFIED_FOLLOWING` is the default for a reason.
    periods = generate(start, end, frequency, calendar=WEEKENDS_ONLY).periods
    # The rate fixes at the adjusted start and the money moves on the payment
    # date, so those are the bond option's expiry and the bond's maturity. The
    # accrual is measured between the adjusted boundaries, which is what a
    # floating payment accrues on.
    times = [year_fraction(reference, periods[0].adjusted_start, basis)]
    accruals = []
    for period in periods:
        times.append(year_fraction(reference, period.payment, basis))
        accruals.append(year_fraction(period.adjusted_start, period.adjusted_end, basis))

    value = cap_price(
        curve,
        model,
        dates=times,
        strike=arguments.strike,
        accruals=accruals,
        floor=arguments.floor,
    )
    caplets = [
        {
            "start": periods[index].adjusted_start.isoformat(),
            "end": periods[index].payment.isoformat(),
            "accrual": accruals[index],
            "value": caplet(
                curve,
                model,
                start=times[index],
                end=times[index + 1],
                strike=arguments.strike,
                accrual=accruals[index],
                floor=arguments.floor,
            ),
        }
        for index in range(len(times) - 1)
    ]

    horizon = arguments.horizon
    probes = [horizon + gap for gap in (1.0, 2.0, 5.0, 10.0) if horizon + gap <= times[-1]]
    correlations = [
        {
            "first": probes[0] - horizon,
            "second": later - horizon,
            "correlation": zero_rate_correlation(model, horizon, probes[0], later).value,
        }
        for later in probes[1:]
    ]

    payload: dict[str, object] = {
        "reference": reference.isoformat(),
        "instrument": "floor" if arguments.floor else "cap",
        "strike": arguments.strike,
        "value": value,
        "caplets": caplets,
        "model": {
            "fast_mean_reversion": model.a,
            "fast_volatility": model.sigma,
            "slow_mean_reversion": model.b,
            "slow_volatility": model.eta,
            "driver_correlation": model.rho,
            "effective_volatility_if_speeds_agreed": model.effective_volatility,
        },
        "curve_repricing_error": model.curve_error(curve),
        "short_rate_shift": {
            "horizon": horizon,
            "phi": model.short_rate_mean(curve, horizon),
            "instantaneous_forward": curve.instantaneous_forward(horizon),
        },
        "correlations": correlations,
        "factor_correlation": factor_moments(model, horizon).correlation,
    }

    # The co-terminal swaption: exercised at the cap's first fixing into the
    # swap over the cap's own dates. Its fixed leg pays on the cap's frequency
    # and accrues on the Swaption default, 30/360, which is how a fixed leg is
    # quoted; the floating side needs no basis in a single-curve model.
    expiry = periods[0].adjusted_start
    swaption: Swaption | None = None
    if expiry > reference:
        swaption = Swaption(
            expiry=expiry,
            effective=expiry,
            maturity=end,
            strike=arguments.strike,
            payoff=Payoff.RECEIVER if arguments.floor else Payoff.PAYER,
            frequency=frequency,
            calendar=WEEKENDS_ONLY,
        )

    def swaption_value(fitted: G2) -> float | None:
        if swaption is None:
            return None
        return g2_swaption(curve, fitted, swaption, reference, basis).price

    if swaption is None:
        payload["swaption"] = {
            "priced": False,
            "reason": (
                f"the cap's first fixing, {expiry.isoformat()}, is not after the "
                f"valuation date, so a swaption exercised there would expire today"
            ),
        }
    else:
        trade = g2_swaption(curve, model, swaption, reference, basis)
        payload["swaption"] = {
            "priced": True,
            "expiry": swaption.expiry.isoformat(),
            "maturity": swaption.maturity.isoformat(),
            "strike": swaption.strike,
            "payoff": swaption.payoff.value,
            "fixed_basis": swaption.basis.name,
            "value": trade.price,
            "conditional": trade.integral,
            "plane": trade.quadrature,
            "relative_gap": trade.gap,
        }

    # Calibration rather than illustration: the cap above is the target the
    # fast volatility is held to, and the premium is what chooses rho.
    if arguments.premium is not None:
        if swaption is None:
            raise BadInput(
                "--premium fits the correlation to the co-terminal swaption, and a "
                "cap fixing on the valuation date has none"
            )
        fit = fit_correlation(
            curve,
            model,
            dates=times,
            strike=arguments.strike,
            cap_target=value,
            swaption=swaption,
            premium=arguments.premium,
            reference=reference,
            accruals=accruals,
            floor=arguments.floor,
            basis=basis,
        )
        payload["correlation_fit"] = {
            "premium": arguments.premium,
            "driver_correlation": fit.model.rho,
            "fast_volatility": fit.model.sigma,
            "cap": fit.cap,
            "swaption": fit.swaption,
            "slope": fit.slope,
            "crossings": fit.crossings,
            "iterations": fit.root.iterations,
        }

    # The identification table. Nothing is being calibrated to market here --
    # the point is the opposite, that the cap does not constrain rho at all.
    if arguments.identify:
        rows: list[dict[str, object]] = []
        pair = probes[0], probes[-1]
        for trial_rho in (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9):
            template = G2(a=model.a, sigma=model.sigma, b=model.b, eta=model.eta, rho=trial_rho)
            try:
                root = fit_fast_volatility(
                    curve,
                    template,
                    dates=times,
                    strike=arguments.strike,
                    target=value,
                    accruals=accruals,
                    floor=arguments.floor,
                )
            except NoRoot as unreachable:
                # Not a failure to report as one. A cap price is not monotone
                # in sigma at a negative rho, so a target below the cheapest
                # attainable price genuinely cannot be matched there -- which
                # is itself part of the answer about what a cap constrains.
                rows.append(
                    {
                        "driver_correlation": trial_rho,
                        "reachable": False,
                        "reason": str(unreachable),
                    }
                )
                continue
            fitted = G2(a=model.a, sigma=root.value, b=model.b, eta=model.eta, rho=trial_rho)
            matched = cap_price(
                curve,
                fitted,
                dates=times,
                strike=arguments.strike,
                accruals=accruals,
                floor=arguments.floor,
            )
            rows.append(
                {
                    "driver_correlation": trial_rho,
                    "reachable": True,
                    "fast_volatility": fitted.sigma,
                    "value": matched,
                    "relative_gap": matched / value - 1.0 if value else 0.0,
                    "zero_rate_correlation": zero_rate_correlation(
                        fitted, horizon, pair[0], pair[1]
                    ).value,
                    "swaption_value": swaption_value(fitted),
                }
            )
        payload["identification"] = rows
    return payload


# -- the subcommands ----------------------------------------------------------


def run_curve(arguments: argparse.Namespace) -> dict[str, object]:
    built = build(arguments)
    points = []
    for pillar in built.curve.pillars[1:]:
        points.append(
            {
                "date": pillar.day.isoformat(),
                "years": round(pillar.time, 6),
                "discount": pillar.discount,
                "zero": built.curve.zero_rate(pillar.day, Compounding.CONTINUOUS),
            }
        )
    return {
        "reference": built.curve.reference.isoformat(),
        "interpolation": built.curve.interpolation.value,
        "basis": built.curve.basis.value,
        "sweeps": built.sweeps,
        "worst_repricing_error": built.worst_error,
        "reprices": built.reprices(),
        "pillars": points,
    }


def run_price(arguments: argparse.Namespace) -> dict[str, object]:
    built = build(arguments)
    reference = built.curve.reference
    bond = _bond(arguments, reference)
    dirty = bond.price_from_curve(built.curve, reference)
    accrued = bond.accrued(reference)
    equivalent = bond.curve_yield(built.curve, reference)
    result: dict[str, object] = {
        "bond": bond.name,
        "dirty": dirty,
        "accrued": accrued,
        "clean": dirty - accrued,
        "equivalent_yield": equivalent.value,
        "solver_iterations": equivalent.iterations,
        "macaulay_duration": bond.macaulay_duration(equivalent.value, reference),
        "modified_duration": bond.modified_duration(equivalent.value, reference),
        "convexity": bond.convexity(equivalent.value, reference),
        "pv01": bond.pv01(equivalent.value, reference),
        "dv01": bond.dv01(built.curve, reference),
        "effective_duration": bond.effective_duration(built.curve, reference),
    }
    if arguments.quote is not None:
        spread = z_spread(bond, arguments.quote, built.curve, reference)
        result["quoted_clean"] = arguments.quote
        result["z_spread"] = spread.value
        result["i_spread"] = i_spread(bond, arguments.quote, built.curve, reference)
    return result


def run_assetswap(arguments: argparse.Namespace) -> dict[str, object]:
    built = build(arguments)
    reference = built.curve.reference
    bond = _bond(arguments, reference)
    leg = asset_swap_leg(
        bond,
        reference,
        frequency=Frequency[arguments.leg_frequency.upper()],
        basis=_basis(arguments.leg_basis),
    )
    quote = arguments.quote
    if quote is None:
        # No price given means the bond is on the curve, and the answer is
        # zero. Printing that is worth more than refusing: it is the check
        # that the structure has been set up the way the caller thinks.
        quote = bond.price_from_curve(built.curve, reference) - bond.accrued(reference)
    par_par = asset_swap_spread(bond, quote, built.curve, reference, leg=leg)
    proceeds = asset_swap_spread(
        bond, quote, built.curve, reference, leg=leg, convention=Quotation.PROCEEDS
    )
    measured = compare_spreads(bond, quote, built.curve, reference, leg=leg)
    result: dict[str, object] = {
        "bond": bond.name,
        "clean": quote,
        "dirty": par_par.dirty_price,
        "curve_price": par_par.curve_price,
        "leg": f"{leg.frequency.name} {leg.basis.name} to {leg.maturity.isoformat()}",
        "annuity": par_par.annuity,
        "par_par_spread": par_par.spread,
        "proceeds_spread": proceeds.spread,
        "proceeds_over_par_par": measured.proceeds_over_par_par,
        "curve_component": par_par.curve_component,
        "price_component": par_par.price_component,
        "z_spread": measured.z_spread,
        "i_spread": measured.i_spread,
        "par_par_less_z": measured.par_par_less_z,
        "residual": par_par.residual,
    }
    if arguments.legs:
        conventions = tuple(
            (frequency, basis)
            for frequency in (Frequency.QUARTERLY, Frequency.SEMI_ANNUAL, Frequency.ANNUAL)
            for basis in (Basis.ACT_360, Basis.ACT_365F)
        )
        rows = leg_sensitivity(bond, quote, built.curve, reference, conventions)
        result["legs"] = [
            {
                "frequency": row.frequency.name,
                "basis": row.basis.name,
                "annuity": row.annuity,
                "spread": row.spread,
            }
            for row in rows
        ]
        result["leg_range"] = max(row.spread for row in rows) - min(
            row.spread for row in rows
        )
    return result


def run_floating(arguments: argparse.Namespace) -> dict[str, object]:
    """Price a floating rate note and report both of its durations.

    Both, rather than one described as "the duration", because for this
    instrument they differ by two orders of magnitude and at the quoted margin
    the rate one is zero. A report giving a single number would be giving the
    wrong one whichever it chose.
    """
    built = build(arguments)
    reference = built.curve.reference
    note = _note(arguments, reference)
    fixing: float | None = arguments.fixing
    margin = arguments.margin if arguments.margin is not None else note.quoted_margin
    if arguments.quote is not None:
        solved = note.discount_margin(
            built.curve, arguments.quote, reference, current_fixing=fixing
        )
        margin = solved.value
    dirty = note.dirty_price(built.curve, reference, margin=margin, current_fixing=fixing)
    accrued = note.accrued(reference, curve=built.curve, current_fixing=fixing)
    coupons = note.coupons(built.curve, reference, margin=margin, current_fixing=fixing)
    result: dict[str, object] = {
        "note": note.name,
        "settlement": reference.isoformat(),
        "on_reset_date": note.is_reset_date(reference),
        "quoted_margin": note.quoted_margin,
        "discount_margin": margin,
        "dirty": dirty,
        "accrued": accrued,
        "clean": dirty - accrued,
        "spread_duration": note.spread_duration(
            built.curve, reference, margin=margin, current_fixing=fixing
        ),
        "rate_duration": note.rate_duration(
            built.curve, reference, margin=margin, current_fixing=fixing
        ),
        "margin_value_of_a_basis_point": note.margin_value_of_a_basis_point(
            built.curve, reference, margin=margin, current_fixing=fixing
        ),
        "current_fixing_projected": coupons[0].projected,
        "coupon_count": len(coupons),
    }
    if arguments.coupons:
        result["coupons"] = [
            {
                "payment": one.payment.isoformat(),
                "accrual": one.accrual,
                "index_rate": one.index_rate,
                "projected": one.projected,
                "coupon": one.coupon,
                "redemption": one.redemption,
                "discount": one.discount,
                "present_value": one.present_value,
            }
            for one in coupons
        ]
    if arguments.quote is not None:
        result["quoted_clean"] = arguments.quote
    return result


def run_linker(arguments: argparse.Namespace) -> dict[str, object]:
    """Price an index-linked bond, in both spaces, and split its accretion.

    The report keeps real and nominal apart throughout, because the quoted price
    and yield are real and the money that changes hands is neither. It also says
    how much of the accretion over the next year is already published: the lag
    means a linker's near-term inflation exposure is largely arithmetic, and how
    much depends on where in the publication cycle the question is asked.
    """
    built = build(arguments)
    reference = built.curve.reference
    index = parse_index(Path(arguments.index).read_text())
    bond = _linker(arguments, reference)
    seasonality = Seasonality.estimate(index) if arguments.seasonal else None
    projection: float | InflationCurve = (
        arguments.projection if arguments.inflation_curve is None else arguments.inflation_curve
    )

    if arguments.real_quote is not None:
        solved = bond.real_yield_from_clean(arguments.real_quote, reference)
        if not solved.converged:
            raise ValueError(
                f"the real yield did not converge against a clean price of "
                f"{arguments.real_quote}: residual {solved.residual:.3g}"
            )
        real_yield = solved.value
        real_clean = arguments.real_quote
    else:
        real_yield = arguments.real_yield
        real_clean = bond.real_clean_price(real_yield, reference)

    ratio = bond.index_ratio(index, reference)
    redemption_ratio, floored = bond.redemption_ratio(
        index, projection=projection, seasonality=seasonality
    )
    nominal = bond.nominal_price_from_curve(
        built.curve, index, reference, projection=projection, seasonality=seasonality
    )
    invoice = bond.settlement_amount(real_clean, index, reference)
    result: dict[str, object] = {
        "bond": bond.name,
        "settlement": reference.isoformat(),
        "index_published_to": "{}-{:02d}".format(*index.last_month),
        "reference_index_known_to": index.last_known_date().isoformat(),
        "reference_index": index.reference(reference),
        "index_ratio": ratio,
        "real_yield": real_yield,
        "real_clean": real_clean,
        "real_accrued": bond.real_accrued(reference),
        "real_modified_duration": bond.real_modified_duration(real_yield, reference),
        "real_convexity": bond.real_convexity(real_yield, reference),
        "settlement_amount": invoice,
        "projection": (
            projection if isinstance(projection, float) else [list(p) for p in projection.pillars]
        ),
        "redemption_index_ratio": redemption_ratio,
        "deflation_floor_binds": floored,
        "nominal_present_value": nominal,
    }
    if seasonality is not None:
        result["seasonality"] = list(seasonality.adjustments)
    implied = implied_inflation_from_price(
        bond, built.curve, index, reference, nominal_price=invoice, seasonality=seasonality
    )
    if implied.converged:
        result["inflation_implied_by_the_invoice"] = implied.value
    if arguments.nominal_yield is not None:
        result["nominal_yield"] = arguments.nominal_yield
        result["breakeven_exact"] = breakeven_inflation(arguments.nominal_yield, real_yield)
        result["breakeven_quoted"] = breakeven_inflation(
            arguments.nominal_yield, real_yield, exact=False
        )
    horizon = date(reference.year + 1, reference.month, reference.day)
    split = index_accretion(
        index,
        reference,
        horizon,
        bond.base_index,
        projection=projection,
        seasonality=seasonality,
    )
    result["accretion_one_year"] = {
        "total": split.total,
        "published": split.known,
        "projected": split.projected,
        "published_share": split.known_fraction,
        "published_through": split.known_through.isoformat(),
    }
    if arguments.flows:
        result["flows"] = [
            {
                "payment": flow.day.isoformat(),
                "real": flow.real_amount,
                "index_ratio": flow.index_ratio,
                "nominal": flow.nominal_amount,
                "projected": flow.projected,
                "redemption": flow.redemption,
            }
            for flow in bond.nominal_cashflows(
                index, reference, projection=projection, seasonality=seasonality
            )
        ]
    return result


def run_horizon(arguments: argparse.Namespace) -> dict[str, object]:
    """Carry and roll-down over a holding period.

    Reports both meanings of "carry" side by side because the market uses
    both, and a decomposition whose terms are ambiguous is worse than none.
    """
    built = build(arguments)
    reference = built.curve.reference
    bond = _bond(arguments, reference)
    horizon = _date(arguments, "horizon")
    found = horizon_return(bond, built.curve, reference, horizon)
    return {
        "bond": bond.name,
        "settlement": reference.isoformat(),
        "horizon": horizon.isoformat(),
        "period_years": found.period,
        "start_price": found.start_price,
        "forward_price": found.forward_price,
        "rolled_price": found.rolled_price,
        "coupons": [
            {"day": one.day.isoformat(), "amount": one.amount, "at_horizon": one.value_at_horizon}
            for one in found.coupons
        ],
        "coupon_income": found.coupon_income,
        "forward_price_change": found.forward_price_change,
        "financing_rate": found.financing_rate,
        "financing_cost": found.financing_cost,
        "carry": found.carry,
        "income_less_financing": found.income_less_financing,
        "roll_down": found.roll_down,
        "total_return": found.total_return,
        "total_return_bps": found.total_return_bps,
        "excess_over_financing": found.excess_over_financing,
        "arbitrage_free": found.is_arbitrage_free(),
    }


def run_risk(arguments: argparse.Namespace) -> dict[str, object]:
    built = build(arguments)
    reference = built.curve.reference
    bond = _bond(arguments, reference)

    def value(curve: object) -> float:
        return bond.price_from_curve(curve, reference)  # type: ignore[arg-type]

    buckets = buckets_from(built.curve, [float(one) for one in arguments.buckets])
    parts = key_rates(value, built.curve, buckets)
    total = shape_duration(value, built.curve, level())
    return {
        "bond": bond.name,
        "total_duration": total,
        "key_rates": [
            {
                "bucket": one.bucket.name,
                "duration": one.duration,
                "value": one.value,
            }
            for one in parts
        ],
        "key_rate_sum": sum(one.duration for one in parts),
        "instruments": [
            {"quote": one.name, "value": one.value} for one in instrument_risk(value, built)
        ],
    }


def run_option(arguments: argparse.Namespace) -> dict[str, object]:
    built = build(arguments)
    reference = built.curve.reference
    bond = _bond(arguments, reference)
    step = 1.0 / Frequency[arguments.frequency.upper()].value
    steps = steps_between(built.curve, reference, bond.maturity, step)
    tree = Lattice.calibrated(
        built.curve,
        reference,
        steps=steps,
        step=step,
        volatility=arguments.volatility,
    )
    coupon = bond.periodic_coupon
    first = steps_between(built.curve, reference, _date(arguments, "first-call"), step)
    schedule = tuple((index, arguments.call_price) for index in range(first, steps))
    calls = Exercise(schedule, issuer=not arguments.put)

    bullet = lattice_price(tree, coupon=coupon)
    with_option = lattice_price(tree, coupon=coupon, exercise=calls)
    ignoring = option_adjusted_spread(tree, with_option, coupon=coupon)
    modelling = option_adjusted_spread(tree, with_option, coupon=coupon, exercise=calls)
    return {
        "bond": bond.name,
        "volatility": arguments.volatility,
        "steps": steps,
        "lattice_reprices_curve": tree.reprices(built.curve, reference, 1e-12),
        "bullet": bullet,
        "with_option": with_option,
        "option_value": bullet - with_option,
        "z_spread": ignoring.value,
        "oas": modelling.value,
        "option_cost": option_cost(ignoring.value, modelling.value),
    }


# -- the front door -----------------------------------------------------------


def parse_forecast_quotes(
    text: str,
    reference: date,
    index: ForecastIndex,
    *,
    flat_frequency: Frequency = Frequency.SEMI_ANNUAL,
) -> tuple[list[ForecastQuote], list[BasisSwap]]:
    """Parse quotes on the index being forecast, one per line.

    Returns the one-unknown quotes and the basis quotes separately, and exactly
    one of the two lists is ever non-empty, because mixing them is refused
    rather than resolved. A par swap rate is a statement about *this* index's
    curve; a tenor basis spread is a statement about a longer index's curve
    against this one taken as known. Both in one file asks for two curves from
    one solve, and the answer would be neither of them. They are returned apart
    rather than in one list because a basis swap needs three curves to price and
    the others need two, so they are not the same kind of thing.
    """
    quotes: list[ForecastQuote] = []
    spreads: list[BasisSwap] = []
    kinds: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        kind = fields[0].lower()
        try:
            if kind == "forward":
                basis = _basis(fields[4]) if len(fields) > 4 else index.basis
                quotes.append(
                    IndexForward(
                        date.fromisoformat(fields[1]),
                        date.fromisoformat(fields[2]),
                        float(fields[3]),
                        basis,
                    )
                )
            elif kind == "swap":
                quotes.append(
                    DualSwap(
                        effective=reference,
                        maturity=date.fromisoformat(fields[1]),
                        rate=float(fields[2]),
                        index=index,
                    )
                )
            elif kind == "basis":
                frequency = Frequency[fields[3].upper()] if len(fields) > 3 else flat_frequency
                if frequency is index.tenor:
                    raise BadInput(
                        f"line {number}: the basis leg and the flat leg are both on "
                        f"the {index.tenor.months}-month tenor, so the quote says "
                        "nothing about either curve"
                    )
                spreads.append(
                    BasisSwap(
                        effective=reference,
                        maturity=date.fromisoformat(fields[1]),
                        spread=float(fields[2]),
                        spread_index=index,
                        flat_index=ForecastIndex(tenor=frequency, basis=index.basis),
                    )
                )
            else:
                raise BadInput(
                    f"line {number}: {fields[0]!r} is not a forecast quote. Known "
                    "kinds are forward, swap and basis."
                )
        except (IndexError, ValueError) as bad:
            if isinstance(bad, BadInput):
                raise
            raise BadInput(f"line {number}: {raw.strip()!r} - {bad}") from bad
        kinds.add(kind)
    if not quotes and not spreads:
        raise BadInput("the forecast quote file has no quotes in it")
    if "basis" in kinds and "swap" in kinds:
        raise BadInput(
            "the forecast file mixes par swap rates with tenor basis spreads. A "
            "swap rate pins this index's own curve and a basis spread pins a "
            "longer index's curve against it, so the two together ask one solve "
            "for two curves. Build the index curve from the swaps first, then the "
            "basis curve from the spreads against it."
        )
    return quotes, spreads


def run_multicurve(arguments: argparse.Namespace) -> dict[str, object]:
    reference = _date(arguments, "reference")
    discounting = build(arguments)
    index = ForecastIndex(
        tenor=Frequency[arguments.index_tenor.upper()],
        basis=_basis(arguments.index_basis),
        payment_lag=arguments.payment_lag,
    )
    flat_frequency = Frequency[arguments.flat_frequency.upper()]
    quotes, basis_quotes = parse_forecast_quotes(
        Path(arguments.forecast).read_text(),
        reference,
        index,
        flat_frequency=flat_frequency,
    )
    short_leg_on = "itself"
    if basis_quotes:
        # A basis spread solves the *longer* tenor's curve against the short
        # one, which has to be known first -- and the only curve this command
        # has been given is the discount curve, so that is what the short leg
        # is projected off. It is an assumption rather than a quote, so it is
        # reported in the payload instead of being left for the reader to
        # infer from a number that looks like a basis and is partly a proxy.
        solving = ForecastIndex(tenor=flat_frequency, basis=index.basis)
        short_leg_on = "the discount curve, for want of a quote on it"
        # Any forward lines in a basis file are quotes on the curve being
        # solved for, so they go in alongside rather than on the floor: a
        # dropped quote is the one failure mode a repricing check cannot see,
        # because the curve reprices everything it was actually given.
        forecast = bootstrap_forecast(
            reference,
            [*quotes, *[FlatLegOf(one, discounting.curve) for one in basis_quotes]],
            discount=discounting.curve,
            basis=_basis(arguments.basis),
            interpolation=_interpolation(arguments.interpolation),
        )
    else:
        solving = index
        forecast = bootstrap_forecast(
            reference,
            quotes,
            discount=discounting.curve,
            basis=_basis(arguments.basis),
            interpolation=_interpolation(arguments.interpolation),
        )

    payload: dict[str, object] = {
        "reference": reference.isoformat(),
        "index": solving.name,
        "discount_curve": {
            "sweeps": discounting.sweeps,
            "worst_repricing_error": discounting.worst_error,
            "reprices": discounting.reprices(),
        },
        "forecast_curve": {
            "solving_for": f"{solving.tenor.months}m index",
            "quotes_used": len(forecast),
            "short_leg_projected_on": short_leg_on,
            "sweeps": forecast.sweeps,
            "worst_repricing_error": forecast.worst_error,
            "reprices": forecast.reprices(),
            "pillars": [
                {
                    "date": pillar.day.isoformat(),
                    "years": round(pillar.time, 6),
                    "discount": pillar.discount,
                }
                for pillar in forecast.curve.pillars[1:]
            ],
        },
    }

    months = solving.tenor.months
    spreads = []
    for pillar in forecast.curve.pillars[1:]:
        end = add_months(pillar.day, months, keep_end_of_month=True)
        if end > forecast.curve.pillars[-1].day:
            continue
        projected = projected_forward(forecast.curve, pillar.day, end, solving.basis)
        discounted = projected_forward(discounting.curve, pillar.day, end, solving.basis)
        spreads.append(
            {
                "start": pillar.day.isoformat(),
                "end": end.isoformat(),
                "projected": projected,
                "discounting": discounted,
                "basis_points": (projected - discounted) * 1e4,
            }
        )
    payload["forward_basis"] = spreads

    if arguments.maturity:
        maturity = _date(arguments, "maturity")
        swap = DualSwap(
            effective=reference,
            maturity=maturity,
            rate=0.0,
            index=solving,
            frequency=Frequency[arguments.fixed_frequency.upper()],
            basis=_basis(arguments.fixed_basis),
        )
        dual = swap.par_rate(discounting.curve, forecast.curve)
        single = swap.par_rate(discounting.curve, discounting.curve)
        struck = DualSwap(
            effective=reference,
            maturity=maturity,
            rate=dual,
            index=solving,
            frequency=Frequency[arguments.fixed_frequency.upper()],
            basis=_basis(arguments.fixed_basis),
        )
        split = split_risk(struck.par_error, discounting.curve, forecast.curve)
        payload["swap"] = {
            "maturity": maturity.isoformat(),
            "par_rate": dual,
            "par_rate_on_one_curve": single,
            "basis_points_from_separating": (dual - single) * 1e4,
            "risk": {
                "from_the_discount_curve": split.discount,
                "from_the_forecast_curve": split.forecast,
                "from_both_together": split.joint,
                "cross_term": split.crossed,
            },
        }
    return payload


def run_swaption(arguments: argparse.Namespace) -> dict[str, object]:
    """A swaption, the cap beside it, and what each curve is worth to them.

    The discount sensitivity is the point of the report. A par swap rate moves
    a fraction of a basis point under a shift to the discount curve; the option
    is that rate's call times the annuity, and the annuity is nothing but
    discount factors, so it moves by two orders of magnitude more.
    """
    reference = _date(arguments, "reference")
    discounting = build(arguments)
    index = ForecastIndex(
        tenor=Frequency[arguments.index_tenor.upper()],
        basis=_basis(arguments.index_basis),
    )
    quotes, spreads = parse_forecast_quotes(Path(arguments.forecast).read_text(), reference, index)
    if spreads:
        raise BadInput(
            "a swaption needs a projection curve for its own index, and a file of "
            "tenor basis spreads solves a different index's curve. Build the "
            "index curve from forward or swap quotes instead."
        )
    forecast = bootstrap_forecast(
        reference,
        quotes,
        discount=discounting.curve,
        basis=_basis(arguments.basis),
        interpolation=_interpolation(arguments.interpolation),
    )

    expiry = _date(arguments, "expiry")
    effective = _date(arguments, "effective") if arguments.effective else expiry
    maturity = _date(arguments, "swap-maturity")
    payoff = Payoff.RECEIVER if arguments.receiver else Payoff.PAYER
    convention = Convention.NORMAL if arguments.normal else Convention.LOGNORMAL
    frequency = Frequency[arguments.fixed_frequency.upper()]
    fixed_basis = _basis(arguments.fixed_basis)
    vol_basis = _basis(arguments.vol_basis)

    def make(strike: float) -> Swaption:
        return Swaption(
            expiry=expiry,
            effective=effective,
            maturity=maturity,
            strike=strike,
            payoff=payoff,
            index=index,
            frequency=frequency,
            basis=fixed_basis,
        )

    probe = make(0.0)
    forward = probe.forward_rate(discounting.curve, forecast.curve)
    strike = arguments.strike if arguments.strike is not None else forward
    option = make(strike)
    annuity = option.annuity(discounting.curve)
    years = option.time_to_expiry(reference, vol_basis)
    value = option.value(
        discounting.curve,
        forecast.curve,
        arguments.volatility,
        convention=convention,
        vol_basis=vol_basis,
    )

    shifted = discounting.curve.shifted(0.0100)
    moved = option.value(
        shifted,
        forecast.curve,
        arguments.volatility,
        convention=convention,
        vol_basis=vol_basis,
    )
    shifted_forward = probe.forward_rate(shifted, forecast.curve)

    strip = Cap(effective=effective, maturity=maturity, strike=strike, payoff=payoff, index=index)
    strip_value = strip.value(
        discounting.curve,
        forecast.curve,
        arguments.volatility,
        convention=convention,
        vol_basis=vol_basis,
        include_first=True,
    )

    payload: dict[str, object] = {
        "reference": reference.isoformat(),
        "expiry": expiry.isoformat(),
        "convention": convention.value,
        "payoff": payoff.value,
        "rate_option": payoff.rate_option,
        "forward_swap_rate": forward,
        "strike": strike,
        "annuity": annuity,
        "years_to_expiry": years,
        "value": value,
        "intrinsic": option.intrinsic(discounting.curve, forecast.curve),
        "discount_shift": {
            "value": moved,
            "relative_change_in_value": (moved - value) / value if value else 0.0,
            "relative_change_in_forward": (shifted_forward - forward) / forward,
            "relative_change_in_annuity": (option.annuity(shifted) - annuity) / annuity,
        },
        "strip": {
            "value": strip_value,
            "over_the_option": strip_value / value - 1.0 if value else 0.0,
            "periods": len(
                strip.caplets(
                    discounting.curve,
                    forecast.curve,
                    arguments.volatility,
                    convention=convention,
                    vol_basis=vol_basis,
                    include_first=True,
                )
            ),
        },
    }
    if value > 0.0:
        payload["implied_volatility_from_its_own_premium"] = implied_volatility(
            value / annuity, forward, strike, years, payoff, convention=convention
        )
    return payload


def run_hullwhite(arguments: argparse.Namespace) -> dict[str, object]:
    """A swaption under Hull-White, both ways, with the model's own diagnostics.

    The three numbers to read first are not prices. The curve repricing error
    says whether the drift fit is intact — it is an identity and must be zero.
    The spread across probe maturities says whether ``A`` and ``B`` agree with
    each other. And the gap between the decomposition and the quadrature says
    whether Jamshidian's theorem is being applied correctly, because the two
    share nothing but the exercise boundary.

    The volatility is either given or fitted to a premium. The mean reversion
    is always given: one quote cannot separate the two, and the report shows
    what that costs by repricing the same option at the reversion either side.
    """
    reference = _date(arguments, "reference")
    discounting = build(arguments)
    curve = discounting.curve
    expiry = _date(arguments, "expiry")
    effective = _date(arguments, "effective") if arguments.effective else expiry
    maturity = _date(arguments, "swap-maturity")
    payoff = Payoff.RECEIVER if arguments.receiver else Payoff.PAYER
    frequency = Frequency[arguments.fixed_frequency.upper()]
    fixed_basis = _basis(arguments.fixed_basis)
    time_basis = _basis(arguments.time_basis)

    if (arguments.volatility is None) == (arguments.premium is None):
        raise BadInput("give exactly one of --volatility and --premium")

    def make(strike: float) -> Swaption:
        return Swaption(
            expiry=expiry,
            effective=effective,
            maturity=maturity,
            strike=strike,
            payoff=payoff,
            frequency=frequency,
            basis=fixed_basis,
        )

    probe = make(0.03)
    schedule = probe.swap.fixed_schedule()
    annuity = sum(
        year_fraction(period.start, period.end, fixed_basis) * curve.discount(period.payment)
        for period in schedule
    )
    forward = (
        curve.discount(schedule[0].adjusted_start) - curve.discount(schedule[-1].payment)
    ) / annuity
    strike = arguments.strike if arguments.strike is not None else forward
    option = make(strike)

    if arguments.volatility is not None:
        model = HullWhite(a=arguments.mean_reversion, sigma=arguments.volatility)
        fit: Calibration | None = None
    else:
        fit = calibrate(
            curve,
            [Quote(option, arguments.premium)],
            reference,
            mean_reversion=arguments.mean_reversion,
            basis=time_basis,
        )
        model = fit.model

    trade = swaption_price(curve, model, option, reference, time_basis)
    years = year_fraction(reference, expiry, time_basis)
    measure = forward_measure(curve, model, years)

    payload: dict[str, object] = {
        "reference": reference.isoformat(),
        "expiry": expiry.isoformat(),
        "payoff": payoff.value,
        "mean_reversion": model.a,
        "volatility": model.sigma,
        "forward_swap_rate": forward,
        "strike": strike,
        "annuity": annuity,
        "years_to_expiry": years,
        "value": trade.price,
        "curve_repricing_error": reprices_curve(curve, model),
        "forward_measure": {
            "mean": measure.mean,
            "instantaneous_forward": curve.instantaneous_forward(years),
            "standard_deviation": measure.standard_deviation,
            "probe_spread": measure.spread,
        },
        "routes": {
            "jamshidian": trade.jamshidian,
            "quadrature": trade.quadrature,
            "relative_gap": trade.gap,
            "reference_rate": trade.reference_rate,
            "monotone": trade.option.is_monotone,
        },
    }
    if fit is not None:
        payload["calibration"] = {
            "premium": arguments.premium,
            "errors": list(fit.errors),
            "worst": fit.worst,
            "iterations": fit.iterations,
        }

    # What the unidentified pair costs: the same option at the reversion either
    # side, refitted to this price, and what that pair does to a nearer expiry.
    if arguments.ridge:
        ridge: list[dict[str, float]] = []
        for reversion in arguments.ridge:
            refit = calibrate(
                curve,
                [Quote(option, trade.price)],
                reference,
                mean_reversion=reversion,
                basis=time_basis,
            )
            ridge.append(
                {
                    "mean_reversion": reversion,
                    "volatility": refit.model.sigma,
                    "refit_error": refit.worst,
                }
            )
        payload["ridge"] = ridge

    if arguments.normal_vol:
        premium = trade.price / annuity
        payload["implied"] = {
            "normal": implied_volatility(
                premium,
                forward=forward,
                strike=strike,
                time=years,
                payoff=payoff,
                convention=Convention.NORMAL,
            ),
            "lognormal": implied_volatility(
                premium,
                forward=forward,
                strike=strike,
                time=years,
                payoff=payoff,
                convention=Convention.LOGNORMAL,
            ),
        }
    return payload


def run_convexity(arguments: argparse.Namespace) -> dict[str, object]:
    """A futures strip's convexity adjustment, all three conventions at once.

    The row to read is ``term_over_ho_lee``. It is above one at the front of the
    strip, because the textbook formula adjusts a continuously compounded rate
    and the contract settles on a simply compounded one, and below one at the
    back, because the textbook formula has no mean reversion in it. Where it
    crosses depends on the reversion speed, so a strip printed at one speed says
    nothing about another.

    The three conventions differ by more than their adjustments. The averaging
    one is measured from the continuously compounded forward rather than the
    simple one, and at a quarterly accrual the gap between those two references
    is larger than the adjustment anywhere inside two years, which is why the
    forward is printed beside each number rather than once at the top.
    """
    discounting = build(arguments)
    curve = discounting.curve
    model = HullWhite(a=arguments.mean_reversion, sigma=arguments.volatility)
    accrual_basis = _basis(arguments.accrual_basis)

    contracts: list[dict[str, object]] = []
    for text in arguments.start:
        start = date.fromisoformat(text)
        end = add_months(start, arguments.months, keep_end_of_month=False)
        expiry = curve.time_to(start)
        closing = curve.time_to(end)
        accrual = year_fraction(start, end, accrual_basis)
        row: dict[str, object] = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "expiry_years": expiry,
            "window_years": closing - expiry,
            "accrual": accrual,
            "continuous_forward": continuous_forward_rate(curve, expiry, closing),
        }
        for settlement in Settlement:
            adjustment = convexity_adjustment(
                curve, model, expiry, closing, accrual=accrual, settlement=settlement
            )
            row[settlement.value] = {
                "futures_rate": adjustment.futures,
                "forward_rate": adjustment.forward,
                "adjustment": adjustment.total,
                "drift": adjustment.drift,
                "jensen": adjustment.jensen,
                "price": 100.0 * (1.0 - adjustment.futures),
            }
        textbook = ho_lee_convexity(model.sigma, expiry, closing)
        row["ho_lee"] = textbook
        term = convexity_adjustment(
            curve, model, expiry, closing, accrual=accrual, settlement=Settlement.TERM
        )
        row["term_over_ho_lee"] = term.total / textbook if textbook > 0.0 else float("nan")
        contracts.append(row)

    return {
        "model": {"mean_reversion": model.a, "volatility": model.sigma},
        "accrual_basis": accrual_basis.value,
        "contracts": contracts,
    }


#: The calendars ``tenor holidays`` can build, by the name typed on the command line.
CALENDARS: dict[str, Callable[[int, int], Calendar]] = {
    "target": target,
    "federal-reserve": federal_reserve,
}


#: Business days from the trade date to FX spot, for every major pair but a few.
SPOT_LAG = 2


def _bundled(names: Sequence[str], first: int, last: int) -> tuple[Calendar, list[Calendar]]:
    """The named calendars built for ``first`` to ``last``, and their join."""
    if len(set(names)) != len(names):
        raise BadInput(
            f"{' '.join(names)} names a calendar twice; joining a "
            "calendar with itself changes nothing, so it is probably a typo"
        )
    built = [CALENDARS[name](first, last) for name in names]
    joint = built[0]
    for one in built[1:]:
        joint = joint.joined(one)
    return joint, built


def _open_on(calendar: Calendar, day: date, what: str) -> date:
    """``day``, if ``calendar`` is open on it; otherwise refused, naming the roll."""
    if not calendar.is_business_day(day):
        rolled = calendar.adjust(day, Rolling.MODIFIED_FOLLOWING)
        raise BadInput(
            f"{what} {day.isoformat()} is not a business day on {calendar.name}; "
            f"modified following would move it to {rolled.isoformat()}"
        )
    return day


def run_holidays(arguments: argparse.Namespace) -> dict[str, object]:
    """The closing days of one calendar, or of several joined, and a date rolled on it.

    It reads no quotes file: a calendar is rules and years. Each closing day
    says which of the joined calendars closes it, because a joint calendar's
    holiday is a day *either* centre is shut, and which one is the first thing
    anyone asks of an unexpected closure.
    """
    first = arguments.first
    last = arguments.last if arguments.last is not None else first
    joint, built = _bundled(arguments.calendar, first, last)
    assert joint.span is not None  # every bundled calendar carries one
    payload: dict[str, object] = {
        "calendar": joint.name,
        "span": {"first": joint.span[0].isoformat(), "last": joint.span[1].isoformat()},
        "closed": [
            {
                "date": day.isoformat(),
                "weekday": day.strftime("%A"),
                "closed_by": ", ".join(one.name for one in built if day in one.holidays),
            }
            for day in sorted(joint.holidays)
        ],
        "closing_days": len(joint.holidays),
    }
    if arguments.adjust is not None:
        day = _date(arguments, "adjust")
        rolling = Rolling[arguments.rolling]
        payload["adjusted"] = {
            "date": day.isoformat(),
            "business_day": joint.is_business_day(day),
            "rolling": rolling.value,
            "rolled_to": joint.adjust(day, rolling).isoformat(),
        }
    return payload


def run_fx(arguments: argparse.Namespace) -> dict[str, object]:
    """Covered interest parity, and whichever of its four quantities is left over.

    With two curves and a spot the forwards are determined, so the report is a
    strip of outrights and their points. Give it observed forwards instead and
    the system is over-determined: the report then inverts them into the foreign
    discount curve they imply and prints the basis against the curve built from
    the foreign quotes, which is the residual nobody can make vanish.

    Two numbers in the output exist to be looked at rather than used. The
    ``lag_pips`` column is what ignoring the two-day spot settlement would cost
    on each tenor, and it barely changes down the column — which is why it is a
    rounding error on a five-year forward and several per cent of a three-month
    one. And ``par_spread`` is a spread paid on an accrual, not a continuously
    compounded basis: the two differ by the day count and the compounding, which
    pull opposite ways, so the basis column and the spread are not the same
    quantity and the report does not pretend otherwise.
    """
    domestic = build(arguments).curve
    foreign_arguments = argparse.Namespace(
        quotes=arguments.foreign_quotes,
        reference=arguments.reference,
        basis=arguments.basis,
        interpolation=arguments.interpolation,
    )
    foreign = build(foreign_arguments).curve
    given_spot = _date(arguments, "spot-date") if arguments.spot_date is not None else None

    observed: list[FxForward] = []
    for entry in arguments.forward or ():
        head, _, tail = entry.partition(":")
        if not tail:
            raise ValueError(
                f"a forward is given as DATE:OUTRIGHT, got {entry!r}"
            )
        observed.append(FxForward(date.fromisoformat(head), float(tail)))
    tenors = [date.fromisoformat(one) for one in arguments.tenor or ()]
    if not tenors:
        tenors = [quote.day for quote in observed]
    if not tenors:
        raise ValueError("give --tenor or --forward, or there is nothing to price")

    calendar = WEEKENDS_ONLY
    if arguments.calendar:
        # A year past the last date, so neither spot nor the swap's final roll
        # can step off the end of what was built.
        latest = max([*tenors, *(quote.day for quote in observed)])
        calendar, _ = _bundled(
            arguments.calendar, domestic.reference.year, latest.year + 1
        )
        for day in sorted(set(tenors) | {quote.day for quote in observed}):
            _open_on(calendar, day, "the forward date")
    if given_spot is not None:
        spot_day = given_spot
        if arguments.calendar:
            _open_on(calendar, given_spot, "--spot-date")
    elif arguments.calendar:
        spot_day = calendar.add_business_days(domestic.reference, SPOT_LAG)
    else:
        spot_day = domestic.reference

    rows: list[dict[str, object]] = []
    for day in sorted(tenors):
        outright = forward_outright(
            arguments.spot, domestic, foreign, day, spot_day=spot_day
        )
        careless = forward_outright(arguments.spot, domestic, foreign, day)
        row: dict[str, object] = {
            "date": day,
            "outright": outright,
            "points": forward_points(arguments.spot, outright),
            "lag_pips": forward_points(arguments.spot, careless)
            - forward_points(arguments.spot, outright),
        }
        rows.append(row)

    payload: dict[str, object] = {
        "calendar": calendar.name,
        "spot": arguments.spot,
        "spot_date": spot_day,
        "forwards": rows,
    }

    if observed:
        implied = implied_curve(
            arguments.spot,
            observed,
            domestic,
            spot_day=spot_day,
            foreign_spot=foreign.discount(spot_day),
        )
        payload["basis"] = [
            {
                "date": point.day,
                "time": point.time,
                "basis_bp": point.spread * 1e4,
            }
            for point in basis_curve(
                implied, foreign, sorted(quote.day for quote in observed)
            )
        ]
        last = max(quote.day for quote in observed)
        schedule = generate(
            spot_day,
            last,
            Frequency[arguments.swap_frequency.upper()],
            calendar=calendar,
            rolling=Rolling.MODIFIED_FOLLOWING,
        )
        accrual = _basis(arguments.accrual_basis)
        try:
            spread = par_basis_spread(schedule, foreign, implied, basis=accrual)
        except OffCurve as beyond:
            # The last forward's date is a maturity, and a maturity on a weekend
            # rolls forward -- so the schedule's final payment can land a day or
            # two past the pillar the forward itself created. The curves have
            # nothing there and saying so is better than quietly shortening the
            # swap, which would be a different trade priced under the right
            # name.
            raise ValueError(
                f"the swap's last payment falls on "
                f"{schedule[-1].payment.isoformat()}, which the rolling "
                f"convention moved past the last forward at "
                f"{last.isoformat()}: {beyond}"
            ) from beyond
        payload["par_spread_bp"] = spread * 1e4
        payload["par_spread_accrual"] = accrual.value
        payload["periods"] = len(schedule)
    return payload


def _fitted_bonds(
    path: str, reference: date, frequency: Frequency, basis: Basis
) -> list[tuple[Bond, float]]:
    """Read ``maturity,coupon,clean[,effective]`` lines into bonds and quotes.

    The coupon is a decimal, as everywhere else here, and a value above one is
    refused rather than fitted: a file written in per cent parses perfectly and
    produces a curve that is wrong by a factor of a hundred, which is the kind
    of mistake that survives a long way.

    An omitted issue date is taken as the most recent coupon anniversary of the
    maturity on or before the reference date. That default is almost always
    invisible, and it is worth saying why rather than implying it is delicate: a
    bullet bond's schedule is generated *backwards* from its maturity, so the
    issue date fixes only the length of the first period. Once settlement is
    past that period the accrual is identical whatever the issue date — 2025-03-07
    and the default 2026-01-15 both accrue 0.0347 on a 2.5% of 2027-07-15 at a
    2026-01-20 settlement. The fourth field therefore matters for exactly one
    case, a bond still inside its first period, and there it matters a lot: an
    issue date of 2026-01-18 accrues 0.0139 instead, two days rather than five.
    """
    months = 12 // int(frequency.value) if int(frequency.value) else 12
    quotes: list[tuple[Bond, float]] = []
    with open(path, encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            fields = [field.strip() for field in line.split(",")]
            if len(fields) not in (3, 4):
                raise ValueError(
                    f"{path}:{number}: expected maturity,coupon,clean[,effective], "
                    f"got {len(fields)} fields"
                )
            maturity = date.fromisoformat(fields[0])
            coupon = float(fields[1])
            if abs(coupon) > 1.0:
                raise ValueError(
                    f"{path}:{number}: a coupon of {coupon} is {coupon * 100:.0f} per "
                    "cent; coupons here are decimals, so 4.5% is 0.045"
                )
            clean = float(fields[2])
            if len(fields) == 4:
                effective = date.fromisoformat(fields[3])
            else:
                effective = maturity
                while effective > reference:
                    effective = add_months(
                        effective, -months, keep_end_of_month=False
                    )
            quotes.append(
                (
                    Bond(
                        effective=effective,
                        maturity=maturity,
                        coupon=coupon,
                        frequency=frequency,
                        basis=basis,
                    ),
                    clean,
                )
            )
    if not quotes:
        raise ValueError(f"{path}: no bond quotes in the file")
    return quotes


def _fit_rows(fit: CurveFit, quotes: list[tuple[Bond, float]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (bond, clean), residual, weighted in zip(
        quotes, fit.residuals, fit.weighted, strict=True
    ):
        rows.append(
            {
                "bond": bond.name,
                "maturity": bond.maturity.isoformat(),
                "quoted_clean": clean,
                "fitted_clean": clean + residual,
                "price_error": residual,
                "weighted_error": weighted,
            }
        )
    return rows


def run_fit(arguments: argparse.Namespace) -> dict[str, object]:
    """Fit a parametric forward curve to bond prices, and say what it did not fit.

    The headline is two numbers, not one. The curve is determined — the quotes
    are repriced to a fraction of a basis point — and its parameters are not:
    the band of decays that reprice within the stated tolerance is reported
    beside the fitted value, and so is how far the level parameters travel
    across that band. On a ten-bond government curve at ten basis points of
    tolerance the decay runs over a factor of a hundred and the slope
    coefficient moves by thousands, which is why quoting a fitted ``b1`` as the
    slope of the curve is quoting a number nobody measured.
    """
    reference = _date(arguments, "reference")
    settlement = (
        _date(arguments, "settlement") if arguments.settlement else reference
    )
    frequency = Frequency[arguments.frequency.upper()]
    quotes = _fitted_bonds(
        arguments.bonds, reference, frequency, _basis(arguments.bond_basis)
    )
    family = Family[arguments.family.upper()]
    weighting = Weighting[arguments.weighting.upper()]
    fit = fit_bonds(
        reference,
        quotes,
        settlement,
        family=family,
        basis=_basis(arguments.basis),
        weighting=weighting,
        tolerance=arguments.tolerance,
    )
    band = fit.identified
    payload: dict[str, object] = {
        "reference": reference.isoformat(),
        "settlement": settlement.isoformat(),
        "family": family.value,
        "weighting": weighting.value,
        "quotes": len(quotes),
        "parameters": family.levels + family.decays,
        "levels": list(fit.curve.levels),
        "decays": list(fit.curve.decays),
        "long_rate": fit.curve.long_rate,
        "short_rate": fit.curve.short_rate,
        "root_mean_square": fit.rms,
        "worst": fit.worst,
        "worst_quote": fit.worst_quote,
        "gauss_newton_steps": fit.iterations,
        "condition": fit.condition,
        "tolerance": band.tolerance,
        "decays_lowest": list(band.lowest),
        "decays_highest": list(band.highest),
        "decay_ratio": band.widest,
        "decays_bounded": list(band.bounded),
        "level_spread": list(band.level_spread),
        "quote_errors": _fit_rows(fit, quotes),
        "zero_curve": [
            {"years": years, "zero": fit.curve.zero(float(years))}
            for years in (1, 2, 3, 5, 7, 10, 20, 30)
        ],
    }
    units = "rate" if weighting is Weighting.YIELD else "price per 100"
    payload["reading"] = (
        f"{len(quotes)} quotes fitted by {family.levels + family.decays} parameters to "
        f"{fit.rms:.3e} ({units}), worst {fit.worst:.3e} on {fit.worst_quote}. "
        f"Within {band.tolerance:.0e} the decays run "
        + ", ".join(
            f"{low:.3f} to {high:.3f}"
            for low, high in zip(band.lowest, band.highest, strict=True)
        )
        + f" — a factor of {band.widest:.2f} — across which the level parameters move "
        + ", ".join(f"{spread:.3g}" for spread in band.level_spread)
        + ". The curve is determined; these parameters are not."
    )
    return payload


def run_overnight(arguments: argparse.Namespace) -> dict[str, object]:
    """One accrual period under every convention, and the same as a leg spread.

    Two tables, and the second is the one worth reading. A single period across
    a policy step shows the conventions at their largest; a whole leg shows what
    survives once only one period in twelve spans the step, which is a factor of
    ten smaller and is the number that gets quoted.
    """
    built = build(arguments)
    curve = built.curve
    start = _date(arguments, "start")
    end = _date(arguments, "end")
    basis = _basis(arguments.index_basis)
    plain = OvernightIndex(basis=basis)
    lag = arguments.lag
    candidates: list[tuple[str, OvernightIndex]] = [("in arrears", plain)]
    for observation in (Observation.LOOKBACK, Observation.SHIFT, Observation.LOCKOUT):
        candidates.append(
            (
                f"{observation.value} {lag}d",
                OvernightIndex(basis=basis, observation=observation, days=lag),
            )
        )
    candidates.append(
        ("arithmetic", OvernightIndex(basis=basis, averaging=Averaging.ARITHMETIC))
    )
    candidates.append(
        (f"payment lag {lag}d", OvernightIndex(basis=basis, payment_lag=lag))
    )

    reference = compounded_rate(curve, start, end, plain)
    rows = []
    for label, index in candidates:
        rate = compounded_rate(curve, start, end, index)
        row: dict[str, object] = {
            "convention": label,
            "rate": rate.rate,
            "basis_points_against_arrears": (rate.rate - reference.rate) * 1e4,
            "telescopes": index.telescopes,
            "observations": rate.days,
            "weight_less_accrual": rate.weight - rate.accrual,
        }
        if index.telescopes:
            factor = replication_factor(curve, start, end, index)
            row["replication_error"] = abs(rate.growth / factor - 1.0)
        rows.append(row)

    payload: dict[str, object] = {
        "reference": curve.reference.isoformat(),
        "period": f"{start.isoformat()}..{end.isoformat()}",
        "index_basis": basis.value,
        "lag": lag,
        "business_days": reference.days,
        "accrual": reference.accrual,
        "in_arrears": reference.rate,
        "replicating_factor": replication_factor(curve, start, end, plain),
        "conventions": rows,
    }

    if arguments.maturity is not None:
        maturity = _date(arguments, "maturity")
        leg = OvernightLeg(
            effective=start,
            maturity=maturity,
            index=plain,
            frequency=Frequency[arguments.leg_frequency.upper()],
        )
        margins = []
        for label, index in candidates[1:]:
            margins.append(
                {
                    "convention": label,
                    "basis_points": convention_margin(leg, index, curve) * 1e4,
                }
            )
        payload["leg"] = {
            "maturity": maturity.isoformat(),
            "frequency": leg.frequency.name,
            "periods": len(leg.schedule),
            "value": leg.value(curve),
            "annuity": leg.annuity(curve),
            "margins": margins,
        }
    return payload


def _report(payload: dict[str, object], as_json: bool) -> str:
    if as_json:
        return json.dumps(payload, indent=2, default=str)
    return "\n".join(_lines(payload, ""))


def _lines(payload: dict[str, object], indent: str) -> list[str]:
    """Render a payload as text, recursing into nested mappings.

    Recursive rather than two levels deep by hand. A nested mapping used to fall
    through to ``str``, so the ``credit`` command's bond block printed as a
    Python dict on one line, complete with quotes and braces -- readable, in the
    sense that everything is in there somewhere.
    """
    lines: list[str] = []
    for key, item in payload.items():
        if isinstance(item, dict):
            lines.append(f"{indent}{key}:")
            lines.extend(_lines(item, indent + "  "))
        elif isinstance(item, list):
            lines.append(f"{indent}{key}:")
            for entry in item:
                if isinstance(entry, dict):
                    lines.append(
                        indent + "  " + "  ".join(f"{k}={_show(v)}" for k, v in entry.items())
                    )
                else:  # pragma: no cover - every list here holds dicts
                    lines.append(f"{indent}  {entry}")
        else:
            lines.append(f"{indent}{key}: {_show(item)}")
    return lines


def _show(item: object) -> str:
    if isinstance(item, float):
        return f"{item:.10g}"
    return str(item)


def _credit_quotes(text: str) -> list[tuple[date, float]]:
    """Parse ``maturity,spread`` rows, naming the line of anything malformed.

    Spreads are read in basis points, because that is how they are quoted and
    a file of decimals is one misplaced factor of ten from a curve that looks
    entirely plausible.
    """
    quotes: list[tuple[date, float]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [cell.strip() for cell in line.replace(",", " ").split()]
        if len(parts) != 2:
            raise ValueError(
                f"line {number}: {raw.strip()!r} has {len(parts)} fields, expected "
                "a maturity and a spread in basis points"
            )
        try:
            maturity = date.fromisoformat(parts[0])
        except ValueError as bad:
            raise ValueError(f"line {number}: {parts[0]!r} is not an ISO date") from bad
        try:
            spread = float(parts[1])
        except ValueError as bad:
            raise ValueError(f"line {number}: {parts[1]!r} is not a number") from bad
        quotes.append((maturity, spread / 1e4))
    if not quotes:
        raise ValueError("the spread file holds no quotes")
    return quotes


def run_bermudan(arguments: argparse.Namespace) -> dict[str, object]:
    """A Bermudan swaption, the Europeans inside it, and what the extra dates buy.

    The price on its own says very little. A Bermudan is worth at least the best
    of its co-terminal Europeans, because exercising only on that one date is a
    strategy available to it, so the number that says whether a desk is paying
    for optionality is the *switch value* — the excess over that best single
    date. It is reported both absolutely and as a share.

    Two diagnostics say whether the lattice is sound. The curve error is an
    identity of the forward induction and has to be zero to floating point. The
    forward bond error is the scheme's real approximation: it is first order in
    the step and always negative, so it is the number to watch when deciding
    whether ``--steps-per-year`` is high enough.

    The boundary column is the short rate at which exercising stops being worse
    than waiting, and it falls across the dates because a shorter remaining swap
    gives up less by being taken.
    """
    reference = _date(arguments, "reference")
    discounting = build(arguments)
    curve = discounting.curve
    expiries = tuple(date.fromisoformat(one) for one in arguments.expiry)
    maturity = _date(arguments, "swap-maturity")
    payoff = Payoff.RECEIVER if arguments.receiver else Payoff.PAYER
    frequency = Frequency[arguments.fixed_frequency.upper()]
    fixed_basis = _basis(arguments.fixed_basis)
    time_basis = _basis(arguments.time_basis)
    slow = (arguments.slow_mean_reversion, arguments.slow_volatility)
    if (slow[0] is None) != (slow[1] is None):
        raise ValueError(
            "--slow-mean-reversion and --slow-volatility describe one factor and "
            "come together; give both for G2++, or neither for Hull-White"
        )
    two_factor = slow[0] is not None
    if arguments.correlation is not None and not two_factor:
        raise ValueError(
            "--correlation is between two factors; give --slow-mean-reversion and "
            "--slow-volatility as well, or leave it out for Hull-White"
        )
    if arguments.quadrature and two_factor:
        raise ValueError(
            "--quadrature prices the Hull-White Europeans a second way; under G2++ "
            "the Europeans already come from the two-factor integrals"
        )
    steps_per_year = arguments.steps_per_year
    if steps_per_year is None:
        steps_per_year = 24 if two_factor else 48
    model = HullWhite(a=arguments.mean_reversion, sigma=arguments.volatility)

    probe = BermudanSwaption(
        expiries=expiries,
        maturity=maturity,
        strike=0.03,
        payoff=payoff,
        frequency=frequency,
        basis=fixed_basis,
    )
    schedule = probe.schedule()
    annuity = sum(
        year_fraction(period.start, period.end, fixed_basis) * curve.discount(period.payment)
        for period in schedule
    )
    forward = (
        curve.discount(schedule[0].adjusted_start) - curve.discount(schedule[-1].payment)
    ) / annuity
    strike = arguments.strike if arguments.strike is not None else forward
    option = BermudanSwaption(
        expiries=expiries,
        maturity=maturity,
        strike=strike,
        payoff=payoff,
        frequency=frequency,
        basis=fixed_basis,
    )
    if two_factor:
        return _two_factor_bermudan(
            arguments, curve, option, reference, time_basis, steps_per_year, forward
        )
    value = bermudan_swaption(
        curve,
        model,
        option,
        reference,
        basis=time_basis,
        steps_per_year=steps_per_year,
    )
    last = value.steps[-1]
    payload: dict[str, object] = {
        "instrument": option.name,
        "strike": strike,
        "forward_swap_rate": forward,
        "price": value.price,
        "best_european": value.best_european,
        "switch_value": value.switch_value,
        "switch_share_of_best": value.switch_value / value.best_european
        if value.best_european
        else None,
        "model": {"mean_reversion": model.a, "volatility": model.sigma},
        "lattice": {
            "steps": value.tree.steps,
            "nodes": value.tree.nodes,
            "spacing": value.tree.spacing,
            "curve_error": value.tree.curve_error(curve),
            "forward_bond_error": value.tree.forward_bond_error(
                curve, model, last.step, last.time + 1.0
            ),
            "single_boundary_everywhere": value.crossings == 0,
        },
        "dates": [
            {
                "expiry": step.expiry,
                "european": step.european,
                "boundary": step.boundary,
                "exercised": step.exercised,
            }
            for step in value.steps
        ],
    }
    if arguments.quadrature:
        payload["europeans_by_quadrature"] = list(
            coterminal_europeans(curve, model, option, reference, time_basis, Method.QUADRATURE)
        )
    return payload


def _two_factor_bermudan(
    arguments: argparse.Namespace,
    curve: DiscountCurve,
    option: BermudanSwaption,
    reference: date,
    time_basis: Basis,
    steps_per_year: int,
    forward: float,
) -> dict[str, object]:
    """The same report under G2++, with the two-factor tree's own diagnostics.

    There is no boundary column: with two factors the exercise boundary is a
    curve in the plane, not a rate. In its place the lattice reports how much
    of the model's correlation the coupled branches could not carry, which is
    zero for a model with no correlation and is the number to read before
    trusting a price at a strong one.
    """
    model = G2(
        a=arguments.mean_reversion,
        sigma=arguments.volatility,
        b=arguments.slow_mean_reversion,
        eta=arguments.slow_volatility,
        rho=arguments.correlation if arguments.correlation is not None else 0.0,
    )
    value = g2_bermudan_swaption(
        curve, model, option, reference, basis=time_basis, steps_per_year=steps_per_year
    )
    return {
        "instrument": option.name,
        "strike": option.strike,
        "forward_swap_rate": forward,
        "price": value.price,
        "best_european": value.best_european,
        "switch_value": value.switch_value,
        "switch_share_of_best": value.switch_value / value.best_european
        if value.best_european
        else None,
        "model": {
            "mean_reversion": model.a,
            "volatility": model.sigma,
            "slow_mean_reversion": model.b,
            "slow_volatility": model.eta,
            "correlation": model.rho,
        },
        "lattice": {
            "steps": value.tree.steps,
            "nodes": value.tree.nodes,
            "spacing": value.tree.spacing_x,
            "slow_spacing": value.tree.spacing_y,
            "width": value.tree.width_x,
            "slow_width": value.tree.width_y,
            "curve_error": value.tree.curve_error(curve),
            "correlation_shortfall": value.tree.shortfall,
            "shortfall_mass": value.tree.shortfall_mass,
        },
        "dates": [
            {
                "expiry": step.expiry,
                "european": step.european,
                "exercised": step.exercised,
            }
            for step in value.steps
        ],
    }


def run_caplets(arguments: argparse.Namespace) -> dict[str, object]:
    """Strip caplet volatilities out of flat cap quotes and say what they cost.

    The repriced column is there for the same reason the credit command prints
    the triangle beside the hazard rate: it is the only check on the bootstrap
    that does not go through another approximation, and it is cheap.

    The sensitivity and indeterminacy columns are the two ways this problem
    goes wrong, and they fail at opposite ends. The first says how far a basis
    point of quoting error moves the bucket, which grows with maturity as each
    bucket becomes a smaller share of its cap's premium. The second says how
    sharply the bucket is pinned at a perfect quote, which collapses as the
    strike moves into the money -- a premium can be monotone in the volatility
    and still not respond to it.
    """
    reference = _date(arguments, "reference")
    discounting = build(arguments)
    index = ForecastIndex(
        tenor=Frequency[arguments.index_tenor.upper()],
        basis=_basis(arguments.index_basis),
    )
    projection = shifted_forecast(discounting.curve, arguments.basis_spread)
    quotes = _cap_quotes(Path(arguments.caps).read_text())
    payoff = Payoff.RECEIVER if arguments.floor else Payoff.PAYER
    convention = Convention.NORMAL if arguments.normal else Convention.LOGNORMAL

    curve = strip_caplets(
        quotes,
        _date(arguments, "effective"),
        arguments.strike,
        discounting.curve,
        projection,
        index=index,
        payoff=payoff,
        convention=convention,
        vol_basis=_basis(arguments.vol_basis),
    )

    rows = []
    worst = 0.0
    for bucket in curve.buckets:
        repriced = flat_volatility(
            curve,
            bucket.maturity,
            _date(arguments, "effective"),
            discounting.curve,
            projection,
            index=index,
            payoff=payoff,
            convention=convention,
            vol_basis=_basis(arguments.vol_basis),
        )
        worst = max(worst, abs(repriced - bucket.quoted))
        rows.append(
            {
                "maturity": bucket.maturity.isoformat(),
                "first_fixing": bucket.first_fixing.isoformat(),
                "last_fixing": bucket.last_fixing.isoformat(),
                "periods": bucket.periods,
                "quoted": bucket.quoted,
                "repriced": repriced,
                "caplet": bucket.volatility,
                "over_quote": bucket.volatility - bucket.quoted,
                "sensitivity": bucket.sensitivity,
                "indeterminacy": bucket.indeterminacy,
            }
        )
    low, high = curve.stripped_span
    quoted_low, quoted_high = curve.quoted_span
    return {
        "reference": reference.isoformat(),
        "strike": arguments.strike,
        "buckets": rows,
        "quoted_span": [quoted_low, quoted_high],
        "stripped_span": [low, high],
        "worst_repricing_error": worst,
    }


def _cap_quotes(text: str) -> list[CapQuote]:
    """Parse ``maturity,flat-volatility`` rows.

    Volatilities are decimals -- 0.18, not 18 -- and a value above one is
    refused rather than used, for the same reason the futures basket refuses a
    coupon in per cent: a file in the other unit parses perfectly and is wrong
    by a factor of a hundred.
    """
    quotes = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = [field.strip() for field in line.replace(",", " ").split()]
        if len(fields) != 2:
            raise BadInput(
                f"line {number} has {len(fields)} fields; a cap quote is a "
                f"maturity and a flat volatility: 2031-01-15,0.26"
            )
        try:
            maturity = date.fromisoformat(fields[0])
        except ValueError as bad:
            raise BadInput(f"line {number}: {fields[0]!r} is not a date") from bad
        volatility = float(fields[1])
        if volatility > 1.0:
            raise BadInput(
                f"line {number} quotes a volatility of {volatility}, which is "
                "over 100%. Quotes here are decimals: 0.26, not 26."
            )
        quotes.append(CapQuote(maturity, volatility))
    if not quotes:
        raise BadInput("the cap quote file has no quotes in it")
    return quotes


def run_credit(arguments: argparse.Namespace) -> dict[str, object]:
    """Strip a survival curve from par spreads and say what it implies.

    The credit triangle is printed beside every stripped hazard rate rather
    than instead of it. The rule of thumb is close enough to be useful and
    wrong by an amount that depends on the interest rate and the premium
    frequency rather than on the credit, which is not what most people expect
    of it, so showing both is more informative than showing either.
    """
    built = build(arguments)
    reference = built.curve.reference
    quotes = _credit_quotes(Path(arguments.spreads).read_text())
    frequency = Frequency[arguments.frequency.upper()]
    swaps = [
        CreditDefaultSwap.standard(
            reference,
            maturity,
            0.0,
            calendar=WEEKENDS_ONLY,
            basis=_basis(arguments.premium_basis),
            frequency=frequency,
        )
        for maturity, _ in quotes
    ]
    spreads = [spread for _, spread in quotes]
    curve = bootstrap_hazards(
        swaps,
        spreads,
        built.curve,
        recovery=arguments.recovery,
        basis=_basis(arguments.basis),
    )

    points = []
    worst = 0.0
    for pillar, swap, quoted in zip(curve.pillars, swaps, spreads, strict=True):
        repriced = swap.par_spread(curve, built.curve)
        worst = max(worst, abs(repriced - quoted))
        points.append(
            {
                "date": pillar.day.isoformat(),
                "years": round(pillar.time, 6),
                "quoted_bp": round(quoted * 1e4, 6),
                "repriced_bp": round(repriced * 1e4, 6),
                "forward_hazard": pillar.hazard,
                # The triangle produces a *flat* hazard to the maturity, so
                # the thing to compare it against is the average hazard to
                # that date, not the forward rate over the last bucket. At
                # the long end of an upward-sloping curve those differ by
                # half as much again, and putting the forward beside the
                # triangle invites exactly the wrong reading.
                "average_hazard": pillar.hazard
                if pillar.time <= 0.0
                else curve.integrated_hazard(pillar.time) / pillar.time,
                "triangle_hazard": triangle_hazard(quoted, arguments.recovery),
                "survival": curve.survival(pillar.day),
                "default_probability": curve.default_probability(pillar.day),
                "risky_annuity": swap.risky_annuity(curve, built.curve),
            }
        )

    result: dict[str, object] = {
        "reference": reference.isoformat(),
        "recovery": arguments.recovery,
        "worst_repricing_error_bp": worst * 1e4,
        "pillars": points,
    }
    if arguments.position_maturity:
        effective = (
            _date(arguments, "position-effective")
            if arguments.position_effective
            else reference
        )
        position = CreditDefaultSwap.standard(
            effective,
            _date(arguments, "position-maturity"),
            arguments.position_coupon,
            calendar=WEEKENDS_ONLY,
            basis=_basis(arguments.premium_basis),
            frequency=frequency,
            notional=arguments.position_notional,
        )
        settlement = position.upfront(curve, built.curve)
        accrued_worth = position.accrued_value(curve, built.curve)
        result["position"] = {
            "effective": effective.isoformat(),
            "maturity": position.schedule.maturity.isoformat(),
            "coupon_bp": arguments.position_coupon * 1e4,
            "notional": arguments.position_notional,
            "periods_remaining": len(position.remaining(reference)),
            "periods_total": len(position.schedule),
            "par_spread_bp": position.par_spread(curve, built.curve) * 1e4,
            "risky_annuity": position.risky_annuity(curve, built.curve),
            "protection_leg": position.protection_leg(curve, built.curve),
            "premium_leg": position.premium_leg(curve, built.curve),
            # The quoted accrued is a day count, undiscounted and owed whatever
            # happens. Its present value is the same slice of coupon paid only
            # on survival to the payment date. Both, because the gap between
            # them is the reason the principal is not a present value.
            "accrued": settlement.accrued,
            "accrued_value": accrued_worth,
            "principal": settlement.principal,
            "cash": settlement.cash,
        }
    if arguments.bond_maturity:
        bond = Bond(
            effective=reference,
            maturity=_date(arguments, "bond-maturity"),
            coupon=arguments.bond_coupon,
            frequency=frequency,
            basis=_basis(arguments.basis),
        )
        risky = risky_bond_price(bond, curve, built.curve)
        riskless = bond.price_from_curve(built.curve, reference)
        result["bond"] = {
            "maturity": bond.maturity.isoformat(),
            "coupon": arguments.bond_coupon,
            "riskless_price": riskless,
            "risky_price": risky,
            "credit_cost": riskless - risky,
        }
    return result


def _basket(text: str, *, bond_basis: Basis, frequency: Frequency) -> list[tuple[Bond, float]]:
    """Parse a deliverable basket: ``maturity, coupon, clean price[, label]``.

    Comma separated if the line has a comma, whitespace otherwise, and a label
    may carry spaces because it is whatever is left of the line. The coupon is a
    decimal and the price is per 100, both stated in the help rather than
    guessed at here: a basket file with coupons in per cent parses perfectly and
    produces conversion factors an order of magnitude out, so the error to avoid
    is the one that does not raise.
    """
    basket: list[tuple[Bond, float]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = (
            [cell.strip() for cell in line.split(",", 3)] if "," in line else line.split(None, 3)
        )
        if len(fields) < 3:
            raise ValueError(
                f"line {number}: {raw.strip()!r} has {len(fields)} fields, expected a "
                "maturity, a coupon and a clean price"
            )
        try:
            maturity = date.fromisoformat(fields[0])
        except ValueError as bad:
            raise ValueError(f"line {number}: {fields[0]!r} is not an ISO date") from bad
        try:
            coupon = float(fields[1])
            price = float(fields[2])
        except ValueError as bad:
            raise ValueError(
                f"line {number}: {fields[1]!r} and {fields[2]!r} are not both numbers"
            ) from bad
        if coupon > 1.0:
            raise ValueError(
                f"line {number}: a coupon of {coupon} is a percentage, not a decimal; "
                "write 0.0475 rather than 4.75"
            )
        label = fields[3].strip() if len(fields) > 3 else ""
        basket.append(
            (
                Bond(
                    effective=date(maturity.year - 40, maturity.month, maturity.day),
                    maturity=maturity,
                    coupon=coupon,
                    frequency=frequency,
                    basis=bond_basis,
                    accrual=Accrual.PERIOD_FRACTION,
                    label=label,
                ),
                price,
            )
        )
    if not basket:
        raise ValueError("the basket file holds no deliverable bonds")
    return basket


def run_futures(arguments: argparse.Namespace) -> dict[str, object]:
    """Price the basis of a deliverable bond future against a quoted basket.

    This is the one command that takes no curve. The whole calculation is the
    bond's own quoted price, its conversion factor and a money-market financing
    rate, and asking for a file of swap quotes to compute it would be asking for
    something it does not read. The switch walk prices the basket off a flat
    yield instead, which is stated in the output so that nobody reads those
    prices as the quoted ones.
    """
    bond_basis = _basis(arguments.bond_basis)
    frequency = Frequency[arguments.frequency.upper()]
    basket = _basket(Path(arguments.basket).read_text(), bond_basis=bond_basis, frequency=frequency)
    settlement = _date(arguments, "settlement")
    future = BondFuture(
        first_delivery=_date(arguments, "first-delivery"),
        delivery=_date(arguments, "delivery"),
        notional_coupon=arguments.notional_coupon,
        digits=arguments.digits,
        money_basis=_basis(arguments.money_basis),
    )
    bonds = [bond for bond, _ in basket]
    prices = [price for _, price in basket]
    ranked = cheapest_to_deliver(
        bonds,
        future,
        clean_prices=prices,
        futures_price=arguments.price,
        settlement=settlement,
        repo=arguments.repo,
    )
    deliverables = [
        {
            "bond": entry.bond.name,
            "maturity": entry.bond.maturity.isoformat(),
            "coupon": entry.bond.coupon,
            "conversion_factor": entry.conversion_factor,
            "clean_price": entry.clean_price,
            "accrued_at_delivery": entry.accrued_at_delivery,
            "invoice_price": entry.invoice_price,
            "gross_basis": entry.gross_basis,
            "carry": entry.carry,
            "net_basis": entry.net_basis,
            "implied_repo": entry.implied_repo,
            "financed_balance": entry.financed_balance,
            "breakeven_futures_price": entry.breakeven_futures_price,
            "interim_coupons": [
                {"date": day.isoformat(), "amount": amount} for day, amount in entry.interim_coupons
            ],
        }
        for entry in ranked.basis
    ]
    result: dict[str, object] = {
        "contract": future.name,
        "first_delivery": future.first_delivery.isoformat(),
        "delivery": future.delivery.isoformat(),
        "settlement": settlement.isoformat(),
        "notional_coupon": future.notional_coupon,
        "quoted_price": arguments.price,
        "repo": arguments.repo,
        "deliverables": deliverables,
        "cheapest_to_deliver": {
            "by_implied_repo": ranked.by_implied_repo.bond.name,
            "by_net_basis": ranked.by_net_basis.bond.name,
            "by_futures_price": ranked.by_futures_price.bond.name,
            "unanimous": ranked.unanimous,
            # The price the basket justifies, against the price it is quoted at.
            # A quote below this is the delivery option being paid for; a quote
            # above it is an arbitrage or a stale price.
            "implied_futures_price": ranked.implied_futures_price,
            "quote_less_implied": arguments.price - ranked.implied_futures_price,
        },
    }
    if arguments.switch:
        levels = delivery_switch(
            bonds,
            future,
            settlement=settlement,
            repo=arguments.repo,
            yields=arguments.switch,
        )
        result["switch"] = {
            "priced_at": "a flat yield, not the quoted prices",
            "levels": [
                {
                    "yield": level.yield_level,
                    "cheapest": level.cheapest,
                    "runner_up": level.runner_up,
                    "futures_price": level.futures_price,
                    "margin": level.margin,
                }
                for level in levels
            ],
        }
    if arguments.volatility is not None:
        option = delivery_option(
            bonds,
            future,
            settlement=settlement,
            forward_level=arguments.forward_level,
            volatility=arguments.volatility,
        )
        result["delivery_option"] = {
            "priced_at": "the delivery date, not settlement",
            "forward_level": option.forward_level,
            "yield_volatility": arguments.volatility,
            "yield_deviation_at_delivery": option.yield_deviation,
            "intrinsic": option.intrinsic,
            "intrinsic_cheapest": option.intrinsic_cheapest,
            "futures_price": option.futures_price,
            # Reported apart because their signs are fixed and opposite, and
            # their sum is not a delivery option.
            "convexity": option.convexity,
            "switch": option.switch,
            "net": option.net,
            "kinks": list(option.kinks),
            "probabilities": [
                {"bond": name, "probability": share} for name, share in option.probabilities
            ],
        }
    return result


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="tenor", description="Build a curve from quotes and measure things on it."
    )
    # Worth having for its own sake, and it doubles as the cheapest possible smoke
    # test of an install: it imports the package and prints something.
    root.add_argument("--version", action="version", version=f"tenor {__version__}")
    root.add_argument("--json", action="store_true", help="machine readable output")
    subcommands = root.add_subparsers(dest="command", required=True)

    def shared(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("quotes", help="a file of instrument quotes")
        sub.add_argument("--reference", required=True, help="the curve's reference date, ISO")
        sub.add_argument(
            "--basis",
            required=True,
            choices=[one.name for one in Basis],
            help="the day count the curve measures its own year fractions in",
        )
        sub.add_argument(
            "--interpolation",
            default=Interpolation.LOG_LINEAR_DISCOUNT.name,
            choices=[one.name for one in Interpolation],
            help="what the curve does between pillars. The default holds the "
            "forward flat across each gap, which is the only choice here that "
            "cannot put a negative forward between two positive quotes.",
        )

    def bond_arguments(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--maturity", required=True, help="the bond's maturity, ISO")
        sub.add_argument("--coupon", required=True, type=float, help="annual, as 0.05")
        sub.add_argument(
            "--frequency",
            default="SEMI_ANNUAL",
            choices=[one.name for one in Frequency],
            help="how often the bond pays",
        )
        sub.add_argument(
            "--bond-basis",
            default=Basis.THIRTY_360_BOND.name,
            choices=[one.name for one in Basis],
            help="the day count the bond's own coupons accrue on, which is not "
            "the curve's and is what settles accrued interest",
        )

    curve = subcommands.add_parser("curve", help="bootstrap and print the curve")
    shared(curve)
    curve.set_defaults(run=run_curve)

    price = subcommands.add_parser("price", help="price a bond and measure its risk")
    shared(price)
    bond_arguments(price)
    price.add_argument("--quote", type=float, help="a clean price, to extract spreads against")
    price.set_defaults(run=run_price)

    assetswap = subcommands.add_parser(
        "assetswap", help="the spread on the leg the bond is actually swapped into"
    )
    shared(assetswap)
    bond_arguments(assetswap)
    assetswap.add_argument("--quote", type=float, help="a clean price; the curve's own if omitted")
    assetswap.add_argument(
        "--leg-frequency",
        default=Frequency.QUARTERLY.name,
        choices=[one.name for one in Frequency],
        help="the floating leg's frequency, which the quote depends on",
    )
    assetswap.add_argument(
        "--leg-basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="the day count the floating leg accrues on. The spread is money "
        "divided by that leg's annuity, so this moves it by over a per cent.",
    )
    assetswap.add_argument(
        "--legs",
        action="store_true",
        help="print the same money divided by six different annuities",
    )
    assetswap.set_defaults(run=run_assetswap)

    risk = subcommands.add_parser("risk", help="break the risk down two ways")
    shared(risk)
    bond_arguments(risk)
    risk.add_argument(
        "--buckets",
        nargs="+",
        required=True,
        help="key rate buckets, in years",
    )
    risk.set_defaults(run=run_risk)

    fitted = subcommands.add_parser(
        "fit",
        help="fit a parametric forward curve to bond prices",
        description=(
            "Fits a Nelson-Siegel or Svensson forward curve to more bond quotes "
            "than it has parameters, which is the case the bootstrap cannot "
            "serve: a set of bonds that disagree with one another and no curve "
            "that prices all of them. Reports the band of decay parameters that "
            "reprice the quotes within the stated tolerance, and how far the "
            "level parameters move across it, because the fitted curve is "
            "determined and the fitted parameters are not."
        ),
    )
    fitted.add_argument("bonds", help="a file of maturity,coupon,clean[,effective] lines")
    fitted.add_argument("--reference", required=True, help="the curve's reference date, ISO")
    fitted.add_argument(
        "--settlement", help="the date the quotes are for; the reference date by default"
    )
    fitted.add_argument(
        "--basis",
        required=True,
        choices=[one.name for one in Basis],
        help="the day count the curve measures its own year fractions in",
    )
    fitted.add_argument(
        "--family",
        default=Family.NELSON_SIEGEL.name,
        choices=[one.name for one in Family],
        help="the shape fitted. SVENSSON adds a second hump and a second decay, "
        "which buys flexibility at the long end and costs identifiability: the "
        "reported decay band is usually much wider for it.",
    )
    fitted.add_argument(
        "--weighting",
        default=Weighting.YIELD.name,
        choices=[one.name for one in Weighting],
        help="PRICE weights price errors equally and leaves the short end loose",
    )
    fitted.add_argument(
        "--tolerance",
        type=float,
        default=1e-4,
        help="the repricing tolerance the decay band is measured at; a basis point by default",
    )
    fitted.add_argument(
        "--frequency",
        default="SEMI_ANNUAL",
        choices=[one.name for one in Frequency],
        help="how often the bonds in the quote file pay",
    )
    fitted.add_argument(
        "--bond-basis",
        default=Basis.THIRTY_360_BOND.name,
        choices=[one.name for one in Basis],
        help="the day count those coupons accrue on",
    )
    fitted.set_defaults(run=run_fit)

    ahead = subcommands.add_parser(
        "horizon",
        help="carry and roll-down over a holding period",
        description=(
            "Splits a holding-period return into the part that is free and the "
            "part that is not. Carry — coupon income plus the forward price "
            "change — is identically the financing cost on an arbitrage-free "
            "curve, so the whole of the expected excess return is roll-down."
        ),
    )
    shared(ahead)
    bond_arguments(ahead)
    ahead.add_argument("--horizon", required=True, help="end of the holding period, ISO")
    ahead.set_defaults(run=run_horizon)

    floating = subcommands.add_parser(
        "floating",
        help="price a floating rate note and report both of its durations",
        description=(
            "A floater at its quoted margin is worth exactly par on any curve, and "
            "its rate duration is exactly zero. What it has instead is spread "
            "duration, over its whole life. Both are reported because reporting "
            "one as 'the duration' would report the wrong one."
        ),
    )
    shared(floating)
    floating.add_argument("--maturity", required=True, help="the note's maturity, ISO")
    floating.add_argument(
        "--quoted-margin",
        required=True,
        type=float,
        help="the spread over the index the note pays, as 0.0075 for 75bp",
    )
    floating.add_argument(
        "--issued",
        default=None,
        help="the note's original effective date, ISO. Defaults to the reference "
        "date, which makes settlement a reset date.",
    )
    floating.add_argument(
        "--frequency",
        default="QUARTERLY",
        choices=[one.name for one in Frequency],
        help="how often the note resets and pays, which are the same dates",
    )
    floating.add_argument(
        "--note-basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="the day count the note's coupons accrue on, which is not the "
        "curve's and is what the discount margin is quoted against",
    )
    floating.add_argument(
        "--margin",
        type=float,
        default=None,
        help="the discount margin to price at. Defaults to the quoted margin, "
        "which prices the note at par.",
    )
    floating.add_argument(
        "--quote",
        type=float,
        help="a clean price to solve the discount margin against instead",
    )
    floating.add_argument(
        "--fixing",
        type=float,
        default=None,
        help="the index rate set for the current period. Required in practice on "
        "any settlement date that is not a reset date, because the curve does not "
        "reach back to it.",
    )
    floating.add_argument(
        "--coupons",
        action="store_true",
        help="list every projected coupon with the rate and discount behind it",
    )
    floating.set_defaults(run=run_floating)

    linked = subcommands.add_parser(
        "linker",
        help="price an index-linked bond and split its accretion",
        description=(
            "An index-linked bond is quoted in real terms and settles in money, "
            "and the two differ by a ratio that is one at issue and drifts for "
            "the life of the bond. Everything here says which space it is in. "
            "The reference index carries the three-month lag, so part of the "
            "accretion over the coming year is already published; the report "
            "says how much."
        ),
    )
    shared(linked)
    linked.add_argument("--index", required=True, help="a file of published index levels")
    linked.add_argument("--maturity", required=True, help="the bond's maturity, ISO")
    linked.add_argument(
        "--coupon", required=True, type=float, help="the real annual rate, as 0.015"
    )
    linked.add_argument(
        "--base-index",
        required=True,
        type=float,
        help="the reference index at the bond's dated date, which every index "
        "ratio divides by. A property of the bond, fixed at issue.",
    )
    linked.add_argument(
        "--issued",
        default=None,
        help="the bond's dated date, ISO. Defaults to the reference date.",
    )
    linked.add_argument(
        "--frequency",
        default="SEMI_ANNUAL",
        choices=[one.name for one in Frequency],
        help="how often the linker pays its real coupon",
    )
    linked.add_argument(
        "--linker-basis",
        default=Basis.ACT_ACT_ISDA.name,
        choices=[one.name for one in Basis],
        help="the day count the real coupon accrues on. Actual/actual is the "
        "sovereign linker convention; the thirty-day forms are not used here.",
    )
    real = linked.add_mutually_exclusive_group(required=True)
    real.add_argument("--real-yield", type=float, help="price at this real yield, as 0.012")
    real.add_argument(
        "--real-quote",
        type=float,
        help="a real clean price to solve the real yield against instead",
    )
    path = linked.add_mutually_exclusive_group(required=True)
    path.add_argument(
        "--projection",
        type=float,
        help="annual inflation for every flow past the published index. Required "
        "rather than defaulted, because it is an assumption about the future "
        "price level and a default of zero would be a silent one.",
    )
    path.add_argument(
        "--inflation-curve",
        type=_inflation_curve,
        metavar="YEARS:RATE,...",
        help="zero-coupon inflation rates by horizon instead, as 1:0.031,2:0.028,5:0.025; "
        "horizons are years from the last date the index reaches, and a flow past "
        "the last one is refused",
    )
    linked.add_argument(
        "--seasonal",
        action="store_true",
        help="shape the projection within each year by the monthly pattern "
        "estimated from the index file, which needs at least thirteen figures. "
        "The pattern sums to zero over a year, so the annual rate is still "
        "the one given to --projection.",
    )
    linked.add_argument(
        "--nominal-yield",
        type=float,
        default=None,
        help="a comparable nominal bond's yield, to report breakeven inflation "
        "against in both the exact and the quoted form",
    )
    linked.add_argument(
        "--no-floor",
        action="store_true",
        help="no deflation floor on the principal, as on an index-linked gilt. "
        "The default floors it at par in index terms, as on a US linker.",
    )
    linked.add_argument(
        "--flows",
        action="store_true",
        help="list every remaining flow in real and nominal terms",
    )
    linked.set_defaults(run=run_linker)

    option = subcommands.add_parser("option", help="value an embedded option")
    shared(option)
    bond_arguments(option)
    option.add_argument(
        "--volatility",
        required=True,
        type=float,
        help="the short rate's annualised volatility the lattice is built at, "
        "as 0.01 for a hundred basis points. The whole option value is this "
        "number: at zero the call is worth nothing and the two spreads agree.",
    )
    option.add_argument("--first-call", required=True, help="first exercise date, ISO")
    option.add_argument(
        "--call-price",
        default=100.0,
        type=float,
        help="the strike, as a clean price. Par by default, which is where a "
        "continuous call schedule normally sits.",
    )
    option.add_argument(
        "--put", action="store_true", help="the holder's option rather than the issuer's"
    )
    option.set_defaults(run=run_option)

    caplets = subcommands.add_parser(
        "caplets",
        help="strip caplet volatilities from flat cap quotes",
        description=(
            "Bootstraps a piecewise-constant caplet volatility curve from flat "
            "cap volatilities quoted one per line as 'maturity,volatility', and "
            "reports each bucket beside the quote that set it. Two conditioning "
            "columns come with it, because this problem fails at both ends: the "
            "sensitivity, which says how far a basis point of quoting error "
            "moves the bucket and grows with maturity, and the indeterminacy, "
            "which says how sharply the bucket is pinned at a perfect quote and "
            "collapses as the strike moves into the money. All the caps share "
            "one strike, because caplet volatilities at two strikes are not the "
            "same quantity."
        ),
    )
    shared(caplets)
    caplets.add_argument("--caps", required=True, help="a file of maturity,flat-volatility rows")
    caplets.add_argument("--effective", required=True, help="start of every cap in the set, ISO")
    caplets.add_argument(
        "--strike", required=True, type=float, help="the common cap rate, as 0.035"
    )
    caplets.add_argument("--floor", action="store_true", help="strip from floors instead of caps")
    caplets.add_argument(
        "--normal", action="store_true", help="normal volatilities rather than lognormal"
    )
    caplets.add_argument(
        "--basis-spread",
        dest="basis_spread",
        type=float,
        default=0.0,
        help="flat spread of the projection curve over the discount curve",
    )
    caplets.add_argument(
        "--index-tenor",
        dest="index_tenor",
        default=Frequency.QUARTERLY.name,
        choices=[one.name for one in Frequency],
        help="the tenor of the index the cap is on, which sets the roll grid "
        "every quoted maturity has to sit on for the strip to be well posed",
    )
    caplets.add_argument(
        "--index-basis",
        dest="index_basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="the day count that index accrues on",
    )
    caplets.add_argument(
        "--vol-basis",
        dest="vol_basis",
        default=Basis.ACT_365F.name,
        choices=[one.name for one in Basis],
        help="day count the volatility's time to fixing is measured in",
    )
    caplets.set_defaults(run=run_caplets)

    credit = subcommands.add_parser(
        "credit",
        help="strip a survival curve from credit default swap spreads",
        description=(
            "Bootstraps a piecewise-constant hazard rate from par spreads quoted "
            "in basis points, one per line as 'maturity,spread', and reports the "
            "survival probabilities it implies. The credit triangle's answer is "
            "printed beside each stripped rate, because the two differ by an "
            "amount that depends on the interest rate and the premium frequency "
            "rather than on the credit."
        ),
    )
    shared(credit)
    credit.add_argument(
        "--spreads", required=True, help="a file of maturity,spread-in-basis-points rows"
    )
    credit.add_argument("--recovery", type=float, default=0.4, help="fraction of face recovered")
    credit.add_argument(
        "--frequency",
        default="QUARTERLY",
        choices=[one.name for one in Frequency],
        help="premium frequency",
    )
    credit.add_argument(
        "--premium-basis",
        dest="premium_basis",
        default="ACT_360",
        choices=[one.name for one in Basis],
        help="day count the premium accrues on, which is not the curve's",
    )
    credit.add_argument(
        "--position-maturity",
        dest="position_maturity",
        default=None,
        help="also mark a single contract against the stripped curve, as an ISO date. "
        "Without --position-effective the contract is taken to start on the "
        "reference date; with it, the contract is marked from inside its own "
        "schedule, which is where every contract in a book sits.",
    )
    credit.add_argument(
        "--position-effective",
        dest="position_effective",
        default=None,
        help="when the contract marked by --position-maturity started, as an ISO date. "
        "Before the reference date it is seasoned: periods already paid drop out "
        "and the current coupon's accrued premium is reported separately. "
        "Defaults to the reference date. Ignored without --position-maturity.",
    )
    credit.add_argument(
        "--position-coupon",
        dest="position_coupon",
        type=float,
        default=0.01,
        help="the contract's running coupon, annual, as 0.01 for a hundred basis "
        "points. The standardised contracts trade at a fixed coupon against an "
        "upfront, which is the principal reported below. Ignored without "
        "--position-maturity.",
    )
    credit.add_argument(
        "--position-notional",
        dest="position_notional",
        type=float,
        default=10_000_000.0,
        help="face protected by the contract marked by --position-maturity. The "
        "accrued and the settlement amounts scale with it, the spread does not. "
        "Ignored without --position-maturity.",
    )
    credit.add_argument(
        "--bond-maturity", dest="bond_maturity", default=None, help="also price a bond"
    )
    credit.add_argument(
        "--bond-coupon",
        dest="bond_coupon",
        type=float,
        default=0.05,
        help="the coupon on the bond priced by --bond-maturity, annual, as 0.05. "
        "Ignored without it.",
    )
    credit.set_defaults(run=run_credit)

    futures = subcommands.add_parser(
        "futures",
        help="price the basis of a deliverable bond future",
        description=(
            "Takes a basket file of 'maturity, coupon, clean price[, label]' rows "
            "and a quoted futures price, and reports every deliverable's "
            "conversion factor, gross basis, carry, net basis and implied repo "
            "rate, then the cheapest to deliver by all three of the conventional "
            "criteria. It takes no curve: the calculation is the quoted price, "
            "the factor and a money-market financing rate, and nothing else. "
            "Coupons are decimals -- 0.0475, not 4.75 -- and a value above one is "
            "refused rather than used, because a basket in per cent parses "
            "perfectly and is wrong by a factor of a hundred."
        ),
    )
    futures.add_argument("basket", help="a file of maturity,coupon,clean-price rows")
    futures.add_argument("--settlement", required=True, help="when the cash bond is bought, ISO")
    futures.add_argument(
        "--first-delivery",
        dest="first_delivery",
        required=True,
        help="first day of the delivery month, which is when the factor is computed",
    )
    futures.add_argument("--delivery", required=True, help="the delivery date assumed, ISO")
    futures.add_argument(
        "--price", required=True, type=float, help="the quoted futures price, per 100"
    )
    futures.add_argument(
        "--repo",
        required=True,
        type=float,
        help="the financing rate as a decimal, simple interest on the money basis",
    )
    futures.add_argument(
        "--volatility",
        type=float,
        default=None,
        help=(
            "annualised normal yield volatility, as a decimal, to value the "
            "short's delivery option with; omitted, it is not valued"
        ),
    )
    futures.add_argument(
        "--forward-level",
        dest="forward_level",
        type=float,
        default=0.06,
        help="expected yield level at delivery, for --volatility",
    )
    futures.add_argument(
        "--notional-coupon",
        dest="notional_coupon",
        type=float,
        default=DEFAULT_NOTIONAL_COUPON,
        help="the yield the conversion factors are computed at",
    )
    futures.add_argument(
        "--digits",
        type=int,
        default=DEFAULT_DIGITS,
        help="published precision of the conversion factor",
    )
    futures.add_argument(
        "--money-basis",
        dest="money_basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="day count the financing accrues on, which is not the bond's",
    )
    futures.add_argument(
        "--bond-basis",
        dest="bond_basis",
        default=Basis.ACT_ACT_ISDA.name,
        choices=[one.name for one in Basis],
        help="day count the deliverables accrue on",
    )
    futures.add_argument(
        "--frequency",
        default=Frequency.SEMI_ANNUAL.name,
        choices=[one.name for one in Frequency],
        help="coupon frequency of the deliverables",
    )
    futures.add_argument(
        "--switch",
        nargs="+",
        type=float,
        default=None,
        metavar="YIELD",
        help=(
            "also walk these flat yields and report the cheapest bond at each, "
            "which is where the short's delivery option comes from"
        ),
    )
    futures.set_defaults(run=run_futures)

    overnight = subcommands.add_parser(
        "overnight",
        help="a compounded overnight rate under each of the window conventions",
        description=(
            "Compounds an overnight rate over one accrual period under every "
            "convention in use, and reports each one against plain compounding "
            "in arrears. The plain case is an identity -- the daily growth "
            "factors are ratios of discount factors, so the product is "
            "P(start)/P(end) and the leg is replicated by two zeros -- and the "
            "replication error is printed so that is checkable rather than "
            "asserted. An observation shift keeps the identity over a shifted "
            "window; a lookback and a lockout cannot, and the table says which. "
            "Give a maturity to see the same conventions as a spread on a whole "
            "leg, which is where they compress by an order of magnitude."
        ),
    )
    shared(overnight)
    overnight.add_argument("--start", required=True, help="the accrual start, ISO")
    overnight.add_argument("--end", required=True, help="the accrual end, ISO")
    overnight.add_argument(
        "--index-basis",
        dest="index_basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="the overnight index's own day count",
    )
    overnight.add_argument(
        "--lag",
        type=int,
        default=5,
        help="business days of lookback, shift, lockout and payment delay",
    )
    overnight.add_argument(
        "--maturity",
        default=None,
        help="also build a leg to this date and express each convention as a spread",
    )
    overnight.add_argument(
        "--leg-frequency",
        dest="leg_frequency",
        default=Frequency.QUARTERLY.name,
        choices=[one.name for one in Frequency],
        help="payment frequency of that leg",
    )
    overnight.set_defaults(run=run_overnight)

    multicurve = subcommands.add_parser(
        "multicurve",
        help="forecast on one curve and discount on another",
        description=(
            "Builds the discount curve from --quotes, then solves a projection "
            "curve out of --forecast against it, and reports the forward basis "
            "between the two. The order is the market's: discounting is settled "
            "first, from overnight-indexed swaps, and the forecast curve is built "
            "on top of it. With --maturity it also prices a par swap both ways "
            "and splits its risk between the curves, which is the number worth "
            "looking at: on a par rate the discount curve is worth a fraction of "
            "a basis point and the forecast curve is worth all of it."
        ),
    )
    shared(multicurve)
    multicurve.add_argument(
        "--forecast",
        required=True,
        help="a file of forward, swap or basis quotes on the index",
    )
    multicurve.add_argument(
        "--index-tenor",
        dest="index_tenor",
        default=Frequency.QUARTERLY.name,
        choices=[one.name for one in Frequency],
        help="reset tenor of the index being forecast",
    )
    multicurve.add_argument(
        "--index-basis",
        dest="index_basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="day count the index accrues on, which is not the fixed leg's",
    )
    multicurve.add_argument(
        "--payment-lag",
        dest="payment_lag",
        type=int,
        default=0,
        help=(
            "business days between a period's end and its payment. Zero is the "
            "money-market convention and the only value under which a leg "
            "forecast on its own discount curve telescopes"
        ),
    )
    multicurve.add_argument(
        "--flat-frequency",
        dest="flat_frequency",
        default=Frequency.SEMI_ANNUAL.name,
        choices=[one.name for one in Frequency],
        help="tenor of the flat leg of a basis quote, whose curve is solved for",
    )
    multicurve.add_argument(
        "--maturity",
        default=None,
        help="also price a par swap to this date and split its risk, ISO",
    )
    multicurve.add_argument(
        "--fixed-frequency",
        dest="fixed_frequency",
        default=Frequency.SEMI_ANNUAL.name,
        choices=[one.name for one in Frequency],
        help="payment frequency of that swap's fixed leg",
    )
    multicurve.add_argument(
        "--fixed-basis",
        dest="fixed_basis",
        default=Basis.THIRTY_360_BOND.name,
        choices=[one.name for one in Basis],
        help="day count that swap's fixed leg accrues on",
    )
    multicurve.set_defaults(run=run_multicurve)

    swaption = subcommands.add_parser(
        "swaption",
        help="price a swaption and the cap of the same strike",
        description=(
            "Builds both curves exactly as 'multicurve' does, then prices a "
            "European swaption on the annuity measure and the cap of the same "
            "strike and tenor beside it. The two numbers worth reading are what "
            "a shift in the discount curve does to the option against what it "
            "does to the underlying rate -- a par rate barely notices the "
            "discount curve and a swaption is the annuity times a call on that "
            "rate -- and the gap between the strip and the option on it, which "
            "is the value of choosing period by period rather than once."
        ),
    )
    shared(swaption)
    swaption.add_argument(
        "--forecast",
        required=True,
        help="a file of forward or swap quotes on the index",
    )
    swaption.add_argument("--expiry", required=True, help="the option's expiry, ISO")
    swaption.add_argument(
        "--swap-maturity",
        dest="swap_maturity",
        required=True,
        help="when the underlying swap matures, ISO",
    )
    swaption.add_argument(
        "--effective",
        default=None,
        help="when the underlying swap starts; defaults to the expiry",
    )
    swaption.add_argument(
        "--strike",
        type=float,
        default=None,
        help="the fixed rate as a decimal; defaults to the forward swap rate",
    )
    swaption.add_argument(
        "--volatility",
        type=float,
        required=True,
        help="annualised, lognormal unless --normal is passed",
    )
    swaption.add_argument(
        "--normal",
        action="store_true",
        help=(
            "read the volatility as a Bachelier one in absolute units of the "
            "rate, which is the only convention a negative forward has"
        ),
    )
    swaption.add_argument(
        "--receiver",
        action="store_true",
        help="price the receiver rather than the payer",
    )
    swaption.add_argument(
        "--index-tenor",
        dest="index_tenor",
        default=Frequency.QUARTERLY.name,
        choices=[one.name for one in Frequency],
        help="the floating leg's reset and payment frequency",
    )
    swaption.add_argument(
        "--index-basis",
        dest="index_basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="the day count the floating leg accrues on",
    )
    swaption.add_argument(
        "--fixed-frequency",
        dest="fixed_frequency",
        default=Frequency.SEMI_ANNUAL.name,
        choices=[one.name for one in Frequency],
        help="the fixed leg's payment frequency",
    )
    swaption.add_argument(
        "--fixed-basis",
        dest="fixed_basis",
        default=Basis.THIRTY_360_BOND.name,
        choices=[one.name for one in Basis],
        help="the day count the fixed leg accrues on, which is what turns the "
        "par rate into money and so moves the premium",
    )
    swaption.add_argument(
        "--vol-basis",
        dest="vol_basis",
        default=Basis.ACT_365F.name,
        choices=[one.name for one in Basis],
        help="day count the volatility's time to expiry is measured in",
    )
    swaption.set_defaults(run=run_swaption)

    cms = subcommands.add_parser(
        "cms",
        help="price a constant maturity swap and show what moves the adjustment",
        description=(
            "Builds both curves exactly as 'multicurve' does, then prices one "
            "CMS fixing by static replication over the swaptions on the same "
            "surface. The adjustment is the gap between what the contract pays "
            "in expectation and the forward swap rate, which differ because the "
            "rate is a martingale under the fixed-leg annuity and the contract "
            "settles against a single payment date. Two tables say why it is "
            "not one number: walking the payment date, which takes the "
            "adjustment down through zero at the annuity's own weighted mean "
            "payment time, and walking the skew with the at-the-money "
            "volatility held fixed, so every row prices the same at-the-money "
            "swaption and none agrees about the CMS. A surface sloping up in "
            "strike has no answer at all, and those rows report that rather "
            "than a number the ceiling chose."
        ),
    )
    shared(cms)
    cms.add_argument(
        "--forecast",
        required=True,
        help="a file of forward or swap quotes on the index",
    )
    cms.add_argument("--expiry", required=True, help="when the rate fixes, ISO")
    cms.add_argument(
        "--tenor-years",
        dest="tenor_years",
        type=int,
        required=True,
        help="the tenor of the swap rate being paid, in whole years",
    )
    cms.add_argument(
        "--payment",
        default=None,
        help="when the money moves, ISO; defaults to --delay-months after the fixing",
    )
    cms.add_argument(
        "--delay-months",
        dest="delay_months",
        type=int,
        default=0,
        help="months from the fixing to the payment when --payment is not given",
    )
    cms.add_argument(
        "--volatility",
        type=float,
        required=True,
        help="at-the-money, annualised, lognormal unless --normal is passed",
    )
    cms.add_argument(
        "--normal",
        action="store_true",
        help=(
            "read the volatility as a Bachelier one in absolute units of the "
            "rate, which is the only convention a negative forward has"
        ),
    )
    cms.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=(),
        metavar="MONTHS",
        help="payment delays to walk, in months from the fixing",
    )
    cms.add_argument(
        "--skews",
        type=float,
        nargs="+",
        default=(),
        metavar="SLOPE",
        help=(
            "volatility slopes per unit of rate to walk, with the at-the-money "
            "point held fixed; a positive one does not converge and says so"
        ),
    )
    cms.add_argument(
        "--leg-maturity",
        dest="leg_maturity",
        default=None,
        help="price the strip to this maturity as well as the single fixing, ISO",
    )
    cms.add_argument(
        "--strike",
        type=float,
        default=None,
        help="strike for the leg's cap and floor; defaults to the forward",
    )
    cms.add_argument("--width", type=float, default=10.0, help="ceiling, in sigma")
    cms.add_argument(
        "--panels",
        type=int,
        default=64,
        help="quadrature panels across the replicating strip. Graded towards "
        "the forward, sixteen already reach 5.1e-13 on the second moment "
        "identity, so the default is headroom for a steep surface rather than "
        "where the accuracy comes from -- the grading is.",
    )
    cms.add_argument(
        "--nodes",
        type=int,
        default=8,
        help="Gauss nodes per panel. Two is the floor: a rule with fewer "
        "cannot integrate a curvature at all.",
    )
    cms.add_argument(
        "--index-tenor",
        dest="index_tenor",
        default=Frequency.QUARTERLY.name,
        choices=[one.name for one in Frequency],
        help="the reset frequency of the floating leg of the swap the rate is on",
    )
    cms.add_argument(
        "--index-basis",
        dest="index_basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="the day count that floating leg accrues on",
    )
    cms.add_argument(
        "--fixed-frequency",
        dest="fixed_frequency",
        default=Frequency.SEMI_ANNUAL.name,
        choices=[one.name for one in Frequency],
        help="the fixed frequency of that swap, which sets the annuity the "
        "convexity adjustment is measured against",
    )
    cms.add_argument(
        "--fixed-basis",
        dest="fixed_basis",
        default=Basis.THIRTY_360_BOND.name,
        choices=[one.name for one in Basis],
        help="the day count that fixed leg accrues on",
    )
    cms.add_argument(
        "--vol-basis",
        dest="vol_basis",
        default=Basis.ACT_365F.name,
        choices=[one.name for one in Basis],
        help="day count the volatility's time to expiry is measured in",
    )
    cms.set_defaults(run=run_cms)

    g2 = subcommands.add_parser(
        "g2",
        help="price a cap and a swaption under two factors, and show what the cap "
        "cannot identify",
        description=(
            "Prices a cap or floor under the two-factor additive Gaussian model, "
            "reports the correlations between zero rates that the second factor "
            "makes possible, and then -- with --identify -- refits the fast "
            "factor's volatility across the whole range of the driver "
            "correlation so that this very cap reprices to the same number. The "
            "cap column comes out identical to rounding and the correlation "
            "column spans almost the whole interval, which is the point: a cap "
            "is a strip of options on single bonds and carries no information "
            "about the joint law of two maturities. The co-terminal swaption, "
            "an option on a coupon bond over the cap's own dates, is priced "
            "beside it and in every row, and its column moves."
        ),
    )
    shared(g2)
    g2.add_argument("--start", required=True, help="first fixing date, ISO")
    g2.add_argument("--end", required=True, help="last payment date, ISO")
    g2.add_argument(
        "--frequency",
        default=Frequency.QUARTERLY.name,
        choices=[one.name for one in Frequency],
        help="how often the cap fixes and pays, which is what divides the "
        "period into caplets",
    )
    g2.add_argument("--strike", required=True, type=float, help="the cap rate, as 0.038")
    g2.add_argument("--floor", action="store_true", help="price the floor instead")
    g2.add_argument(
        "--mean-reversion",
        dest="mean_reversion",
        required=True,
        type=float,
        help="the fast factor's a, in reciprocal years",
    )
    g2.add_argument("--volatility", required=True, type=float, help="the fast factor's sigma")
    g2.add_argument(
        "--slow-mean-reversion",
        dest="slow_mean_reversion",
        required=True,
        type=float,
        help="the slow factor's b; equal to a collapses the model to one factor",
    )
    g2.add_argument(
        "--slow-volatility",
        dest="slow_volatility",
        required=True,
        type=float,
        help="the slow factor's eta",
    )
    g2.add_argument(
        "--correlation",
        required=True,
        type=float,
        help="rho between the two drivers, strictly inside (-1, 1)",
    )
    g2.add_argument(
        "--horizon",
        type=float,
        default=1.0,
        help="years ahead at which the zero-rate correlations are measured",
    )
    g2.add_argument(
        "--identify",
        action="store_true",
        help="refit the fast volatility across rho, holding this cap's price fixed, "
        "and price the co-terminal swaption under each fit",
    )
    g2.add_argument(
        "--premium",
        type=float,
        default=None,
        help="a co-terminal swaption premium: fit rho so that it and this cap both "
        "reprice, refitting the fast volatility to the cap at every trial rho",
    )
    g2.add_argument(
        "--time-basis",
        dest="time_basis",
        default=Basis.ACT_365F.name,
        choices=[one.name for one in Basis],
        help="the day count model time is measured in, which is what the two "
        "mean reversions and volatilities are quoted per",
    )
    g2.set_defaults(run=run_g2)

    hullwhite = subcommands.add_parser(
        "hullwhite",
        help="price a swaption under a calibrated short rate model",
        description=(
            "Prices a European swaption under Hull-White's one-factor model by "
            "Jamshidian's decomposition and by quadrature over the terminal "
            "short rate, and reports the gap between them along with the two "
            "identities the model rests on: that it reprices the curve it was "
            "given, and that every probe maturity implies the same "
            "forward-measure mean. The mean reversion is an argument because "
            "one quote cannot separate it from the volatility; --ridge shows "
            "what that costs."
        ),
    )
    shared(hullwhite)
    hullwhite.add_argument("--expiry", required=True, help="the option's expiry, ISO")
    hullwhite.add_argument(
        "--swap-maturity",
        dest="swap_maturity",
        required=True,
        help="when the underlying swap matures, ISO",
    )
    hullwhite.add_argument(
        "--effective",
        default=None,
        help="when the underlying swap starts; defaults to the expiry",
    )
    hullwhite.add_argument(
        "--strike",
        type=float,
        default=None,
        help="the fixed rate as a decimal; defaults to the forward swap rate",
    )
    hullwhite.add_argument(
        "--receiver", action="store_true", help="receive fixed; the default pays it"
    )
    hullwhite.add_argument(
        "--mean-reversion",
        dest="mean_reversion",
        type=float,
        required=True,
        help="the model's a, in reciprocal years",
    )
    hullwhite.add_argument(
        "--volatility",
        type=float,
        default=None,
        help="the model's sigma, in absolute rate units per root year",
    )
    hullwhite.add_argument(
        "--premium",
        type=float,
        default=None,
        help="fit the volatility to this price instead of supplying one",
    )
    hullwhite.add_argument(
        "--fixed-frequency",
        dest="fixed_frequency",
        default=Frequency.SEMI_ANNUAL.name,
        choices=[one.name for one in Frequency],
        help="the fixed leg's payment frequency",
    )
    hullwhite.add_argument(
        "--fixed-basis",
        dest="fixed_basis",
        default=Basis.THIRTY_360_BOND.name,
        choices=[one.name for one in Basis],
        help="the day count the fixed leg accrues on",
    )
    hullwhite.add_argument(
        "--time-basis",
        dest="time_basis",
        default=Basis.ACT_365F.name,
        choices=[one.name for one in Basis],
        help="day count the model measures its own year fractions in",
    )
    hullwhite.add_argument(
        "--ridge",
        type=float,
        nargs="+",
        default=None,
        metavar="A",
        help="refit the volatility at these mean reversions and report the spread",
    )
    hullwhite.add_argument(
        "--normal-vol",
        dest="normal_vol",
        action="store_true",
        help="also report the annuity-measure volatilities the price implies",
    )
    hullwhite.set_defaults(run=run_hullwhite)

    convexity = subcommands.add_parser(
        "convexity",
        help="the convexity adjustment for a strip of rate futures",
        description=(
            "Computes the gap between a margined future's settlement rate and "
            "the forward the same window implies, exactly, under Hull-White. "
            "All three settlement conventions are reported for every contract "
            "-- a term rate fixed at the start, a rate compounded in arrears "
            "and an arithmetic average -- together with the Ho-Lee figure and "
            "the ratio of the exact term adjustment to it. That ratio is above "
            "one at the front of a strip and below one at the back, so a strip "
            "is the shortest way to see that the approximation's error changes "
            "sign."
        ),
    )
    shared(convexity)
    convexity.add_argument(
        "--start",
        nargs="+",
        required=True,
        metavar="DATE",
        help="each contract's first accrual date, ISO",
    )
    convexity.add_argument(
        "--months",
        type=int,
        default=3,
        help="the accrual window's length in months; 3 for a quarterly contract",
    )
    convexity.add_argument(
        "--mean-reversion",
        dest="mean_reversion",
        type=float,
        required=True,
        help="the model's a, in reciprocal years",
    )
    convexity.add_argument(
        "--volatility",
        type=float,
        required=True,
        help="the model's sigma, absolute: 0.01 for a hundred basis points a year",
    )
    convexity.add_argument(
        "--accrual-basis",
        dest="accrual_basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="the day count the contract accrues on, which need not be the curve's",
    )
    convexity.set_defaults(run=run_convexity)

    bermudan = subcommands.add_parser(
        "bermudan",
        help="price a Bermudan swaption and the Europeans inside it",
        description=(
            "Prices a co-terminal Bermudan swaption by backward induction on a "
            "Hull-White trinomial tree fitted to the curve, and reports the "
            "switch value over the best of its co-terminal Europeans, which is "
            "what the extra exercise dates are actually worth. Exercise dates "
            "may be given as the unadjusted anniversary or as the business day "
            "it rolls to. The curve error is an identity and must be zero; the "
            "forward bond error is the scheme's real approximation and is first "
            "order in the step count. With --slow-mean-reversion and "
            "--slow-volatility it prices under G2++ on a two-factor tree instead, "
            "and reports the share of the correlation its branches could not carry."
        ),
    )
    shared(bermudan)
    bermudan.add_argument(
        "--expiry",
        required=True,
        nargs="+",
        metavar="DATE",
        help="the exercise dates, ISO, ascending",
    )
    bermudan.add_argument(
        "--swap-maturity",
        dest="swap_maturity",
        required=True,
        help="the common end of the underlying swap, ISO",
    )
    bermudan.add_argument(
        "--strike",
        type=float,
        default=None,
        help="the fixed rate as a decimal; defaults to the forward swap rate",
    )
    bermudan.add_argument(
        "--receiver", action="store_true", help="receive fixed; the default pays it"
    )
    bermudan.add_argument(
        "--mean-reversion",
        dest="mean_reversion",
        type=float,
        required=True,
        help="the model's a, in reciprocal years",
    )
    bermudan.add_argument(
        "--volatility",
        type=float,
        required=True,
        help="the model's sigma, in absolute rate units per root year",
    )
    bermudan.add_argument(
        "--slow-mean-reversion",
        dest="slow_mean_reversion",
        type=float,
        default=None,
        help="a second factor's b; with --slow-volatility, prices under G2++ on a "
        "two-factor tree",
    )
    bermudan.add_argument(
        "--slow-volatility",
        dest="slow_volatility",
        type=float,
        default=None,
        help="the second factor's eta",
    )
    bermudan.add_argument(
        "--correlation",
        type=float,
        default=None,
        help="rho between the two drivers, strictly inside (-1, 1); 0 if omitted",
    )
    bermudan.add_argument(
        "--steps-per-year",
        dest="steps_per_year",
        type=int,
        default=None,
        help="step density between exercise dates, which always land on nodes; "
        "48 on the one-factor tree and 24 on the two-factor one",
    )
    bermudan.add_argument(
        "--fixed-frequency",
        dest="fixed_frequency",
        default=Frequency.SEMI_ANNUAL.name,
        choices=[one.name for one in Frequency],
        help="the fixed leg's payment frequency, whose dates are also the "
        "exercise dates",
    )
    bermudan.add_argument(
        "--fixed-basis",
        dest="fixed_basis",
        default=Basis.THIRTY_360_BOND.name,
        choices=[one.name for one in Basis],
        help="the day count the fixed leg accrues on",
    )
    bermudan.add_argument(
        "--time-basis",
        dest="time_basis",
        default=Basis.ACT_365F.name,
        choices=[one.name for one in Basis],
        help="day count the model measures its own year fractions in",
    )
    bermudan.add_argument(
        "--quadrature",
        action="store_true",
        help="also price the Europeans by the integral instead of the decomposition",
    )
    bermudan.set_defaults(run=run_bermudan)

    crosscurrency = subcommands.add_parser(
        "fx",
        help="covered interest parity, and the cross-currency basis left over",
        description=(
            "Prices a strip of foreign exchange forwards from two curves and a "
            "spot, and -- given observed outrights instead -- inverts them into "
            "the foreign discount curve they imply and prints the basis against "
            "the foreign quotes' own curve. Parity has four quantities and the "
            "market quotes all four, so the basis is a residual rather than a "
            "data problem. The lag column is what ignoring the spot settlement "
            "would cost: it hardly changes with tenor, so it is nothing on a "
            "five-year forward and several per cent of a three-month one."
        ),
    )
    shared(crosscurrency)
    crosscurrency.add_argument(
        "--foreign-quotes",
        dest="foreign_quotes",
        required=True,
        help="a file of instrument quotes in the foreign currency",
    )
    crosscurrency.add_argument(
        "--spot",
        type=float,
        required=True,
        help="domestic currency per unit of foreign",
    )
    crosscurrency.add_argument(
        "--spot-date",
        dest="spot_date",
        default=None,
        help="settlement of the spot trade, ISO. If omitted: two business days "
        "after the reference date on --calendar, or the reference date itself "
        "without one",
    )
    crosscurrency.add_argument(
        "--calendar",
        nargs="+",
        default=None,
        choices=sorted(CALENDARS),
        help="the settlement calendar, joined if more than one: sets spot, refuses "
        "a forward on a closed day and rolls the basis swap. Weekends only if omitted",
    )
    crosscurrency.add_argument(
        "--tenor",
        nargs="+",
        metavar="DATE",
        help="forward settlement dates to price from parity, ISO",
    )
    crosscurrency.add_argument(
        "--forward",
        nargs="+",
        metavar="DATE:OUTRIGHT",
        help="observed outrights, which over-determine parity and imply a basis",
    )
    crosscurrency.add_argument(
        "--swap-frequency",
        dest="swap_frequency",
        default=Frequency.QUARTERLY.name,
        choices=[one.name for one in Frequency],
        help="payment frequency of the basis swap the par spread is quoted on",
    )
    crosscurrency.add_argument(
        "--accrual-basis",
        dest="accrual_basis",
        default=Basis.ACT_360.name,
        choices=[one.name for one in Basis],
        help="day count the spread accrues on, which moves it by over a per cent",
    )
    crosscurrency.set_defaults(run=run_fx)

    calendars = subcommands.add_parser(
        "holidays",
        help="the closing days of TARGET, the Federal Reserve, or both",
        description=(
            "Lists every weekday a bundled calendar is closed over a range of "
            "years, generated from its published rules, and names the calendar "
            "that closes each one. Give two calendars to join them: a trade "
            "settling in both centres needs both open. --adjust rolls a date on "
            "the result. The calendar knows only the years asked for, so a date "
            "outside them is refused rather than called a business day."
        ),
    )
    calendars.add_argument(
        "calendar",
        nargs="+",
        choices=sorted(CALENDARS),
        help="one calendar, or several to join",
    )
    calendars.add_argument(
        "--first", type=int, required=True, help="the first year to build, as 2026"
    )
    calendars.add_argument(
        "--last",
        type=int,
        default=None,
        help="the last year to build, inclusive; the first year alone if omitted",
    )
    calendars.add_argument(
        "--adjust",
        default=None,
        metavar="DATE",
        help="a date to roll onto a business day, ISO; inside the years built",
    )
    calendars.add_argument(
        "--rolling",
        default=Rolling.MODIFIED_FOLLOWING.name,
        choices=[one.name for one in Rolling],
        help="the convention --adjust rolls by",
    )
    calendars.set_defaults(run=run_holidays)

    return root


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        payload = arguments.run(arguments)
    except (ValueError, OSError) as bad:
        print(f"{type(bad).__name__}: {bad}", file=sys.stderr)
        return 2
    try:
        print(_report(payload, arguments.json))
    except BrokenPipeError:  # pragma: no cover - needs a closed pipe to reach
        # Piping into head closes the pipe early. Reporting that as a traceback
        # makes a tool look broken for doing exactly what it was asked to.
        sys.stderr.close()
        return 0
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
