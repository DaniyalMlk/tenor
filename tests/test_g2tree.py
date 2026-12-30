"""Bermudan swaptions under G2++: two exact reductions, one independent route.

**Exact.** Forward induction reprices every grid zero, to floating point. And a
G2++ model with one volatility at zero *is* a one-factor Hull-White model, so the
two-factor tree has to reproduce :func:`~tenor.bermudan.bermudan_swaption` --
not to a tolerance set by the mesh, but to rounding, because the surviving axis
is built by the same construction on the same grid. The one difference is the
axis cap, which the one-factor tree does not have; where it cuts into the mass
the reduction is measured instead, and closes with the mesh.

**Independent.** A Bermudan with one exercise date is a European, which
:mod:`tenor.g2` prices by integrals that share no code with the tree. With equal
speeds the model collapses to Hull-White at the effective volatility, which
gives a second comparison, against the one-factor tree at a much finer mesh.

**Measured.** Both comparisons oscillate with the mesh, as on the one-factor
tree, so they are asserted as the worst case over a band of step counts.
"""

from __future__ import annotations

import math
from datetime import date

import pytest

from tenor.bermudan import (
    BadBermudan,
    BermudanSwaption,
    bermudan_swaption,
    coterminal_europeans,
)
from tenor.curve import DiscountCurve, flat_curve
from tenor.daycount import Basis
from tenor.g2 import G2
from tenor.g2tree import (
    G2BermudanValue,
    _axis,
    _couple,
    build_g2_tree,
    g2_bermudan_swaption,
    g2_coterminal_europeans,
)
from tenor.hullwhite import BadModel, HullWhite
from tenor.options import Payoff

REFERENCE = date(2026, 1, 15)
MATURITY = date(2031, 1, 15)
ANNUAL = tuple(date(year, 1, 15) for year in range(2027, 2031))

#: An ordinary fitted shape: a fast factor, a slow one, drivers anti-correlated.
FITTED = G2(a=0.5, sigma=0.008, b=0.05, eta=0.01, rho=-0.7)


def flat() -> DiscountCurve:
    return flat_curve(REFERENCE, date(2046, 1, 15), 0.03, basis=Basis.ACT_365F)


def sloped() -> DiscountCurve:
    return DiscountCurve.from_zeros(
        REFERENCE,
        tuple((date(2026 + k, 1, 15), 0.015 + 0.0015 * k) for k in range(1, 21)),
        basis=Basis.ACT_365F,
    )


CURVES = {"flat": flat, "sloped": sloped}


def option(
    expiries: tuple[date, ...] = ANNUAL,
    payoff: Payoff = Payoff.PAYER,
    maturity: date = MATURITY,
    strike: float = 0.03,
) -> BermudanSwaption:
    return BermudanSwaption(
        expiries=expiries, maturity=maturity, strike=strike, payoff=payoff
    )


# -- the axes and the coupling -------------------------------------------------


@pytest.mark.parametrize("speed", [0.01, 0.05, 0.5, 2.0])
@pytest.mark.parametrize("length", [1 / 12, 1 / 24, 1 / 48])
def test_every_axis_branch_is_a_probability_with_the_exact_moments(
    speed: float, length: float
) -> None:
    axis = _axis(speed, 0.01, (length,))
    variance = -0.01**2 * math.expm1(-2.0 * speed * length) / (2.0 * speed)
    decay = math.exp(-speed * length)
    for node in range(-axis.width, axis.width + 1):
        centre, down, middle, up, residual = axis.branch(length, node)
        assert min(down, middle, up) >= 0.0
        assert down + middle + up == pytest.approx(1.0, abs=1e-15)
        assert abs(centre) <= max(axis.width - 1, 0)
        mean = centre + up - down
        assert mean == pytest.approx(node * decay, abs=1e-12)
        spread = (up + down) - (up - down) ** 2
        assert spread * axis.spacing**2 == pytest.approx(variance, rel=1e-12)
        assert residual == pytest.approx(node * decay - centre, abs=1e-15)


@pytest.mark.parametrize("speed", [0.05, 0.5])
def test_the_cap_is_the_narrowest_at_which_the_edge_branch_is_positive(speed: float) -> None:
    """One node narrower and the branch back from the edge has a negative middle."""
    length = 1 / 24
    axis = _axis(speed, 0.01, (length,))
    ratio = axis.ratios[0]
    decay = math.exp(-speed * length)
    narrower = axis.width - 1
    residual = narrower * decay - (narrower - 1)
    assert 1.0 - ratio - residual * residual < 0.0
    residual = axis.width * decay - (axis.width - 1)
    assert 1.0 - ratio - residual * residual >= 0.0


def test_a_factor_without_volatility_has_one_node() -> None:
    axis = _axis(0.3, 0.0, (0.1, 0.1))
    assert axis.width == 0
    assert axis.spacing == 0.0
    assert axis.branch(0.1, 0) == (0, 0.0, 1.0, 0.0, 0.0)


def _margins(cells: tuple[tuple[int, int, float], ...]) -> tuple[list[float], list[float]]:
    first = [0.0, 0.0, 0.0]
    second = [0.0, 0.0, 0.0]
    for dx, dy, mass in cells:
        first[dx + 1] += mass
        second[dy + 1] += mass
    return first, second


RESIDUALS = (-0.5, -0.3, 0.0, 0.2, 0.5)


@pytest.mark.parametrize("ux", RESIDUALS)
@pytest.mark.parametrize("uy", RESIDUALS)
@pytest.mark.parametrize("correlation", [-0.95, -0.5, 0.0, 0.4, 0.9])
def test_the_coupling_keeps_both_margins_and_reaches_the_covariance_or_says_not(
    ux: float, uy: float, correlation: float
) -> None:
    v = 1.0 / 3.0

    def branch(u: float) -> tuple[int, float, float, float, float]:
        return (0, 0.5 * (v + u * u - u), 1.0 - v - u * u, 0.5 * (v + u * u + u), u)

    first, second = branch(ux), branch(uy)
    target = correlation * v
    cells, shortfall = _couple(first, second, target)
    assert all(mass > 0.0 for _, _, mass in cells)
    got_x, got_y = _margins(cells)
    assert got_x == pytest.approx([first[1], first[2], first[3]], abs=1e-15)
    assert got_y == pytest.approx([second[1], second[2], second[3]], abs=1e-15)
    covariance = math.fsum(dx * dy * mass for dx, dy, mass in cells) - ux * uy
    if shortfall == 0.0:
        assert covariance == pytest.approx(target, abs=1e-15)
    else:
        assert 0.0 < shortfall < 1.0
        assert covariance == pytest.approx(target * (1.0 - shortfall), abs=1e-15)
        assert abs(covariance) < abs(target)


def test_residuals_half_a_spacing_apart_cap_any_coupling_at_five_eighths() -> None:
    """The worst pair of branches, and the number the module's prose quotes."""
    v = 1.0 / 3.0

    def branch(u: float) -> tuple[int, float, float, float, float]:
        return (0, 0.5 * (v + u * u - u), 1.0 - v - u * u, 0.5 * (v + u * u + u), u)

    for first, second in ((branch(0.0), branch(0.5)), (branch(-0.5), branch(0.0))):
        for sign in (1.0, -1.0):
            _, shortfall = _couple(first, second, sign * 0.99 * v)
            assert 0.99 * (1.0 - shortfall) == pytest.approx(0.625, abs=1e-14)
            _, shortfall = _couple(first, second, sign * 0.62 * v)
            assert shortfall == 0.0


# -- the tree ------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CURVES))
def test_forward_induction_reprices_every_grid_zero(name: str) -> None:
    curve = CURVES[name]()
    tree = build_g2_tree(curve, FITTED, (1.0, 2.0, 3.5), 12)
    assert tree.curve_error(curve) < 1e-14
    assert len(tree.shift) == tree.steps


def test_the_widths_stop_at_the_caps() -> None:
    tree = build_g2_tree(flat(), FITTED, (6.0,), 12)
    assert max(tree.upper_x) == tree.width_x
    assert min(tree.lower_x) == -tree.width_x
    assert max(tree.upper_y) <= tree.width_y
    assert tree.nodes == sum(
        len(plane) * len(plane[0]) for plane in tree.state_prices
    )
    assert tree.state(2, -3) == (2 * tree.spacing_x, -3 * tree.spacing_y)


def test_without_correlation_nothing_falls_short() -> None:
    model = G2(a=0.5, sigma=0.008, b=0.05, eta=0.01, rho=0.0)
    tree = build_g2_tree(flat(), model, (3.0,), 12)
    assert tree.shortfall == 0.0
    assert tree.shortfall_mass == 0.0


def test_strong_correlation_falls_short_on_little_of_the_mass() -> None:
    """Measured: 0.38% of a step's mass at rho = -0.7, 24 steps a year."""
    tree = build_g2_tree(flat(), FITTED, (1.0, 2.0, 3.0, 4.0), 24)
    assert 0.0 < tree.shortfall < 1.0
    assert 0.0 < tree.shortfall_mass < 0.005


def test_the_grid_requirements_are_those_of_the_one_factor_tree() -> None:
    with pytest.raises(BadBermudan, match="steps per year"):
        build_g2_tree(flat(), FITTED, (1.0,), 0)
    with pytest.raises(BadBermudan, match="ascending"):
        build_g2_tree(flat(), FITTED, (2.0, 1.0), 12)
    with pytest.raises(BadBermudan, match="too uneven"):
        build_g2_tree(flat(), FITTED, (0.01, 3.0), 1)


def test_a_one_factor_model_is_refused_by_name() -> None:
    with pytest.raises(BadModel, match="two-factor"):
        build_g2_tree(flat(), HullWhite(a=0.1, sigma=0.01), (1.0,), 12)  # type: ignore[arg-type]
    with pytest.raises(BadModel, match="two-factor"):
        g2_bermudan_swaption(flat(), HullWhite(a=0.1, sigma=0.01), option(), REFERENCE)  # type: ignore[arg-type]
    with pytest.raises(BadModel, match="two-factor"):
        g2_coterminal_europeans(flat(), HullWhite(a=0.1, sigma=0.01), option(), REFERENCE)  # type: ignore[arg-type]


def test_the_one_factor_pricer_names_the_two_factor_one() -> None:
    with pytest.raises(BadModel, match="g2_bermudan_swaption"):
        bermudan_swaption(flat(), FITTED, option(), REFERENCE)  # type: ignore[arg-type]


# -- exact reductions ----------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CURVES))
@pytest.mark.parametrize("payoff", list(Payoff))
def test_without_a_second_volatility_it_is_the_one_factor_tree(
    name: str, payoff: Payoff
) -> None:
    curve = CURVES[name]()
    instrument = option(payoff=payoff)
    one = bermudan_swaption(
        curve, HullWhite(a=0.1, sigma=0.01), instrument, REFERENCE, steps_per_year=24
    )
    for model in (
        G2(a=0.1, sigma=0.01, b=0.7, eta=0.0, rho=0.3),
        G2(a=0.7, sigma=0.0, b=0.1, eta=0.01, rho=-0.3),
    ):
        two = g2_bermudan_swaption(curve, model, instrument, REFERENCE, steps_per_year=24)
        assert two.price == pytest.approx(one.price, rel=1e-13, abs=0.0)
        assert two.tree.shortfall == 0.0


def test_a_fast_surviving_factor_is_cut_by_the_cap_and_the_cut_closes_with_the_mesh() -> None:
    """Where the reduction above stops being exact, and by how much.

    The two-factor axis stops at its cap and the one-factor tree does not. For a
    slow factor the cap lies many deviations out and the two trees agree to
    rounding; a fast one at a coarse mesh has its cap inside the mass. Measured
    at ``a = 0.5``: 3.7e-04, 8.4e-06 and 1.1e-09 relative at 12, 24 and 48 steps
    a year. Neither tree is the worse for it: both stay inside the band the
    closed-form European holds them to, and within 2.2e-06 of notional of each
    other at the coarsest mesh.
    """
    curve = flat()
    model = HullWhite(a=0.5, sigma=0.008)
    instrument = option(expiries=(date(2029, 1, 15),), maturity=date(2036, 1, 15))
    exact = coterminal_europeans(curve, model, instrument, REFERENCE)[0]
    gaps = []
    for density in (12, 24, 48):
        one = bermudan_swaption(curve, model, instrument, REFERENCE, steps_per_year=density)
        two = g2_bermudan_swaption(
            curve, G2(a=0.5, sigma=0.008, b=0.3, eta=0.0), instrument, REFERENCE,
            steps_per_year=density,
        )
        gaps.append(abs(two.price / one.price - 1.0))
        assert abs(one.price - exact) < 5e-5
        assert abs(two.price - exact) < 5e-5
        assert abs(two.price - one.price) < 5e-6
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[0] > 1e-4
    assert gaps[2] < 1e-8


def test_without_any_volatility_it_is_the_best_discounted_intrinsic() -> None:
    curve = sloped()
    instrument = option(strike=0.02, payoff=Payoff.PAYER)
    value = g2_bermudan_swaption(
        curve, G2(a=0.3, sigma=0.0, b=0.1, eta=0.0), instrument, REFERENCE
    )
    assert value.tree.nodes == len(value.tree.times)
    assert value.price == pytest.approx(value.best_european, rel=1e-12, abs=0.0)


# -- independent routes --------------------------------------------------------


def band_error(
    curve: DiscountCurve,
    model: G2,
    instrument: BermudanSwaption,
    densities: tuple[int, ...],
) -> float:
    """Worst absolute error against the closed-form European over a band of meshes."""
    worst = 0.0
    for density in densities:
        value = g2_bermudan_swaption(
            curve, model, instrument, REFERENCE, steps_per_year=density
        )
        worst = max(worst, abs(value.price - value.europeans[0]))
    return worst


@pytest.mark.parametrize("rho", [-0.7, 0.0, 0.7])
@pytest.mark.parametrize("payoff", list(Payoff))
def test_one_exercise_date_is_the_european(rho: float, payoff: Payoff) -> None:
    """Measured worst 4.6e-05 of notional over 16-28 steps a year, three curves.

    Into a five-year swap from five years out, payer and receiver, at
    ``rho`` of -0.7, 0 and 0.7. The same tolerance the one-factor tree is held
    to, at a coarser mesh.
    """
    model = G2(a=0.5, sigma=0.008, b=0.05, eta=0.01, rho=rho)
    instrument = option(
        expiries=(date(2031, 1, 15),), payoff=payoff, maturity=date(2036, 1, 15)
    )
    assert band_error(flat(), model, instrument, (16, 24)) < 5e-5


@pytest.mark.parametrize(("rho", "payoff"), [(-0.6, Payoff.RECEIVER), (0.6, Payoff.PAYER)])
def test_equal_speeds_are_hull_white_at_the_effective_volatility(
    rho: float, payoff: Payoff
) -> None:
    """Against the one-factor tree at 96 steps a year, on seven annual dates.

    Measured within 2.8e-05 of notional at 16 and 24 steps a year, over three
    curves and both payoffs.
    """
    curve = flat()
    model = G2(a=0.1, sigma=0.006, b=0.1, eta=0.007, rho=rho)
    instrument = option(
        expiries=tuple(date(year, 1, 15) for year in range(2029, 2036)),
        payoff=payoff,
        maturity=date(2036, 1, 15),
    )
    one = bermudan_swaption(
        curve,
        HullWhite(a=0.1, sigma=model.effective_volatility),
        instrument,
        REFERENCE,
        steps_per_year=96,
    )
    two = g2_bermudan_swaption(curve, model, instrument, REFERENCE, steps_per_year=16)
    assert abs(two.price - one.price) < 5e-5


# -- the instrument ------------------------------------------------------------


@pytest.mark.parametrize("payoff", list(Payoff))
def test_a_bermudan_beats_every_european(payoff: Payoff) -> None:
    value = g2_bermudan_swaption(sloped(), FITTED, option(payoff=payoff), REFERENCE)
    assert isinstance(value, G2BermudanValue)
    assert value.switch_value > 0.0
    assert all(value.price > european for european in value.europeans)
    assert value.europeans == g2_coterminal_europeans(
        sloped(), FITTED, option(payoff=payoff), REFERENCE
    )


def test_exercise_dates_are_nodes_and_shares_are_probabilities() -> None:
    value = g2_bermudan_swaption(flat(), FITTED, option(), REFERENCE)
    shares = [step.exercised for step in value.steps]
    assert all(0.0 <= share <= 1.0 for share in shares)
    assert shares[-1] > shares[0]
    for step in value.steps:
        assert value.tree.times[step.step] == step.time
    # 15 January 2028 is a Saturday: the right is taken on the Monday.
    assert [step.expiry for step in value.steps] == [
        date(2027, 1, 15), date(2028, 1, 17), date(2029, 1, 15), date(2030, 1, 15)
    ]


def test_correlation_moves_the_bermudan() -> None:
    """The second factor is not decoration: the same Europeans' model, three rhos."""
    prices = [
        g2_bermudan_swaption(
            flat(), G2(a=0.5, sigma=0.008, b=0.05, eta=0.01, rho=rho), option(), REFERENCE,
            steps_per_year=12,
        ).price
        for rho in (-0.7, 0.0, 0.7)
    ]
    assert prices[0] < prices[1] < prices[2]


def test_an_expiry_on_or_before_the_valuation_date_is_a_decision() -> None:
    with pytest.raises(BadBermudan, match="decision"):
        g2_bermudan_swaption(flat(), FITTED, option(), date(2027, 1, 15))
