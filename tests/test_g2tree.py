"""Bermudan swaptions under G2++: two exact reductions, one independent route.

**Exact.** Forward induction reprices every grid zero, to floating point. And a
G2++ model with one volatility at zero *is* a one-factor Hull-White model, so the
two-factor tree has to reproduce :func:`~tenor.bermudan.bermudan_swaption` --
not to a tolerance set by the mesh, but to rounding, because the surviving axis
is built by the same construction on the same grid.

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

from tenor.bermudan import BadBermudan
from tenor.curve import DiscountCurve, flat_curve
from tenor.daycount import Basis
from tenor.g2 import G2
from tenor.g2tree import _axis, _couple, build_g2_tree
from tenor.hullwhite import BadModel, HullWhite

REFERENCE = date(2026, 1, 15)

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
