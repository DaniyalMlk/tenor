"""Bermudan swaptions under G2++, on a two-dimensional tree.

:func:`~tenor.bermudan.bermudan_swaption` prices on a one-factor Hull-White
tree, and a one-factor model forces every pair of rates to be perfectly
correlated. For a Bermudan that is not a detail. The holder who declines to
exercise today is betting on the swap rate at the *next* date, and how far that
rate can wander from today's depends on how the short and long ends move
against each other, which is exactly what one factor cannot describe.
:mod:`tenor.g2` has the model that can; this module rolls it back.

**The two axes.** Each factor gets its own one-dimensional grid, built exactly
as :mod:`tenor.bermudan` builds the Hull-White one: nodes at integer multiples
of one spacing, each node branching to the three nodes around its own
conditional mean, probabilities that match the conditional mean and variance
of the Ornstein-Uhlenbeck step exactly rather than their Euler forms. The two
grids share the time steps and nothing else.

**Where an axis stops.** A one-dimensional tree can afford to let its width grow
until mean reversion stops it, a few hundred nodes for a slow factor. Two
dimensions multiply the widths, so each axis is capped at ``J`` nodes either
side of zero, and a node at the cap branches to the three nodes *below* it. That
branch is positive only where the drift back from the cap is strong enough --
the residual ``u = J q - (J - 1)`` must satisfy ``u**2 <= 1 - v`` -- so ``J`` is
the smallest width for which it holds on every step, and the cap is therefore
where the moments are still matched exactly. This is Hull and White's
``0.184 / (a dt)`` with the exact moments in place of the Euler ones. What the
cap costs is the tail beyond it: it sits roughly ``0.45 / sqrt(a dt)`` stationary
deviations out, many for a slow factor and under three for ``a = 0.5`` at
twelve steps a year, where a G2++ with ``eta = 0`` parts from the uncapped
one-factor tree by 3.7e-04 relative -- 8.4e-06 at 24 steps, 1.1e-09 at 48.

**Correlation is carried by the coupling, not by a rotation.** The joint branch
from a pair of nodes is a distribution on nine cells whose two margins are the
two axes' own branches, so each factor's mean and variance survive the coupling
untouched. What the coupling chooses is the covariance. The independent coupling
is the product of the margins; the *comonotone* coupling pairs the two branches
in rank order and has the largest covariance any coupling of those margins can
have, the *antimonotone* one pairs them in opposite order and has the smallest.
The branch used is the mixture of the product with whichever extreme lies on
the side of the target, weighted to hit the conditional covariance
``rho sigma eta (1 - e^{-(a+b) dt}) / (a + b)`` exactly. A mixture of two
distributions is a distribution, so no probability can go negative, which is
the failure the fixed correction matrices of the literature are known for away
from the centre of the tree.

**What the coupling cannot do, reported rather than hidden.** Two three-point
branches whose residual drifts are half a spacing apart -- one centred on its
node, the other half way to the next -- cannot be correlated beyond 0.625 in
either direction by any coupling at all, so where the model's correlation is
stronger than a pair of branches allows, the extreme coupling is used and the
covariance falls short. :attr:`G2Tree.shortfall` is the largest relative
shortfall on any node the tree reaches and :attr:`G2Tree.shortfall_mass` the
largest share of one step's state-price mass that sits on such nodes; both are
zero for a model with ``|rho|`` small enough. The effect on a price is measured
against the closed-form European, not assumed small.

**The curve** is fitted by forward induction, one shift per step, so that every
grid zero is repriced to floating point, as in the one-factor tree. **The
exercise value** at a node is the analytic forward swap value under G2++, read
from :meth:`~tenor.g2.G2.bond_price` at the node's two factor values -- no tree
quantity enters it -- and **the Europeans** it is compared with come from
:func:`~tenor.g2.g2_swaption`'s integrals, which share no code with the tree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .bermudan import (
    _VARIANCE_CEILING,
    _VARIANCE_FLOOR,
    BadBermudan,
    BermudanSwaption,
    _time_grid,
    coterminal_bonds,
)
from .curve import DiscountCurve
from .daycount import Basis, year_fraction
from .g2 import G2, _by_conditioning, _by_plane, _two_factor
from .hullwhite import CouponBondOption

__all__ = [
    "G2BermudanValue",
    "G2ExerciseStep",
    "G2Tree",
    "build_g2_tree",
    "g2_bermudan_swaption",
    "g2_coterminal_europeans",
]

#: A branch: the centre node it is built around and the probabilities of the
#: nodes one below, at and one above it, then the residual drift from the centre
#: in units of the spacing.
_Branch = tuple[int, float, float, float, float]

#: A coupled branch: ``(dx, dy, probability)`` for every cell with mass, the
#: offsets measured from each axis's own centre.
_Cells = tuple[tuple[int, int, float], ...]

#: Offsets of the three nodes a branch reaches, in the order its probabilities
#: are stored.
_OFFSETS = (-1, 0, 1)


@dataclass(frozen=True, slots=True)
class _Axis:
    """One factor's grid: its spacing, its cap, and its branch on each step."""

    spacing: float
    width: int
    ratios: tuple[float, ...]
    branches: dict[float, tuple[_Branch, ...]]

    def branch(self, length: float, node: int) -> _Branch:
        """The branch from ``node`` over a step of ``length``."""
        return self.branches[length][node + self.width]


def _axis(speed: float, volatility: float, lengths: tuple[float, ...]) -> _Axis:
    """Build one factor's grid over the steps in ``lengths``.

    Raises:
        BadBermudan: If the step variances are too uneven for one spacing.
    """
    distinct = sorted(set(lengths))
    if volatility == 0.0:
        # No randomness, one node, and every branch stays where it is.
        still: _Branch = (0, 0.0, 1.0, 0.0, 0.0)
        return _Axis(
            spacing=0.0,
            width=0,
            ratios=tuple(0.0 for _ in lengths),
            branches={length: (still,) for length in distinct},
        )
    variance = {
        length: -volatility**2 * math.expm1(-2.0 * speed * length) / (2.0 * speed)
        for length in distinct
    }
    spacing = math.sqrt(3.0 * math.fsum(variance[length] for length in lengths) / len(lengths))
    ratio = {length: variance[length] / spacing**2 for length in distinct}
    worst, best = min(ratio.values()), max(ratio.values())
    if worst < _VARIANCE_FLOOR or best > _VARIANCE_CEILING:
        raise BadBermudan(
            f"the time grid is too uneven for one state spacing: step variances "
            f"span {worst:.4f} to {best:.4f} of dx**2, outside the "
            f"[{_VARIANCE_FLOOR}, {_VARIANCE_CEILING}] that keeps every branching "
            "probability non-negative. Raise the step density so the required "
            "times are split more finely, or space them more evenly."
        )
    # The smallest cap at which the branch back from it is positive on every
    # step: the residual there, 1 - J (1 - q), must not exceed sqrt(1 - v).
    width = 1
    for length in distinct:
        pull = -math.expm1(-speed * length)
        width = max(width, math.ceil((1.0 - math.sqrt(1.0 - ratio[length])) / pull))
    branches: dict[float, tuple[_Branch, ...]] = {}
    for length in distinct:
        decay = math.exp(-speed * length)
        v = ratio[length]
        row: list[_Branch] = []
        for node in range(-width, width + 1):
            centre = min(max(round(node * decay), 1 - width), width - 1)
            residual = node * decay - centre
            square = residual * residual
            row.append(
                (
                    centre,
                    0.5 * (v + square - residual),
                    1.0 - v - square,
                    0.5 * (v + square + residual),
                    residual,
                )
            )
        branches[length] = tuple(row)
    return _Axis(
        spacing=spacing,
        width=width,
        ratios=tuple(ratio[length] for length in lengths),
        branches=branches,
    )


def _extreme(
    down: tuple[float, float, float], across: tuple[float, float, float], opposite: bool
) -> tuple[tuple[int, int, float], ...]:
    """The comonotone coupling of two branches, or the antimonotone one.

    The north-west corner rule on the two branches laid out in rank order -- or,
    for the antimonotone coupling, the second one reversed. It puts as much mass
    as the margins allow on cells that move together (or apart), which is what
    makes its covariance the extreme one.
    """
    order = (1, 0, -1) if opposite else (-1, 0, 1)
    left = list(down)
    right = [across[offset + 1] for offset in order]
    cells: list[tuple[int, int, float]] = []
    i = j = 0
    while i < 3 and j < 3:
        mass = left[i] if left[i] <= right[j] else right[j]
        if mass > 0.0:
            cells.append((_OFFSETS[i], order[j], mass))
        if left[i] <= right[j]:
            right[j] -= left[i]
            i += 1
        else:
            left[i] -= right[j]
            j += 1
    return tuple(cells)


def _couple(
    first: _Branch, second: _Branch, covariance: float
) -> tuple[_Cells, float]:
    """Join two branches so that their covariance is ``covariance``, or as near as can be.

    ``covariance`` is in units of the two spacings. Returns the cells and the
    relative shortfall: zero when the target was reached, otherwise the share of
    the target covariance that no coupling of these margins can carry.
    """
    p = (first[1], first[2], first[3])
    q = (second[1], second[2], second[3])
    product = [(dx, dy, p[dx + 1] * q[dy + 1]) for dx in _OFFSETS for dy in _OFFSETS]
    if covariance == 0.0:
        return tuple(cell for cell in product if cell[2] > 0.0), 0.0
    centre = first[4] * second[4]
    target = covariance + centre
    extreme = _extreme(p, q, opposite=covariance < 0.0)
    reach = math.fsum(dx * dy * mass for dx, dy, mass in extreme)
    span = reach - centre
    weight = (target - centre) / span if span != 0.0 else 0.0
    shortfall = 0.0
    if weight > 1.0:
        shortfall = 1.0 - span / covariance
        weight = 1.0
    keep = 1.0 - weight
    joint = {(dx, dy): keep * mass for dx, dy, mass in product}
    for dx, dy, mass in extreme:
        joint[(dx, dy)] += weight * mass
    return tuple((dx, dy, mass) for (dx, dy), mass in joint.items() if mass > 0.0), shortfall


@dataclass(frozen=True, slots=True)
class G2Tree:
    """A two-factor tree on ``(x, y)``, fitted to a curve by forward induction.

    Attributes:
        times: Node times in years from the valuation date, ascending, starting
            at zero. There are ``len(times) - 1`` steps.
        spacing_x: State spacing of the first factor.
        spacing_y: State spacing of the second factor.
        width_x: The first factor's cap, in nodes either side of zero.
        width_y: The second factor's cap.
        shift: ``theta_i`` for the step beginning at ``times[i]``, so the short
            rate on that step at node ``(i, j)`` is
            ``shift + i * spacing_x + j * spacing_y``.
        lower_x: Lowest first-factor node reached at each time.
        upper_x: Highest first-factor node reached at each time.
        lower_y: Lowest second-factor node reached at each time.
        upper_y: Highest second-factor node reached at each time.
        state_prices: Arrow-Debreu price of each node, by time, then by
            first-factor node from ``lower_x``, then by second-factor node from
            ``lower_y``. Their sum at each time is the discount factor to it.
        shortfall: The largest relative covariance shortfall on any node with
            state-price mass: zero where every coupling reached its target.
        shortfall_mass: The largest share of one time's state-price mass on
            nodes whose coupling fell short.
    """

    times: tuple[float, ...]
    spacing_x: float
    spacing_y: float
    width_x: int
    width_y: int
    shift: tuple[float, ...]
    lower_x: tuple[int, ...]
    upper_x: tuple[int, ...]
    lower_y: tuple[int, ...]
    upper_y: tuple[int, ...]
    state_prices: tuple[tuple[tuple[float, ...], ...], ...]
    shortfall: float
    shortfall_mass: float

    @property
    def steps(self) -> int:
        """Number of steps, one fewer than the number of node times."""
        return len(self.times) - 1

    @property
    def nodes(self) -> int:
        """Total node count, which is what the cost of a backward pass scales with."""
        return sum(
            (hx - lx + 1) * (hy - ly + 1)
            for lx, hx, ly, hy in zip(
                self.lower_x, self.upper_x, self.lower_y, self.upper_y, strict=True
            )
        )

    def state(self, node_x: int, node_y: int) -> tuple[float, float]:
        """The two factor values ``(x, y)`` at a pair of node indices."""
        return node_x * self.spacing_x, node_y * self.spacing_y

    def curve_error(self, curve: DiscountCurve) -> float:
        """Largest relative error in repricing the curve's own zeros on the grid.

        Zero up to floating point by construction; a larger number means the
        grid and the curve have come apart, not that the tree is coarse.
        """
        worst = 0.0
        for time, plane in zip(self.times, self.state_prices, strict=True):
            total = math.fsum(math.fsum(row) for row in plane)
            worst = max(worst, abs(total / curve.discount_at(time) - 1.0))
        return worst


@dataclass(frozen=True, slots=True)
class _Lattice:
    """A built tree with the pieces the backward pass needs again."""

    tree: G2Tree
    first: _Axis
    second: _Axis
    lengths: tuple[float, ...]
    cells: dict[tuple[float, int, int], tuple[_Cells, float]]


def _covariances(
    model: G2, lengths: tuple[float, ...], first: _Axis, second: _Axis
) -> dict[float, float]:
    """The conditional covariance of one step, in units of the two spacings."""
    if first.spacing == 0.0 or second.spacing == 0.0:
        return {length: 0.0 for length in lengths}
    total = model.a + model.b
    return {
        length: -model.rho
        * model.sigma
        * model.eta
        * math.expm1(-total * length)
        / total
        / (first.spacing * second.spacing)
        for length in set(lengths)
    }


def _build(
    curve: DiscountCurve,
    model: G2,
    times: tuple[float, ...],
    steps_per_year: int,
) -> _Lattice:
    node_times, lengths = _time_grid(times, steps_per_year)
    first = _axis(model.a, model.sigma, lengths)
    second = _axis(model.b, model.eta, lengths)
    covariance = _covariances(model, lengths, first, second)
    cells: dict[tuple[float, int, int], tuple[_Cells, float]] = {}
    lower_x, upper_x, lower_y, upper_y = [0], [0], [0], [0]
    shift: list[float] = []
    planes: list[tuple[tuple[float, ...], ...]] = [((1.0,),)]
    current: list[list[float]] = [[1.0]]
    worst = 0.0
    worst_mass = 0.0
    dx, dy = first.spacing, second.spacing
    for index, length in enumerate(lengths):
        lx, hx, ly, hy = lower_x[index], upper_x[index], lower_y[index], upper_y[index]
        undiscounted = math.fsum(
            price * math.exp(-((lx + i) * dx + (ly + j) * dy) * length)
            for i, row in enumerate(current)
            for j, price in enumerate(row)
        )
        target = curve.discount_at(node_times[index + 1])
        theta = -math.log(target / undiscounted) / length
        shift.append(theta)
        nlx = max(lx - 1, -first.width) if first.width else 0
        nhx = min(hx + 1, first.width) if first.width else 0
        nly = max(ly - 1, -second.width) if second.width else 0
        nhy = min(hy + 1, second.width) if second.width else 0
        nxt = [[0.0] * (nhy - nly + 1) for _ in range(nhx - nlx + 1)]
        short = 0.0
        mass = 0.0
        for i, row in enumerate(current):
            node_x = lx + i
            branch_x = first.branch(length, node_x)
            for j, price in enumerate(row):
                node_y = ly + j
                branch_y = second.branch(length, node_y)
                key = (length, node_x, node_y)
                coupled = cells.get(key)
                if coupled is None:
                    coupled = _couple(branch_x, branch_y, covariance[length])
                    cells[key] = coupled
                found, lost = coupled
                mass += price
                if lost > 0.0 and price > 0.0:
                    short += price
                    worst = max(worst, lost)
                flow = price * math.exp(-(theta + node_x * dx + node_y * dy) * length)
                base_x = branch_x[0] - nlx
                base_y = branch_y[0] - nly
                for off_x, off_y, probability in found:
                    nxt[base_x + off_x][base_y + off_y] += flow * probability
        if mass > 0.0:
            worst_mass = max(worst_mass, short / mass)
        lower_x.append(nlx)
        upper_x.append(nhx)
        lower_y.append(nly)
        upper_y.append(nhy)
        planes.append(tuple(tuple(row) for row in nxt))
        current = nxt
    tree = G2Tree(
        times=node_times,
        spacing_x=dx,
        spacing_y=dy,
        width_x=first.width,
        width_y=second.width,
        shift=tuple(shift),
        lower_x=tuple(lower_x),
        upper_x=tuple(upper_x),
        lower_y=tuple(lower_y),
        upper_y=tuple(upper_y),
        state_prices=tuple(planes),
        shortfall=worst,
        shortfall_mass=worst_mass,
    )
    return _Lattice(tree=tree, first=first, second=second, lengths=lengths, cells=cells)



def build_g2_tree(
    curve: DiscountCurve,
    model: G2,
    times: tuple[float, ...],
    steps_per_year: int,
) -> G2Tree:
    """Build a curve-fitted two-factor tree whose nodes include every time in ``times``.

    Args:
        curve: The initial curve. Every grid zero is repriced from it.
        model: The five G2++ parameters.
        times: Times that must land on nodes, ascending and positive.
        steps_per_year: Target step density, as for
            :func:`~tenor.bermudan.build_tree`.

    Raises:
        BadModel: If ``model`` is not a :class:`~tenor.g2.G2`.
        BadBermudan: If ``times`` or ``steps_per_year`` is invalid, or if either
            factor's step variances are too uneven for one spacing.
    """
    _two_factor(model, "build_g2_tree")
    return _build(curve, model, times, steps_per_year).tree


@dataclass(frozen=True, slots=True)
class G2ExerciseStep:
    """One exercise date under G2++, and how much of the tree took it.

    There is no single exercise boundary to report, as there is on the
    one-factor tree: with two factors the boundary is a curve in the plane.

    Attributes:
        expiry: The business day the right may be taken, after any roll.
        time: Its year fraction from the valuation date.
        step: Index into the tree's ``times``.
        european: The co-terminal European expiring here, from
            :func:`~tenor.g2.g2_swaption`'s integrals.
        exercised: Fraction of this date's state-price mass that exercises,
            counted with paths that already exercised earlier, as on the
            one-factor tree.
    """

    expiry: date
    time: float
    step: int
    european: float
    exercised: float


@dataclass(frozen=True, slots=True)
class G2BermudanValue:
    """A Bermudan priced under G2++, with the Europeans it has to beat.

    Attributes:
        price: Value per unit notional.
        steps: One entry per exercise date, in date order.
        tree: The tree it was priced on.
    """

    price: float
    steps: tuple[G2ExerciseStep, ...]
    tree: G2Tree

    @property
    def europeans(self) -> tuple[float, ...]:
        """The co-terminal European prices, in date order."""
        return tuple(step.european for step in self.steps)

    @property
    def best_european(self) -> float:
        """The most valuable single-date right inside this instrument."""
        return max(self.europeans)

    @property
    def switch_value(self) -> float:
        """What the exercise dates beyond the best single one are worth.

        Non-negative for the instrument; a negative number is a discretisation
        error larger than the optionality, and a reason to refine the grid.
        """
        return self.price - self.best_european


def _european(curve: DiscountCurve, model: G2, bond: CouponBondOption) -> float:
    """The conditional integral where it applies, the plane integral otherwise."""
    conditioned = _by_conditioning(curve, model, bond)
    return _by_plane(curve, model, bond) if conditioned is None else conditioned


def g2_coterminal_europeans(
    curve: DiscountCurve,
    model: G2,
    option: BermudanSwaption,
    reference: date,
    basis: Basis = Basis.ACT_365F,
) -> tuple[float, ...]:
    """Price each co-terminal European under G2++, in exercise-date order.

    The same flows the tree exercises into, from
    :func:`~tenor.bermudan.coterminal_bonds`, priced by the integrals behind
    :func:`~tenor.g2.g2_swaption`.

    Raises:
        BadModel: If ``model`` is not a :class:`~tenor.g2.G2`.
    """
    _two_factor(model, "g2_coterminal_europeans")
    return tuple(
        _european(curve, model, bond)
        for bond in coterminal_bonds(option, reference, basis)
    )


def g2_bermudan_swaption(
    curve: DiscountCurve,
    model: G2,
    option: BermudanSwaption,
    reference: date,
    *,
    basis: Basis = Basis.ACT_365F,
    steps_per_year: int = 24,
) -> G2BermudanValue:
    """Price a Bermudan swaption by backward induction on a G2++ tree.

    Args:
        curve: The initial curve, which the tree is fitted to.
        model: The five G2++ parameters, the same ones the Europeans use.
        option: The instrument, exactly as the one-factor pricer takes it.
        reference: Valuation date; times are measured from here.
        basis: Day count for turning dates into times.
        steps_per_year: Step density between exercise dates. Lower than the
            one-factor default because each step costs the product of two
            widths rather than one.

    Raises:
        BadModel: If ``model`` is not a :class:`~tenor.g2.G2`.
        BadBermudan: If the first exercise date is not after ``reference``, if
            an exercise date is not a fixed-leg boundary, or if the grid cannot
            carry one spacing per factor.
    """
    _two_factor(model, "g2_bermudan_swaption")
    if option.expiries[0] <= reference:
        raise BadBermudan(
            f"{option.name} may first be exercised on "
            f"{option.expiries[0].isoformat()}, on or before the valuation date "
            f"{reference.isoformat()}; that is a decision, not a value"
        )
    schedule = option.schedule()
    resolved = option.resolve(schedule)
    expiries = tuple(start for _, start in resolved)
    times = tuple(year_fraction(reference, start, basis) for start in expiries)
    lattice = _build(curve, model, times, steps_per_year)
    tree = lattice.tree
    bonds = coterminal_bonds(option, reference, basis)
    europeans = tuple(_european(curve, model, bond) for bond in bonds)
    exercise_steps = tuple(tree.times.index(time) for time in times)
    sign = option.payoff.sign
    dx, dy = tree.spacing_x, tree.spacing_y

    last = exercise_steps[-1]
    values = [
        [0.0] * (tree.upper_y[last] - tree.lower_y[last] + 1)
        for _ in range(tree.upper_x[last] - tree.lower_x[last] + 1)
    ]
    exercised = [0.0] * len(times)
    for position in range(len(times) - 1, -1, -1):
        step = exercise_steps[position]
        now = tree.times[step]
        lx, hx = tree.lower_x[step], tree.upper_x[step]
        ly, hy = tree.lower_y[step], tree.upper_y[step]
        # P(t, T) = A exp(-Bx x - By y): the two exponentials are separable, so
        # each is tabulated once per flow along its own axis.
        flows = bonds[position].flows
        scale = [
            flow.amount * model.bond_price(curve, now, flow.time, 0.0, 0.0) for flow in flows
        ]
        loads_x = [model.b_factor(model.a, flow.time - now) * dx for flow in flows]
        loads_y = [model.b_factor(model.b, flow.time - now) * dy for flow in flows]
        along_x = [[math.exp(-load * node) for node in range(lx, hx + 1)] for load in loads_x]
        along_y = [[math.exp(-load * node) for node in range(ly, hy + 1)] for load in loads_y]
        plane = tree.state_prices[step]
        taken = 0.0
        for i in range(hx - lx + 1):
            row = values[i]
            for j in range(hy - ly + 1):
                bond = math.fsum(
                    weight * ex[i] * ey[j]
                    for weight, ex, ey in zip(scale, along_x, along_y, strict=True)
                )
                gain = sign * (1.0 - bond)
                if row[j] < gain:
                    row[j] = gain
                    taken += plane[i][j]
        total = math.fsum(math.fsum(line) for line in plane)
        exercised[position] = taken / total if total > 0.0 else 0.0
        previous = exercise_steps[position - 1] if position > 0 else 0
        for index in range(step - 1, previous - 1, -1):
            length = lattice.lengths[index]
            theta = tree.shift[index]
            lx, hx = tree.lower_x[index], tree.upper_x[index]
            ly, hy = tree.lower_y[index], tree.upper_y[index]
            base_x, base_y = tree.lower_x[index + 1], tree.lower_y[index + 1]
            rolled = [[0.0] * (hy - ly + 1) for _ in range(hx - lx + 1)]
            for i in range(hx - lx + 1):
                node_x = lx + i
                centre_x = lattice.first.branch(length, node_x)[0] - base_x
                for j in range(hy - ly + 1):
                    node_y = ly + j
                    centre_y = lattice.second.branch(length, node_y)[0] - base_y
                    cells, _ = lattice.cells[(length, node_x, node_y)]
                    expected = 0.0
                    for off_x, off_y, probability in cells:
                        expected += probability * values[centre_x + off_x][centre_y + off_y]
                    rate = theta + node_x * dx + node_y * dy
                    rolled[i][j] = math.exp(-rate * length) * expected
            values = rolled
    return G2BermudanValue(
        price=values[0][0],
        steps=tuple(
            G2ExerciseStep(
                expiry=expiry, time=time, step=step, european=european, exercised=share
            )
            for expiry, time, step, european, share in zip(
                expiries, times, exercise_steps, europeans, exercised, strict=True
            )
        ),
        tree=tree,
    )
