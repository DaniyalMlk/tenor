"""The figures on the front page are the figures the code produces.

The README opens with a table of results checked against things outside this
repository. A table like that is worth exactly as much as the guarantee that
it still matches, and a number copied into a document once is a number that
stops being true quietly: the code changes, the suite stays green because
nothing in it reads the document, and the front page goes on claiming a
precision the library no longer has.

So the claim is pinned here. Every figure the README quotes has to appear in
the output of ``examples/worked.py``, which is itself a gate — it reproduces
published results and exits non-zero if any of them moves. The two together
mean a reader can trust the front page without running anything, and a change
that moves a figure fails the suite rather than the reader.
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from tenor import (
    G2,
    Basis,
    BermudanSwaption,
    HullWhite,
    bermudan_swaption,
    coterminal_europeans,
    flat_curve,
    g2_bermudan_swaption,
)
from tenor.solve import brent

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
WORKED = ROOT / "examples" / "worked.py"

#: Figures the README quotes, as they appear in the worked example's output.
#: Each entry is the substring that must be present. They are written out
#: rather than parsed from the README so that deleting a row from the table
#: does not silently delete the check that defends it.
QUOTED = (
    "5.551115123e-17",  # log-linear bootstrap, worst repricing error
    "3.191891196e-16",  # monotone convex, worst repricing error
    "47.52",  # Hull's futures convexity adjustment
    "7.89499734",  # Macaulay duration against its closed form
    "4166.666667",  # accrued premium on 10mm at 100bp, a day count
    "0.04189452915",  # the Bermudan, 48 steps a year
    "0.03238488873",  # the best co-terminal European, in closed form
    "0.2931040237",  # switch share of it at 24 steps a year, the band's floor
    "0.2939542404",  # and at 192, its ceiling
    "0.008325050",  # co-terminal payer on one cap's fit at rho = -0.9
    "0.0196664",  # and at rho = 0.9, the same cap to rounding
    "0.0001063431",  # one date on the two-factor tree against the integral
    "0.2545853048",  # G2++ switch share, the band's floor over 16-32 steps
    "0.2551957241",  # and its ceiling
    "0.290984263",  # Hull-White on the same best European, floor over 24-192
    "0.2919544387",  # and ceiling
)

#: Figures that are floating-point noise and whose digits are therefore not
#: reproducible: the Z-spread of a bond priced on its own curve comes back at
#: -8.3e-14 on CPython 3.12 and +1.3e-13 on 3.11, because the last bits a root
#: finder lands on are not portable. The README quotes them as bounds, so the
#: bound is what is checked. Each entry is the label the worked example prints
#: and the magnitude the README promises it stays under.
BOUNDED = (
    ("Z-spread of a bond priced on the curve, bp", 1e-12),
    ("OAS of the callable, bp", 1e-12),
    ("premium leg of a running contract, relative to a midpoint rule", 1e-10),
    # The same quantity by two routes, but not the same arithmetic: one divides
    # each flow by the settlement discount factor and sums, the other sums and
    # divides once. The residue is 1.4e-14 on 3.11 and exactly zero on 3.12 and
    # 3.13, which is why this is a bound and not one of the EXACT rows below.
    ("risky less riskless forward price, settling 2026-01-05", 1e-13),
    ("risky less riskless forward price, settling 2028-01-05", 1e-13),
    # Not noise -- a discretisation error, and the only entry here whose
    # bound is the claim rather than a concession to the last bits. The
    # README promises 2.2e-3 and the worst of four meshes is 2.1e-3.
    ("one date, tree against closed form, worst mesh", 2.2e-3),
    # Two models, two modules, the same swaption: G2++ with equal speeds is
    # Hull-White, so this is a comparison across code that shares nothing but
    # the swaption's schedule. Measured 3.7e-15 over twelve options.
    ("G2++ at equal speeds against Hull-White, worst", 1e-12),
    # Seven refits of one cap; the spread is root-finding residue, 7.1e-15.
    ("one cap across seven fits, widest relative spread", 1e-12),
    # The surviving axis of the two-factor tree is the one-factor tree, built
    # by the same code on the same grid; the residue is summation order,
    # 6.7e-16 where measured.
    ("G2++ with eta = 0, against the Hull-White tree", 1e-12),
    # An identity of forward induction, 2.2e-16 where measured.
    ("G2++ grid zeros repriced, worst", 1e-14),
)

#: Rows whose reference is an identity rather than a published figure, so the
#: answer is zero and not a small number. These are checked as exact zeros:
#: accepting "near enough" from an identity is accepting the one failure the
#: row exists to catch, since a subtly wrong implementation returns a
#: plausibly small number and a correct one returns nothing at all.
EXACT = (
    "protection before the mark, running less struck-today",
    "settlement less its own principal and accrued",
    # A count, not a residue: the swaption has to rise with the correlation
    # at every one of the seven fits, and one step down is a failure.
    "fits where the swaption fell as rho rose",
)


@pytest.fixture(scope="module")
def worked_output() -> str:
    """Run the worked example once and share its output across the tests."""
    finished = subprocess.run(
        [sys.executable, str(WORKED)],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert finished.returncode == 0, (
        f"examples/worked.py exited {finished.returncode}:\n{finished.stdout}"
        f"\n{finished.stderr}"
    )
    return finished.stdout


@pytest.mark.parametrize("figure", QUOTED)
def test_a_quoted_figure_is_one_the_worked_example_prints(
    figure: str, worked_output: str
) -> None:
    assert figure in worked_output, (
        f"the README quotes {figure}, which examples/worked.py no longer prints"
    )


@pytest.mark.parametrize(("label", "bound"), BOUNDED)
def test_a_noise_figure_stays_inside_the_bound_the_readme_promises(
    label: str, bound: float, worked_output: str
) -> None:
    """Quoting the digits of a rounding error is quoting the platform.

    These two are spreads measured against the curve the instrument was priced
    on, so the true answer is zero and what prints is whatever the root finder
    had left over. That value is not the same on every interpreter, which is
    why the README states a bound and this reads the printed figure back and
    checks it against that bound rather than against a remembered string.
    """
    match = re.search(
        rf"{re.escape(label)}\s+(-?[\d.]+e?-?\d*)", worked_output
    )
    assert match is not None, f"the worked example no longer prints {label!r}"
    value = float(match.group(1))
    assert abs(value) < bound, f"{label} printed {value}, outside {bound}"
    # And that the README actually promises a bound of this size. The two
    # halves of this used to be the same string or-ed together, which cannot
    # fail: once any row quoted 1e-12 the check passed for every bound.
    assert f"{bound:.0e}" in README.read_text(), (
        f"the README does not promise {bound:.0e} anywhere"
    )


@pytest.mark.parametrize("label", EXACT)
def test_an_identity_row_reproduces_as_an_exact_zero(label: str, worked_output: str) -> None:
    """Not "small": zero.

    Both of these are differences between two routes to one quantity that
    agree by construction rather than by cancellation - a protection integral
    whose lower limit is the valuation date under either contract, and a
    settlement split into two halves derived from it. Nothing is approximated
    on the way, so a non-zero answer is a bug and not a rounding error, and a
    tolerance here would accept exactly the failure the row is for.
    """
    match = re.search(rf"{re.escape(label)}\s+(\S+)", worked_output)
    assert match is not None, f"the worked example no longer prints {label!r}"
    assert float(match.group(1)) == 0.0, f"{label} printed {match.group(1)}"


#: The row labels of the README's evidence table. Presence is what is checked
#: rather than the values beside them, for the reason in the test below.
ROWS = (
    "A bootstrapped curve reprices every instrument it was built from",
    "under monotone convex interpolation",
    "Hull's futures convexity adjustment",
    "The three ISDA 4.16 conventions",
    "Z-spread of a bond priced on its own curve",
    "Option-adjusted spread of a callable priced on its own curve",
    "Macaulay duration at a 6% yield",
    "Premium leg of a contract already running, against a midpoint rule",
    "Protection before the valuation date, priced from inside the schedule",
    "A settlement amount against its own split into principal and accrued",
    "A defaultable bond's forward price, against the riskless one at no hazard",
    "A one-date Bermudan on the tree, against the same option in closed form",
    "The switch value as a share of the best co-terminal European",
    "G2++ at equal speeds, against Hull-White's swaption pricer",
    "One cap held fixed across seven correlations, priced on a swaption",
    "G2++ with one volatility at zero, on the two-factor tree, against the Hull-White tree",
    "The two-factor tree's grid zeros, repriced",
    "A one-date Bermudan on the two-factor tree, against the G2++ European integral",
    "The switch share under G2++, against a Hull-White fitted to the same best European",
)


@pytest.mark.parametrize("row", ROWS)
def test_the_evidence_table_still_has_the_row(row: str) -> None:
    """A row removed from the table takes its claim with it, so it is pinned.

    Only the label, not the figure beside it. A check that the README still
    quotes the right *value* cannot be done by scanning the document: the
    table deliberately prints the library's result next to the published
    number it is being compared against — "47.52 bp against his 47.5" — and
    those two agree to four parts in ten thousand, which is far inside any
    tolerance that would still accept the rounding elsewhere in the same
    table. A scan cannot tell which number it found.

    The direction that catches drift is the other one, above: every figure the
    table quotes has to be one the worked example prints. That fails the
    moment the code's output moves, which is the failure worth catching. This
    test covers the other way a claim disappears, which is somebody deleting
    it.
    """
    assert row in README.read_text(), f"the evidence table no longer has: {row}"


def printed(label: str, worked_output: str) -> float:
    """The figure the worked example prints beside ``label``."""
    match = re.search(
        rf"^    {re.escape(label)}\s+(-?[\d.]+(?:e-?\d+)?)", worked_output, re.MULTILINE
    )
    assert match is not None, f"the worked example no longer prints {label!r}"
    return float(match.group(1))


def test_the_switch_share_row_renders_the_printed_bands(worked_output: str) -> None:
    """The row's percentages are the fractions section 12 prints, rendered.

    The fractions are pinned above as quoted figures, so a moved number fails
    there. The rendering is a second place it can be wrong -- a transposed
    floor and ceiling, or the two models' bands swapped -- and the cell is
    pinned whole, value and order together, so that neither can pass on the
    strength of the right digits elsewhere on the page.
    """

    def band(low: str, high: str) -> str:
        floor = printed(low, worked_output)
        ceiling = printed(high, worked_output)
        assert floor < ceiling
        return f"{100 * floor:.2f} to {100 * ceiling:.2f}%"

    two = band("G2++ switch share, lowest mesh", "G2++ switch share, highest mesh")
    one = band(
        "matched Hull-White switch share, lowest mesh",
        "matched Hull-White switch share, highest mesh",
    )
    cell = (
        "| The switch share under G2++, against a Hull-White fitted to the same best "
        f"European | {two} against {one} |"
    )
    assert cell in README.read_text(), f"the evidence row is not {cell!r}"


def test_the_sections_are_numbered_without_a_gap(worked_output: str) -> None:
    """The count the README gives has to be the count the example prints.

    The last section was labelled 9 while being the eighth, which is the kind
    of thing nobody notices until they are counting.
    """
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", worked_output, re.MULTILINE)]
    assert numbers == list(range(1, len(numbers) + 1))
    # The README writes the count as a word. Reading it back and comparing it
    # to the sections actually printed is the whole point; the previous version
    # accepted the literal "eight" as an alternative to the real count, and
    # "eight" appears elsewhere in the README, so it could no longer fail.
    words = {
        1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
        7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
    }
    expected = f"all {words[len(numbers)]} sections"
    assert expected in README.read_text(), (
        f"the worked example prints {len(numbers)} sections and the README does "
        f"not say {expected!r}"
    )


def test_the_suite_size_on_the_front_page_is_not_wildly_stale() -> None:
    """A loose bound, deliberately, and applied to every figure rather than one.

    Pinning the exact count would fail on every commit that adds a test, which
    trains people to update the number without reading it. An order-of-
    magnitude check still catches the README claiming hundreds when there are
    thousands, which is the error that matters.

    This used to take the *first* count on the page and check that one. The
    README states the size twice -- once in the evidence section and once in
    the development instructions -- so the second figure was never looked at.
    It had drifted to 1,535 against a real 2,015: 23.8% low, which is to say
    *just* inside this band and one commit from falling out of it, with nothing
    reading it either way. A guard that stops at the first match on a long page
    is a guard over the first match, so every figure the page states is checked
    here.
    """
    text = README.read_text()
    stated = [int(found.replace(",", "")) for found in re.findall(r"([\d,]+) tests", text)]
    assert stated, "the README no longer states a suite size"
    assert len(stated) == 2, (
        f"the README states {len(stated)} suite sizes; this test expects the two it "
        "has always had, and a new one needs looking at rather than averaging in"
    )
    collected = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "--collect-only", "-q", "-o",
         "addopts="],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    found = re.search(r"(\d+) tests collected", collected.stdout)
    assert found is not None, collected.stdout[-500:]
    actual = int(found.group(1))
    for figure in stated:
        assert 0.75 * actual <= figure <= 1.25 * actual, (
            f"the README says {figure} tests somewhere and there are {actual}"
        )


def test_the_bermudan_percentages_in_the_prose_are_recomputed() -> None:
    """The percentages beside the Bermudan example, against the library.

    Everything above checks a figure against the worked example's *output*,
    which is the right direction for a figure the example prints. These are not
    printed by it. The example publishes the shares as fractions --
    ``0.2931040237`` and ``0.2939542404`` -- and the prose renders them as
    percentages to three decimal places, so the rendering is a second place the
    number can be wrong and the first place a reader looks.

    It had been wrong. The inline comment read "29.4% of it" on the line below
    ``best_european`` and two below ``price``, and against the price the share
    is 22.7%. The figure was right for a denominator the sentence did not name.
    So both denominators are computed here and both are required to appear,
    which is the only form of this check that cannot be satisfied by the right
    number sitting beside the wrong noun.
    """
    reference = date(2026, 1, 15)
    curve = flat_curve(reference, date(2046, 1, 15), 0.03, basis=Basis.ACT_365F)
    model = HullWhite(a=0.05, sigma=0.01)
    option = BermudanSwaption(
        expiries=tuple(date(year, 1, 15) for year in range(2029, 2036)),
        maturity=date(2036, 1, 15),
        strike=0.03,
    )
    text = README.read_text()
    priced = bermudan_swaption(curve, model, option, reference)

    of_best = priced.switch_value / priced.best_european
    of_price = priced.switch_value / priced.price

    # The comment line is pinned whole, not searched for across the page.
    # Asserting "29.4% of the best European" appears *somewhere* in the README
    # passes on the strength of the paragraph below the example, so reverting
    # the comment to "29.4% of it" -- the original defect -- went unnoticed by
    # the first version of this test. The value, the denominator and their
    # order are one string, anchored to the line that renders them.
    comment = (
        f"value.switch_value    # {priced.switch_value:.6f} -- {of_best:.1%} "
        f"of the best European, not of the price"
    )
    assert comment in text, (
        f"the example's switch-value line is not {comment!r}. A share needs the "
        "quantity it is a share of on the same line as the figure."
    )
    assert f"{of_price:.1%} of the price" in text, (
        f"the prose does not say {of_price:.1%} is the share of the price"
    )

    # The gap between the two readings is the reason the sentence exists, so it
    # is recomputed rather than described. Writing "six and a half" here was
    # wrong by two tenths of a point, which is the size of error a word hides
    # and a figure does not.
    gap = 100 * (of_best - of_price)
    assert f"{gap:.1f} percentage points apart" in text, (
        f"the prose does not state the gap as {gap:.1f} percentage points"
    )

    # Every mesh in the band, each to the precision the prose renders it.
    for steps in (24, 48, 96, 192):
        at_mesh = bermudan_swaption(
            curve, model, option, reference, steps_per_year=steps
        )
        share = at_mesh.switch_value / at_mesh.best_european
        assert f"{share:.3%}" in text, (
            f"the band in the prose does not contain {share:.3%}, the share at "
            f"{steps} steps a year"
        )

    # And the band's two ends are the ones quoted in the table, rounded the way
    # the table rounds them. A table saying 29.3 to 29.4% while the prose says
    # something else is the disagreement this pins.
    assert "29.3 to 29.4% across 24 to 192 steps a year" in text


def test_the_two_factor_figures_in_the_prose_are_recomputed() -> None:
    """The G2++ example's comments and the matched comparison, against the library.

    Like the one-factor percentages above, none of these is printed by the
    worked example in this form, so each is recomputed here and pinned to the
    line or sentence that renders it rather than searched for anywhere on the
    page.
    """
    reference = date(2026, 1, 15)
    curve = flat_curve(reference, date(2046, 1, 15), 0.03, basis=Basis.ACT_365F)
    option = BermudanSwaption(
        expiries=tuple(date(year, 1, 15) for year in range(2029, 2036)),
        maturity=date(2036, 1, 15),
        strike=0.03,
    )
    text = README.read_text()
    value = g2_bermudan_swaption(
        curve, G2(a=0.5, sigma=0.008, b=0.05, eta=0.01, rho=-0.7), option, reference
    )
    share = value.switch_value / value.best_european
    best = value.europeans.index(value.best_european)
    for line in (
        f"value.price           # {value.price:.6f}",
        f"value.best_european   # {value.best_european:.6f} -- the "
        f"{value.steps[best].expiry.year} date, from tenor.g2's integrals",
        f"value.switch_value    # {value.switch_value:.6f} -- {share:.1%} of the best "
        "European, not of the price",
        f"value.tree.shortfall_mass  # {value.tree.shortfall_mass:.4f} -- share of a "
        "step's mass the coupling fell short on",
    ):
        assert line in text, f"the G2++ example does not carry {line!r}"

    sigma = brent(
        lambda trial: coterminal_europeans(
            curve, HullWhite(a=0.05, sigma=trial), option, reference
        )[best]
        - value.best_european,
        0.001,
        0.03,
    ).value
    matched = bermudan_swaption(curve, HullWhite(a=0.05, sigma=sigma), option, reference)
    assert f"{matched.best_european:.6f}" == f"{value.best_european:.6f}"
    for sentence in (
        f"prices the {value.steps[best].expiry.year}\nEuropean at G2++'s "
        f"{value.best_european:.6f} -- {sigma:.4f} --",
        f"prices the seven dates at {matched.price:.6f}, a switch value of "
        f"{matched.switch_value:.6f} where G2++ has\n{value.switch_value:.6f}",
        f"worth {1.0 - value.switch_value / matched.switch_value:.1%} less under two factors",
    ):
        assert sentence in text, f"the matched comparison does not say {sentence!r}"
