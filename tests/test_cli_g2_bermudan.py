"""``tenor bermudan`` with a second factor: the same report, priced under G2++.

Giving ``--slow-mean-reversion`` and ``--slow-volatility`` moves the command
from the one-factor tree to the two-factor one. The checks here are the ones
that cross that switch: a second factor with no volatility has to return the
one-factor command's price, the library's own pricer has to be what the command
reports, and every half-given combination is an error that names its fix.
"""

from __future__ import annotations

import json
import re
import shlex
from datetime import date
from pathlib import Path

import pytest

from tenor import G2, BermudanSwaption, Interpolation, bootstrap, g2_bermudan_swaption
from tenor.cli import main, parse_quotes
from tenor.daycount import Basis

QUOTES = """
deposit  2026-07-15  0.0300  ACT_360
swap     2028-01-17  0.0320  ANNUAL  ACT_365F
swap     2031-01-15  0.0340  ANNUAL  ACT_365F
swap     2036-01-15  0.0360  ANNUAL  ACT_365F
swap     2046-01-15  0.0374  ANNUAL  ACT_365F
"""

EXPIRIES = ("2028-01-17", "2029-01-15", "2030-01-15")


@pytest.fixture
def base(tmp_path: Path) -> list[str]:
    quotes = tmp_path / "ois.txt"
    quotes.write_text(QUOTES)
    return [
        "bermudan",
        str(quotes),
        "--reference",
        "2026-01-15",
        "--basis",
        "ACT_365F",
        "--expiry",
        *EXPIRIES,
        "--swap-maturity",
        "2031-01-15",
        "--mean-reversion",
        "0.5",
        "--volatility",
        "0.008",
        "--steps-per-year",
        "12",
    ]


SECOND = ["--slow-mean-reversion", "0.05", "--slow-volatility", "0.01"]


def run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    assert main(["--json", *arguments]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)
    return payload


def test_a_second_factor_reports_the_two_factor_tree(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    payload = run([*base, *SECOND, "--correlation", "-0.7"], capsys)
    lattice = payload["lattice"]
    assert isinstance(lattice, dict)
    assert abs(lattice["curve_error"]) < 1e-14
    # 3.5% of a step's mass at this coarse mesh and rho = -0.7; it falls with
    # the step, to 0.4% at 24 a year.
    assert 0.0 < lattice["shortfall_mass"] < 0.05
    assert lattice["slow_width"] > lattice["width"] > 0
    assert payload["model"] == {
        "mean_reversion": 0.5,
        "volatility": 0.008,
        "slow_mean_reversion": 0.05,
        "slow_volatility": 0.01,
        "correlation": -0.7,
    }
    dates = payload["dates"]
    assert isinstance(dates, list)
    assert [one["expiry"] for one in dates] == list(EXPIRIES)
    assert all("boundary" not in one for one in dates)
    assert payload["best_european"] == max(one["european"] for one in dates)
    assert payload["price"] > payload["best_european"]  # type: ignore[operator]


def test_the_command_reports_what_the_library_prices(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    payload = run([*base, *SECOND, "--correlation", "0.4", "--strike", "0.035"], capsys)
    reference = date(2026, 1, 15)
    curve = bootstrap(
        reference,
        parse_quotes(QUOTES, reference),
        basis=Basis.ACT_365F,
        interpolation=Interpolation.LOG_LINEAR_DISCOUNT,
    ).curve
    option = BermudanSwaption(
        expiries=tuple(date.fromisoformat(one) for one in EXPIRIES),
        maturity=date(2031, 1, 15),
        strike=0.035,
    )
    value = g2_bermudan_swaption(
        curve,
        G2(a=0.5, sigma=0.008, b=0.05, eta=0.01, rho=0.4),
        option,
        reference,
        steps_per_year=12,
    )
    assert payload["price"] == pytest.approx(value.price, rel=1e-15, abs=0.0)
    assert payload["switch_value"] == pytest.approx(value.switch_value, rel=1e-12, abs=0.0)


def test_a_second_factor_without_volatility_is_the_one_factor_command(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    # A slow surviving factor, so that the two-factor tree's cap on its axis lies
    # beyond the mass the tree carries; a fast one at this mesh is the case
    # tests/test_g2tree.py measures separately.
    slow = [*base]
    slow[slow.index("--mean-reversion") + 1] = "0.05"
    one = run(slow, capsys)
    arguments = [*slow, "--slow-mean-reversion", "0.3", "--slow-volatility", "0"]
    two = run(arguments, capsys)
    assert two["price"] == pytest.approx(one["price"], rel=1e-13, abs=0.0)
    assert two["best_european"] == pytest.approx(one["best_european"], rel=1e-12, abs=0.0)


def test_the_default_mesh_follows_the_tree(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    without = base[: base.index("--steps-per-year")]
    one = run(without, capsys)
    two = run([*without, *SECOND], capsys)
    one_lattice, two_lattice = one["lattice"], two["lattice"]
    assert isinstance(one_lattice, dict) and isinstance(two_lattice, dict)
    # Steps to the last exercise date and one past it, at 48 and 24 a year.
    assert one_lattice["steps"] == 2 * two_lattice["steps"] - 1


def test_the_text_rendering_has_no_boundary_column(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*base, *SECOND]) == 0
    out = capsys.readouterr().out
    assert "shortfall_mass" in out
    assert "boundary=" not in out


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--slow-mean-reversion", "0.05"], "come together"),
        (["--slow-volatility", "0.01"], "come together"),
        (["--correlation", "0.3"], "--correlation is between two factors"),
        ([*SECOND, "--quadrature"], "--quadrature prices the Hull-White Europeans"),
        ([*SECOND, "--correlation", "1.0"], "rho must lie strictly inside"),
        (["--slow-mean-reversion", "0", "--slow-volatility", "0.01"], "mean reversion b"),
    ],
    ids=["speed-only", "volatility-only", "rho-alone", "quadrature", "rho-one", "b-zero"],
)
def test_a_half_given_second_factor_is_an_error_naming_the_fix(
    base: list[str], extra: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*base, *extra]) == 2
    assert message in capsys.readouterr().err


def test_the_readme_command_runs_as_written(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two-factor example on the front page, run from the repository root."""
    root = Path(__file__).resolve().parent.parent
    text = (root / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```bash\n(.*?)```", text, re.DOTALL)
    found = [
        block
        for block in blocks
        if block.startswith("tenor bermudan") and "--slow-mean-reversion" in block
    ]
    assert len(found) == 1, "the README should show the two-factor command once"
    words = shlex.split(found[0].replace("\\\n", " "))
    assert words[0] == "tenor"
    monkeypatch.chdir(root)
    payload = run(words[1:], capsys)
    lattice = payload["lattice"]
    assert isinstance(lattice, dict)
    assert "correlation_shortfall" in lattice
    assert payload["model"]["correlation"] == -0.7  # type: ignore[index]
