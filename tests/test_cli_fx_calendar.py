"""``tenor fx --calendar``: spot and the basis swap on a real settlement calendar.

The curves here start on Thursday 2 April 2026, the day before Good Friday,
because that is where the calendar earns its keep. TARGET is shut on Good
Friday and Easter Monday and the Federal Reserve on neither, so EUR/USD spot,
two business days counted on both, is Wednesday 8 April; on the Federal
Reserve's calendar alone it is Monday 6 April; and two weekdays would give
Monday 6 April as well, the date TARGET does not settle on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tenor.cli import main

DOMESTIC = """
deposit  2026-10-02  0.0300  ACT_360
swap     2028-04-03  0.0320  SEMI_ANNUAL  THIRTY_360_BOND
swap     2036-04-02  0.0350  SEMI_ANNUAL  THIRTY_360_BOND
"""

FOREIGN = """
deposit  2026-10-02  0.0200  ACT_360
swap     2028-04-03  0.0220  SEMI_ANNUAL  THIRTY_360_BOND
swap     2036-04-02  0.0250  SEMI_ANNUAL  THIRTY_360_BOND
"""


@pytest.fixture
def base(tmp_path: Path) -> list[str]:
    domestic = tmp_path / "domestic.txt"
    domestic.write_text(DOMESTIC)
    foreign = tmp_path / "foreign.txt"
    foreign.write_text(FOREIGN)
    return [
        "fx",
        str(domestic),
        "--reference",
        "2026-04-02",
        "--basis",
        "ACT_365F",
        "--foreign-quotes",
        str(foreign),
        "--spot",
        "1.10",
    ]


def run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    assert main(["--json", *arguments]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)
    return payload


def test_spot_is_two_business_days_on_both_calendars(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    payload = run(
        [*base, "--tenor", "2026-10-08", "--calendar", "target", "federal-reserve"], capsys
    )
    assert payload["calendar"] == "TARGET+Federal Reserve"
    assert payload["spot_date"] == "2026-04-08"


def test_on_one_calendar_spot_is_where_that_calendar_puts_it(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    fed = run([*base, "--tenor", "2026-10-08", "--calendar", "federal-reserve"], capsys)
    assert fed["spot_date"] == "2026-04-06"
    target = run([*base, "--tenor", "2026-10-08", "--calendar", "target"], capsys)
    assert target["spot_date"] == "2026-04-08"


def test_without_a_calendar_nothing_changes(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Spot stays the reference date and the forwards are the explicit-spot ones."""
    implicit = run([*base, "--tenor", "2026-10-08", "2027-04-08"], capsys)
    explicit = run(
        [*base, "--tenor", "2026-10-08", "2027-04-08", "--spot-date", "2026-04-02"], capsys
    )
    assert implicit["calendar"] == "weekends"
    assert implicit["spot_date"] == "2026-04-02"
    assert implicit["forwards"] == explicit["forwards"]


def test_the_computed_spot_prices_as_the_same_spot_given_by_hand(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    calendar = ["--calendar", "target", "federal-reserve"]
    tenors = ["--tenor", "2026-10-08", "2027-04-08", "2027-11-26"]
    computed = run([*base, *tenors, *calendar], capsys)
    by_hand = run([*base, *tenors, *calendar, "--spot-date", "2026-04-08"], capsys)
    assert computed["forwards"] == by_hand["forwards"]


def test_the_wrong_spot_moves_every_forward(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Settling on the weekday TARGET is shut is not a small change to make silently."""
    tenors = ["--tenor", "2026-10-08", "2027-04-08"]
    right = run([*base, *tenors, "--calendar", "target"], capsys)
    wrong = run([*base, *tenors, "--spot-date", "2026-04-06"], capsys)
    for good, bad in zip(right["forwards"], wrong["forwards"], strict=True):  # type: ignore[call-overload]
        assert good["outright"] != bad["outright"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            ["--tenor", "2026-10-08", "--spot-date", "2026-04-06", "--calendar", "target"],
            "--spot-date 2026-04-06 is not a business day on TARGET; modified following "
            "would move it to 2026-04-07",
        ),
        (
            ["--tenor", "2026-12-25", "--calendar", "target", "federal-reserve"],
            "the forward date 2026-12-25 is not a business day on TARGET+Federal Reserve; "
            "modified following would move it to 2026-12-28",
        ),
        (
            ["--forward", "2026-11-26:1.105", "--calendar", "federal-reserve"],
            "the forward date 2026-11-26 is not a business day on Federal Reserve",
        ),
        (
            ["--tenor", "2026-10-08", "--calendar", "target", "target"],
            "names a calendar twice",
        ),
    ],
)
def test_a_closed_day_is_refused_with_the_day_it_would_roll_to(
    base: list[str], extra: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*base, *extra]) == 2
    error = capsys.readouterr().err
    assert message in error
    assert "Traceback" not in error


def test_the_same_spot_given_on_a_closed_day_is_accepted_without_a_calendar(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --calendar there is nothing to check a date against, as before."""
    payload = run([*base, "--tenor", "2026-10-08", "--spot-date", "2026-04-06"], capsys)
    assert payload["spot_date"] == "2026-04-06"


def test_the_basis_swap_rolls_on_the_calendar(
    base: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """A quarterly date on Thanksgiving 2026 rolls to the Friday on the Fed's calendar.

    Spot is pinned by hand so that the schedule's rolling is the only thing that
    differs. Moving one period end by a day lengthens one accrual and shortens
    the next, so the par spread moves at the sixth decimal of a basis point —
    small, but a schedule ignoring the calendar would leave it exactly equal.
    """
    forwards = ["--forward", "2026-10-08:1.1050", "2027-04-08:1.1100", "2027-11-26:1.1170"]
    pinned = [*base, *forwards, "--spot-date", "2026-04-06"]
    weekends = run(pinned, capsys)
    fed = run([*pinned, "--calendar", "federal-reserve"], capsys)
    gap = abs(float(fed["par_spread_bp"]) - float(weekends["par_spread_bp"]))  # type: ignore[arg-type]
    assert 0.0 < gap < 1e-3
