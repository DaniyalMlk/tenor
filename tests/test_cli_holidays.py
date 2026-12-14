"""``tenor holidays``: the bundled calendars from the command line.

Driven through ``main`` as a user would drive it, for both the text and the
JSON report, and with every way of getting it wrong that has a message to
check: a year before a calendar's rules, a date outside the years built, a
date that is not a date, the same calendar twice, and years in the wrong order.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tenor.cli import CALENDARS, main, parser
from tenor.holidays import federal_reserve_holidays, target_holidays


def run_json(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    assert main(["--json", "holidays", *arguments]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)
    return payload


def test_one_calendar_lists_its_closing_days(capsys: pytest.CaptureFixture[str]) -> None:
    payload = run_json(["target", "--first", "2026"], capsys)
    assert payload["calendar"] == "TARGET"
    assert payload["span"] == {"first": "2026-01-01", "last": "2026-12-31"}
    closed = payload["closed"]
    assert isinstance(closed, list)
    assert [row["date"] for row in closed] == sorted(d.isoformat() for d in target_holidays(2026))
    assert {row["closed_by"] for row in closed} == {"TARGET"}
    assert payload["closing_days"] == 5
    assert "adjusted" not in payload


def test_two_calendars_join_and_say_which_closes_each_day(
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = run_json(["target", "federal-reserve", "--first", "2026", "--last", "2027"], capsys)
    assert payload["calendar"] == "TARGET+Federal Reserve"
    closed = {row["date"]: row for row in payload["closed"]}  # type: ignore[attr-defined]
    expected = (
        target_holidays(2026)
        | target_holidays(2027)
        | federal_reserve_holidays(2026)
        | federal_reserve_holidays(2027)
    )
    assert set(closed) == {day.isoformat() for day in expected}
    assert payload["closing_days"] == len(expected)
    assert closed["2026-04-06"]["closed_by"] == "TARGET"
    assert closed["2026-11-26"]["closed_by"] == "Federal Reserve"
    assert closed["2026-12-25"]["closed_by"] == "TARGET, Federal Reserve"
    assert closed["2026-11-26"]["weekday"] == "Thursday"


def test_adjust_rolls_a_date_on_the_joined_calendar(capsys: pytest.CaptureFixture[str]) -> None:
    """Good Friday and Easter Monday 2026 both shut TARGET: Friday rolls to Tuesday."""
    payload = run_json(
        ["target", "federal-reserve", "--first", "2026", "--adjust", "2026-04-03"], capsys
    )
    assert payload["adjusted"] == {
        "date": "2026-04-03",
        "business_day": False,
        "rolling": "modified following",
        "rolled_to": "2026-04-07",
    }


def test_the_saturday_rule_shows_on_the_command_line(capsys: pytest.CaptureFixture[str]) -> None:
    """4 July 2026 is a Saturday, so Friday 3 July is open and preceding stops there."""
    payload = run_json(
        ["federal-reserve", "--first", "2026", "--adjust", "2026-07-04", "--rolling", "PRECEDING"],
        capsys,
    )
    assert payload["adjusted"] == {
        "date": "2026-07-04",
        "business_day": False,
        "rolling": "preceding",
        "rolled_to": "2026-07-03",
    }


def test_the_text_report_lists_one_line_per_closing_day(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["holidays", "federal-reserve", "--first", "2026"]) == 0
    out = capsys.readouterr().out
    assert "calendar: Federal Reserve" in out
    assert "  date=2026-06-19  weekday=Friday  closed_by=Federal Reserve" in out
    assert out.count("  date=") == 10
    assert "closing_days: 10" in out


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["target", "--first", "1990"], "complete from 1999"),
        (["federal-reserve", "--first", "1985"], "complete from 1986"),
        (["target", "--first", "2026", "--adjust", "2027-01-04"], "is not known"),
        (["target", "--first", "2026", "--adjust", "tomorrow"], "--adjust is 'tomorrow'"),
        (["target", "target", "--first", "2026"], "names a calendar twice"),
        (["target", "--first", "2027", "--last", "2026"], "is before the first"),
    ],
)
def test_a_bad_request_is_an_error_a_user_can_act_on(
    arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    status = main(["holidays", *arguments])
    captured = capsys.readouterr()
    assert status == 2
    assert message in captured.err
    assert "Traceback" not in captured.err


def test_a_roll_that_leaves_the_years_built_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Saturday 30 December 2028 rolls forward through Sunday into 2029.

    The last day built is open and answers; the roll past it does not.
    """
    base = ["holidays", "federal-reserve", "--first", "2028", "--rolling", "FOLLOWING"]
    assert main([*base, "--adjust", "2028-12-29"]) == 0
    assert "rolled_to: 2028-12-29" in capsys.readouterr().out
    assert main([*base, "--adjust", "2028-12-30"]) == 2
    assert "whether 2029-01-01 is a business day is not known" in capsys.readouterr().err


def test_an_unknown_calendar_is_a_usage_error_listing_the_ones_there_are() -> None:
    finished = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tenor.cli import main; raise SystemExit(main())",
            "holidays",
            "tokyo",
            "--first",
            "2026",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert finished.returncode == 2
    for name in CALENDARS:
        assert name in finished.stderr


def test_the_readme_example_is_what_the_command_prints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every line the README shows is printed, in the order shown.

    The page elides with ``...``; what it does show has to be the real output,
    and in sequence, so a reordered or renamed field fails here.
    """
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    command = "$ tenor holidays target federal-reserve --first 2026 --adjust 2026-04-03"
    start = readme.index(command)
    block = readme[start : readme.index("```", start)].splitlines()[1:]
    shown = [line for line in block if line.strip() != "..."]
    assert len(shown) >= 15, "the example block was not found whole"
    assert (
        main(["holidays", "target", "federal-reserve", "--first", "2026", "--adjust", "2026-04-03"])
        == 0
    )
    printed = capsys.readouterr().out.splitlines()
    position = 0
    for line in shown:
        assert line in printed[position:], f"not printed after line {position}: {line!r}"
        position = printed.index(line, position) + 1


def test_holidays_and_futures_are_the_only_commands_without_a_curve() -> None:
    """The README says so; the parser is asked rather than trusted.

    The test is a reference date, not a quotes file: ``fit`` reads bond prices
    rather than swap quotes, but it builds a curve and needs a reference date to
    hang it on. ``futures`` and ``holidays`` have no curve, read or built.
    """
    root = parser()
    (choices,) = (
        action.choices for action in root._actions if isinstance(action, argparse._SubParsersAction)
    )
    without = sorted(
        name
        for name, command in choices.items()
        if not any(action.dest == "reference" for action in command._actions)
    )
    assert without == ["futures", "holidays"]
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "It is one of two subcommands that take no curve, `holidays` being the other." in (
        readme
    )
