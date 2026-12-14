"""The TARGET and Federal Reserve calendars, against QuantLib and the rules.

The strongest check here is the first: both calendars are compared, closing day
by closing day, with QuantLib's independent implementations of the same two
calendars over two centuries. Those lists are committed under ``tests/data``
by ``scripts/quantlib_holidays.py``, so QuantLib is not needed to run this.

Beside it the rules are written out as cases a reader can check against a
diary: a year of each calendar in full, the Federal Reserve's Saturday rule,
which differs from the federal government's, the years Juneteenth and the
six-day TARGET rule began, and Easter, on dates fixed by the computus.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from tenor.calendar import Rolling
from tenor.holidays import (
    FEDERAL_RESERVE_FIRST_YEAR,
    JUNETEENTH_FIRST_YEAR,
    TARGET_FIRST_YEAR,
    easter_sunday,
    federal_reserve,
    federal_reserve_holidays,
    target,
    target_holidays,
)
from tenor.schedule import Frequency, generate

DATA = Path(__file__).resolve().parent / "data"
QUANTLIB_LAST_YEAR = 2198


def quantlib(name: str) -> frozenset[date]:
    return frozenset(date.fromisoformat(line) for line in (DATA / name).read_text().split())


# -- against QuantLib --------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "build", "first"),
    [
        ("quantlib_target.txt", target, TARGET_FIRST_YEAR),
        ("quantlib_federal_reserve.txt", federal_reserve, FEDERAL_RESERVE_FIRST_YEAR),
    ],
)
def test_every_closing_day_agrees_with_quantlib(name: str, build: object, first: int) -> None:
    reference = quantlib(name)
    assert callable(build)
    ours = build(first, QUANTLIB_LAST_YEAR).holidays
    assert len(reference) > 900, "the reference list is too short to be the whole range"
    assert min(reference).year == first
    assert max(reference).year == QUANTLIB_LAST_YEAR
    assert sorted(reference - ours)[:5] == [], "QuantLib closes on days tenor does not"
    assert sorted(ours - reference)[:5] == [], "tenor closes on days QuantLib does not"


def test_the_reference_lists_hold_only_weekdays() -> None:
    """Otherwise agreement could hide a weekend holiday on one side only."""
    for name in ("quantlib_target.txt", "quantlib_federal_reserve.txt"):
        assert all(day.weekday() < 5 for day in quantlib(name))


# -- a year written out ------------------------------------------------------


def test_target_in_2026() -> None:
    """26 December 2026 is a Saturday, so it closes nothing."""
    assert target_holidays(2026) == {
        date(2026, 1, 1),
        date(2026, 4, 3),  # Good Friday
        date(2026, 4, 6),  # Easter Monday
        date(2026, 5, 1),
        date(2026, 12, 25),
    }


def test_federal_reserve_in_2026() -> None:
    """Independence Day 2026 is a Saturday: Fedwire is open on Friday 3 July."""
    assert federal_reserve_holidays(2026) == {
        date(2026, 1, 1),
        date(2026, 1, 19),  # Martin Luther King Jr. Day
        date(2026, 2, 16),  # Washington's Birthday
        date(2026, 5, 25),  # Memorial Day
        date(2026, 6, 19),  # Juneteenth
        date(2026, 9, 7),  # Labor Day
        date(2026, 10, 12),  # Columbus Day
        date(2026, 11, 11),  # Veterans Day
        date(2026, 11, 26),  # Thanksgiving Day
        date(2026, 12, 25),
    }
    assert federal_reserve(2026, 2026).is_business_day(date(2026, 7, 3))


# -- the Federal Reserve's rules ---------------------------------------------


def test_a_saturday_holiday_closes_nothing() -> None:
    """New Year's Day 2022 was a Saturday; 31 December 2021 was a business day."""
    calendar = federal_reserve(2021, 2022)
    assert calendar.is_business_day(date(2021, 12, 31))
    assert calendar.is_business_day(date(2021, 12, 24))  # Christmas 2021 was a Saturday


@pytest.mark.parametrize(
    ("holiday", "closed"),
    [
        (date(2022, 6, 19), date(2022, 6, 20)),  # Juneteenth
        (date(2022, 12, 25), date(2022, 12, 26)),  # Christmas Day
        (date(2023, 1, 1), date(2023, 1, 2)),  # New Year's Day
        (date(2021, 7, 4), date(2021, 7, 5)),  # Independence Day
        (date(2018, 11, 11), date(2018, 11, 12)),  # Veterans Day
    ],
)
def test_a_sunday_holiday_closes_the_monday(holiday: date, closed: date) -> None:
    assert holiday.weekday() == 6
    assert closed in federal_reserve_holidays(closed.year)


def test_juneteenth_is_observed_from_2022_and_not_before() -> None:
    assert date(2021, 6, 18) not in federal_reserve_holidays(2021)
    assert date(2021, 6, 21) not in federal_reserve_holidays(2021)
    assert date(2022, 6, 20) in federal_reserve_holidays(JUNETEENTH_FIRST_YEAR)
    assert date(2027, 6, 18) not in federal_reserve_holidays(2027)  # a Saturday


def test_each_saturday_holiday_takes_exactly_one_closure_away() -> None:
    """Ten rules, eleven from 2022, less one for each fixed date on a Saturday.

    The weekday rules always land on a weekday and a Sunday moves to Monday, so
    a Saturday is the only way a year loses a closure, and it loses exactly one.
    """
    for year in range(FEDERAL_RESERVE_FIRST_YEAR, 2200):
        fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 11, 11), date(year, 12, 25)]
        if year >= JUNETEENTH_FIRST_YEAR:
            fixed.append(date(year, 6, 19))
        saturdays = sum(day.weekday() == 5 for day in fixed)
        rules = 11 if year >= JUNETEENTH_FIRST_YEAR else 10
        assert len(federal_reserve_holidays(year)) == rules - saturdays, year


def test_the_monday_holidays_are_mondays_and_thanksgiving_is_a_thursday() -> None:
    for year in range(FEDERAL_RESERVE_FIRST_YEAR, 2200):
        for day in federal_reserve_holidays(year):
            fixed = (day.month, day.day) in {(1, 1), (6, 19), (7, 4), (11, 11), (12, 25)}
            moved = day.weekday() == 0 and (day.month, day.day - 1) in {
                (1, 1),
                (6, 19),
                (7, 4),
                (11, 11),
                (12, 25),
            }
            if fixed or moved:
                continue
            if day.month == 11:
                assert day.weekday() == 3 and 22 <= day.day <= 28, day
            else:
                assert day.weekday() == 0, day


def test_memorial_day_is_the_last_monday_of_may() -> None:
    for year in range(FEDERAL_RESERVE_FIRST_YEAR, 2200):
        (memorial,) = (day for day in federal_reserve_holidays(year) if day.month == 5)
        assert memorial.weekday() == 0
        assert (memorial + timedelta(days=7)).month == 6


# -- TARGET's rules ----------------------------------------------------------


def test_target_in_1999_closed_for_new_year_christmas_and_the_millennium() -> None:
    """Christmas Day 1999 was a Saturday, so two weekdays closed, not three."""
    assert target_holidays(1999) == {date(1999, 1, 1), date(1999, 12, 31)}
    assert target(1999, 1999).is_business_day(date(1999, 4, 2))  # Good Friday


def test_the_euro_changeover_closed_31_december_2001_only() -> None:
    assert date(2001, 12, 31) in target_holidays(2001)
    assert date(2002, 12, 31) not in target_holidays(2002)
    assert date(2003, 12, 31) not in target_holidays(2003)


def test_good_friday_and_easter_monday_bracket_easter() -> None:
    for year in range(2000, 2200):
        easter = easter_sunday(year)
        holidays = target_holidays(year)
        assert easter - timedelta(days=2) in holidays
        assert easter + timedelta(days=1) in holidays


# -- Easter ------------------------------------------------------------------


@pytest.mark.parametrize(
    "easter",
    [
        date(1818, 3, 22),  # the earliest possible date
        date(1943, 4, 25),  # the latest possible date
        date(2000, 4, 23),
        date(2008, 3, 23),
        date(2011, 4, 24),
        date(2019, 4, 21),
        date(2024, 3, 31),
        date(2025, 4, 20),
        date(2026, 4, 5),
        date(2038, 4, 25),
        date(2285, 3, 22),
    ],
)
def test_easter_on_known_dates(easter: date) -> None:
    assert easter_sunday(easter.year) == easter


def test_easter_is_a_sunday_between_22_march_and_25_april() -> None:
    for year in range(1583, 4100):
        easter = easter_sunday(year)
        assert easter.weekday() == 6, year
        assert date(year, 3, 22) <= easter <= date(year, 4, 25), year


def knuth_easter(year: int) -> date:
    """Easter by the epact, as Knuth gives it in TAOCP volume 1, section 1.3.2.

    A different construction from the one in :func:`easter_sunday` — it finds
    the paschal full moon through the epact and its two exceptions instead of
    through Meeus's residues — so agreement over every year is two methods
    agreeing, not one method agreeing with itself.
    """
    golden = year % 19 + 1
    century = year // 100 + 1
    skipped = 3 * century // 4 - 12
    moon = (8 * century + 5) // 25 - 5
    sunday = 5 * year // 4 - skipped - 10
    epact = (11 * golden + 20 + moon - skipped) % 30
    if (epact == 25 and golden > 11) or epact == 24:
        epact += 1
    full_moon = 44 - epact
    if full_moon < 21:
        full_moon += 30
    day = full_moon + 7 - (sunday + full_moon) % 7
    return date(year, 4, day - 31) if day > 31 else date(year, 3, day)


def test_easter_agrees_with_the_epact_method_in_every_year() -> None:
    """Including the centuries no QuantLib list and no known date reaches."""
    for year in range(1583, 4100):
        assert easter_sunday(year) == knuth_easter(year), year


def test_easter_before_the_gregorian_calendar_is_refused() -> None:
    with pytest.raises(ValueError, match="Gregorian"):
        easter_sunday(1582)


# -- spans and refusals ------------------------------------------------------


def test_a_calendar_covers_exactly_the_years_asked_for() -> None:
    calendar = target(2025, 2027)
    assert calendar.span == (date(2025, 1, 1), date(2027, 12, 31))
    assert calendar.holidays == target_holidays(2025) | target_holidays(2026) | target_holidays(
        2027
    )
    with pytest.raises(ValueError, match="is not known"):
        calendar.is_business_day(date(2028, 5, 1))
    with pytest.raises(ValueError, match="is not known"):
        calendar.is_business_day(date(2024, 12, 25))


@pytest.mark.parametrize(
    ("build", "too_early"),
    [(target, TARGET_FIRST_YEAR - 1), (federal_reserve, FEDERAL_RESERVE_FIRST_YEAR - 1)],
)
def test_a_year_before_the_rules_are_complete_is_refused(build: object, too_early: int) -> None:
    assert callable(build)
    with pytest.raises(ValueError, match="complete from"):
        build(too_early, 2026)


@pytest.mark.parametrize("build", [target, federal_reserve])
def test_years_in_the_wrong_order_are_refused(build: object) -> None:
    assert callable(build)
    with pytest.raises(ValueError, match="is before the first"):
        build(2027, 2026)


def test_the_last_year_must_leave_room_to_roll() -> None:
    with pytest.raises(ValueError, match="last year a date can roll into"):
        target(2026, 9999)


@pytest.mark.parametrize("holidays", [target_holidays, federal_reserve_holidays])
def test_the_one_year_functions_refuse_the_same_early_years(holidays: object) -> None:
    assert callable(holidays)
    with pytest.raises(ValueError, match="complete from"):
        holidays(1985)


# -- in use ------------------------------------------------------------------


def test_a_euro_dollar_calendar_is_closed_when_either_centre_is() -> None:
    joint = target(2026, 2026).joined(federal_reserve(2026, 2026))
    assert joint.holidays == target_holidays(2026) | federal_reserve_holidays(2026)
    assert joint.span == (date(2026, 1, 1), date(2026, 12, 31))
    assert not joint.is_business_day(date(2026, 4, 6))  # Easter Monday, TARGET only
    assert not joint.is_business_day(date(2026, 11, 26))  # Thanksgiving, Fed only
    # Spot two business days after the Wednesday before Thanksgiving.
    assert joint.add_business_days(date(2026, 11, 25), 2) == date(2026, 11, 30)


def test_a_schedule_rolls_off_a_target_holiday() -> None:
    """A quarterly date on Good Friday 2026 rolls to the Tuesday after Easter."""
    schedule = generate(
        date(2025, 4, 3),
        date(2027, 4, 3),
        Frequency.QUARTERLY,
        calendar=target(2025, 2027),
        rolling=Rolling.MODIFIED_FOLLOWING,
    )
    assert date(2026, 4, 7) in schedule.payment_dates
    assert date(2026, 4, 3) not in schedule.payment_dates


def test_the_readme_states_the_reference_sizes_it_was_checked_against() -> None:
    """A count in prose that nothing recomputes drifts the first time the lists move."""
    readme = (DATA.parents[1] / "README.md").read_text(encoding="utf-8")
    target_days = len(quantlib("quantlib_target.txt"))
    fed_days = len(quantlib("quantlib_federal_reserve.txt"))
    assert (target_days, fed_days) == (969, 2161)
    assert f"{target_days} and {fed_days:,} days over two centuries" in readme
