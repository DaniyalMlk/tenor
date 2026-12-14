"""Two bundled holiday calendars: TARGET and the Federal Reserve.

TARGET is the euro's settlement system, and its closing days are the business
day calendar of every euro swap, deposit and floating rate note. The Federal
Reserve's holidays are the days Fedwire is shut, which is the calendar US
dollar settlement and SOFR fixings run on. Between them they cover the two
currencies most of this package's examples are written in.

**Both are rules, not lists, and both are generated for a span of years.** Each
calendar is built for the years asked for and carries that span, so a date
past it is refused rather than called a business day (see
:class:`tenor.calendar.Calendar`). There is no default range: the years are the
caller's, because a range picked here would be wrong for somebody's trade and
silent about it.

**Neither includes one-off closures.** A national day of mourning or a closure
announced at short notice is not a rule, cannot be generated, and is the
caller's to join on through :func:`tenor.calendar.calendar_from`. What is here
is what the published rules produce, and nothing that would have to be kept up
to date by hand.

**The holidays held are the weekdays each system is closed.** A holiday that
falls on a weekend closes nothing, so it is not in the list. For the Federal
Reserve that is a rule and not a convenience: a holiday on a Sunday closes the
Monday after, while a holiday on a Saturday closes nothing at all, not even the
Friday before. That asymmetry is the Reserve Banks' own and differs from the
federal government's, which takes the Friday.
"""

from __future__ import annotations

from datetime import date, timedelta

from .calendar import Calendar

#: TARGET opened for settlement in January 1999.
TARGET_FIRST_YEAR = 1999

#: The first year Martin Luther King Jr. Day was observed. The other Federal
#: Reserve holidays are older; the rules here are complete from this year on.
FEDERAL_RESERVE_FIRST_YEAR = 1986

#: Juneteenth was made a federal holiday on 17 June 2021, too late for the
#: Reserve Banks to close on the 18th; they first closed for it in 2022.
JUNETEENTH_FIRST_YEAR = 2022

_SATURDAY, _SUNDAY = 5, 6


def easter_sunday(year: int) -> date:
    """Easter Sunday in the Gregorian calendar.

    The anonymous Gregorian algorithm (Meeus, *Astronomical Algorithms*),
    exact for every Gregorian year. Good Friday and Easter Monday, two of the
    six TARGET closing days, are two days either side of it.
    """
    if year < 1583:
        raise ValueError(
            f"{year} is before the Gregorian calendar was in use, and the "
            "Gregorian computus does not give Easter for it"
        )
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month, day = divmod(h + el - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _years(name: str, first: int, last: int, earliest: int) -> range:
    if first < earliest:
        raise ValueError(
            f"{name}: the rules here are complete from {earliest}, so a calendar "
            f"starting in {first} would answer for years it does not know"
        )
    if last < first:
        raise ValueError(f"{name}: the last year {last} is before the first {first}")
    if last > 9998:
        raise ValueError(f"{name}: {last} is past the last year a date can roll into")
    return range(first, last + 1)


def _weekdays(days: list[date]) -> frozenset[date]:
    return frozenset(day for day in days if day.weekday() < _SATURDAY)


def target_holidays(year: int) -> frozenset[date]:
    """The weekdays TARGET is closed in ``year``.

    From 2002 the six days fixed by the ECB: New Year's Day, Good Friday,
    Easter Monday, 1 May, Christmas Day and 26 December. In 1999 the system
    closed only for New Year's Day and Christmas Day, plus 31 December for the
    change of millennium; the six-day rule began in 2000, and 31 December 2001
    was closed once more for the euro cash changeover.
    """
    _years("TARGET", year, year, TARGET_FIRST_YEAR)
    days = [date(year, 1, 1), date(year, 12, 25)]
    if year >= 2000:
        easter = easter_sunday(year)
        days += [
            easter - timedelta(days=2),
            easter + timedelta(days=1),
            date(year, 5, 1),
            date(year, 12, 26),
        ]
    if year in (1999, 2001):
        days.append(date(year, 12, 31))
    return _weekdays(days)


def target(first: int, last: int) -> Calendar:
    """The TARGET calendar for the years ``first`` to ``last``, inclusive."""
    years = _years("TARGET", first, last, TARGET_FIRST_YEAR)
    return Calendar(
        name="TARGET",
        holidays=frozenset().union(*(target_holidays(year) for year in years)),
        span=(date(first, 1, 1), date(last, 12, 31)),
    )


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    following = date(year + month // 12, month % 12 + 1, 1)
    last = following - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: date) -> date:
    """A Sunday holiday closes the Monday; a Saturday one is left on Saturday."""
    return day + timedelta(days=1) if day.weekday() == _SUNDAY else day


def federal_reserve_holidays(year: int) -> frozenset[date]:
    """The weekdays the Federal Reserve is closed in ``year``.

    The eleven federal holidays: the seven on a fixed weekday of a month, and
    the four on a fixed date — New Year's Day, Juneteenth (from 2022),
    Independence Day, Veterans Day and Christmas Day — each moved to Monday
    when it falls on a Sunday and not observed at all when it falls on a
    Saturday.
    """
    _years("Federal Reserve", year, year, FEDERAL_RESERVE_FIRST_YEAR)
    monday, thursday = 0, 3
    fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 11, 11), date(year, 12, 25)]
    if year >= JUNETEENTH_FIRST_YEAR:
        fixed.append(date(year, 6, 19))
    days = [_observed(day) for day in fixed]
    days += [
        _nth_weekday(year, 1, monday, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, monday, 3),  # Washington's Birthday
        _last_weekday(year, 5, monday),  # Memorial Day
        _nth_weekday(year, 9, monday, 1),  # Labor Day
        _nth_weekday(year, 10, monday, 2),  # Columbus Day
        _nth_weekday(year, 11, thursday, 4),  # Thanksgiving Day
    ]
    return _weekdays(days)


def federal_reserve(first: int, last: int) -> Calendar:
    """The Federal Reserve calendar for the years ``first`` to ``last``, inclusive."""
    years = _years("Federal Reserve", first, last, FEDERAL_RESERVE_FIRST_YEAR)
    return Calendar(
        name="Federal Reserve",
        holidays=frozenset().union(*(federal_reserve_holidays(year) for year in years)),
        span=(date(first, 1, 1), date(last, 12, 31)),
    )


__all__ = [
    "FEDERAL_RESERVE_FIRST_YEAR",
    "JUNETEENTH_FIRST_YEAR",
    "TARGET_FIRST_YEAR",
    "easter_sunday",
    "federal_reserve",
    "federal_reserve_holidays",
    "target",
    "target_holidays",
]
