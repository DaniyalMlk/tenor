"""Write QuantLib's TARGET and Federal Reserve closing days as reference lists.

QuantLib is an independent implementation of both calendars, maintained for two
decades and used in production, so a disagreement between it and
``tenor.holidays`` is a question worth asking of one or the other. It is not a
dependency of this package or of its tests: the lists it produces are committed
under ``tests/data``, and ``tests/test_holidays.py`` reads them. Rerun this to
regenerate them::

    pip install QuantLib
    python scripts/quantlib_holidays.py

Each file holds one ISO date per line: every weekday the calendar is closed,
from the first year ``tenor.holidays`` supports to 2198. QuantLib's dates end
on 31 December 2199 and its holiday search looks one day past the end of the
range it is given, so 2198 is the last full year it will list.
"""

from __future__ import annotations

from pathlib import Path

import QuantLib as ql  # type: ignore[import-not-found]

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"

#: (file, QuantLib calendar, first year), the first year being tenor's.
CALENDARS = [
    ("quantlib_target.txt", ql.TARGET(), 1999),
    (
        "quantlib_federal_reserve.txt",
        ql.UnitedStates(ql.UnitedStates.FederalReserve),
        1986,
    ),
]
LAST_YEAR = 2198


def main() -> None:
    for name, calendar, first in CALENDARS:
        days = ql.Calendar.holidayList(
            calendar, ql.Date(1, 1, first), ql.Date(31, 12, LAST_YEAR), False
        )
        lines = [day.ISO() for day in days]
        (DATA / name).write_text("\n".join(lines) + "\n")
        print(f"{name}: {len(lines)} days, QuantLib {ql.__version__}")


if __name__ == "__main__":
    main()
