"""A calendar's span: the dates its holiday list is complete for.

The defect this guards against is quiet. A holiday list loaded for 2025 to 2027,
asked about Christmas 2028, would report a business day, and a schedule rolled
on it would pay on a closed day with nothing anywhere saying so. A span turns
that into a refusal at the first date outside it.
"""

from __future__ import annotations

from datetime import date

import pytest

from tenor.calendar import WEEKENDS_ONLY, Calendar, Rolling, calendar_from
from tenor.schedule import Frequency, generate

SPAN = (date(2025, 1, 1), date(2027, 12, 31))
CHRISTMASES = [date(2025, 12, 25), date(2026, 12, 25), date(2027, 12, 24)]
LOADED = calendar_from("loaded", CHRISTMASES, span=SPAN)


def test_inside_the_span_a_spanned_calendar_answers_as_before() -> None:
    unspanned = calendar_from("unspanned", CHRISTMASES)
    day = date(2025, 1, 1)
    while day <= date(2027, 12, 31):
        assert LOADED.is_business_day(day) == unspanned.is_business_day(day)
        day = date.fromordinal(day.toordinal() + 1)


def test_both_ends_of_the_span_are_inside_it() -> None:
    assert LOADED.is_business_day(date(2025, 1, 1))  # Wednesday
    assert LOADED.is_business_day(date(2027, 12, 31))  # Friday


@pytest.mark.parametrize("outside", [date(2024, 12, 31), date(2028, 1, 3), date(2028, 12, 25)])
def test_a_date_outside_the_span_is_refused(outside: date) -> None:
    with pytest.raises(ValueError, match="is not known") as raised:
        LOADED.is_business_day(outside)
    assert "2025-01-01 to 2027-12-31" in str(raised.value)
    assert outside.isoformat() in str(raised.value)


def test_without_a_span_the_same_question_is_answered() -> None:
    """The unspanned calendar claims nothing, so it answers, wrongly or not."""
    assert calendar_from("unspanned", CHRISTMASES).is_business_day(date(2028, 12, 25))


def test_rolling_off_the_end_of_the_span_is_refused_rather_than_guessed() -> None:
    """Friday 31 December 2027 is the last date covered; the next business day is not."""
    with pytest.raises(ValueError, match="is not known"):
        LOADED.adjust(date(2028, 1, 1), Rolling.FOLLOWING)
    with pytest.raises(ValueError, match="is not known"):
        LOADED.next_business_day(date(2027, 12, 31))
    assert LOADED.previous_business_day(date(2027, 12, 31)) == date(2027, 12, 30)


def test_a_schedule_reaching_past_the_span_is_refused() -> None:
    inside = generate(date(2025, 3, 15), date(2027, 9, 15), Frequency.SEMI_ANNUAL, calendar=LOADED)
    assert inside.periods
    with pytest.raises(ValueError, match="is not known"):
        generate(date(2025, 3, 15), date(2029, 3, 15), Frequency.SEMI_ANNUAL, calendar=LOADED)


def test_a_span_that_ends_before_it_starts_is_refused() -> None:
    with pytest.raises(ValueError, match="before it starts"):
        Calendar(name="reversed", span=(date(2027, 1, 1), date(2026, 1, 1)))


def test_a_one_day_span_is_allowed() -> None:
    single = Calendar(name="single", span=(date(2026, 3, 2), date(2026, 3, 2)))
    assert single.is_business_day(date(2026, 3, 2))


def test_a_holiday_outside_the_span_it_is_said_to_complete_is_refused() -> None:
    with pytest.raises(ValueError, match="outside the span"):
        calendar_from("stray", [date(2024, 12, 25), *CHRISTMASES], span=SPAN)


def test_a_joined_calendar_covers_only_the_overlap() -> None:
    later = calendar_from(
        "later", [date(2026, 5, 1), date(2028, 5, 1)], span=(date(2026, 1, 1), date(2028, 12, 31))
    )
    joint = LOADED.joined(later)
    assert joint.span == (date(2026, 1, 1), date(2027, 12, 31))
    assert joint.holidays == frozenset({date(2026, 12, 25), date(2027, 12, 24), date(2026, 5, 1)})
    assert later.joined(LOADED).span == joint.span
    with pytest.raises(ValueError, match="is not known"):
        joint.is_business_day(date(2025, 12, 25))


def test_joining_an_unspanned_calendar_keeps_the_other_span() -> None:
    assert LOADED.joined(WEEKENDS_ONLY).span == SPAN
    assert WEEKENDS_ONLY.joined(LOADED).span == SPAN
    assert WEEKENDS_ONLY.joined(WEEKENDS_ONLY).span is None


def test_two_calendars_with_no_common_date_have_no_joint_calendar() -> None:
    earlier = calendar_from("earlier", [], span=(date(2020, 1, 1), date(2024, 12, 31)))
    with pytest.raises(ValueError, match="no date both can answer for"):
        LOADED.joined(earlier)


def test_spans_that_touch_on_one_day_join_to_that_day() -> None:
    touching = calendar_from("touching", [], span=(date(2027, 12, 31), date(2030, 1, 1)))
    assert LOADED.joined(touching).span == (date(2027, 12, 31), date(2027, 12, 31))
