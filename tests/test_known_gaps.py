"""The README's known-gaps list defends itself.

A list of shortcomings is the first thing in a document to go stale, because
closing a gap is satisfying and deleting the line that described it is not. So
each line carries a predicate, and the predicate holds only while the gap is
real: implement the feature and its line fails, forcing the line out.

Two rules about what belongs on the list:

**Absences, not refusals.** Nearly everything this package declines to do it
declines on purpose -- a survival curve will not be read before today, a
zero-reversion Hull-White is refused rather than approximated as Ho-Lee, an
uneven Bermudan grid is refused rather than interpolated -- and those are
documented as behaviour where they belong. A list of deliberate refusals
relabelled as gaps would read as candour and be worth less than no list.

**Call something.** A predicate that searches for a name cannot see the feature
arriving under a different one. Each predicate below calls an entry point and
observes what happens, scans for instances rather than names, or pins an exact
declared surface, so that an addition under any name breaks it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"

#: The heading the list lives under, and the heading that ends it.
SECTION = "## Known gaps"
NEXT_SECTION = "## Development"

# --- one predicate per line of the list ----------------------------------- #

#: Empty since the last line came out. The Bermudan line's predicate called
#: ``bermudan_swaption`` with a ``G2`` and expected a refusal, and it still held
#: when the two-factor pricer arrived, because that pricer is a new function
#: rather than a new behaviour of the old one: the refusal stayed and now names
#: the function that prices the case. A predicate that calls one entry point
#: cannot see the gap closing through another, so the line was taken out by
#: hand, and that is the lesson kept here rather than the predicate.
GAPS: tuple[tuple[str, Callable[[], None]], ...] = ()


def gaps_section() -> str:
    """The text from the list's heading up to the heading that follows it."""
    text = README.read_text(encoding="utf-8")
    start = text.index(SECTION)
    end = text.index(NEXT_SECTION, start + len(SECTION))
    return text[start:end]


def rendered_bullets() -> list[str]:
    """The bold lead of each bullet under the heading, in page order."""
    return re.findall(r"^- \*\*(.+?)\*\*", gaps_section(), re.MULTILINE)


@pytest.mark.parametrize("line, predicate", GAPS, ids=[line for line, _ in GAPS])
def test_the_gap_is_still_real(line: str, predicate: Callable[[], None]) -> None:
    predicate()


@pytest.mark.parametrize("line", [line for line, _ in GAPS])
def test_the_line_is_still_on_the_page(line: str) -> None:
    assert line in rendered_bullets(), f"not a bullet under {SECTION!r}: {line!r}"


def test_the_page_lists_nothing_that_has_no_predicate() -> None:
    """Same lines, same order: a bullet added to the page needs a predicate too."""
    assert rendered_bullets() == [line for line, _ in GAPS]


def test_every_predicate_is_distinct() -> None:
    predicates = [predicate for _, predicate in GAPS]
    assert len({p.__name__ for p in predicates}) == len(predicates)


def test_a_bold_lead_does_not_wrap() -> None:
    """A lead broken across two lines is invisible to the bullet reader.

    The reader matches within a line, so a wrapped lead is simply not seen and
    the page appears to list one gap fewer. Every bullet in the section must
    therefore close its bold on the line it opened it.
    """
    for line in gaps_section().splitlines():
        if line.startswith("- **"):
            assert line.count("**") >= 2, f"the bold lead wraps: {line!r}"


def test_the_section_ends_at_the_heading_that_follows_it() -> None:
    """The list is bounded by the next ``## `` heading, whatever it is called."""
    headings = re.findall(r"^## .+$", README.read_text(encoding="utf-8"), re.MULTILINE)
    assert SECTION in headings
    following = headings[headings.index(SECTION) + 1]
    assert following == NEXT_SECTION, (
        f"the list is bounded by {NEXT_SECTION!r} and is followed by {following!r}"
    )
