"""Behavioral tests for the assignment's date utilities."""

from __future__ import annotations

from datetime import date

from model.date_utils import (
    Condition,
    DateUniverse,
    condition_matches,
    date_to_vector,
    format_date,
    is_leap_year,
    parse_line,
    render_prediction_line,
)


def test_parse_line_with_target() -> None:
    parsed = parse_line("[MON] [DEC] [False] [196] 3-12-1962", expect_target=True)
    assert parsed.condition.day_token == "MON"
    assert parsed.condition.month_token == "DEC"
    assert parsed.condition.leap_year is False
    assert parsed.condition.decade == 196
    assert parsed.target_date == date(1962, 12, 3)


def test_parse_line_without_target() -> None:
    condition = parse_line("[THU] [DEC] [True] [204]", expect_target=False)
    assert condition == Condition(day_token="THU", month_token="DEC", leap_year=True, decade=204)


def test_leap_year_logic() -> None:
    assert is_leap_year(2000) is True
    assert is_leap_year(1900) is False
    assert is_leap_year(2048) is True


def test_condition_matching() -> None:
    condition = Condition(day_token="MON", month_token="DEC", leap_year=False, decade=196)
    assert condition_matches(condition, date(1962, 12, 3)) is True
    assert condition_matches(condition, date(1962, 12, 4)) is False


def test_nearest_valid_date_projection() -> None:
    universe = DateUniverse()
    condition = Condition(day_token="THU", month_token="DEC", leap_year=True, decade=204)
    projected = universe.nearest_valid_date(condition, date_to_vector(date(2048, 12, 3)))
    assert projected == date(2048, 12, 3)


def test_output_rendering() -> None:
    condition = Condition(day_token="WED", month_token="JAN", leap_year=False, decade=181)
    rendered = render_prediction_line(condition, date(1810, 1, 10))
    assert rendered == "[WED] [JAN] [False] [181] 10-1-1810"
    assert format_date(date(1810, 1, 10)) == "10-1-1810"
