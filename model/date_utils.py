"""Calendar parsing, encoding, and constraint-aware projection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
import re
from typing import Iterable

import numpy as np

DAY_TOKENS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
MONTH_TOKENS = (
    "JAN",
    "FEB",
    "MAR",
    "APR",
    "MAY",
    "JUN",
    "JUL",
    "AUG",
    "SEP",
    "OCT",
    "NOV",
    "DEC",
)
DAY_TO_INDEX = {token: idx for idx, token in enumerate(DAY_TOKENS)}
MONTH_TO_INDEX = {token: idx + 1 for idx, token in enumerate(MONTH_TOKENS)}
INDEX_TO_MONTH = {value: key for key, value in MONTH_TO_INDEX.items()}
LINE_PATTERN = re.compile(
    r"^\[(?P<day>[A-Z]{3})\]\s+\[(?P<month>[A-Z]{3})\]\s+\[(?P<leap>True|False)\]\s+\[(?P<decade>\d{3})\](?:\s+(?P<date>\d{1,2}-\d{1,2}-\d{4}))?$"
)


@dataclass(frozen=True, slots=True)
class Condition:
    """Condition tuple from the assignment prompt."""

    day_token: str
    month_token: str
    leap_year: bool
    decade: int

    @property
    def decade_start(self) -> int:
        return self.decade * 10

    @property
    def decade_end(self) -> int:
        return self.decade_start + 9

    @property
    def key(self) -> tuple[str, str, bool, int]:
        return (self.day_token, self.month_token, self.leap_year, self.decade)


@dataclass(frozen=True, slots=True)
class Example:
    """Single parsed training sample."""

    condition: Condition
    target_date: date


def is_leap_year(year: int) -> bool:
    """Return whether a year is a Gregorian leap year."""

    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def weekday_token(value: date) -> str:
    """Map a date to the assignment's three-letter weekday token."""

    return DAY_TOKENS[value.weekday()]


def format_date(value: date) -> str:
    """Render a date exactly like the dataset examples."""

    return f"{value.day}-{value.month}-{value.year}"


def parse_date(value: str) -> date:
    """Parse a `d-m-yyyy` dataset date string."""

    day_str, month_str, year_str = value.strip().split("-")
    return date(int(year_str), int(month_str), int(day_str))


def parse_line(line: str, expect_target: bool = True) -> Example | Condition:
    """Parse a dataset line or an input-only condition line."""

    match = LINE_PATTERN.match(line.strip())
    if match is None:
        raise ValueError(f"Invalid line format: {line!r}")
    condition = Condition(
        day_token=match.group("day"),
        month_token=match.group("month"),
        leap_year=match.group("leap") == "True",
        decade=int(match.group("decade")),
    )
    date_group = match.group("date")
    if expect_target:
        if date_group is None:
            raise ValueError(f"Missing target date in line: {line!r}")
        return Example(condition=condition, target_date=parse_date(date_group))
    return condition


def render_prediction_line(condition: Condition, predicted_date: date) -> str:
    """Render output lines in the assignment-required format."""

    leap_token = "True" if condition.leap_year else "False"
    return (
        f"[{condition.day_token}] [{condition.month_token}] "
        f"[{leap_token}] [{condition.decade:03d}] {format_date(predicted_date)}"
    )


def condition_to_vector(condition: Condition) -> np.ndarray:
    """Encode the four conditions into a single dense one-hot vector."""

    vector = np.zeros(62, dtype=np.float32)
    vector[DAY_TO_INDEX[condition.day_token]] = 1.0
    vector[7 + (MONTH_TO_INDEX[condition.month_token] - 1)] = 1.0
    vector[19 + int(condition.leap_year)] = 1.0
    decade_index = condition.decade - 180
    if decade_index < 0 or decade_index > 40:
        raise ValueError(f"Decade {condition.decade} is outside the supported range.")
    vector[21 + decade_index] = 1.0
    return vector


def date_to_vector(value: date) -> np.ndarray:
    """Map a date to a normalized 3D continuous representation."""

    return np.asarray(
        [
            (value.day - 1) / 30.0,
            (value.month - 1) / 11.0,
            (value.year - 1800) / 400.0,
        ],
        dtype=np.float32,
    )


def vectors_to_array(values: Iterable[date]) -> np.ndarray:
    """Vectorize an iterable of dates."""

    return np.asarray([date_to_vector(item) for item in values], dtype=np.float32)


def condition_matches(condition: Condition, value: date) -> bool:
    """Return whether a date satisfies all assignment constraints."""

    return (
        weekday_token(value) == condition.day_token
        and value.month == MONTH_TO_INDEX[condition.month_token]
        and is_leap_year(value.year) == condition.leap_year
        and condition.decade_start <= value.year <= condition.decade_end
    )


@lru_cache(maxsize=1)
def build_date_universe() -> tuple[tuple[date, ...], np.ndarray]:
    """Enumerate all valid dates in the supported year range once."""

    values: list[date] = []
    current = date(1800, 1, 1)
    end = date(2200, 12, 31)
    while current <= end:
        values.append(current)
        current += timedelta(days=1)
    return tuple(values), vectors_to_array(values)


class DateUniverse:
    """Helper for condition filtering and nearest valid projection."""

    def __init__(self) -> None:
        self._dates, self._vectors = build_date_universe()
        self._condition_cache: dict[tuple[str, str, bool, int], np.ndarray] = {}

    @property
    def dates(self) -> tuple[date, ...]:
        return self._dates

    @property
    def vectors(self) -> np.ndarray:
        return self._vectors

    def candidate_indices(self, condition: Condition) -> np.ndarray:
        """Return all date indices satisfying a condition."""

        key = condition.key
        cached = self._condition_cache.get(key)
        if cached is not None:
            return cached

        matching = [
            idx for idx, value in enumerate(self._dates) if condition_matches(condition, value)
        ]
        if not matching:
            raise ValueError(f"No valid dates found for condition {condition}.")
        result = np.asarray(matching, dtype=np.int32)
        self._condition_cache[key] = result
        return result

    def nearest_valid_date(self, condition: Condition, prediction: np.ndarray) -> date:
        """Project a continuous prediction onto the closest valid date."""

        candidates = self.candidate_indices(condition)
        candidate_vectors = self._vectors[candidates]
        distances = np.sum(np.square(candidate_vectors - prediction[None, :]), axis=1)
        return self._dates[int(candidates[int(np.argmin(distances))])]

    def random_valid_date(self, condition: Condition, rng: np.random.Generator) -> date:
        """Sample a random valid date for a condition."""

        candidates = self.candidate_indices(condition)
        choice = int(rng.choice(candidates))
        return self._dates[choice]
