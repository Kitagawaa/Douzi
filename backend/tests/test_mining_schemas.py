from datetime import UTC, datetime
from importlib import import_module

import pytest
from pydantic import ValidationError


def query(**kwargs):
    return import_module("app.schemas.mining").HistoryQuery(**kwargs)


def test_optional_history_dates_and_inclusive_local_end_date():
    assert query().time_bounds() == (None, None)
    assert query().limit is None
    assert query(start_date="2026-10-24").time_bounds() == (datetime(2026, 10, 23, 16, tzinfo=UTC), None)
    assert query(end_date="2026-10-24").time_bounds() == (None, datetime(2026, 10, 24, 16, tzinfo=UTC))
    assert query(start_date="2026-10-24", end_date="2026-10-24", limit=10_000).limit == 10_000


@pytest.mark.parametrize("values", [
    {"limit": 0}, {"limit": 10_001},
    {"start_date": "2026-10-25", "end_date": "2026-10-24"},
    {"end_date": "9999-12-31"},
])
def test_history_query_rejects_unusable_range_and_limit(values):
    with pytest.raises(ValidationError):
        query(**values)
