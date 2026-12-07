from datetime import datetime

import pytest

from server import wig20


@pytest.mark.parametrize("period,setting,now,previous,following", [
    ("1D", {}, "2026-12-06T12:30", "2026-12-06T12:30", "2026-12-07T12:30"),
    ("1W", {"WEEKDAY": "Friday"}, "2026-12-04T08:00", "2026-11-27T12:30", "2026-12-04T12:30"),
    ("1M", {"MONTH_DAY": "31"}, "2028-02-29T12:30", "2028-02-29T12:30", "2028-03-31T12:30"),
    ("1M", {"MONTH_DAY": "31"}, "2026-12-31T18:00", "2026-12-31T12:30", "2027-01-31T12:30"),
])
def test_schedule_occurrences(monkeypatch, period, setting, now, previous, following):
    monkeypatch.setenv("WIG20_REFRESH_PERIOD", period)
    monkeypatch.setenv("WIG20_REFRESH_TIME", "12:30")
    for key, value in setting.items():
        monkeypatch.setenv(f"WIG20_REFRESH_{key}", value)
    schedule = wig20.RefreshSchedule.from_env()
    now = datetime.fromisoformat(now).timestamp()
    assert schedule.occurrence(now, upcoming=False) == datetime.fromisoformat(previous).timestamp()
    assert schedule.occurrence(now, upcoming=True) == datetime.fromisoformat(following).timestamp()


@pytest.mark.parametrize("period,key,value", [
    ("2D", "PERIOD", "2D"), ("1D", "TIME", "24:00"),
    ("1W", "WEEKDAY", "funday"), ("1M", "MONTH_DAY", "32"),
])
def test_invalid_schedule(monkeypatch, period, key, value):
    monkeypatch.setenv("WIG20_REFRESH_PERIOD", period)
    monkeypatch.setenv("WIG20_REFRESH_TIME", "00:00")
    monkeypatch.setenv(f"WIG20_REFRESH_{key}", value)
    with pytest.raises(ValueError, match=f"WIG20_REFRESH_{key}"):
        wig20.RefreshSchedule.from_env()


def test_weekly_cache_staleness(monkeypatch):
    now = datetime(2026, 12, 6, 12).timestamp()  # Sunday
    monkeypatch.setattr(wig20.time, "time", lambda: now)
    schedule = wig20.RefreshSchedule(period="1W", weekday=4)
    cache = {"tickers": ["CDR.WA"], "updated_at": datetime(2026, 12, 4, 8).timestamp()}
    monkeypatch.setattr(wig20, "_load_cache", lambda: cache)
    assert not wig20._cache_is_stale(schedule)
    cache["updated_at"] = datetime(2026, 12, 3, 8).timestamp()
    assert wig20._cache_is_stale(schedule)