from datetime import datetime, timedelta

import pytest

from server import cache
from server import yfinance_imp as provider


def bar(day, hour, o, h, l, c):
    return dict(x=datetime.combine(day, datetime.min.time()).replace(hour=hour).isoformat(),
                o=o, h=h, l=l, c=c)


@pytest.mark.parametrize('interval', tuple(provider.HOURS_MAP))
def test_interval_api_persists_cache(interval, tmp_path, monkeypatch):
    start = datetime(2026, 11, 23, 9)
    end = start + timedelta(hours=7)
    point = bar(start.date(), 9, 10, 12, 9, 11)
    monkeypatch.setattr(cache, 'CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(provider, 'get_trading_hours_date_range', lambda *_: (start, end))
    monkeypatch.setattr(provider, 'fetch_chart_ohlc_data', lambda *_: ([point], 'PZU'))

    assert provider.get_stock_ohlc_data_api('pzu.wa', interval) == [point]
    assert (tmp_path / f'PZU.WA_{interval}.json').is_file()
    assert cache.load_cache('PZU.WA', interval)['data'] == [point]

    monkeypatch.setattr(provider, 'fetch_chart_ohlc_data', lambda *_: ([], 'PZU'))
    assert provider.get_stock_ohlc_data_api('PZU.WA', interval) == [point]


def test_panning_persists_older_candles_without_returning_newer_cache(tmp_path, monkeypatch):
    from flask import Flask
    from server.chart import chart_bp

    older = bar(datetime(2026, 1, 23).date(), 0, 10, 12, 9, 11)
    newer = bar(datetime(2026, 5, 5).date(), 0, 11, 13, 10, 12)
    monkeypatch.setattr(cache, 'CACHE_DIR', str(tmp_path))
    cache.save_cache('PZU.WA', 'PZU', '1d', {'last_updated': None, 'data': [newer]})
    monkeypatch.setattr(provider, 'fetch_chart_ohlc_data', lambda *_: ([older], 'PZU'))
    app = Flask(__name__)
    app.register_blueprint(chart_bp)

    for _ in range(2):
        response = app.test_client().get('/get_ohlc_range', query_string={
            'symbol': 'pzu.wa', 'interval': '1d',
            'start': '2026-01-22T22:00:00.000Z', 'end': '2026-05-04T22:00:00.000Z',
        })
        assert response.status_code == 200
        assert response.get_json() == {'ohlc': [older]}
        assert cache.load_cache('PZU.WA', '1d')['data'] == [older, newer]


def test_chart_fills_daily_and_weekly_gaps(monkeypatch):
    today = datetime.now().date()
    monday = today - timedelta(days=today.weekday() + 14)
    friday = monday + timedelta(days=4)
    saturday = friday + timedelta(days=1)
    cached = bar(monday, 0, 10, 14, 9, 12)
    invalid = bar(monday, 0, 10, 14, 9, float('nan'))
    hourly = [bar(friday, 13, 17, 20, 16, 19), bar(friday, 9, 12, 18, 11, 17),
              bar(saturday, 9, 100, 100, 100, 100)]
    monkeypatch.setattr(provider, 'load_cache', lambda symbol, interval: {
        'data': [cached] if interval == '1d' else []})
    monkeypatch.setattr(provider, 'fetch_ohlc_data', lambda symbol, interval, start, end: (
        {'1wk': [], '1d': [invalid], '1h': hourly}[interval], 'PZU'))
    start = datetime.combine(monday, datetime.min.time())
    end = start + timedelta(days=7)

    daily, _ = provider.fetch_chart_ohlc_data('PZU.WA', '1d', start, end)
    weekly, _ = provider.fetch_chart_ohlc_data('PZU.WA', '1wk', start, end)

    assert daily == [cached, bar(friday, 0, 12, 20, 11, 19)]
    assert weekly == [bar(monday, 0, 10, 20, 9, 19)]


def test_old_gap_uses_cached_intraday_data(monkeypatch):
    start = datetime(2025, 1, 6)
    end = start + timedelta(days=1)
    cached = bar(start.date(), 9, 10, 14, 9, 12)

    def fetch(symbol, interval, start, end):
        assert interval == '1d'
        return [], 'PZU'

    monkeypatch.setattr(provider, 'fetch_ohlc_data', fetch)
    monkeypatch.setattr(provider, 'load_cache', lambda symbol, interval: {
        'data': [cached] if interval == '4h' else []})

    result, _ = provider.fetch_chart_ohlc_data('PZU.WA', '1d', start, end)
    assert result == [bar(start.date(), 0, 10, 14, 9, 12)]


def test_flat_candles_use_better_data_without_discarding_unconfirmed_bars(monkeypatch):
    start = datetime(2025, 1, 6)
    day = start.date()
    flat = [bar(day + timedelta(days=i), 0, 10, 10, 10, 10) for i in range(3)]
    cached = bar(day, 0, 10, 12, 9, 11)
    intraday = bar(day + timedelta(days=1), 9, 10, 13, 8, 12)
    monkeypatch.setattr(provider, 'load_cache', lambda symbol, interval: {
        'data': {'1d': [cached], '4h': [intraday]}.get(interval, [])})
    monkeypatch.setattr(provider, 'fetch_ohlc_data', lambda symbol, interval, start, end: (
        flat if interval == '1d' else flat[:1], 'PZU'))

    daily, _ = provider.fetch_chart_ohlc_data('PZU.WA', '1d', start, start + timedelta(days=7))
    weekly, _ = provider.fetch_chart_ohlc_data('PZU.WA', '1wk', start, start + timedelta(days=7))

    assert daily == [cached, bar(day + timedelta(days=1), 0, 10, 13, 8, 12), flat[2]]
    assert weekly == [bar(day, 0, 10, 13, 8, 10)]