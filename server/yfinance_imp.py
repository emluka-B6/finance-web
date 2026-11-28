from datetime import datetime, timedelta, time
import logging
from math import isfinite
import yfinance as yf
from .cache import load_cache, save_cache

MAX_BARS = 50
OHLC_FIELDS = ("o", "h", "l", "c")
logger = logging.getLogger(__name__)

def fetch_with_backoff(symbol, interval, retries=5):
    for i in range(retries):
        try:
            return yf.download(symbol, interval=interval, period='5d')
        except yf.YFRateLimitError:
            wait = 2 ** i
            print(f"Rate limited, retrying in {wait} seconds...")
            time.sleep(wait)
    raise Exception("Exceeded maximum retries.")

def fetch_ohlc_data(symbol, interval, start_date, end_date):
    stock = yf.Ticker(symbol)

    shortname = stock.info.get("shortName", "<NoSymbolName>")
    hist = stock.history(start=start_date,
                         end=end_date, interval=interval)
    
    if hist.empty:
        print("[WARNING] No data returned for the specified date range!")

    return [
        {
            "x": d.strftime('%Y-%m-%dT%H:%M:%S'),
            "o": round(row['Open'], 2),
            "h": round(row['High'], 2),
            "l": round(row['Low'], 2),
            "c": round(row['Close'], 2),
        }
        for d, row in hist.iterrows()
    ], shortname

def merge_ohlc_data(existing_data, new_data, max_bars=MAX_BARS):
    merged = {point["x"]: point for point in existing_data}
    for point in new_data:
        merged[point["x"]] = point
    merged_sorted = sorted(merged.values(), key=lambda x: x["x"])
    return merged_sorted[-max_bars:]


def valid_ohlc(points):
    return [point for point in points if all(
        isinstance(point.get(key), (int, float)) and isfinite(point[key])
        for key in OHLC_FIELDS
    )]


def _candle_day(point):
    return datetime.fromisoformat(point["x"]).date()


def _is_flat_candle(point):
    return point["o"] == point["h"] == point["l"] == point["c"]


def _load_lower_interval_data(symbol, interval, start, end):
    lower = []
    try:
        if interval == "1wk":
            daily, _ = fetch_chart_ohlc_data(symbol, "1d", start, end)
            return daily

        lower = valid_ohlc(load_cache(symbol, "4h").get("data", []))
        # Bound the intraday fallback; older gaps can still use cached bars.
        recent_start = max(start, datetime.combine(
            datetime.now().date() - timedelta(days=59), time.min))
        if recent_start < end:
            hourly, _ = fetch_ohlc_data(symbol, "1h", recent_start, end)
            hourly = valid_ohlc(hourly)
            hourly_days = {_candle_day(point) for point in hourly}
            lower = [point for point in lower if _candle_day(point) not in hourly_days] + hourly
    except Exception:
        logger.warning("Could not fill %s %s chart gaps", symbol, interval, exc_info=True)
    return lower


def _aggregate_missing_candles(points, missing, bucket, first, stop):
    candles = {}
    for point in sorted(points, key=lambda point: point["x"]):
        day = _candle_day(point)
        key = bucket(day)
        if day.weekday() >= 5 or not first <= day < stop or key not in missing:
            continue
        if key not in candles:
            candles[key] = {**point, "x": datetime.combine(key, time.min).isoformat()}
        else:
            candle = candles[key]
            candle["h"] = max(candle["h"], point["h"])
            candle["l"] = min(candle["l"], point["l"])
            candle["c"] = point["c"]
    return candles


def fetch_chart_ohlc_data(symbol, interval, start, end):
    """Keep native candles and fill empty chart buckets from observed trades."""
    if interval in ("1d", "1wk"):
        start = start.replace(hour=0, minute=0, second=0, microsecond=0)
        if interval == "1wk":
            start -= timedelta(days=start.weekday())
    fetched, name = fetch_ohlc_data(symbol, interval, start, end)
    native = valid_ohlc(fetched)
    if interval not in ("1d", "1wk"):
        return native, name

    def bucket(day):
        return day - timedelta(days=day.weekday()) if interval == "1wk" else day

    first, stop = start.date(), end.date()
    if end.time() != time.min:
        stop += timedelta(days=1)
    cached = valid_ohlc(load_cache(symbol, interval).get("data", []))
    candles = {}
    for point in cached + native:
        day = _candle_day(point)
        if day.weekday() < 5 and first <= day < stop:
            key = bucket(day)
            if key not in candles or _is_flat_candle(candles[key]) or not _is_flat_candle(point):
                candles[key] = point

    missing = set()
    day = bucket(first)
    while day < stop:
        key = bucket(day)
        if day.weekday() < 5 and (key not in candles or _is_flat_candle(candles[key])):
            missing.add(key)
        day += timedelta(days=1)
    if not missing:
        return sorted(candles.values(), key=lambda point: point["x"]), name

    lower_start = datetime.combine(min(missing), time.min)
    lower_end = min(end.replace(tzinfo=None), datetime.combine(
        max(missing) + timedelta(days=7 if interval == "1wk" else 1), time.min))
    lower = _load_lower_interval_data(symbol, interval, lower_start, lower_end)
    reconstructed = _aggregate_missing_candles(lower, missing, bucket, lower_start.date(), stop)
    candles.update({key: point for key, point in reconstructed.items()
                    if key not in candles or not _is_flat_candle(point)})

    return sorted(candles.values(), key=lambda point: point["x"]), name


HOURS_MAP = {
    "30m": 0.5,
    "1h": 1,
    "4h": 4,
    "1d": 24,
    "1wk": 7*24
}

def get_trading_days_date_range(interval: str):
    if interval not in HOURS_MAP:
        raise ValueError("Invalid interval")

    total_hours = HOURS_MAP[interval] * MAX_BARS
    end_date = datetime.now()

    # Adjust end date if it's weekend
    while end_date.weekday() >= 5:
        end_date -= timedelta(days=1)

    start_date = end_date
    remaining_hours = total_hours
    while remaining_hours > 0:
        start_date -= timedelta(hours=1)
        if start_date.weekday() < 5:
            remaining_hours -= 1

    return start_date, end_date

from zoneinfo import ZoneInfo  # built into Python 3.9+

MARKET_TZ = ZoneInfo("America/New_York")
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

def is_trading_day(dt):
    """Return True if weekday (Mon–Fri)."""
    return dt.weekday() < 5

def is_trading_time(dt):
    """Return True if within 9:30–16:00 market hours."""
    return MARKET_OPEN <= dt.time() <= MARKET_CLOSE

def get_trading_hours_date_range(interval: str, end_date):
    if interval not in HOURS_MAP:
        raise ValueError("Invalid interval")

    step_hours = HOURS_MAP[interval]
    total_bars = MAX_BARS
    
    # Adjust end date to last trading time
    while not (is_trading_day(end_date) and is_trading_time(end_date)):
        end_date -= timedelta(minutes=30)  # move back in half-hour steps until valid

    bars = [end_date]

    # Walk backwards through time counting only trading intervals
    current = end_date
    while len(bars) < total_bars:
        current -= timedelta(hours=step_hours)

        # Only count if current time is within a trading session
        while not (is_trading_day(current) and is_trading_time(current)):
            current -= timedelta(minutes=30)
        bars.append(current)

    start_date = bars[-1]
    return start_date, end_date


def get_stock_ohlc_data(symbol, interval):
    symbol = symbol.upper()
    start_date, end_date = get_trading_hours_date_range(interval, datetime.now(MARKET_TZ))
    # Extend end date for daily/weekly
    if interval in ["1d", "1wk"]:
        end_date = (end_date + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    
    new_data, name = fetch_chart_ohlc_data(
        symbol, interval, start_date.replace(tzinfo=None), end_date.replace(tzinfo=None))
    return _persist_chart_ohlc(symbol, interval, end_date, new_data, name), name


def _persist_chart_ohlc(symbol, interval, end_date, new_data, name):
    cache = load_cache(symbol, interval)
    combined = merge_ohlc_data(valid_ohlc(cache["data"]), new_data)
    
    save_cache(symbol, name, interval, {
        "last_updated": end_date.isoformat(),
        "data": combined
    })
    return combined


def get_stock_ohlc_range(symbol, interval, start_date, end_date):
    symbol = symbol.upper()
    data, name = fetch_chart_ohlc_data(symbol, interval, start_date, end_date)
    if data:
        _persist_chart_ohlc(symbol, interval, end_date, data, name)
    return data


def get_stock_ohlc_data_api(symbol, interval):
    data, _ = get_stock_ohlc_data(symbol, interval)
    return data

def update_ohlc_cache(symbol, interval, start_date, end_date):
    cache = load_cache(symbol, interval)
    cached = cache.get("data", [])

    if not cached:
        new_data, _ = fetch_ohlc_data(symbol, interval, start_date, end_date)
        return {"last_updated": end_date, "data": merge_ohlc_data([], new_data)}

    cached_x = sorted(p["x"] for p in cached)
    C_start, C_end = cached_x[0], cached_x[-1]
    R_start, R_end = start_date, end_date
    fetched = []

    # Case B — request fully covers cache, not use two fetches may be optimal
    if R_start < C_start and R_end >= C_end:
        fetched, _ = fetch_ohlc_data(symbol, interval, R_start, R_end)
    # Case C — missing left part
    elif R_start < C_start:
        fetched, _ = fetch_ohlc_data(symbol, interval, R_start, C_start)
    # Case D — missing right part
    elif R_end > C_end:
        fetched, _ = fetch_ohlc_data(symbol, interval, C_end, R_end)
    # Case E — fully cached
    else:
        fetched, _ = fetch_ohlc_data(symbol, interval, C_end, C_end)

    merged = merge_ohlc_data(cached, fetched)
    return {"last_updated": R_end, "data": merged}
