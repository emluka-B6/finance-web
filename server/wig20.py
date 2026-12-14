"""
WIG20 index constituents management.

Queries the current list of WIG20 companies from an LLM (see ``llm.py``),
caches the result on disk, and refreshes it on a configured schedule. If the LLM or
the network is unavailable, it falls back to a hardcoded last-known list so the
table always renders something.

The generic LLM client (providers, models, API key, the web-search query paths)
lives in ``llm.py`` and the web-search settings/providers it can use in
``llm_web.py``; both are reused by other features, while this module keeps only
what is specific to WIG20 tickers plus the refresh scheduler.

Configuration (WIG20-specific):

    WIG20_REFRESH_ON_START  "1"/"true" to perform an immediate warm-up refresh
                  when the scheduler starts. The scheduler also refreshes on
                  start if the cache is missing or stale (last refreshed on an
                  earlier scheduled occurrence). Defaults to disabled so server restarts during
                  development do not trigger an LLM call.
"""
import json
import os
import re
import threading
import time
from calendar import monthrange
from dataclasses import dataclass
from datetime import datetime, time as wall_time, timedelta
from pathlib import Path

from .diagnostics import diagnostics_lock, execution_status, read_records

from .llm import (
    get_llm_api_key,
    get_llm_model,
    _query_with_web_search,
)
from .llm_web import LLM_USE_WEB_SEARCH, get_llm_max_searches, get_llm_web_provider

# --- Fallback (last known) WIG20 constituents --------------------------------
DEFAULT_WIG20_TICKERS = [
    'CDR.WA', 'PKN.WA', 'PKO.WA', 'PZU.WA', 'MBK.WA',
    'SPL.WA', 'PEO.WA', 'KGH.WA', 'LPP.WA', 'PGE.WA',
    'ALR.WA', 'DNP.WA', 'ALE.WA', 'ZAB.WA', 'CCC.WA',
    'KTY.WA', 'KRU.WA', 'PCO.WA', 'OPL.WA', 'BDX.WA',
]

# When enabled, the scheduler performs an immediate warm-up refresh on startup.
# Disabled by default so a server restart (common during development) does not
# trigger an LLM call; set it to "1"/"true" when iterating on this area. Even
# when disabled, the scheduler still refreshes if the cache is missing/stale.
WIG20_REFRESH_ON_START = os.environ.get("WIG20_REFRESH_ON_START", "0").lower() in ("1", "true", "yes")
WIG20_CACHE_FILE = os.environ.get("WIG20_CACHE_FILE", "cache/wig20_constituents.json")
DIAGNOSTICS_LOG_FILE = os.environ.get("WIG20_DIAGNOSTICS_LOG", "cache/wig20_diagnostics.jsonl")

_refresh_lock = threading.Lock()

# Guards against starting more than one scheduler thread per process (e.g. if
# start_wig20_scheduler() is invoked more than once during startup).
_scheduler_thread = None
_scheduler_start_lock = threading.Lock()

# Domains the web-search tool routinely returns that are not authoritative for
# WIG20 constituents (social media, forums, blogspam, unrelated PDFs, mirrors,
# and near-duplicate technical-analysis pages). Filtered out of the stored
# "visited URLs" list so diagnostics stay readable. This is intentionally
# conservative and only drops clear noise - it never removes the "cited" set.
_URL_DENYLIST = {
    "reddit.com",
    "linkedin.com",
    "substack.com",
    "researchgate.net",
    "opensanctions.org",
    "eticanews.it",
    "cne.cl",
    "muslimxchange.com",
    "ayondo.com",
    "naga.com",
    "stockinvest.us",
    "buysidedigest.com",
    "compoundwithrene.com",
    "robertditrych.substack.com",
    "koomberg.pl",
    "prudo.pl",
    "fin-reports.pl",
    "stocktoria.com",
    "topforeignstocks.com",
    "databahn.com",
    "marketgenius.app",
    "modivoplatform.com",
    "freenance.io",
    "rt.http3.lol",
    "dspace.cuni.cz",
    "bip.uek.krakow.pl",
}


class Wig20Diagnostics:
    """Collects status/diagnostics from a single WIG20 lookup.

    The same structure is printed to the log, stored in the cache on success,
    and appended to a pretty-printed JSON log file, so per-model statistics can
    be built later.
    """

    def __init__(self, model):
        self.model = model
        self.requested_at = datetime.now()  # when this lookup started
        self.source = None           # "web_search" when attempted
        self.web_provider = None
        self.max_searches = None
        self.answer = None
        self.visited_urls = []       # filtered/deduped search sources (see below)
        self.cited_urls = []         # URLs actually cited in the final answer
        self.json_ok = None          # None (no LLM call) / True / False
        self.json_error = None
        self.raw_tickers = []
        self.repeated_tickers = []
        self.format_issues = []
        self.ticker_count = 0
        self.errors = []
        self.warnings = []

    def add_error(self, msg):
        self.errors.append(str(msg))

    def add_warning(self, msg):
        self.warnings.append(str(msg))

    def to_dict(self):
        return {
            "requested_at": self.requested_at.isoformat(timespec="seconds"),
            "model": self.model,
            "source": self.source,
            "web_provider": self.web_provider,
            "max_searches": self.max_searches,
            "answer": self.answer,
            "visited_urls": list(self.visited_urls),
            "cited_urls": list(self.cited_urls),
            "json_ok": self.json_ok,
            "json_error": self.json_error,
            "raw_count": len(self.raw_tickers),
            "repeated_tickers": list(self.repeated_tickers),
            "format_issues": list(self.format_issues),
            "ticker_count": self.ticker_count,
            "count_mismatch": self.ticker_count != 20,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    def summarize(self, with_details=False):
        lines = [
            f"[wig20] diagnostics: model={self.model} source={self.source} "
            f"requested_at={self.requested_at.isoformat(timespec='seconds')}"
        ]

        lines.append(
            f"  urls: visited={len(self.visited_urls)} cited={len(self.cited_urls)}"
        )
        if self.visited_urls and with_details:
            lines.append("  visited URLs:")
            for u in self.visited_urls:
                lines.append(f"    - {u}")
        if self.cited_urls and with_details:
            lines.append("  cited URLs:")
            for u in self.cited_urls:
                lines.append(f"    - {u}")
        
        lines.append(
            f"  json_ok={self.json_ok}" + (f" ({self.json_error})" if self.json_error else "")
        )
        lines.append(f"  raw={len(self.raw_tickers)} repeated={self.repeated_tickers or 'none'}")
        if self.format_issues:
            lines.append(f"  format_issues ({len(self.format_issues)}):")
            for fi in self.format_issues:
                lines.append(f"    - {fi['raw']!r} -> {fi['normalized']!r}")
        lines.append(f"  normalized={self.ticker_count} count_ok={self.ticker_count == 20}")
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        return "\n".join(lines)


def _log_diagnostics(diag):
    """Append one diagnostics record as pretty-printed JSON to the log file.

    Each record is written with indentation and newlines for human readability,
    separated from the next by a blank line.
    """
    try:
        path = Path(DIAGNOSTICS_LOG_FILE)
        with diagnostics_lock(path), path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(diag.to_dict(), indent=2) + "\n\n")
    except OSError as e:
        print(f"[wig20] could not write diagnostics log: {e}")


def _load_cache():
    """Return the cached payload or None if missing/corrupt."""
    try:
        with open(WIG20_CACHE_FILE, "r") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _save_cache(payload):
    os.makedirs(os.path.dirname(WIG20_CACHE_FILE) or ".", exist_ok=True)
    with open(WIG20_CACHE_FILE, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _parse_tickers(content):
    """Extract a list of ticker strings from an LLM text response."""
    content = (content or "").strip()

    print(f"[wig20] LLM response: {content[:400]}{'...' if len(content) > 400 else ''}")
    # Strip markdown code fences, e.g. ```json [...] ```.
    if content.startswith("```"):
        content = content.strip("`").strip()
        if content.lower().startswith("json"):
            content = content[4:].strip()

    # If the model wrapped the array in prose, extract the first JSON array.
    match = re.search(r"\[.*\]", content, re.DOTALL)
    if not match:
        if not content:
            raise ValueError(
                "LLM returned an empty response (no content to parse as JSON)"
            )
        raise ValueError(
            f"LLM response contained no JSON array: {content[:120]!r}"
        )
    content = match.group(0)

    tickers = json.loads(content)
    if not isinstance(tickers, list) or not tickers:
        raise ValueError("LLM returned an invalid ticker list")

    return [str(t).strip().upper() for t in tickers if str(t).strip()]


# Common ticker-name mistakes: map a wrong/verbose token to the real GPW code.
TICKER_ALIASES = {
    "ORLEN": "PKN",
    "PKNORLEN": "PKN",
    "SANTANDER": "SPL",
    "ERSTE": "EBP",
    "PEKAO": "PEO",
    "BANKPEKAO": "PEO",
    "KGHM": "KGH",
    "ALLEGRO": "ALE",
    "CDPROJEKT": "CDR",
    "CDPROJEKTRED": "CDR",
    "MBANK": "MBK",
    "ZABKA": "ZAB",
    "ALIOR": "ALR",
    "ALIORBANK": "ALR",
    "KETY": "KTY",
    "GRUPAKETY": "KTY",
    "TAURON": "TPE",
    "BUDIMEX": "BDX",
    "KRUK": "KRU",
    "PEPCO": "PCO",
    "PKOBP": "PKO",
    "DNIPOLSKA": "DNP",
}

_TICKER_CODE_RE = re.compile(r"[A-Z0-9]{3,4}")


def _normalize_one(value):
    """Normalize a single raw entry into a Yahoo .WA ticker, or None."""
    t = str(value).strip().upper()
    if not t:
        return None
    if t.endswith(".WA"):
        t = t[:-3]
    # Extract the first all-caps alphanumeric token as the candidate code.
    m = re.search(r"[A-Z0-9]+", t)
    if not m:
        return None
    code = TICKER_ALIASES.get(m.group(0), m.group(0))
    if not _TICKER_CODE_RE.fullmatch(code):
        return None
    return f"{code}.WA"


def _normalize_tickers(tickers):
    """Normalize raw LLM output into valid Yahoo .WA tickers, fixing aliases."""
    result = []
    seen = set()
    for raw in tickers:
        yahoo = _normalize_one(raw)
        if yahoo and yahoo not in seen:
            seen.add(yahoo)
            result.append(yahoo)
    return result


def _is_clean_ticker(value):
    """True if the entry already looks like a proper ticker code (3-4 A-Z0-9)."""
    t = str(value).strip().upper()
    if t.endswith(".WA"):
        t = t[:-3]
    return bool(_TICKER_CODE_RE.fullmatch(t))


def _dedupe_by_hostname(entries):
    """Collapse URL entries to one per hostname, keeping the first occurrence.

    WIG20-specific post-processing of the web-search source list, so it lives
    here rather than in the generic ``llm.py`` (which any feature imports).
    """
    seen, result = set(), []
    for e in entries:
        hostname = e.get("hostname")
        if hostname and hostname in seen:
            continue
        if hostname:
            seen.add(hostname)
        result.append(e)
    return result


def _filter_noise(entries, denylist):
    """Drop entries whose hostname is on the denylist (see ``_URL_DENYLIST``)."""
    return [e for e in entries if e.get("hostname") not in denylist]


_PROMPT = (
    "Find the CURRENT list of the 20 companies in the WIG20 index (Warsaw "
    "Stock Exchange, GPW) as of today. Return ONLY a valid JSON array of their "
    "Yahoo Finance ticker symbols, each ending in .WA, for example "
    '["PKO.WA", "PKN.WA"]. '
    "Use the official GPW ticker for each company; the ticker is not always "
    "the company name (e.g. Orlen is PKN.WA, PKO Bank Polski is PKO.WA, "
    "Pekao is PEO.WA, KGHM is KGH.WA, mBank is MBK.WA). Do not add commentary."
)


def query_wig20_via_llm(diag):
    """Populate `diag` and return the raw ticker list. Raises on hard failure."""
    if not get_llm_api_key():
        diag.add_error("No LLM API key configured")
        raise RuntimeError("No LLM API key configured (set LLM_API_KEY).")

    if not LLM_USE_WEB_SEARCH:
        message = "WIG20 refresh requires web search (set LLM_USE_WEB_SEARCH=1)."
        diag.add_error(message)
        raise RuntimeError(message)

    diag.source = "web_search"
    try:
        diag.web_provider = get_llm_web_provider()
        if diag.web_provider != "native":
            diag.max_searches = get_llm_max_searches()
        content, cited, searched = _query_with_web_search(
            _PROMPT, web_provider=diag.web_provider, max_searches=diag.max_searches
        )
        diag.answer = content
        if not any(entry.get("url") for entry in (*cited, *searched)):
            raise RuntimeError("web search returned no sources")
        diag.cited_urls = [e["url"] for e in cited]
        diag.visited_urls = [
            e["url"] for e in _filter_noise(_dedupe_by_hostname(searched), _URL_DENYLIST)
        ]
    except Exception as e:
        diag.add_error(f"web search failed: {e}")
        raise

    try:
        tickers = _parse_tickers(content)
        diag.json_ok = True
    except Exception as e:
        diag.json_ok = False
        diag.json_error = str(e)
        diag.add_error(f"Incorrect JSON format: {e}")
        raise ValueError(f"incorrect JSON format: {e}") from e

    diag.raw_tickers = list(tickers)
    return tickers


def _analyze_raw_tickers(raw, diag):
    """Analyze raw tickers and normalize them, recording findings on `diag`.

    Returns the normalized ticker list (possibly empty).
    """
    diag.raw_tickers = list(raw)

    # Repeated tickers in the raw answer (before deduplication).
    counts = {}
    for t in raw:
        counts[t] = counts.get(t, 0) + 1
    diag.repeated_tickers = [t for t, c in counts.items() if c > 1]

    # Entries that were not clean tickers (e.g. company names) -> warnings.
    for entry in raw:
        if not _is_clean_ticker(entry):
            diag.format_issues.append({"raw": entry, "normalized": _normalize_one(entry)})

    normalized = _normalize_tickers(raw)
    diag.ticker_count = len(normalized)
    if normalized and diag.ticker_count != 20:
        diag.add_warning(f"not 20 tickers (got {diag.ticker_count})")

    if not normalized:
        diag.add_error("no valid tickers after normalization")

    return normalized


def _diff_tickers(previous, current):
    """Return ``(added, removed)`` sorted lists comparing two ticker lists.

    Membership is compared as a set; ordering differences are not reported.
    """
    prev_set = set(previous or [])
    curr_set = set(current or [])
    return sorted(curr_set - prev_set), sorted(prev_set - curr_set)


def refresh_wig20_tickers():
    """Log a candidate for review and update the scheduler's refresh cache."""
    diag = Wig20Diagnostics(model=get_llm_model())
    try:
        raw = query_wig20_via_llm(diag)
    except Exception as e:
        print(f"[wig20] LLM query failed: {e}")
        _log_diagnostics(diag)
        print(diag.summarize())
        raise

    normalized = _analyze_raw_tickers(raw, diag)
    if not normalized:
        _log_diagnostics(diag)
        print(diag.summarize())
        raise ValueError("no valid WIG20 tickers returned")

    # Report any change vs. the currently served list (cache, or the hardcoded
    # fallback on first run) so additions/removals are visible in the logs.
    previous = get_wig20_tickers()
    added, removed = _diff_tickers(previous, normalized)
    if added or removed:
        if added:
            print(f"[wig20] WIG20 constituents added: {', '.join(added)}")
        if removed:
            print(f"[wig20] WIG20 constituents removed: {', '.join(removed)}")
    else:
        print("[wig20] WIG20 constituents unchanged")

    _save_cache({
        "tickers": normalized,
        "updated_at": time.time(),
        "diagnostics": diag.to_dict(),
    })
    _log_diagnostics(diag)
    print(diag.summarize())

    return normalized


@dataclass(frozen=True)
class RefreshSchedule:
    period: str = "1D"
    at: wall_time = wall_time(0, 0)
    weekday: int = 0
    month_day: int = 1

    @classmethod
    def from_env(cls, prefix="WIG20_REFRESH"):
        period = os.environ.get(f"{prefix}_PERIOD", "1D").strip().upper()
        if period not in ("1D", "1W", "1M"):
            raise ValueError(f"{prefix}_PERIOD must be 1D, 1W or 1M")
        at = os.environ.get(f"{prefix}_TIME", "00:00").strip()
        if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", at):
            raise ValueError(f"{prefix}_TIME must be HH:MM (00:00–23:59)")
        weekday, month_day = 0, 1
        if period == "1W":
            days = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
            day = os.environ.get(f"{prefix}_WEEKDAY", "monday").strip().lower()
            if day not in days:
                raise ValueError(f"{prefix}_WEEKDAY must be a full weekday name")
            weekday = days.index(day)
        if period == "1M":
            day = os.environ.get(f"{prefix}_MONTH_DAY", "1").strip()
            if not re.fullmatch(r"[0-9]{1,2}", day) or not 1 <= int(day) <= 31:
                raise ValueError(f"{prefix}_MONTH_DAY must be 1–31")
            month_day = int(day)
        return cls(period, wall_time.fromisoformat(at), weekday, month_day)

    def occurrence(self, now, *, upcoming):
        """Return the next (strictly future) or latest (inclusive) run timestamp."""
        day = datetime.fromtimestamp(now).date()
        step = timedelta(days=1 if upcoming else -1)
        while True:
            if (self.period == "1D"
                    or (self.period == "1W" and day.weekday() == self.weekday)
                    or (self.period == "1M" and day.day == min(
                        self.month_day, monthrange(day.year, day.month)[1]))):
                # Naive local datetime uses the host's timezone rules for this date.
                # fold=0 picks the first occurrence of a repeated wall time.
                run_at = datetime.combine(day, self.at).timestamp()
                if (upcoming and run_at > now) or (not upcoming and run_at <= now):
                    return run_at
            day += step


def _cache_is_stale(schedule=RefreshSchedule()):
    """Return True if the cache is missing/empty or predates the latest run."""
    cached = _load_cache()
    if not cached or not cached.get("tickers"):
        return True
    updated_at = float(cached.get("updated_at", 0) or 0)
    return updated_at < schedule.occurrence(time.time(), upcoming=False)


def get_wig20_tickers():
    """Serve the newest approved lookup, or the built-in list if none exists."""
    path = Path(DIAGNOSTICS_LOG_FILE)
    try:
        with diagnostics_lock(path):
            records = read_records(path)
    except (OSError, ValueError):
        records = []

    for record in reversed(records):
        if execution_status(record)[0] != "Validated":
            continue
        try:
            raw = _parse_tickers(record["answer"])
        except ValueError:
            continue
        tickers = _normalize_tickers(raw)
        if len(raw) == len(tickers) == 20 and all(map(_is_clean_ticker, raw)):
            return tickers
    return list(DEFAULT_WIG20_TICKERS)


def start_wig20_scheduler():
    """Start the configured scheduler, with a best-effort cache warm-up."""
    global _scheduler_thread
    def _run():
        # Initial warm-up refresh (best-effort, non-fatal). Runs when explicitly
        # enabled or when the cache is missing/stale.
        print(f"[wig20] scheduler thread started (refresh on start: {WIG20_REFRESH_ON_START})")
        if WIG20_REFRESH_ON_START or _cache_is_stale(schedule):
            try:
                with _refresh_lock:
                    refresh_wig20_tickers()
            except Exception as e:
                print(f"[wig20] initial refresh failed: {e}")

        while True:
            run_at = schedule.occurrence(time.time(), upcoming=True)
            while (remaining := run_at - time.time()) > 0:
                time.sleep(min(remaining, 60))
            print(f"[wig20] refreshing WIG20 tickers at {datetime.now().isoformat()}")
            try:
                with _refresh_lock:
                    refresh_wig20_tickers()
            except Exception as e:
                print(f"[wig20] scheduled refresh failed: {e}")

    with _scheduler_start_lock:
        if _scheduler_thread is not None and _scheduler_thread.is_alive():
            print("[wig20] scheduler thread already running; skipping duplicate start")
            return _scheduler_thread
        schedule = RefreshSchedule.from_env()
        thread = threading.Thread(target=_run, daemon=True, name="wig20-scheduler")
        _scheduler_thread = thread
        thread.start()
        return thread
