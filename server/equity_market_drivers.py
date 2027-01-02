from llm_research import search_events
"""Scheduled, web-grounded global equity market research."""
import json
import logging
import os
import re
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from uuid import uuid4

from .market_verification import EvidenceError, VerificationMode, _verify_factors
from .llm import _query_with_external_web_search, _query_with_native_web_search, get_llm_model
from .llm_web import LLM_USE_WEB_SEARCH, get_llm_max_searches, get_llm_web_provider
from .diagnostics import diagnostics_lock, record_key
from .wig20 import RefreshSchedule

_logger = logging.getLogger(__name__)
_lock = threading.Lock()
_thread = None
_PROGRESS_INTERVAL = 30


def _log_refresh_progress(execution, started, message):
    searches = execution.get("search_requests", [])
    if "status" in execution:
        counts = "/".join(str(len(entry["returned_urls"])) if "returned_urls" in entry else "?"
                          for entry in searches) or "none"
        message += (f"; evidence={execution['evidence_status']}; "
                    f"candidates={execution.get('candidate_count', 'not_run')}; "
                    f"verified={execution.get('verified_counts', 'not_run')}; results={counts}")
        if turn := execution.get("final_turn"):
            message += f"; final_turn={json.dumps(turn, ensure_ascii=True)}"
    print(
        f"[Equity Market Drivers {execution['run_id']}] {message}; "
        f"phase={execution['phase']}, elapsed={time.monotonic() - started:.0f}s, "
        f"search requests recorded={len(execution.get('search_requests', []))}",
        flush=True,
    )


def _cache_path():
    return Path(os.environ.get("MARKET_SENTIMENT_CACHE_FILE", "cache/market_sentiment.json"))


def load_equity_market_drivers():
    try:
        payload = json.loads(_cache_path().read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(payload):
    _write_json(_cache_path(), payload)


_RAW_VERIFICATION_STAGES = {mode.archive_key for mode in VerificationMode} | {
    "verification_raw", "verification_article_raw", "verification_alternate_raw",
}


def _archive_reply(directory, run, stage, reply):
    if isinstance(reply, dict):
        path = directory / f"{stage}_{run}.json"
        _write_json(path, reply)
        return str(path)
    if stage not in _RAW_VERIFICATION_STAGES:
        try:
            payload = (_decode_answer(reply, ("positive", "negative"))
                       if stage == "research" else json.loads(reply))
        except (TypeError, ValueError):
            pass
        else:
            path = directory / f"{stage}_{run}.json"
            _write_json(path, payload)
            return str(path)
    path = directory / f"{stage}_{run}.txt"
    _write_text(path, lambda handle: handle.write(reply or ""))
    return str(path)


def _verification_summary(verification):
    grouped = {"positive": [], "negative": []}
    for item in verification:
        grouped[item["direction"]].append(dict(
            headline=item["headline"], event_date=item["date"], status=item["status"],
            original_source_url=item["source_url"], verified_source_url=item.get("verified_source_url"),
            accepted_quote=item.get("accepted_quote", item.get("passage")),
            **{key: item[key] for key in ("accepted_date_quote",) if key in item},
            **{key: item[key] for key in ("article_status", "evidence_stage", "narrowed_headline",
                                         "source_preference", "http_status", "http_reason") if key in item},
        ))
    return grouped


def _prune_response_archives(directory):
    groups = {}
    for path in directory.iterdir():
        stage, _, key = path.stem.partition("_")
        for raw_stage in _RAW_VERIFICATION_STAGES | {"research_tool_payloads"}:
            if path.stem.startswith(f"{raw_stage}_"):
                stage, key = "verification", path.stem[len(raw_stage) + 1:]
                break
        if stage in {"research", "repair", "verification"} and path.suffix in {".json", ".txt"}:
            groups.setdefault(key, []).append(path)
    for key in sorted(groups, reverse=True)[3:]:
        for path in groups[key]:
            path.unlink(missing_ok=True)


def _archive_responses(directory, run, responses, verification=None):
    files = {stage: _archive_reply(directory, run, stage, reply) for stage, reply in responses.items()}
    if verification is not None:
        path = directory / f"verification_{run}.json"
        _write_json(path, _verification_summary(verification))
        files["verification"] = str(path)
    _prune_response_archives(directory)
    return files


def _write_json(path, payload):
    def write(handle):
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    _write_text(path, write)


def _write_text(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def equity_market_drivers_reports(payload):
    """Return saved reports newest first, including the old single-report format."""
    return payload.get("reports") or ([payload["result"]] if payload.get("result") else [])


def _with_evidence_issues(report, stages):
    def candidate_key(row):
        return tuple(row.get(key) for key in ("direction", "date", "headline", "source_url"))

    issues = {}
    for stage in stages:
        for row in stage.get("candidates", []):
            if row.get("evidence_issues"):
                issues.setdefault(candidate_key(row), []).extend(row["evidence_issues"])
    return dict(report, unverified=[
        dict(row, evidence_issues=list(dict.fromkeys(
            row.get("evidence_issues", []) + issues.get(candidate_key(row), []))))
        for row in report.get("unverified", [])
    ])


def equity_market_drivers_display_report(report, payload):
    """Recover evidence issues for older reports without rewriting the cache."""
    if not report or not any("evidence_issues" not in row for row in report.get("unverified", [])):
        return report
    stages = []
    for execution in payload.get("executions", []):
        if execution.get("requested_at") != report["requested_at"]:
            continue
        for mode in VerificationMode:
            filename = execution.get("response_files", {}).get(mode.archive_key)
            if not filename:
                continue
            try:
                stage = json.loads(Path(filename).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(stage, dict):
                stages.append(stage)
        break
    return _with_evidence_issues(report, stages)


def sentiment_execution_key(index, execution):
    return f"sentiment-{record_key(index, execution)}"


def remove_sentiment_execution(key):
    return bool(remove_sentiment_executions({key}))


def remove_sentiment_executions(keys):
    """Remove a diagnostics entry without changing reports or scheduling state."""
    with diagnostics_lock(_cache_path()):
        payload = load_equity_market_drivers()
        executions = payload.get("executions", [])
        remaining = [execution for index, execution in enumerate(executions)
                     if sentiment_execution_key(index, execution) not in keys]
        removed = len(executions) - len(remaining)
        if removed:
            payload.setdefault("last_attempt_status", executions[0].get("status"))
            payload["executions"] = remaining
            _save(payload)
        return removed


def equity_market_drivers_report_id(report):
    return report.get("id") or report["requested_at"]


def _settings():
    limits = {}
    for direction in ("positive", "negative"):
        key = f"MARKET_SENTIMENT_MAX_{direction.upper()}"
        raw = os.environ.get(key, "5").strip()
        if not re.fullmatch(r"[0-5]", raw):
            raise ValueError(f"{key} must be 0–5")
        limits[direction] = int(raw)
    minimums = _minimums(limits)
    key = "MARKET_SENTIMENT_LOOKBACK_DAYS"
    raw = os.environ.get(key, "3").strip()
    if not re.fullmatch(r"[1-3]", raw):
        raise ValueError(f"{key} must be 1–3")
    return limits, int(raw), minimums


def _minimums(limits):
    minimums = {}
    for direction, maximum in limits.items():
        key = f"MARKET_SENTIMENT_MIN_{direction.upper()}"
        raw = os.environ.get(key, str(min(2, maximum))).strip()
        if not re.fullmatch(r"[0-5]", raw) or int(raw) > maximum:
            raise ValueError(f"{key} must be 0–{maximum}")
        minimums[direction] = int(raw)
    return minimums


class AnswerFormatError(ValueError):
    """The model did not return the requested JSON structure."""

    def __init__(self, message, kind="invalid_schema"):
        super().__init__(message)
        self.kind = kind


def _log_answer_preview(execution, content, kind):
    execution["research_answer_kind"] = kind
    preview = json.dumps((content or "")[:200], ensure_ascii=True)[1:-1][:200]
    print(f"[Equity Market Drivers {execution['run_id']}] research_answer={kind}; "
          f"preview=\"{preview}\"", flush=True)


def _decode_answer(content, limits):
    text = (content or "").strip()
    candidates = [text, *re.findall(r"```(?:json)?\s*(.*?)```", text, re.I | re.S)]
    decoded = False
    for candidate in candidates:
        candidate = candidate.strip()
        start = 0 if candidate.startswith("[") else candidate.find("{")
        if start < 0:
            continue
        try:
            payload, _ = json.JSONDecoder().raw_decode(candidate[start:])
        except json.JSONDecodeError:
            continue
        decoded = True
        if isinstance(payload, dict) and all(isinstance(payload.get(key), list) for key in limits):
            return payload
    if not text:
        raise AnswerFormatError("Web search completed, but the model returned no final answer.", "empty_content")
    raise AnswerFormatError(
        f"Final reply ({len(text)} characters) did not contain a JSON object with positive and negative arrays.",
        "invalid_schema" if decoded else "invalid_json",
    )


def _parse(content, sources, first, today, limits, *, execution=None):
    payload = _decode_answer(content, limits)
    result = {}
    for direction, limit in limits.items():
        factors = []
        seen = set()
        for item in payload[direction]:
            if not isinstance(item, dict):
                continue
            if not all(isinstance(item.get(key), str) and item[key].strip()
                       for key in ("date", "headline", "equity_rationale", "source_url")):
                continue
            try:
                event_date = date.fromisoformat(item["date"])
            except ValueError:
                continue
            url = item["source_url"].strip()
            headline = item["headline"].strip()
            if not first <= event_date <= today or url not in sources or headline.casefold() in seen:
                continue
            seen.add(headline.casefold())
            factors.append(dict(date=event_date.isoformat(), headline=headline,
                                 equity_rationale=item["equity_rationale"].strip(), source_url=url))
        result[direction] = sorted(factors, key=lambda factor: factor["date"], reverse=True)[:limit]
        if limit and payload[direction] and not factors:
            raise AnswerFormatError(f"No valid recent, sourced {direction} factors in the answer",
                                    "candidates_rejected")
    if execution is not None and not any(result.values()):
        _log_answer_preview(execution, content, "candidates_rejected" if any(payload[key] for key in limits)
                            else "valid_empty_arrays")
    return result


def _research_prompt(first, today, limits, minimums):
    return f"""Use web search to identify fundamental events dated {first} through {today}
inclusive that could affect equities across major markets or sectors.

SEARCH
Start with broad discovery across markets and both impact directions. Use
follow-ups to fill coverage gaps. Use the last follow-up to confirm a credible
lead with a specific evidence gap; otherwise, broaden discovery. Remember to respect
minimum factors number as well.

EVIDENCE
Require a retrieved passage that supports what happened, what changed, and
when. The priority is the date of the event, not the date the article was published. 
For example, an article from today might describe an event that took place a week ago. 
Prefer the original release for official actions or data; a scheduled release is not 
proof it occurred.
Price moves, futures, positioning, and risk sentiment are context, not standalone drivers.

SELECTION
Aim for {minimums['positive']}–{limits['positive']} positive and
{minimums['negative']}–{limits['negative']} negative drivers. Respect both
maxima. Select the most material supported events. Include each event once. 
Classify according to the probable net effect on the broad stock market over 
the coming days and weeks. Omit unclear cases.

OUTPUT
Return only JSON with `positive` and `negative` arrays. Each item must have
`date` (YYYY-MM-DD), `headline` (event and what changed), `equity_rationale`,
and `source_url` (the exact supporting URL returned by search). Explain
the impact on equity markets. Distinguish sourced facts from interpretation.

When search is unavailable or exhausted, return the JSON using
only retrieved evidence."""


def _research_search_options(provider, first, today):
    if provider == "parallel":
        return {"after_date": first.isoformat(), "live": True}
    if provider == "tavily":
        # Tavily has no two- or three-day time_range; use the next wider window.
        return {"time_range": "day" if first == today else "week"}
    return {}


def _prefer_research_domains(prompt, execution):
    preferred = [host.strip() for host in os.environ.get(
        "MARKET_SENTIMENT_PREFERRED_DOMAINS", "").split(",") if host.strip()]
    if preferred:
        prompt += "\nWhen searching, prefer these publishers where relevant, but do not exclude other reliable sources: " + ", ".join(preferred)
        execution["preferred_domains"] = dict(domains=preferred, mode="prompt preference and alternate ranking")
    return prompt


def _collect_research_evidence(entries):
    sources = set()
    passages = {}
    for entry in entries:
        url = entry.get("url")
        if isinstance(url, str) and url.startswith(("https://", "http://")) and urlsplit(url).hostname:
            sources.add(url)
            text = entry.get("text")
            if isinstance(text, str) and (text := " ".join(text.split())[:6000]):
                excerpts = passages.setdefault(url, [])
                if text not in excerpts and len(excerpts) < 3:
                    excerpts.append(text)
    return sources, passages


def _build_research_prompt(first, today, limits, minimums, execution, max_searches):
    prompt = _prefer_research_domains(_research_prompt(first, today, limits, minimums), execution)
    if max_searches is not None:
        prompt += f"\nYou have at most {max_searches} search calls."
    return prompt


def _research_observer(execution, payloads):
    requests = execution.setdefault("search_requests", [])
    by_id = {}

    def observe(event):
        if isinstance(event, search_events.SearchStarted):
            entry = dict(search_id=event.search_id, provider=event.provider, 
                         query=event.query, options=dict(event.options))
            requests.append(entry)
            by_id[event.search_id] = entry
        elif isinstance(event, search_events.SearchFinished):
            entry = by_id[event.search_id]
            if event.outcome == "completed":
                entry.update(returned_urls=list(event.returned_urls), 
                             result_count=event.result_count)
            else:
                entry["exception_type"] = event.exception_type
        elif isinstance(event, search_events.SearchResultPrepared):
            payloads.append(dict(search_id=event.search_id, 
                                 tool_payload=event.tool_payload))
        elif isinstance(event, search_events.FinalTurnRecorded):
            execution["final_turn"] = dict(trigger=event.trigger, 
                                           tools_enabled=event.tools_enabled,
                                           finish_reason=event.finish_reason)
            for key in ("response_status", "incomplete_reason"):
                if (value := getattr(event, key)) is not None:
                    execution["final_turn"][key] = value

    return observe


def _search_market_drivers(prompt, provider, max_searches, first, today, execution, responses, payloads):
    execution["phase"] = f"{provider} search / {execution['model']} research synthesis"
    try:
        if provider == "native":
            content, cited, searched = _query_with_native_web_search(
                prompt, search_trace=execution.setdefault("search_requests", []),
            )
        else:
            content, cited, searched = _query_with_external_web_search(
                prompt, web_provider=provider, max_searches=max_searches, include_source_text=True,
                observer=_research_observer(execution, payloads),
                **_research_search_options(provider, first, today),
            )
    except RuntimeError as exc:
        if str(exc) != "Model returned no final answer after a tool-free retry":
            raise
        _log_answer_preview(execution, "", "empty_content")
        raise AnswerFormatError(str(exc), "empty_content") from exc
    responses["research"] = content
    execution["phase"] = "research answer parsing"
    execution["cited_urls"] = [entry["url"] for entry in cited if entry.get("url")]
    execution["visited_urls"] = [entry["url"] for entry in searched if entry.get("url")]
    return content, *_collect_research_evidence((*cited, *searched))


def _research_factors(first, today, limits, minimums, execution, responses):
    if not LLM_USE_WEB_SEARCH:
        raise RuntimeError("Equity market drivers requires LLM_USE_WEB_SEARCH=1")
    provider = get_llm_web_provider()
    max_searches = None if provider == "native" else get_llm_max_searches()
    execution.update(web_provider=provider, max_searches=max_searches)
    prompt = _build_research_prompt(first, today, limits, minimums, execution, max_searches)
    payloads = []
    try:
        content, sources, passages = _search_market_drivers(
            prompt, provider, max_searches, first, today, execution, responses, payloads)
    except AnswerFormatError:
        if payloads:
            responses["research_tool_payloads"] = {"searches": payloads}
        raise
    try:
        factors = _parse(content, sources, first, today, limits, execution=execution)
    except AnswerFormatError as exc:
        _log_answer_preview(execution, content, exc.kind)
        if payloads:
            responses["research_tool_payloads"] = {"searches": payloads}
        raise
    execution["candidate_count"] = sum(map(len, factors.values()))
    if not execution["candidate_count"] and payloads:
        responses["research_tool_payloads"] = {"searches": payloads}
    if not sources:
        raise EvidenceError("Web search returned no sources.")
    execution["stage"] = "verification"
    execution["phase"] = "verification"
    return _verify_factors(factors, passages, execution, responses)


def refresh_equity_market_drivers(limits, lookback, *, minimums=None):
    now = datetime.now()
    started = time.monotonic()
    execution = dict(requested_at=now.isoformat(timespec="seconds"), model=get_llm_model(),
                     stage="research", phase="research setup", run_id=uuid4().hex[:8])
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(_PROGRESS_INTERVAL):
            _log_refresh_progress(execution, started, "Still running")

    worker = threading.Thread(target=heartbeat, name="market-drivers-progress", daemon=True)
    _log_refresh_progress(execution, started, f"Starting refresh (lookback: {lookback})")
    worker.start()
    try:
        _refresh_equity_market_drivers(now, limits, lookback, minimums, execution)
    except Exception:
        _logger.exception("Could not finish market drivers refresh %s (phase: %s)",
                          execution["run_id"], execution["phase"])
        raise
    else:
        _log_refresh_progress(execution, started, execution["status"])
    finally:
        stopped.set()
        worker.join()


def _refresh_equity_market_drivers(now, limits, lookback, minimums, execution):
    today = now.date()
    first = today - timedelta(days=lookback - 1)
    report = None
    responses = {}
    try:
        minimums = _minimums(limits) if minimums is None else minimums
        factors = _research_factors(first, today, limits, minimums, execution, responses)
        report = dict(**factors, id=uuid4().hex, requested_at=execution["requested_at"],
                      first=first.isoformat(), through=today.isoformat())
        report["unverified"] = [item for item in execution["verification"] if item["status"] != "verified"]
        report = _with_evidence_issues(report, (
            responses[mode.archive_key] for mode in VerificationMode if mode.archive_key in responses))
        counts = ", ".join(f"{len(items)} {direction}" for direction, items in factors.items())
        execution["verified_counts"] = counts
        shortfalls = [f"{direction}: {len(factors[direction])}/{minimum}"
                      for direction, minimum in minimums.items() if len(factors[direction]) < minimum]
        if shortfalls:
            counts += "; below evidence targets (" + ", ".join(shortfalls) + ")"
        execution.update(status="Success", detail=counts, execution_status="completed",
                         evidence_status="below_target" if shortfalls else "meets_target")
    except (AnswerFormatError, EvidenceError) as exc:
        detail = f"{execution['stage'].capitalize()} failed: {exc}"
        if execution["stage"] == "research":
            detail += " Verification was not run."
        _logger.warning("Global equity market drivers: %s", detail)
        execution.update(status="Failed", detail=detail,
                         execution_status="completed" if isinstance(exc, EvidenceError) else "failed",
                         evidence_status="insufficient" if isinstance(exc, EvidenceError) else "not_assessed")
    except Exception:
        stage = execution["stage"]
        _logger.warning("Global equity market drivers %s failed", stage, exc_info=True)
        execution.update(status="Failed", detail=f"{stage.capitalize()} failed; see server logs.",
                         execution_status="failed", evidence_status="not_assessed")
    _persist_market_drivers_refresh(now, execution, responses, report)


def _persist_market_drivers_refresh(now, execution, responses, report):
    """Archive replies and record the attempt, retaining the prior report on failure."""
    execution["phase"] = "saving diagnostics"
    with diagnostics_lock(_cache_path()):
        if responses:
            try:
                directory = _cache_path().with_suffix(".responses")
                run = f"{now:%Y-%m-%d-T%H-%M-%S-%f}-{uuid4().hex[:8]}"
                execution["response_files"] = _archive_responses(
                    directory, run, responses, execution.get("verification"),
                )
            except OSError:
                _logger.warning("Could not archive market driver responses", exc_info=True)
        payload = load_equity_market_drivers()
        if report is not None:
            payload["reports"] = [report, *equity_market_drivers_reports(payload)][:50]
            payload["result"] = report
        payload["executions"] = [execution, *payload.get("executions", [])][:50]
        payload["last_attempt"] = now.timestamp()
        payload["last_attempt_status"] = execution["status"]
        _save(payload)


def _needs_startup_refresh(payload, latest_slot):
    """A failed attempt does not satisfy the scheduled slot."""
    executions = payload.get("executions") or []
    return not (
        payload.get("result")
        and payload.get("last_attempt_status", executions[0].get("status") if executions else None) == "Success"
        and payload.get("last_attempt", 0) >= latest_slot
    )


def start_equity_market_drivers_scheduler():
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return _thread
        schedule = RefreshSchedule.from_env("MARKET_SENTIMENT_REFRESH")
        limits, lookback, minimums = _settings()
        force = os.environ.get("MARKET_SENTIMENT_REFRESH_ON_START", "0").lower() in ("1", "true", "yes")

        def run_once():
            try:
                refresh_equity_market_drivers(limits, lookback, minimums=minimums)
            except Exception:
                _logger.exception("Could not record equity market drivers execution")

        def run():
            print(f"[Equity Market Drivers] scheduler thread started (refresh on start: {force})")
            now = time.time()
            next_run = schedule.occurrence(now, upcoming=True)
            latest_slot = schedule.occurrence(now, upcoming=False)
            if force or _needs_startup_refresh(load_equity_market_drivers(), latest_slot):
                run_once()
            while True:
                while (remaining := next_run - time.time()) > 0:
                    time.sleep(min(remaining, 60))
                run_once()
                next_run = schedule.occurrence(time.time(), upcoming=True)

        _thread = threading.Thread(target=run, daemon=True, name="equity-market-drivers-scheduler")
        _thread.start()
        return _thread