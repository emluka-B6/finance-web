from server import market_verification as verification
import json
from threading import Event
from datetime import date, timedelta

import pytest

from server import equity_market_drivers as sentiment


def test_refresh_heartbeat_reports_phase_and_stops(monkeypatch):
    seen = Event()
    ticks = []

    def log(execution, started, message):
        if message == "Still running" and execution["phase"] == "verification: fetching articles":
            ticks.append(sentiment.threading.current_thread())
            seen.set()

    def refresh(now, limits, lookback, minimums, execution):
        execution["phase"] = "verification: fetching articles"
        assert seen.wait(2), "No progress log while refresh was blocked"
        execution["status"] = "Success"

    monkeypatch.setattr(sentiment, "_PROGRESS_INTERVAL", 0.01)
    monkeypatch.setattr(sentiment, "_log_refresh_progress", log)
    monkeypatch.setattr(sentiment, "_refresh_equity_market_drivers", refresh)
    sentiment.refresh_equity_market_drivers({}, 3)
    assert ticks and all(not worker.is_alive() for worker in ticks)


@pytest.fixture
def accept_evidence(monkeypatch):
    def verify(prompt):
        checks = json.loads(prompt.split("\n", 1)[1])
        return json.dumps({check["index"]: dict.fromkeys(("claim_quote", "date_quote"), check["source_excerpts"][0]) for check in checks})

    monkeypatch.setattr(verification, "_query_chat", verify)


def test_minimum_targets_default_and_validate_against_maximum(monkeypatch):
    monkeypatch.delenv("MARKET_SENTIMENT_MIN_POSITIVE", raising=False)
    monkeypatch.delenv("MARKET_SENTIMENT_MIN_NEGATIVE", raising=False)
    limits = {"positive": 5, "negative": 1}
    assert sentiment._minimums(limits) == {"positive": 2, "negative": 1}
    monkeypatch.setenv("MARKET_SENTIMENT_MIN_POSITIVE", "3")
    assert sentiment._minimums(limits)["positive"] == 3
    monkeypatch.setenv("MARKET_SENTIMENT_MIN_NEGATIVE", "2")
    with pytest.raises(ValueError, match="MARKET_SENTIMENT_MIN_NEGATIVE"):
        sentiment._minimums(limits)


@pytest.mark.parametrize("minimums, limits, expected", [
    ({"positive": 2, "negative": 3}, {"positive": 5, "negative": 4},
     "Aim for 2–5 positive and 3–4 negative drivers."),
    ({"positive": 0, "negative": 1}, {"positive": 0, "negative": 6},
     "Aim for 0–0 positive and 1–6 negative drivers."),
])
def test_research_prompt_formats_dates_and_factor_ranges(minimums, limits, expected):
    prompt = sentiment._research_prompt(date(2026, 12, 31), date(2027, 1, 2), limits, minimums)
    rendered = " ".join(prompt.split())
    assert "dated 2026-12-31 through 2027-01-02 inclusive" in rendered
    assert expected in rendered


@pytest.mark.parametrize("provider, lookback, time_range", [
    ("parallel", 3, None),
    ("tavily", 1, "day"),
    ("tavily", 2, "week"),
    ("tavily", 3, "week"),
])
def test_research_prompt_and_freshness(monkeypatch, tmp_path, capsys, provider, lookback, time_range):
    monkeypatch.setenv("MARKET_SENTIMENT_CACHE_FILE", str(tmp_path / "sentiment.json"))
    monkeypatch.setattr(sentiment, "LLM_USE_WEB_SEARCH", True)
    monkeypatch.setattr(sentiment, "get_llm_web_provider", lambda: provider)
    monkeypatch.setattr(sentiment, "get_llm_max_searches", lambda: 1)
    calls = []
    tool_payload = '{"results":[{"content":"private diagnostic excerpt"}]}'

    def search(prompt, **kwargs):
        calls.append((prompt, kwargs))
        observe = kwargs["observer"]
        events = sentiment.search_events
        observe(events.SearchStarted(1, provider, "discovery", {}))
        observe(events.SearchFinished(1, "completed", ("https://example.com/news",), 1))
        observe(events.SearchResultPrepared(1, tool_payload))
        return '{"positive": [], "negative": []}', [], [{"url": "https://example.com/news", "text": "News"}]

    monkeypatch.setattr(sentiment, "_query_with_external_web_search", search)
    sentiment.refresh_equity_market_drivers(
        {"positive": 5, "negative": 4}, lookback, minimums={"positive": 2, "negative": 3}
    )
    (prompt, options), = calls
    payload = sentiment.load_equity_market_drivers()
    assert callable(options.pop("observer"))
    expected = dict(web_provider=provider, max_searches=1, include_source_text=True)
    if provider == "parallel":
        expected.update(after_date=payload["result"]["first"], live=True)
    else:
        expected.update(time_range=time_range)
    assert options == expected
    assert "External web search budget" not in prompt
    assert "broad discovery" in prompt
    assert "2–5 positive" in prompt and "3–4 negative" in prompt
    assert "positive: 0/2, negative: 0/3" in payload["executions"][0]["detail"]
    console = capsys.readouterr().out
    assert "private diagnostic excerpt" not in console
    archive = payload["executions"][0]["response_files"]["research_tool_payloads"]
    with open(archive, encoding="utf-8") as handle:
        assert json.load(handle) == {"searches": [{"search_id": 1, "tool_payload": tool_payload}]}
    assert "research_answer=valid_empty_arrays" in console
    assert "evidence=below_target; candidates=0; verified=0 positive, 0 negative" in console


def test_market_research_native_search_receives_only_trace(monkeypatch):
    execution = {"model": "test-model"}
    responses = {}
    reply = '{"positive": [], "negative": []}'

    def native(prompt, *, search_trace):
        assert prompt == "Research prompt"
        assert search_trace is execution["search_requests"]
        return reply, [], []

    def unexpected_external(*args, **kwargs):
        pytest.fail("Native market research must not call external search")

    monkeypatch.setattr(sentiment, "_query_with_native_web_search", native)
    monkeypatch.setattr(sentiment, "_query_with_external_web_search", unexpected_external)
    day = date(2027, 1, 2)
    assert sentiment._search_market_drivers(
        "Research prompt", "native", None, day, day, execution, responses, [],
    ) == (reply, set(), {})
    assert responses["research"] == reply


def test_previous_report_can_be_selected(client, tmp_path, monkeypatch, accept_evidence):
    monkeypatch.setenv("MARKET_SENTIMENT_CACHE_FILE", str(tmp_path / "sentiment.json"))
    monkeypatch.setattr(sentiment, "LLM_USE_WEB_SEARCH", True)
    monkeypatch.setattr(sentiment, "get_llm_web_provider", lambda: "tavily")
    monkeypatch.setattr(sentiment, "get_llm_max_searches", lambda: 3)
    day = date.today().isoformat()
    url = "https://example.com/research"

    def answer(headline):
        return json.dumps({"positive": [{"date": day, "headline": headline,
                                         "equity_rationale": "Potential upside", "source_url": url}], "negative": []})

    old = dict(json.loads(answer("Previous headline")), requested_at=f"{day}T00:00:00",
               first=day, through=day)
    sentiment._save({"result": old})
    monkeypatch.setattr(sentiment, "_query_with_external_web_search",
                        lambda prompt, **kwargs: (answer("Latest headline"), [],
                                                  [{"url": url, "text": f"Latest headline on {day}"}]))
    sentiment.refresh_equity_market_drivers({"positive": 5, "negative": 5}, 3)
    assert len(sentiment.load_equity_market_drivers()["reports"]) == 2

    path = "/news/market-sentiment"
    latest = client.get(path)
    assert b"Latest headline" in latest.data
    assert b"Previous headline" not in latest.data
    previous = client.get(path, query_string={"report": old["requested_at"]})
    assert b"Previous headline" in previous.data
    assert b"Latest headline" not in previous.data
    assert b"Latest headline" in client.get(path, query_string={"report": "unknown"}).data


@pytest.mark.parametrize("status,last_attempt,has_report,expected", [
    ("Failed", 105, True, True),
    ("Failed", 105, False, True),
    ("Success", 100, True, False),
    ("Success", 99, True, True),
    ("Success", 105, False, True),
])
def test_startup_retries_until_latest_slot_succeeds(status, last_attempt, has_report, expected):
    payload = {"executions": [{"status": status}], "last_attempt": last_attempt}
    if has_report:
        payload["result"] = {"positive": [], "negative": []}
    assert sentiment._needs_startup_refresh(payload, latest_slot=100) is expected


def test_startup_refreshes_missing_cache():
    assert sentiment._needs_startup_refresh({}, latest_slot=100)


def test_research_filters_sorts_and_preserves_result_on_failure(tmp_path, monkeypatch, client,
                                                             accept_evidence):
    monkeypatch.setenv("MARKET_SENTIMENT_CACHE_FILE", str(tmp_path / "sentiment.json"))
    monkeypatch.setattr(sentiment, "LLM_USE_WEB_SEARCH", True)
    monkeypatch.setattr(sentiment, "get_llm_web_provider", lambda: "tavily")
    monkeypatch.setattr(sentiment, "get_llm_max_searches", lambda: 3)
    today = date.today()
    source = "https://example.com/research"

    def event(headline, days_ago, url=source):
        return dict(headline=headline, date=(today - timedelta(days=days_ago)).isoformat(),
                    equity_rationale="May affect global equities", source_url=url)

    answer = {
        "positive": [event("Older upside", 1), event("Newest upside", 0), event("Too old", 3)],
        "negative": [event("Downside driver", 1), event("Invalid source", 0, "javascript:bad")],
    }
    monkeypatch.setattr(sentiment, "_query_with_external_web_search",
                        lambda prompt, **kwargs: (json.dumps(answer), [],
                                                  [{"url": source, "text": json.dumps(answer)}]))
    limits = {"positive": 1, "negative": 5}
    sentiment.refresh_equity_market_drivers(limits, 3)
    payload = sentiment.load_equity_market_drivers()
    assert [item["headline"] for item in payload["result"]["positive"]] == ["Newest upside"]
    assert [item["headline"] for item in payload["result"]["negative"]] == ["Downside driver"]
    execution = payload["executions"][0]
    assert execution["web_provider"] == "tavily"
    assert execution["max_searches"] == 3
    assert execution["visited_urls"] == [source]
    assert sentiment.remove_sentiment_execution(sentiment.sentiment_execution_key(0, execution))
    saved = sentiment.load_equity_market_drivers()
    assert saved["executions"] == []
    assert saved["reports"] == payload["reports"]
    assert not sentiment._needs_startup_refresh(saved, latest_slot=payload["last_attempt"])
    monkeypatch.setattr(sentiment, "_query_with_external_web_search",
                        lambda prompt, **kwargs: (json.dumps(answer), [], [{"url": source}]))
    sentiment.refresh_equity_market_drivers(limits, 3)
    assert sentiment.load_equity_market_drivers()["result"] == payload["result"]
    failed = sentiment.load_equity_market_drivers()["executions"][0]
    assert failed["status"] == "Failed"
    assert failed["verification"][0]["status"] == "missing source text"

    with client.session_transaction() as session:
        session["guest_favorites"] = [{"symbol": "NVDA", "name": "NVIDIA"}]
    response = client.get("/news/market-sentiment")
    assert response.status_code == 200
    for text in (b"Newest upside", b"Downside driver",
                 b'data-symbol="NVDA"', b"news.js"):
        assert text in response.data
    assert b"General Market News" not in response.data
    assert b"sentiment-executions" not in response.data


def test_market_schedule_is_independent(monkeypatch):
    monkeypatch.setenv("WIG20_REFRESH_PERIOD", "1D")
    monkeypatch.setenv("MARKET_SENTIMENT_REFRESH_PERIOD", "1W")
    monkeypatch.setenv("MARKET_SENTIMENT_REFRESH_WEEKDAY", "friday")
    monkeypatch.setenv("MARKET_SENTIMENT_REFRESH_TIME", "18:00")
    schedule = sentiment.RefreshSchedule.from_env("MARKET_SENTIMENT_REFRESH")
    assert (schedule.period, schedule.weekday, schedule.at.hour) == ("1W", 4, 18)


def test_prose_around_fenced_json_is_accepted():
    assert sentiment._decode_answer('Here is the research:\n```json\n{"positive": [], "negative": []}\n```',
                                    ("positive", "negative")) == {"positive": [], "negative": []}


def test_verification_failure_preserves_both_replies(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_SENTIMENT_CACHE_FILE", str(tmp_path / "sentiment.json"))
    monkeypatch.setattr(sentiment, "LLM_USE_WEB_SEARCH", True)
    calls = []
    url = "https://example.com/news"

    def search(prompt, **kwargs):
        calls.append("search")
        text = f"Inflation eased on {date.today()}."
        answer = json.dumps(dict(positive=[dict(date=date.today().isoformat(), headline="Inflation eased",
                                                equity_rationale="May support equities", source_url=url)], negative=[]))
        return f"```json\n{answer}\n```", [], [{"url": url, "text": text}]

    def verify(prompt):
        assert prompt.startswith("Verify")
        calls.append("verify")
        return "not JSON"

    monkeypatch.setattr(sentiment, "_query_with_external_web_search", search)
    monkeypatch.setattr(verification, "_query_chat", verify)
    sentiment.refresh_equity_market_drivers({"positive": 5, "negative": 5}, 3)
    assert calls == ["search", "verify"]
    execution = sentiment.load_equity_market_drivers()["executions"][0]
    assert execution["status"] == "Failed"
    assert execution["detail"].startswith("Verification failed:")
    assert execution["candidate_count"] == 1
    files = execution["response_files"]
    assert json.loads((tmp_path / files["research"]).read_text())["positive"]
    archive_path = tmp_path / files["verification_original_excerpts"]
    assert archive_path.suffix == ".json"
    archive = json.loads(archive_path.read_text())
    assert archive["candidates"][0]["status"] == "invalid verifier response"
    assert archive["candidates"][0]["headline"] == "Inflation eased"
    assert json.loads((tmp_path / files["verification"]).read_text()) == {
        "positive": [{"headline": "Inflation eased", "event_date": date.today().isoformat(),
                      "status": "invalid verifier response", "original_source_url": url,
                      "verified_source_url": None, "accepted_quote": None}],
        "negative": [],
    }


def test_verification_archive_groups_evidence_and_prunes_raw_replies(tmp_path):
    original = "https://example.com/original"
    alternate = "https://example.com/alternate"
    quote = "See [this report](https://example.com/inline)."
    raw = {"stage": "alternate", "candidates": [
        dict(headline="A downside event", event_date="2026-12-21",
             reply=dict(source_url=alternate, quote=quote)),
    ]}
    diagnostics = [dict(direction="negative", headline="A downside event", date="2026-12-21",
                        status="verified", source_url=original, verified_source_url=alternate,
                        passage=quote)]
    for run in ("1", "2", "3", "4"):
        files = sentiment._archive_responses(tmp_path, run, {"verification_raw": raw}, diagnostics)
    assert json.loads((tmp_path / "verification_raw_4.json").read_text()) == raw
    assert json.loads((tmp_path / "verification_4.json").read_text()) == {
        "positive": [],
        "negative": [{"headline": "A downside event", "event_date": "2026-12-21",
                      "status": "verified", "original_source_url": original,
                      "verified_source_url": alternate, "accepted_quote": quote}],
    }
    assert set(files) == {"verification", "verification_raw"}
    assert not list(tmp_path.glob("*_1.*"))


def test_empty_final_answer_reports_specific_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_SENTIMENT_CACHE_FILE", str(tmp_path / "sentiment.json"))
    monkeypatch.setattr(sentiment, "LLM_USE_WEB_SEARCH", True)
    monkeypatch.setattr(sentiment, "_query_with_external_web_search",
                        lambda prompt, **kwargs: ("  ", [], [{"url": "https://example.com/news"}]))
    sentiment.refresh_equity_market_drivers({"positive": 5, "negative": 5}, 3)
    execution = sentiment.load_equity_market_drivers()["executions"][0]
    assert execution["status"] == "Failed"
    assert "no final answer" in execution["detail"]


def test_response_archive_retains_three_runs_without_repair(tmp_path, monkeypatch):
    cache = tmp_path / "sentiment.json"
    monkeypatch.setenv("MARKET_SENTIMENT_CACHE_FILE", str(cache))
    monkeypatch.setattr(sentiment, "LLM_USE_WEB_SEARCH", True)
    monkeypatch.setattr(sentiment, "_query_with_external_web_search",
                        lambda *args, **kwargs: ("Research prose\n\nMore prose\n", [],
                                                 [{"url": "https://example.com"}]))
    def unexpected_chat(prompt):
        raise AssertionError("Malformed research must not trigger another model call")

    monkeypatch.setattr(verification, "_query_chat", unexpected_chat)
    for _ in range(4):
        sentiment.refresh_equity_market_drivers({"positive": 1, "negative": 1}, 3)
    payload = sentiment.load_equity_market_drivers()
    assert len(payload["executions"]) == 4
    directory = tmp_path / "sentiment.responses"
    assert len(list(directory.glob("research_*.txt"))) == 3
    latest = payload["executions"][0]
    assert set(latest["response_files"]) == {"research"}
    assert (directory / latest["response_files"]["research"]).read_text() == "Research prose\n\nMore prose\n"
    assert latest["detail"].startswith("Research failed:")
    assert "Verification was not run" in latest["detail"]
    assert latest["status"] == "Failed"
    assert "responses" not in latest


def test_evidence_gate_checks_quote_provenance_and_filters_unsupported_events(monkeypatch):
    monkeypatch.setattr(verification, "fetch_article", lambda url: [])
    first = dict(headline="Inflation eased", date="2026-12-18", source_url="https://example.com/a")
    second = dict(first, headline="Rates fell", source_url="https://example.com/b")
    third = dict(first, headline="Invented event")
    quote = "Inflation eased on 2026-12-18."
    sources = {first["source_url"]: [quote], second["source_url"]: ["Rates held steady."]}
    monkeypatch.setattr(verification, "_query_chat", lambda prompt: json.dumps({index: dict(claim_quote=quote, date_quote=quote) for index in ("0", "1")}))
    execution = {}
    assert sentiment._verify_factors({"positive": [first, second, third], "negative": []},
                                     sources, execution) == {"positive": [first], "negative": []}
    assert execution["verification"][0]["accepted_quote"] == quote
    assert all(item["status"] != "verified" for item in execution["verification"][1:])


def test_verification_checks_separate_quotes_and_omits_rationale(monkeypatch):
    url = "https://example.com/release"
    event = dict(headline="Central bank raises rates", date="2026-12-18",
                 source_url=url, equity_rationale="Higher discount rates may weigh on equities.")
    claim = "The central bank raised its policy rate."
    event_date = "The decision was announced on December 18, 2026."
    checks = {"positive": [event], "negative": []}
    execution = {}
    responses = {}
    monkeypatch.setattr(verification, "_query_chat", lambda _: json.dumps({
        "0": dict(claim_quote=claim, date_quote=event_date)}))
    assert verification._verify_factors(checks, {url: [claim, event_date]}, execution, responses) == checks
    diagnostic = execution["verification"][0]
    assert diagnostic["accepted_quote"] == claim
    assert diagnostic["accepted_date_quote"] == event_date
    assert "equity_rationale" not in diagnostic
    assert "equity_rationale" not in responses["verification_original_excerpts"]["candidates"][0]
    rejected = {}
    verified = {"positive": []}
    verification._apply_verification(
        [("positive", event, [claim], {"https://example.org": [event_date]}, rejected)],
        {"0": dict(claim_quote=claim, date_quote=event_date)}, verified)
    assert rejected["status"] == "date quote not found in selected source text"
    assert verified == {"positive": []}


def test_evidence_gate_accepts_quote_from_retrieved_alternate(monkeypatch):
    fetched = []

    def fetch(url):
        fetched.append(url)
        raise OSError("unavailable")

    monkeypatch.setattr(verification, "fetch_article", fetch)
    original = "https://example.com/original"
    alternate = "https://example.com/alternate"
    event = dict(headline="Japan raises rates", date="2026-12-18", source_url=original)
    quote = "Japan raises rates on December 18, 2026."
    accepted = dict(event, headline="Japan keeps rates steady", source_url="https://example.com/steady")
    steady_quote = "Japan keeps rates steady on December 18, 2026."
    prompts = []

    def verify(prompt):
        prompts.append(json.loads(prompt.split("\n", 1)[1]))
        if len(prompts) == 1:
            return json.dumps({"1": dict(claim_quote=steady_quote, date_quote=steady_quote), "0": {"reasons": [
                "missing_quote", "missing_event_date", "missing_publication_date"]}})
        return json.dumps({"0": {"source_url": alternate, "claim_quote": quote, "date_quote": quote}})

    monkeypatch.setattr(verification, "_query_chat", verify)
    execution = {}
    responses = {}
    result = sentiment._verify_factors({"positive": [], "negative": [event, accepted]},
                                       {original: ["No details."], alternate: [quote],
                                        accepted["source_url"]: [steady_quote]}, execution, responses)
    assert result["negative"] == [accepted, dict(event, source_url=alternate)]
    assert all(not candidate["alternatives"] for candidate in prompts[0])
    assert [candidate["headline"] for candidate in prompts[1]] == [event["headline"]]
    assert prompts[1][0]["source_excerpts"] == []
    assert set(responses) == {mode.archive_key for mode in verification.VerificationMode}
    candidates = responses["verification_original_excerpts"]["candidates"]
    assert [entry["headline"] for entry in candidates] == [event["headline"], accepted["headline"]]
    assert [entry["status"] for entry in candidates] == [
        "no supporting quote returned", "verified by original excerpts"]
    assert candidates[0]["evidence_issues"] == [
        "no supporting quote", "event date not established", "article publication date unavailable"]
    assert [entry["status"] for entry in responses["verification_alternate_excerpts"]["candidates"]] == [
        "verified by alternate", "verified by original excerpts"]
    assert responses["verification_article_fetch"]["candidates"][0]["fetch_error"] == "OSError: unavailable"
    assert fetched == [original]
    assert execution["verification"][0]["article_status"] == "fetch failed"
    assert execution["verification"][0]["source_url"] == original


def test_article_pass_finds_late_evidence_without_sending_whole_page(monkeypatch):
    from server import article_evidence

    url = "https://example.com/article"
    event = dict(headline="EIA crude inventories rise 800,000 barrels", date="2026-12-18", source_url=url)
    quote = "EIA crude inventories rose 800,000 barrels in the week ended 18 December."
    html = "<article>" + "<p>Unrelated market commentary.</p>" * 500 + f"<p>{quote}</p></article>"
    monkeypatch.setattr(article_evidence, "_download", lambda requested: html)
    prompts = []

    def verify(prompt):
        batch = json.loads(prompt.split("\n", 1)[1])
        prompts.append(batch)
        if len(prompts) == 1:
            return "{}"
        passages = batch[0]["source_excerpts"]
        assert len(passages) <= 4
        assert sum(map(len, passages)) <= 6000
        assert any(quote in passage for passage in passages)
        return json.dumps({"0": dict(claim_quote=quote, date_quote=quote)})

    monkeypatch.setattr(verification, "_query_chat", verify)
    execution, responses = {}, {}
    factors = {"positive": [event], "negative": []}
    assert sentiment._verify_factors(factors, {url: ["No inventory details."]}, execution, responses) == factors
    assert len(prompts) == 2
    assert "verification_article_fetch" in responses
    assert execution["verification"][0]["evidence_stage"] == "article"


@pytest.mark.parametrize("confirmed", [True, False])
def test_partial_headline_requires_second_verdict(monkeypatch, confirmed):
    url = "https://example.com/article"
    event = dict(headline="Central bank cuts rates by 50 basis points", date="2026-12-18", source_url=url)
    quote = "The central bank lowered rates on December 18, 2026."
    narrower = "Central bank cuts rates"
    replies = iter([{"0": {"narrowed_headline": narrower, "claim_quote": quote, "date_quote": quote, "source_url": url}},
                    {"0": dict(claim_quote=quote, date_quote=quote)} if confirmed else {}])
    monkeypatch.setattr(verification, "_query_chat", lambda prompt: json.dumps(next(replies)))

    def forbidden(url):
        raise verification.ArticleHTTPError(403)

    monkeypatch.setattr(verification, "fetch_article", forbidden)
    execution, responses = {}, {}
    args = ({"positive": [event], "negative": []}, {url: [quote]}, execution, responses)
    if confirmed:
        assert sentiment._verify_factors(*args)["positive"] == [dict(event, headline=narrower)]
    else:
        with pytest.raises(verification.EvidenceError):
            sentiment._verify_factors(*args)
        article = responses["verification_article_fetch"]["candidates"][0]
        assert (article["status"], article["http_status"], article["http_reason"]) == (
            "fetch failed", 403, "Forbidden")
    original = responses["verification_original_excerpts"]["candidates"][0]
    assert original["source_excerpts"] == [quote]
    assert original["proposed_quote"] == quote
    assert original["narrowed_headline"] == narrower