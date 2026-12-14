import pytest
from types import SimpleNamespace

from server.diagnostics import diagnostics_lock, execution_status, read_records, record_key, search_hosts, write_records
from server.diagnostics import answer_chunks
from server import session as stats


@pytest.mark.parametrize('has_wig20', [True, False])
@pytest.mark.parametrize('status, detail', [('Success', '2 positive, 0 negative'),
                                           ('Failed', 'No final answer.')])
def test_diagnostics_lists_sentiment_in_shared_table(client, monkeypatch, tmp_path, has_wig20, status, detail):
    path = tmp_path / 'wig20.jsonl'
    if has_wig20:
        write_records(path, [{'model': 'wig-model', 'requested_at': '2026-12-05T10:00:00',
                              'answer': '[]'}])
    monkeypatch.setattr(stats.wig20, 'DIAGNOSTICS_LOG_FILE', str(path))
    item = {'model': 'sentiment-model', 'requested_at': '2026-12-06T10:00:00',
            'status': status, 'detail': detail}
    monkeypatch.setattr(stats, 'load_equity_market_drivers', lambda: {'executions': [item]})
    key = f'sentiment-{record_key(0, item)}'
    with client.application.test_request_context(f'/ai-diagnostics?entry={key}'):
        from flask import g
        g._login_user = SimpleNamespace(name='Admin', is_authenticated=True, is_admin=lambda: True)
        html = stats.ai_diagnostics()
    assert '>Sentiment<' in html
    assert 'No manual review required' in html
    assert 'sentiment-model' in html
    table, details = html.split('id="execution-details"', 1)
    assert f'<td>{status}</td>' in table
    assert detail not in table
    assert 'No manual review required' not in table
    assert f'<p>{detail}</p>' in details
    assert 'value="remove"' in details
    assert 'value="validate"' not in details
    assert 'Not recorded' in details
    assert f'entry={key}' in table
    assert 'aria-current="true"' in table
    if has_wig20:
        assert html.index('>Sentiment<') < html.index('>WIG 20 search</a>')
        assert 'data-diagnostics-entry' in html
    else:
        assert 'No AI executions' not in html


def test_answer_chunks_preserve_tickers_and_raw_text():
    answer = ' ["PKO.WA","PKN.WA", "item,with comma"] '
    assert answer_chunks(answer) == [' ["PKO.WA",', '"PKN.WA",', ' "item,with comma"] ']
    assert answer_chunks('Ordinary answer\nSecond line') == ['Ordinary answer\nSecond line']


@pytest.mark.parametrize(('record', 'expected'), [
    ({'ticker_count': 20}, 'Invalid'),
    ({'answer': '  ', 'validated': True}, 'Invalid'),
    ({'answer': '[]', 'ticker_count': 19}, 'Incorrect'),
    ({'answer': '[]', 'ticker_count': 20, 'repeated_tickers': ['PKO']}, 'Incorrect'),
    ({'answer': 'not JSON', 'json_ok': False}, 'Incorrect'),
    ({'answer': '[]', 'format_issues': ['bad'], 'validated': True}, 'Incorrect'),
    ({'answer': '[...]', 'ticker_count': 20}, 'Unrevised'),
    ({'answer': '[...]', 'ticker_count': 20, 'validated': True}, 'Validated'),
])
def test_execution_status(record, expected):
    assert execution_status(record)[0] == expected


def test_review_preserves_other_records(tmp_path):
    path = tmp_path / 'diagnostics.jsonl'
    path.write_text('{\n  "model": "legacy"\n}\n\n{"model":"new","answer":"[]"}\n')
    with diagnostics_lock(path):
        records = read_records(path)
        previous_key = record_key(1, records[1])
        records[1]['validated'] = True
        write_records(path, records)
        assert read_records(path) == [{'model': 'legacy'}, {'model': 'new', 'answer': '[]', 'validated': True}]
        assert record_key(1, records[1]) != previous_key
        write_records(path, records[1:])
        assert read_records(path) == records[1:]


def test_hosts_are_normalized_and_deduplicated():
    assert search_hosts({
        'visited_urls': ['https://www.Example.com/a', 'http://example.com:8080/b', 'https://[bad'],
        'cited_urls': ['example.com/c', 'https://news.example.com/'],
    }) == ['example.com', 'news.example.com']