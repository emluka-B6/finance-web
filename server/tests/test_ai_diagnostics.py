import pytest

from server.diagnostics import diagnostics_lock, execution_status, read_records, record_key, search_hosts, write_records
from server.diagnostics import answer_chunks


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