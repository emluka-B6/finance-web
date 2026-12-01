"""Read and review the shared WIG20 diagnostics log."""
import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from pathlib import Path
from urllib.parse import urlsplit


@contextmanager
def diagnostics_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + '.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        yield


def read_records(path):
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return []
    decoder = json.JSONDecoder()
    records = []
    offset = 0
    while offset < len(text):
        if text[offset].isspace():
            offset += 1
            continue
        record, offset = decoder.raw_decode(text, offset)
        if not isinstance(record, dict):
            raise ValueError('Expected a diagnostics object')
        records.append(record)
    return records


def write_records(path, records):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     delete=False) as output:
        temporary = Path(output.name)
        try:
            for record in records:
                output.write(json.dumps(record, indent=2) + '\n\n')
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def record_key(index, record):
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return f'{index}-{digest}'


def execution_status(record):
    answer = record.get('answer')
    if not isinstance(answer, str) or not answer.strip():
        return 'Invalid', 'No answer was recorded.'

    issues = []
    count = record.get('ticker_count')
    if record.get('json_ok') is False or record.get('json_error'):
        issues.append('The answer could not be parsed as a ticker list.')
    if record.get('count_mismatch') or (count is not None and count != 20):
        issues.append(f'Expected 20 tickers; found {count}.' if count is not None else 'Expected 20 tickers.')
    if record.get('repeated_tickers'):
        issues.append('The answer contains duplicate tickers.')
    if record.get('format_issues'):
        issues.append('Some tickers did not match the expected format.')
    if issues:
        return 'Incorrect', ' '.join(issues)
    if record.get('validated'):
        return 'Validated', 'Reviewed and marked valid.'
    return 'Unrevised', 'Awaiting manual review.'


def answer_chunks(answer):
    """Preserve the raw answer, allowing breaks after JSON string separators."""
    if '\n' in answer or '\r' in answer:
        return [answer]
    string = r'"(?:[^"\\]|\\.)*"'
    if not re.fullmatch(rf'\s*\[\s*{string}(?:\s*,\s*{string})*\s*\]\s*', answer):
        return [answer]
    offsets = [0, *(match.end() for match in re.finditer(rf'{string}\s*,', answer)), len(answer)]
    return [answer[start:end] for start, end in zip(offsets, offsets[1:])]


def search_hosts(record):
    hosts = set()
    for field in ('visited_urls', 'cited_urls'):
        for url in record.get(field) or []:
            if not isinstance(url, str):
                continue
            try:
                host = urlsplit(url if '://' in url or url.startswith('//') else '//' + url).hostname
            except ValueError:
                continue
            if host:
                hosts.add(host.lower().removeprefix('www.').rstrip('.'))
    return sorted(hosts - {''})