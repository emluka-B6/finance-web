"""Bounded article retrieval and local passage selection for verification."""
import http.client
import ipaddress
import re
import socket
from datetime import date
from html.parser import HTMLParser
from http import HTTPStatus
from urllib.parse import urlsplit


# Match whole tokens: numbers with at least two digits (including 800,000 and
# 423.3), or runs of at least three word characters (letters, digits, underscores).
_PASSAGE_TOKEN_RE = re.compile(r"\b(?:\d[\d,.]*\d|\w{3,})\b")


class _ArticleText(HTMLParser):
    _ignored = {"script", "style", "nav", "footer", "aside", "noscript", "template"}
    _blocks = {"p", "div", "section", "article", "li", "br", "time", "h1", "h2", "h3", "td"}

    def __init__(self):
        super().__init__()
        self.hidden = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self._ignored:
            self.hidden.append(tag)
        if not self.hidden and tag in self._blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.hidden and tag == self.hidden[-1]:
            self.hidden.pop()
        if not self.hidden and tag in self._blocks:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data.replace("\n", " "))


def _open_public_connection(parsed):
    port = 443 if parsed.scheme == "https" else 80
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or
            parsed.username is not None or parsed.port not in {None, port}):
        raise ValueError("Unsupported article URL")
    addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    ips = [ipaddress.ip_address(entry[4][0]) for entry in addresses]
    if not ips or any(not ip.is_global or ip.is_multicast for ip in ips):
        raise ValueError("Article destination is not public")
    connection_type = http.client.HTTPSConnection if port == 443 else http.client.HTTPConnection
    connection = connection_type(parsed.hostname, port, timeout=3)
    # Connect to the validated address without resolving the hostname again.
    # HTTPS still uses the original hostname for TLS verification.
    connection._create_connection = lambda address, timeout, source_address: socket.create_connection(
        (str(ips[0]), port), timeout, source_address)
    return connection


class ArticleHTTPError(ValueError):
    def __init__(self, status):
        self.status = status
        try:
            self.reason = HTTPStatus(status).phrase
        except ValueError:
            self.reason = "Unknown status"
        super().__init__(f"HTTP {status} {self.reason}")


def _read_html(response):
    # Redirects are deliberately not followed.
    if response.status != 200:
        raise ArticleHTTPError(response.status)
    if response.headers.get_content_type() not in {
        "text/html", "application/xhtml+xml",
    }:
        raise ValueError("Expected a successful HTML response")
    limit = 512 * 1024
    data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Article exceeds response size limit")
    return data.decode(response.headers.get_content_charset() or "utf-8", errors="replace")


def _download(url):
    parsed = urlsplit(url)
    connection = _open_public_connection(parsed)
    try:
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        connection.request("GET", path, headers={"Accept": "text/html"})
        return _read_html(connection.getresponse())
    finally:
        connection.close()


def fetch_article(url):
    parser = _ArticleText()
    parser.feed(_download(url))
    parser.close()
    return [text for part in "".join(parser.parts).splitlines() if (text := " ".join(part.split()))]


def rank_passages(paragraphs, headline, event_date):
    def terms(text):
        return set(_PASSAGE_TOKEN_RE.findall(text.casefold()))

    day = date.fromisoformat(event_date)
    query = terms(headline) | terms(f"{day.year} {day.day} {day:%B %b}")
    query.add(str(day.day))
    windows = []
    for index, paragraph in enumerate(paragraphs):
        text = " ".join(paragraphs[max(0, index - 1):index + 2]) if len(paragraph) < 650 else paragraph
        for start in range(0, len(text), 1000):
            passage = text[start:start + 1500].strip()
            score = sum(3 if term[0].isdigit() else 1 for term in terms(passage) & query)
            if score:
                windows.append((score, passage))
            if start + 1500 >= len(text):
                break
    ranked = dict.fromkeys(passage for _, passage in sorted(windows, key=lambda pair: -pair[0]))
    return list(ranked)[:4]