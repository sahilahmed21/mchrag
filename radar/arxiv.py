"""Fetch and parse arXiv metadata. Writes nothing. Everything received is untrusted data."""
import http.client
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import NamedTuple

URL = "https://export.arxiv.org/api/query?"
PAGE = 500
DELAY = 3.0                 # seconds before every request, so back-to-back runs stay polite too
RETRIES = 3
MAX_BYTES = 50_000_000
ATOM = "{http://www.w3.org/2005/Atom}"
TOTAL = "{http://a9.com/-/spec/opensearch/1.1/}totalResults"
CATEGORY = re.compile(r"[a-z]+(-[a-z]+)*(\.[A-Za-z]+(-[a-z]+)?)?")
ID = re.compile(r"https?://arxiv\.org/abs/([a-z.\-]+/\d{7}|\d{4}\.\d{4,5})v(\d{1,4})", re.I)
STAMP = "%Y-%m-%dT%H:%M:%SZ"


class Paper(NamedTuple):
    arxiv_id: str           # without the version
    version: int
    title: str
    abstract: str
    authors: str
    created: str            # first submission, 2026-01-31T12:00:00Z
    updated: str            # this version
    categories: list


def check_category(category):
    if not CATEGORY.fullmatch(category):
        raise ValueError(f"not an arXiv category: {category!r}")
    return category


def parse(data):
    """An Atom feed -> (totalResults, [Paper]). Raises ValueError on anything unexpected."""
    # no DTD, so no entity tricks; NUL also rules out UTF-16/32, which would hide the marker
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data or b"\0" in data:
        raise ValueError("feed has a DTD or is not UTF-8")
    try:
        root = ET.fromstring(data)
        total = int(root.findtext(TOTAL))
    except (ET.ParseError, TypeError) as e:
        raise ValueError(f"bad feed: {e}") from e
    papers = []
    for e in root.findall(ATOM + "entry"):
        text = lambda tag: " ".join((e.findtext(ATOM + tag) or "").split())
        match = ID.fullmatch(text("id"))
        created, updated, title = text("published"), text("updated"), text("title")
        if not match or not title:
            raise ValueError(f"bad entry: {text('id')[:200]!r} {text('summary')[:200]!r}")
        for stamp in (created, updated):
            datetime.strptime(stamp, STAMP)
        papers.append(Paper(
            match[1], int(match[2]), title, text("summary"),
            ", ".join(" ".join((a.findtext(ATOM + "name") or "").split()) for a in e.findall(ATOM + "author")),
            created, updated,
            [c for c in (x.get("term", "") for x in e.findall(ATOM + "category")) if CATEGORY.fullmatch(c)]))
    return total, papers


def http_get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "research-radar/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("response too large")
    return data


def _page(category, since, start, get, size):
    url = URL + urllib.parse.urlencode({
        "search_query": f"cat:{category} AND lastUpdatedDate:[{since} TO 999912312359]",
        "sortBy": "lastUpdatedDate", "sortOrder": "ascending", "start": start, "max_results": size})
    for attempt in range(RETRIES + 1):
        time.sleep(DELAY * (1 + 3 * attempt))
        try:
            total, papers = parse(get(url))
            if not papers and total > start:    # the API does this now and then
                raise ValueError("empty page")
            return total, papers
        except (OSError, ValueError, http.client.HTTPException):
            if attempt == RETRIES:
                raise


def pages(category, since, get=http_get, size=PAGE):
    """Yield lists of papers in `category` updated at or after `since` (YYYYMMDDHHMM), oldest update first.
    The next request starts at the last timestamp seen, so a revision made meanwhile cannot shift a paper
    past the offset."""
    check_category(category)
    start = 0
    while True:
        total, papers = _page(category, since, start, get, size)
        if papers:
            yield sorted(papers, key=lambda p: (p.updated, p.arxiv_id))
        if start + len(papers) >= total:
            return
        last = max(p.updated for p in papers)
        last = re.sub(r"\D", "", last)[:12]
        if last > since:
            since, start = last, 0
        else:
            start += len(papers)
