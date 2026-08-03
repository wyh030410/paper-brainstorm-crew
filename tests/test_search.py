"""Literature search talks to Semantic Scholar without trusting a bad payload."""

import json
import urllib.error

import pytest

import brainstorm as bs


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _paper(**overrides):
    paper = {
        "title": "QuantVLA",
        "authors": [
            {"name": "Zhang"},
            {"name": "Li"},
            {"name": "Wang"},
            {"name": "Chen"},
        ],
        "year": 2026,
        "citationCount": 12,
        "abstract": "A" * 250,
        "url": "https://example.com/quantvla",
    }
    paper.update(overrides)
    return paper


@pytest.fixture
def cache_path(monkeypatch, tmp_path):
    path = tmp_path / "cache.json"
    monkeypatch.setattr(bs, "CACHE_FILE", str(path))
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    return path


def test_year_filter_is_normalized_and_cached(monkeypatch, cache_path):
    calls = []

    def fake_urlopen(req, timeout=15):
        calls.append(req.full_url)
        assert req.get_header("X-api-key") is None
        return _Response({"data": [_paper()]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    first = bs.search_papers("quantization VLA", max_results=5, year_range="2024 - 2026")
    second = bs.search_papers("quantization VLA", year_range="2024-2026")
    assert first == second
    assert calls == [calls[0]]
    assert "year=2024-2026" in calls[0]
    assert "Zhang, Li, Wang et al." in first
    assert "A" * 200 in first
    assert cache_path.is_file()


def test_api_key_is_sent_when_configured(monkeypatch, cache_path):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "ss-test")

    def fake_urlopen(req, timeout=15):
        assert req.get_header("X-api-key") == "ss-test"
        return _Response({"data": [_paper(authors=[{"name": "Zhang"}])]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    text = bs.search_papers("quantization VLA", max_results=1)
    assert "Authors: Zhang" in text
    assert "et al." not in text


def test_invalid_year_range_does_not_call_the_api(monkeypatch, cache_path):
    def fake_urlopen(req, timeout=15):
        raise AssertionError("API should not be called")

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    text = bs.search_papers("quantization VLA", year_range="2026-2024")
    assert "starts after it ends" in text
    assert not cache_path.exists()


def test_bare_year_is_not_sent(monkeypatch, cache_path):
    """A filter without a dash was already ignored. Keep that."""

    def fake_urlopen(req, timeout=15):
        assert "year=" not in req.full_url
        return _Response({"data": []})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    text = bs.search_papers("quantization VLA", year_range="2024")
    assert text.startswith("No papers found")


def test_rate_limit_retries_then_succeeds(monkeypatch, cache_path):
    sleeps = []
    calls = {"n": 0}

    def fake_sleep(seconds):
        sleeps.append(seconds)

    def fake_urlopen(req, timeout=15):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.HTTPError(
                req.full_url, 429, "rate", hdrs=None, fp=None
            )
        return _Response({"data": [_paper()]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    # search_papers imports time inside the function and calls time.sleep.
    import time
    monkeypatch.setattr(time, "sleep", fake_sleep)

    text = bs.search_papers("quantization VLA")
    assert "QuantVLA" in text
    assert calls["n"] == 3
    assert sleeps == [2, 4]


def test_malformed_payload_and_authors_do_not_raise(monkeypatch, cache_path):
    payloads = iter([
        [],
        {"data": [{"title": "Only", "authors": [{"id": "1"}, "nope", {"name": "Ada"}]}]},
    ])

    def fake_urlopen(req, timeout=15):
        return _Response(next(payloads))

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    failed = bs.search_papers("first query")
    assert "unexpected response" in failed
    assert not cache_path.exists()
    ok = bs.search_papers("second query")
    assert "Authors: Ada" in ok


def test_corrupt_cache_is_ignored(monkeypatch, cache_path):
    cache_path.write_text("{", encoding="utf-8")

    def fake_urlopen(req, timeout=15):
        return _Response({"data": [_paper(title="Fresh")]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    assert "Fresh" in bs.search_papers("quantization VLA")


def test_max_results_is_clamped_and_must_be_an_integer(monkeypatch, cache_path):
    seen = {}

    def fake_urlopen(req, timeout=15):
        seen["url"] = req.full_url
        return _Response({"data": [_paper()]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    bs.search_papers("quantization VLA", max_results=50)
    assert "limit=10" in seen["url"]
    assert "integer" in bs.search_papers("quantization VLA", max_results="many")


def test_blank_query_does_not_call_the_api(monkeypatch, cache_path):
    def fake_urlopen(req, timeout=15):
        raise AssertionError("API should not be called")

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    assert "non-empty" in bs.search_papers("   ")
    assert "non-empty" in bs.search_papers("")
    assert not cache_path.exists()


def test_padded_query_shares_the_cache_entry(monkeypatch, cache_path):
    calls = []

    def fake_urlopen(req, timeout=15):
        calls.append(req.full_url)
        return _Response({"data": [_paper()]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    bs.search_papers("  quantization VLA  ")
    bs.search_papers("quantization VLA")
    assert len(calls) == 1


def test_unicode_dash_year_range_normalizes():
    assert bs.semantic_scholar_year("2024\u20132026") == "2024-2026"
    assert bs.semantic_scholar_year("2024\u20142026") == "2024-2026"


def test_bool_max_results_is_rejected(monkeypatch, cache_path):
    def fake_urlopen(req, timeout=15):
        raise AssertionError("API should not be called")

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    assert "integer" in bs.search_papers("quantization VLA", max_results=True)


def test_gateway_error_is_retried(monkeypatch, cache_path):
    calls = {"n": 0}

    def fake_urlopen(req, timeout=15):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "unavailable", hdrs=None, fp=None)
        return _Response({"data": [_paper(title="After retry")]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    import time
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    assert "After retry" in bs.search_papers("quantization VLA")
    assert calls["n"] == 2


def test_string_author_names_are_listed(monkeypatch, cache_path):
    def fake_urlopen(req, timeout=15):
        return _Response({"data": [_paper(authors=["Zhang", "Li"])]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    assert "Authors: Zhang, Li" in bs.search_papers("quantization VLA")


def test_search_cache_drops_the_oldest_entry(monkeypatch, cache_path):
    monkeypatch.setattr(bs, "SEARCH_CACHE_MAX_ENTRIES", 2)
    titles = iter(["One", "Two", "Three"])

    def fake_urlopen(req, timeout=15):
        return _Response({"data": [_paper(title=next(titles))]})

    monkeypatch.setattr(bs.urllib.request, "urlopen", fake_urlopen)
    bs.search_papers("query one")
    bs.search_papers("query two")
    bs.search_papers("query three")
    stored = cache_path.read_text(encoding="utf-8")
    assert "One" not in stored
    assert "Two" in stored
    assert "Three" in stored
