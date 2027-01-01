"""SSRF-safe client for the Brave Web Search API.

Design mirrors :mod:`app.files.mineru_client`: a thin, synchronous client whose
target host is a FIXED constant (not env, not a request field), that disables
environment proxies, bounds every call by a timeout and the response body by a
byte ceiling, and maps every failure to a short, stable ``code`` so no upstream
detail or the subscription token can ever reach the caller path.

Why Brave: the Owner chose it for cost/quality. The Web Search API is a paid,
official endpoint (no scraping), so using it respects site terms and robots
policy by construction — the legal-compliance property the Owner asked for is a
consequence of calling the sanctioned API rather than crawling.

Security / OWASP:
* **A10 SSRF** — the endpoint is the module constant :data:`_ENDPOINT`; the only
  operator input is the API key. There is no code path that sends a request to a
  user- or config-supplied URL. ``trust_env=False`` also ignores ``*_PROXY``.
* **A02/A09** — the ``X-Subscription-Token`` is sent in a header, never logged;
  failures log only a stable ``code`` and the HTTP status class, never the body,
  the token, or the query text.
* **A04/LLM04** — query length, result count and response bytes are all capped
  so one turn cannot issue an unbounded or costly request.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import httpx

_log = logging.getLogger("app.websearch.brave_client")

# FIXED target. Not configurable — see the SSRF note in the module docstring.
_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

# Brave rejects q longer than 400 chars / 50 words; truncate defensively by BOTH
# so a huge pasted turn cannot form a giant query and a query under the char cap
# but over the word cap is not rejected upstream (then silently answered without
# fresh results). Result count is hard-capped independently of the caller.
_MAX_QUERY_CHARS = 380
_MAX_QUERY_WORDS = 50
_MAX_COUNT = 10
# Ceiling on the JSON body we will read, so a misbehaving/huge response cannot be
# buffered whole into memory.
_MAX_RESPONSE_BYTES = 2_000_000
# Cap on any single HTTP call regardless of the caller's budget.
_MAX_REQUEST_SECONDS = 15


class WebSearchError(Exception):
    """Brave search could not be completed (unreachable, timed out, upstream
    failure, or a malformed/empty result).

    Carries a short stable ``code`` so the caller can degrade without leaking any
    upstream detail or the subscription token.
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class SearchResult:
    """One web result, reduced to the fields a model needs to answer + cite."""

    title: str
    url: str
    description: str


def _cap_query(query: str) -> str:
    """Bound a query by BOTH Brave limits: 380 chars and 50 words.

    Char-only truncation let a query under 380 chars but over 50 words reach
    Brave and be rejected, so the turn fell back to an answer with no fresh
    results. Capping words too keeps the query servable.
    """
    q = query.strip()[:_MAX_QUERY_CHARS]
    words = q.split()
    if len(words) > _MAX_QUERY_WORDS:
        q = " ".join(words[:_MAX_QUERY_WORDS])
    return q


def brave_search(
    *,
    query: str,
    api_key: str,
    count: int,
    timeout_seconds: float,
) -> list[SearchResult]:
    """Return up to ``count`` Brave web results for ``query``.

    ``api_key`` is the operator's ``BRAVE_SEARCH_API_KEY``. Raises
    :class:`WebSearchError` on any failure or empty result. Never raises the raw
    httpx error (which can contain the token in a header repr) to the caller.
    """
    q = _cap_query(query or "")
    if not q:
        raise WebSearchError("web_search_empty_query", "No query to search.")
    if not api_key:
        raise WebSearchError("web_search_unconfigured", "Web search is not configured.")
    if timeout_seconds <= 0:
        raise WebSearchError("web_search_timeout", "Web search timed out.")
    # Clamp to the hard per-request ceiling: an operator's WEB_SEARCH_TIMEOUT_SECONDS
    # must never let one stalled Brave request hold the chat turn (before SSE
    # headers) longer than _MAX_REQUEST_SECONDS.
    timeout_seconds = min(float(timeout_seconds), float(_MAX_REQUEST_SECONDS))
    n = max(1, min(int(count), _MAX_COUNT))

    params = {
        "q": q,
        "count": str(n),
        # Guardrail: filter adult content at the source (legal/safety).
        "safesearch": "moderate",
        # Trim payload: we only render title/url/description, so ask Brave to
        # drop the heavy extra result families we never use.
        "result_filter": "web",
    }
    headers = {
        # identity, not gzip: we stream the body with a hard byte ceiling, and a
        # compressed body would expand PAST that ceiling while decoding. Reading
        # identity bytes makes the cap effective on real memory use.
        "Accept": "application/json",
        "Accept-Encoding": "identity",
        "X-Subscription-Token": api_key,
    }
    try:
        with httpx.Client(timeout=_MAX_REQUEST_SECONDS, trust_env=False) as client:
            # Stream + bounded read: never buffer more than _MAX_RESPONSE_BYTES,
            # so an unexpectedly large response cannot balloon worker memory.
            with client.stream(
                "GET", _ENDPOINT, params=params, headers=headers, timeout=timeout_seconds
            ) as resp:
                if resp.status_code == 429:
                    # Rate-limited / quota: a distinct code so the caller can log
                    # it without treating it as a hard outage.
                    raise WebSearchError("web_search_rate_limited", "Web search is rate limited.")
                resp.raise_for_status()
                buf = bytearray()
                for chunk in resp.iter_raw(chunk_size=8192):
                    buf.extend(chunk[: _MAX_RESPONSE_BYTES - len(buf)])
                    if len(buf) >= _MAX_RESPONSE_BYTES:
                        break
            data = json.loads(bytes(buf).decode("utf-8", "replace"))
    except WebSearchError:
        raise
    except httpx.TimeoutException as exc:
        _log.warning("web_search request timed out: %s", type(exc).__name__)
        raise WebSearchError("web_search_timeout", "Web search timed out.") from exc
    except httpx.HTTPError as exc:
        # Log the exception TYPE only — never its string (can contain the header
        # repr with the token) and never the response body.
        _log.warning("web_search request failed: %s", type(exc).__name__)
        raise WebSearchError("web_search_unavailable", "Web search is unavailable.") from exc
    except ValueError as exc:  # JSON decode
        _log.warning("web_search returned non-JSON: %s", type(exc).__name__)
        raise WebSearchError(
            "web_search_bad_response", "Web search returned a bad response."
        ) from exc

    results = _parse(data, limit=n)
    if not results:
        raise WebSearchError("web_search_no_results", "Web search returned no results.")
    return results


def _parse(data: object, *, limit: int) -> list[SearchResult]:
    """Extract ``web.results[]`` -> SearchResult, defensively.

    Every field is coerced to a bounded string; a malformed entry is skipped
    rather than trusted, so a compromised/odd upstream shape cannot inject an
    unbounded or non-string value into the prompt.
    """
    out: list[SearchResult] = []
    if not isinstance(data, dict):
        return out
    web = data.get("web")
    entries = web.get("results") if isinstance(web, dict) else None
    if not isinstance(entries, list):
        return out
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        url = str(entry.get("url") or "").strip()
        # Only accept http(s) result URLs; a non-web scheme has no place in a
        # citation and could be a client-side vector if rendered.
        if not url.startswith(("https://", "http://")):
            continue
        title = str(entry.get("title") or "").strip()[:200]
        description = str(entry.get("description") or "").strip()[:500]
        out.append(SearchResult(title=title or url, url=url[:1000], description=description))
        if len(out) >= limit:
            break
    return out


__all__ = ["SearchResult", "WebSearchError", "brave_search"]
