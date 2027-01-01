"""Fresh-web retrieval for the Chat surface (Brave Search).

Two modules:
* :mod:`app.websearch.brave_client` — the thin, SSRF-safe HTTP client.
* :mod:`app.websearch.augment` — turns a query into a data-only, cited context
  block injected into the chat prompt (the retrieval-augmentation path), and the
  single ``is_web_search_available`` capability flag.

The heavier, multi-step web work (browsing, follow-up searches) is the Agent
Runtime's job and is reached by delegation, not from here.
"""
