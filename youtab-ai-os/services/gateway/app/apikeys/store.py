# In-memory placeholder store. Keyed by the API key string; the record shape
# is owned by whichever service populates it, so the value stays `object`
# (stricter than Any) until a real reader pins it down.
API_KEYS: dict[str, object] = {}
