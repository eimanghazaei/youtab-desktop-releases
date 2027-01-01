"""Retired direct-vector compatibility boundary.

Qdrant is a projection of governed PostgreSQL Memory.  Keeping importable
names gives old deployments a truthful failure during a rolling upgrade while
preventing either legacy entry point from creating or reading an authority
shadow.
"""


class DirectVectorAuthorityRemovedError(RuntimeError):
    """A caller attempted to treat a rebuildable projection as durable truth."""


def store_memory(tenant_id: str, user_id: str, text: str) -> None:
    del tenant_id, user_id, text
    raise DirectVectorAuthorityRemovedError(
        "direct Qdrant writes are disabled; use the governed MemoryBus"
    )


def search_memory(tenant_id: str, user_id: str, query: str) -> list[dict[str, object]]:
    del tenant_id, user_id, query
    raise DirectVectorAuthorityRemovedError(
        "direct Qdrant recall is disabled; use governed Memory recall"
    )


__all__ = ["DirectVectorAuthorityRemovedError", "search_memory", "store_memory"]
