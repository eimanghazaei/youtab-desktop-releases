"""Knowledge fabric (WP-13): provider-neutral knowledge domains + sharing.

This package defines the domain/ownership/sharing contract that every Agent and
Simorgh knowledge store is scoped by. It is deliberately provider-neutral: it
does not import Qdrant, any graph backend, or LightRAG. Storage adapters and the
federation fabric depend on this contract, never the reverse.
"""
