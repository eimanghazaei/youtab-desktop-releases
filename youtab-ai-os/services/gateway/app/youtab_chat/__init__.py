"""Phase 7.U Layer 1 — youtab_chat portable chat backend.

Per ADR 0017 + PHASE_07_U_DESIGN.md, this is a host-agnostic portable module
implementing the platform's first user-facing surface of the Phase-6
cognitive substrate. Embeddable by at least two hosts (standalone Youtab +
YoutabSocial via Phase 7.5 Fact integration).

7.U.1 lands: migration 0032 (3 tables) + migration 0033 (flag CHECK
extension) + ORM models + limits constants + flag registration. No
endpoint, no executor, no streaming, no persistence repositories — those
land in 7.U.2 through 7.U.5. Layer 1 ships personality-less per bind 4.

The flag ``youtab_chat_enabled`` defaults False for every tenant; the
substrate is dormant by flag until 7.U.7's smoke matrix.
"""
