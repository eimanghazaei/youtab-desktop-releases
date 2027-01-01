"""A revision id must fit the column Alembic stores it in.

``alembic_version.version_num`` starts as ``character varying(32)`` and is
widened to 64 by revision ``0094_reflection_grant_consumption``. A revision
that exceeds the storage width active at its point in the chain passes
every local check, every import, and every test — and then fails on the INSERT
that records the revision, which happens **after** the migration body has run.
On a data migration that means the rows have already moved and the version has
not, so the deploy fails and the next run tries the whole thing again.

It has happened twice in one evening in this repository: once at forty
characters, and once at forty-one, by the same author, hours apart. Naming is
not the sort of mistake that reviews catch, so it is checked here.

The four ids already over the limit are frozen below. They are historical and
not being changed; each would fail the same way if it were ever the head being
stamped, which is worth knowing rather than quietly tolerating.
"""

from __future__ import annotations

import re
from pathlib import Path

VERSIONS = Path(__file__).resolve().parents[2] / "alembic/versions"

#: Storage widths before and after the explicit 0094 widening migration.
LEGACY_LIMIT = 32
CURRENT_LIMIT = 64
WIDENING_REVISION = "0094_reflection_grant_consumption"

#: Over the limit before this test existed. Frozen, not forgiven: nothing may
#: join this list, and any of these would break on `alembic stamp head`.
KNOWN_TOO_LONG = {
    "0013_drop_legacy_users_username_key",
    "0018_phase_5f_admin_safety_controls",
    "0021_webauthn_credentials_and_challenges",
    "0024_timeline_intelligence_engine",
}

REVISION_RE = re.compile(r'^revision = "([^"]+)"', re.MULTILINE)


def revision_ids() -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(VERSIONS.glob("*.py")):
        match = REVISION_RE.search(path.read_text(encoding="utf-8"))
        if match:
            found[match.group(1)] = path.name
    return found


def test_no_new_revision_id_is_too_long_to_store():
    ids = revision_ids()
    assert ids, "no revisions were found; the scan is looking in the wrong place"

    assert ids.get(WIDENING_REVISION) == "0094_reflection_grant_consumption.py"

    offenders = {
        revision: filename
        for revision, filename in ids.items()
        if len(revision)
        > (CURRENT_LIMIT if revision[:4].isdigit() and int(revision[:4]) >= 94 else LEGACY_LIMIT)
        and revision not in KNOWN_TOO_LONG
    }

    assert not offenders, (
        "these revision ids do not fit alembic_version.version_num "
        "at the point where Alembic records them:\n  "
        + "\n  ".join(
            f"{revision} ({len(revision)} chars) in {filename}"
            for revision, filename in sorted(offenders.items())
        )
        + "\n\nThe INSERT that records the revision runs AFTER the migration "
        "body, so a long id fails once the data has already moved. Shorten it."
    )


def test_the_frozen_list_is_still_accurate():
    """A stale exception list is an exception nobody notices.

    If one of these is renamed or removed, this fails and the entry goes with
    it — rather than sitting there granting permission to a revision that no
    longer exists.
    """
    ids = revision_ids()

    missing = KNOWN_TOO_LONG - set(ids)
    assert not missing, (
        f"these are listed as known-too-long but no longer exist: {sorted(missing)}. "
        "Remove them from KNOWN_TOO_LONG."
    )

    now_short = {r for r in KNOWN_TOO_LONG if len(r) <= LEGACY_LIMIT}
    assert not now_short, f"these now fit and no longer need an exception: {sorted(now_short)}"
