"""P1-S3 / WP-G-02 deterministic C1/C2/C3 smoke harness."""

from .harness import run_deterministic_smoke, run_harness_once
from .models import C2AdmissionEvidence, EvidenceBundleStub

__all__ = [
    "C2AdmissionEvidence",
    "EvidenceBundleStub",
    "run_deterministic_smoke",
    "run_harness_once",
]
