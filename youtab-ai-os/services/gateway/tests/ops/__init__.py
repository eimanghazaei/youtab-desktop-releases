"""Tests for ops tooling (dry-run scripts, deploy harness, etc.).

These tests guard the operational scripts in ``scripts/ops/`` against
discipline drift. Specifically, ``test_dry_run_scripts.py`` enforces that
every new ``dry_run_*.sh`` script sources the shared fail-loud helpers,
preventing the "silent partial schema-load -> false-green dry-run" defect
class documented in ``docs/progress/PHASE_06_7_GUARDS_AND_DEFECTS.md`` §7.
"""
