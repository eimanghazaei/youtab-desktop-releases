"""Test-only mock executors for the Layer-1 chat suite.

Files in this package are NEVER imported from production code paths
(operator Q-NEW lock 2026-06-10). The leading-underscore directory name
also signals "implementation detail of the test suite, not test source"
so pytest does not attempt to collect any contained ``test_*.py``
(there are none here either way).
"""
