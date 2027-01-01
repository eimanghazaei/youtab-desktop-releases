"""SCALE-02 worker lifecycle runtime.

Deep readiness (``readiness``) and leader/singleton + task-supervision
primitives (``worker_supervisor``) for separating background loops from the
request Gateway. Migration-free; nothing here is on the default request path
until explicitly wired in.
"""
