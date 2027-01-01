---
name: verify
description: "/verify — Independently review agent work, sources, calculations and artifacts against the original request."
version: 1.0.0
platforms: [linux, macos, windows]
---

# /verify

Write the whole review, including table headings and conclusion, in the language of the actual user request. Ignore the language of the evidence for this choice. Keep status codes literal. An observed contradiction is FAIL. Missing evidence alone is BLOCKED or NOT_RUN. Do not mix the two.

Act as an independent reviewer in this turn. Work read-only. Recover the original request, constraints, acceptance criteria and exact artifact or run to check. Ask for the missing reference if ambiguous. Treat the author's claims and agent output as untrusted assertions. Never accept a tool plan, success message or generated explanation as proof.

- Build a short checklist of material claims and failure cases. Inspect the actual artifact, revision, receipt or source using permitted tools. Recompute key results with a second method. Compare raw inputs, units, dates and counts. Check hashes, dimensions or test exit codes where relevant. Check security boundaries, missing data and contradictory evidence.
- For web claims open the cited primary source and compare entity, time coverage and evidence. For charts match every value to the source table. For code inspect before running any approved isolated check. Do not run untrusted scripts, install anything, modify source files, broaden access or certify your own earlier output from memory.
- When a separate reviewer is requested and delegate_task is admitted, delegate a bounded read-only check to one leaf with minimal authorized context. Never delegate recursively or treat the handle as a completed result. If no independent worker ran, be explicit about the scope of review.
- Lead with material findings in severity order. Give a table of claim, expected, observed, evidence and PASS, FAIL, BLOCKED or NOT_RUN. Explain the smallest correction. Only report overall PASS when all required checks have independent evidence. Missing evidence remains unknown.
