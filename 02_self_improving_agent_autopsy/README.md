# Part 2 — Coding-Agent Verification Gaps, RSI Metric Critique & Positive Contrast

**Run standalone verification (includes exact-rational L1-duality proof & appendix replay):**
```bash
python3 verify_agent_autopsy.py
```

## Included Evidence
- `data/codex_9_studies/` — Machine-readable summaries from 9 contamination-guarded, pre-registered real-code studies (`01_code_transfer.json` through `09_ubelix_repair_policy.json`, covering `567` SWE-Smith issues and `110` repair-policy issues) plus post-score clean-reference behavioral regression probes (`09_probe_astroid.json`, `09_probe_bottle.json`, `09_probe_other.json`).
- `rsi_theorem/` — Full proof writeup (`general-theorem.md`), pure-stdlib exact-rational L1-duality checkers (`rsi_check_bound.py`, `rsi_gain_bound.py`), sealed certificate (`certificate.json`, `certificate.csv`, `tickets.z`), and sealed multi-round records and verifiers (`workshop-*` & `transfer-*`).
- `data/v23_followup/sprint_receipt_q.json` — Validated positive contrast: peer-ranked verified reuse inside a fixed 16-rule grammar (`12/12` seeds in forward & reverse orders vs independent and scrambled controls).
- **Appendix — Pipeline Hygiene Forensics (`data/v23_review/` & remaining files in `data/v23_followup/`):** Live 35B RLVR queue snapshots (`later_queue.json`, `worker_summary.json`, `lengths.json`, `cycles.json`), standalone stdlib replay (`replay.py`), and policy unit tests (`test_policy.py`). Contains hashed pipeline IDs and aggregate counts only—no raw prompts, code, or weights.
