# Part 2 — Self-Improving Coding Agent Autopsy & Exact RSI L1-Duality Theorem

**Run standalone verification (includes exact-rational RSI proof & v23 replay):**
```bash
python3 verify_agent_autopsy.py
```

## Included Evidence
- `data/v23_review/` — Live 35B RLVR factory queue snapshots (`queue.json`, `later_queue.json`, `waves.jsonl`, `training.json`, `cumulative.json`, `replay.json`, `family_space.json`) plus standalone stdlib replay and policy tests (`replay.py`, `depth_policy.py`, `policy_trial.py`, `test_policy.py`). Contains hashed pipeline IDs and aggregate counts only—no raw prompts, code, or weights.
- `data/v23_followup/` — Follow-up 842-record worker audit (`worker_summary.json`), token-truncation & wrapper analysis (`lengths.json`), 18 trainer cycle outcomes (`cycles.json`), route bounds (`route_bounds.py`, `projection.json`), and clean finite-grammar peer-teaching receipts (`sprint_receipt_q.json`, `sprint_receipt_k.json`).
- `data/codex_9_studies/` — Machine-readable summaries from the pre-registered real-code studies (`01_code_transfer.json` through `09_ubelix_repair_policy.json`) plus post-score behavioral regression probes (`09_probe_astroid.json`, `09_probe_bottle.json`, `09_probe_other.json`).
- `rsi_theorem/` — Full proof writeup (`general-theorem.md`), pure-stdlib exact-rational checkers (`rsi_check_bound.py`, `rsi_gain_bound.py`), sealed certificate (`certificate.json`, `certificate.csv`, `tickets.z`), and sealed Study 51 (`workshop-*`) & Study 53 (`transfer-*`) records and verifiers.
