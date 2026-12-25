# Share a pretraining experiment

A useful report lets another researcher decide whether to repeat your run, change one variable or try a different approach. Replications, improvements, null results and corrections are all welcome.

**[Open an experiment report](https://github.com/karmicoperator/OpenPretrain/issues/new?template=experiment.yml)** if you already have a write-up or logs. For a [correction](https://github.com/karmicoperator/OpenPretrain/issues/new?template=correction.yml), link the original entry and explain which comparison changes.

## Contribute a record by pull request

1. Copy the template below into `experiments/<short-descriptive-name>/README.md`. Keep one question per record.
2. Add sanitized logs alongside the record or link a stable snapshot. Include the control. Remove credentials, private examples, personal data and local paths. Share only material you can publish.
3. Add a link under [Community reports](experiments/README.md#community-reports). If your result challenges an earlier one, link both and describe what changed.
4. Open a pull request. Include the command or calculation you used to check the result. For changes to existing analyses, run the [relevant verifier](README.md#quick-start).

## Copyable template

```markdown
# Short finding in plain language

- **Hypothesis** — What did you expect to improve?
- **Model size** — Architecture, parameter count and active parameters if relevant.
- **Dataset** — Name, version, split and tokenizer.
- **Token budget** — Tokens per run and any early stopping.
- **Baseline** — Control, treatment, what stayed fixed and what differed.
- **Result** — Metric, direction, values for both arms, seeds and uncertainty where available.
- **Raw logs** — Relative paths or stable links for both arms. Explain how to recompute the comparison.

## Limits and follow-up

What could change the conclusion? Which experiment would you run next?
```

If you know the hardware and allocation, add the GPU model, count and elapsed time per run. Sum GPU count × elapsed hours across runs. Label estimates and distinguish training time from queue time.

**Example** — In the [weight-sharing comparison](04_pretraining_dead_ends/data/track1_confirm_n6_fresh.json), the shared model led by 25.3 millinats at 98M tokens. At 295M tokens the lead fell to 6.6 millinats. The longer comparison changes how attractive sharing looks when time is limited.

## Review and reuse

Reports start as observations. For inclusion, a reviewer should be able to trace the result to the logs, identify the baseline and understand the limits of the comparison. Flag missing evidence explicitly. Contributions to this archive use [MITNC-1.0](LICENSE). Link to externally licensed datasets instead of redistributing them here.

## Maintain the experiment index

Add community reports **below** the generated tables in [Community reports](experiments/README.md#community-reports). The original 23 IDs stay fixed so citations keep working.

For corrections to those entries, edit [record metadata](experiments/records.json) or the [calculation](04_pretraining_dead_ends/verify_dead_ends.py) and regenerate both views.

```bash
python3 04_pretraining_dead_ends/verify_dead_ends.py
python3 experiments/catalog.py
python3 experiments/catalog.py --check
```

Review the Markdown and CSV changes together. The [verification workflow](.github/workflows/verify.yml) checks evidence paths, generated values and local documentation links, then runs all four studies on CPU.
