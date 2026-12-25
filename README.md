![OpenPretrain — The Open Pretraining Research Archive](figures/openpretrain.svg)

<p align="center">
  <strong>Frontier labs have institutional memory. Open-source AI needs collective memory.</strong>
</p>

<p align="center">
  <a href="https://github.com/karmicoperator/OpenPretrain/actions/workflows/verify.yml"><img alt="Verify archive" src="https://github.com/karmicoperator/OpenPretrain/actions/workflows/verify.yml/badge.svg?branch=main"></a>
  <a href="experiments/README.md"><img alt="23 experiments" src="https://img.shields.io/badge/experiments-23-167565"></a>
  <a href="#quick-start"><img alt="CPU verification" src="https://img.shields.io/badge/verification-CPU-17658a"></a>
  <a href="LICENSE"><img alt="License MITNC-1.0" src="https://img.shields.io/badge/license-MITNC--1.0-46536a"></a>
</p>

<p align="center">
  <a href="experiments/README.md"><strong>Browse results</strong></a> ·
  <a href="#quick-start">Verify locally</a> ·
  <a href="RESEARCH_NOTE.md">Research note</a> ·
  <a href="https://github.com/karmicoperator/OpenPretrain/issues/new?template=experiment.yml"><strong>Submit an experiment</strong></a>
</p>

OpenPretrain collects the pretraining results you’d want to see **before spending GPU hours on the same idea**. Each entry links a comparison to its control and logs. Replications and counterexamples are welcome.

## Before your next run

| Experiment | What we observed | What to check |
| --- | --- | --- |
| [OP-21 · Weight sharing](experiments/README.md#scale-and-diagnostic-checks) | The loss advantage shrank **74%** as training grew from 98M to 295M tokens. | Does the lead hold at your target budget? |
| [OP-19 · Auxiliary losses](experiments/README.md#optimizer-and-auxiliary-losses) | SoftMTP and CausalJEPA cut throughput **34%** without improving validation loss. | How much does each extra forward pass cost? |
| [OP-23 · Small models](experiments/README.md#scale-and-diagnostic-checks) | Vocabulary parameters accounted for **97.4%** of one toy model’s gain. | Does the backbone improve on its own? |

These findings come from specific model sizes, seeds and schedules. The main pretraining studies cover FineWeb-10B models in the 38M–124M range and 124M Track-3 trajectories.

**[All 23 experiments](experiments/README.md)** · [Search the CSV](experiments/results.csv) · [Download CSV](https://raw.githubusercontent.com/karmicoperator/OpenPretrain/main/experiments/results.csv) · [Metrics JSON](04_pretraining_dead_ends/verified_metrics.json)

[![Sixteen loss comparisons and four checks before scaling up](figures/fig4_pretraining_dead_ends.png)](figures/fig4_pretraining_dead_ends.png)

## Quick start

Verify the 23 results from saved records on CPU with Python 3.10 or newer. No package installation or GPU is needed.

```bash
git clone https://github.com/karmicoperator/OpenPretrain.git
cd OpenPretrain
python3 04_pretraining_dead_ends/verify_dead_ends.py
```

Look for `[PASS]` and compare an ID with the [experiment index](experiments/README.md). For example, **OP-21** reports a 25.3 millinat lead at 98M tokens and a 6.6 millinat lead at 295M tokens. The longer runs took 1.91× the control time.

<details>
<summary><strong>Reproduce all four studies and figures</strong></summary>

From the repository root, run the following commands on macOS or Linux.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce_all.py
.venv/bin/python experiments/catalog.py --check
```

The scripts recalculate metrics from bundled data and regenerate the [figures](figures/). They do not retrain the models.

</details>

<details>
<summary><strong>Audit the estimate of 290 GPU-hours</strong></summary>

Run `python3 compute_hours.py` to sum [161 FineWeb wall times](01_pretraining_mirages/data/w2_runs.json) and [102 Track 1 training times](04_pretraining_dead_ends/data/). They total **290 hours across 263 timed runs**. The GPU-hour estimate assumes one GPU per run. Other experiments and cluster allocation records are outside this count.

</details>

## Research archive

| Study | Evidence | Figure |
| --- | --- | --- |
| [Pretraining experiments](04_pretraining_dead_ends/) | Architecture, recurrence, auxiliary losses and scale | [Comparisons](figures/fig4_pretraining_dead_ends.png) |
| [Optimizers and schedules](01_pretraining_mirages/) | Cooldown timing, learning rates and compute estimates | [Training curves](figures/fig1_pretraining_mirages.png) |
| [Latent reasoning](03_latent_looping_autopsy/) | 1,728 replay records comparing inference depths | [Depth and cost](figures/fig3_latent_looping_autopsy.png) |
| [Coding agents](02_self_improving_agent_autopsy/) | Fault localization, verified repairs and behavioral tests | [Repair outcomes](figures/fig2_coding_agent_autopsy.png) |

## Contribute

**Did a result change when you scaled up?** Share the model size, token budget, control and logs. If you repeated an existing experiment, include its ID and tell us what changed.

- [Submit an experiment](https://github.com/karmicoperator/OpenPretrain/issues/new?template=experiment.yml) directly on GitHub.
- [Report a correction](https://github.com/karmicoperator/OpenPretrain/issues/new?template=correction.yml) for a result, log or verification command.
- [Add a record by pull request](CONTRIBUTING.md) using the seven-field template.

## Cite the archive

Use [CITATION.cff](CITATION.cff) or the BibTeX entry below. Include the experiment ID and commit hash when citing a specific result.

```bibtex
@misc{amberg_openpretrain,
  author = {Amberg, Max},
  title  = {{OpenPretrain} — The Open Pretraining Research Archive},
  year   = {2026},
  url    = {https://github.com/karmicoperator/OpenPretrain}
}
```

## Acknowledgments

Thank you to the **UBELIX HPC team at the University of Bern** for maintaining the infrastructure that made these experiments possible. Part of this work ran on [UBELIX](https://www.id.unibe.ch/hpc), the University of Bern’s high-performance computing cluster.

## License

The archive is source-available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). It excludes Anthropic and certain related parties and includes redistribution conditions. See the [original license text](https://github.com/the-shop/mitnc/blob/c60939f0d38bcd3368c16680de33d2cf96adb87a/LICENSE). Earlier releases retain their original terms. Third-party material remains subject to its own terms.
