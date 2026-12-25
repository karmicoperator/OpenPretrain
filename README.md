# OpenPretrain — The Open Pretraining Research Archive

**Frontier labs have institutional memory. Open-source AI needs collective memory.**

How many GPU hours have we spent independently discovering the same thing?

OpenPretrain is a shared archive of pretraining experiments, negative results, scaling failures and apparent gains that disappeared under closer testing.

I’ll go first. I’m sharing **[23 pretraining experiments](experiments/README.md)** where a promising idea fell short, a gain faded with scale, or a measurement hid the real cost. Each result is an invitation to check the comparison, challenge it, or try it under different conditions.

[Browse all 23 results](experiments/README.md) · [Submit an experiment](https://github.com/karmicoperator/OpenPretrain/issues/new?template=experiment.yml) · [Read the research note](RESEARCH_NOTE.md)

## Before you start another run

| If you’re considering… | What happened here | What to check |
| --- | --- | --- |
| Sharing weights across layers | The validation loss advantage fell from 25.3 to 6.6 millinats as training grew from 98M to 295M tokens. The shared model took 1.91× as long. | Compare at your target token budget and at equal elapsed time. |
| Adding SoftMTP and CausalJEPA | Throughput fell 34% with no measurable improvement in validation loss. | Report tokens per second alongside loss. |
| Scaling up a small model result | In one toy model, vocabulary parameters accounted for 97.4% of the apparent gain. | Separate the embedding and backbone contributions. |
| Switching optimizers | A 20-step change in cooldown timing explained 67.5% of one apparent win. | Align the schedules before attributing a gain to the optimizer. |

The founding pretraining studies cover FineWeb-10B models in the 38M–124M range and 124M Track-3 trajectories. These outcomes depend on the baseline, schedule and scale. A counterexample at a larger scale would be especially useful.

![Validation loss penalties for matched pretraining comparisons, with four examples of gains that weakened under further testing](figures/fig4_pretraining_dead_ends.png)

## Check the evidence

| Study | Records and methods | Figure |
| --- | --- | --- |
| Pretraining comparisons | [Matched controls, distillation trials and scaling checks](04_pretraining_dead_ends/) | [Comparison chart](figures/fig4_pretraining_dead_ends.png) |
| Optimizers and schedules | [Cooldown timing, learning rates and compute estimates](01_pretraining_mirages/) | [Training curves](figures/fig1_pretraining_mirages.png) |
| Related study on latent reasoning | [1,728 replay records comparing inference depths](03_latent_looping_autopsy/) | [Depth and cost](figures/fig3_latent_looping_autopsy.png) |
| Related study on coding agents | [Fault localization, verified repairs and behavioral tests](02_self_improving_agent_autopsy/) | [Repair outcomes](figures/fig2_coding_agent_autopsy.png) |

### How much compute?

**About 290 GPU-hours across 263 timed pretraining runs**, assuming one GPU per run. The [timing audit](compute_hours.py) sums 161 [FineWeb wall times](01_pretraining_mirages/data/w2_runs.json) and 102 [Track 1 training times](04_pretraining_dead_ends/data/). It excludes other experiments and does not measure cluster allocations or utilization.

### Verify locally

From a fresh checkout, run the timing audit with Python’s standard library.

```bash
python3 compute_hours.py
```

To run all four verification suites and regenerate the figures, install the scientific Python dependencies in a virtual environment.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce_all.py

# For the 23 comparisons alone, after installing dependencies
.venv/bin/python 04_pretraining_dead_ends/verify_dead_ends.py
```

These commands recompute metrics from saved records on CPU. They do not retrain the models.

## Add your result

What did you wish you’d known before launching your last training job? Share a failed run, a successful replication, a correction or a result that contradicts one here. Include the baseline and enough evidence for someone else to check the comparison.

[Open a report](https://github.com/karmicoperator/OpenPretrain/issues/new?template=experiment.yml) or [contribute a record by pull request](CONTRIBUTING.md).

## Acknowledgments

Thank you to the **UBELIX HPC team at the University of Bern** for maintaining the infrastructure that made these experiments possible. Part of this work ran on [UBELIX](https://www.id.unibe.ch/hpc), the University of Bern’s high-performance computing cluster.

## License

The archive is source-available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). It excludes Anthropic and certain related parties and includes redistribution conditions. See the [original license text](https://github.com/the-shop/mitnc/blob/c60939f0d38bcd3368c16680de33d2cf96adb87a/LICENSE). Earlier releases retain their original terms. Third-party material remains subject to its own terms.
