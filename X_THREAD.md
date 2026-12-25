# OpenPretrain launch thread

Attach [the pretraining comparison chart](figures/fig4_pretraining_dead_ends.png) to the first post.

## 1/6

How many GPU hours do we spend rediscovering what frontier labs ruled out years ago?

Anthropic says its next Opus will block LLM pretraining research. Let’s pool what we’ve learned.

Introducing OpenPretrain.

I’ll go first. 23 results. ~290 GPU-hours in the timed subset. 🧵

## 2/6

Frontier labs have institutional memory. Open-source AI needs collective memory.

When an experiment fails inside a lab, the next person can ask what happened.

When mine fails and I never publish it, the next person has to pay for the answer.

## 3/6

I thought sharing weights across layers looked promising. At 98M tokens, the model was ahead by 25.3 millinats.

At 295M tokens, the lead was down to 6.6 millinats. Training took 1.91× as long as the baseline.

I’d have loved to see that second comparison before starting.

## 4/6

Two more things I wish I’d known earlier.

Moving the cooldown by just 20 steps explained 67.5% of what looked like an optimizer win.

Adding SoftMTP and CausalJEPA cut throughput by 34% without improving validation loss.

I've included the logs so you can check both.

## 5/6

Across 263 timed runs, I counted 290 hours of runtime, or roughly 290 GPU-hours assuming one GPU per run.

A huge thank you to the UBELIX HPC team at the University of Bern for keeping the cluster running and making this research possible.

## 6/6

OpenPretrain — The Open Pretraining Research Archive

23 results, raw logs and CPU verification scripts. MIT + NO CLAUDE licensed.

https://github.com/karmicoperator/OpenPretrain

What did you learn the expensive way? Open an issue with your baseline and logs. Replications welcome.
