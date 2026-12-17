# Project workspace

[Overview](../README.md) · [中文介绍](../README.zh-CN.md) · [Documentation guide](docs/README.md)

This directory contains our course-project implementation, results and research documents. The table tracks each experiment and the planned controls.

| Stage | Question | Where to look |
| --- | --- | --- |
| **GSM8K pilot — completed** | How do token/sequence clipping and clipping width behave in a small-model TRL/LoRA setting? | [Setup, results and reproduction](docs/gsm8k_pilot.md) |
| **ALFWorld study — in progress** | Do official CISPO/GSPO show the reported stability patterns at 4B, and what happens in the 0.5B setting? | [Public results](post_midterm/README.md) · [Current progress](docs/current_progress.md) |
| **Sokoban — completed** | How do action and trajectory weighting compare on small puzzles with a four-action policy? | [Notebook, results and limitations](sokoban/README.md) |
| **Sokoban with SFT — completed** | How does learning from BFS solutions affect the starting policy and subsequent RL stability? | [Eight policies, training logs and figures](sokoban/sft/README.md) |
| **Sokoban sequence masking — completed** | What changes when we mask selected negative-advantage trajectories during CISPO training? | [Paired results, figure and notebook](sokoban/sequence_masking/README.md) |
| **Task calibration and clipping ablations — planned** | Which tasks are learnable for the small model, and when does clipping help? | [Research plan](docs/post_midterm_plan.md) |

## Code and saved experiments

| File or directory | Role |
| --- | --- |
| [grpo_clipping_experiment.py](grpo_clipping_experiment.py) | GSM8K v2 training with TRL GRPOTrainer and LoRA; four clipping configurations. |
| [plot_pilot.py](plot_pilot.py) | Plot the pilot's recorded training and evaluation metrics. |
| [pilot.sbatch](pilot.sbatch) | Historical Torch submission script for the GSM8K pilot. |
| [results/v2/](results/v2/) | Main pilot: four runs with configuration files, per-step logs and a comparison figure. |
| [results/v1/](results/v1/) | Earlier reward-design failure, retained with its original results. |
| [post_midterm/](post_midterm/) | Public ALFWorld validation data, figures and aggregate results. |
| [sokoban/](sokoban/) | Colab notebook, pilot and formal logs, configuration, summary and figures for the 0.5B comparison. |
| [sokoban/sft/](sokoban/sft/) | Supervised demonstrations, two RL continuations, evaluation records and a Colab runner. |
| [demo/](demo/README.md) | A recorded ALFWorld task example and the script that renders its schematic replay. |
| [docs/](docs/README.md) | Current research plan, progress, pilot guide and historical proposal. |

## Use the material

**To reproduce the GSM8K pilot**, follow the [environment and commands](docs/gsm8k_pilot.md#reproducing-the-pilot). They use the scripts in this directory. The pilot's `token_wide` / `seq_narrow` comparison is distinct from official CISPO / GSPO.

**To review ALFWorld results**, start with the [results page](post_midterm/README.md). It explains the final score, mid-training drawdown and small-model behavior, with links to the public CSV and JSON. Full cluster launch/configuration archives and checkpoints are not part of this public result bundle.

**To regenerate the Sokoban figures**, run `python sokoban/plot_results.py` from this directory with pandas and matplotlib installed. See the [experiment notes](sokoban/README.md) for the training workflow.

**To check the SFT extension**, run `python sokoban/sft/analyze.py` with NumPy, pandas and Matplotlib. The [SFT guide](sokoban/sft/README.md) covers training and checkpoint recovery.

**To continue the research**, read the [current plan](docs/post_midterm_plan.md), then the [dated progress record](docs/current_progress.md) and [agent.md](../agent.md). The existing job IDs and operational constraints are kept in those records.

The repository's surrounding framework code comes from ARLArena. Our documented cluster experiments used a pinned upstream revision and separate runtime adaptations; the evidence and current plan identify those differences.
