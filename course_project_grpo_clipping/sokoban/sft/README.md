# Sokoban after supervised fine-tuning

[Original run](../README.md) · [Eight-policy results](data/all_experiment_results.csv) · [Stability summary](data/stability_summary.csv) · [Colab runner](sokoban_sft.ipynb) · [中文摘要](../../docs/current_progress.md)

**Learning from solved puzzles produced the largest gain.** With Qwen2.5-0.5B-Instruct, the initial policy solved 31 of 192 test episodes. After one epoch of supervised fine-tuning (SFT) on demonstrations it solved 133. Two additional supervised epochs gave the highest observed score, 172 of 192.

**Both RL runs started at SFT epoch 1.** We chose this checkpoint after reviewing development performance to leave room for improvement. Each method then ran for 100 iterations. GSPO-style training had a smaller development drawdown and finished three test successes ahead of CISPO-style training.

## Held-out performance

Each policy had four attempts on each of 48 map seeds. Success rate counts individual wins across all 192 attempts. The gain column compares each RL continuation with its own starting policy. Values are in percentage points (pp), calculated before rounding.

| Policy | Wins / 192 | Success | Mean reward | RL gain |
|---|---:|---:|---:|---:|
| Random actions | 35 | 18.23% | 0.2125 | — |
| Initial model | 31 | 16.15% | −0.0432 | — |
| CISPO-style | 22 | 11.46% | −0.5740 | −4.69 pp |
| GSPO-style | 37 | 19.27% | 0.3563 | +3.13 pp |
| SFT epoch 1 | 133 | 69.27% | 6.5693 | — |
| SFT epoch 3 | **172** | **89.58%** | **9.1990** | — |
| SFT + CISPO-style | 140 | 72.92% | 7.1302 | +3.65 pp |
| SFT + GSPO-style | 143 | 74.48% | 7.3557 | +5.21 pp |

![Eight held-out success rates, grouped by initialization and training path](figures/held_out.png)

The **1.56 pp** difference between the two SFT-initialized RL runs is small. Across the 48 map seeds, GSPO-style won more attempts on 6, tied on 35 and won fewer on 7. Attempts on a given seed share the same puzzle. With one training seed, the results do not establish a reliable advantage across runs. SFT epoch 3 used a different training budget and serves as a supervised comparison.

## Stability during RL

Development evaluation used 24 separate map seeds with four attempts each. We evaluated at iterations 0, 2, 10 and every 10 iterations thereafter. Maximum drawdown measures the largest drop from any earlier running peak at those checkpoints. Final test scores above use iteration 100 for both methods.

| Development or training metric | SFT + CISPO-style | SFT + GSPO-style |
|---|---:|---:|
| Starting success | 72.92% | 72.92% |
| Peak success | 84.38% at 80 | 85.42% at 60 |
| Final success | 71.88% | 82.29% |
| Peak to final | 12.50 pp | 3.13 pp |
| Maximum drawdown | 12.50 pp | 6.25 pp |
| Mean reference KL | 0.292351 | 0.163044 |
| Mean off-policy KL | 0.007694 | 0.001283 |
| Mean gradient norm before clipping | 5.6101 | 1.4452 |
| Zero-advantage fraction | 57.69% | 53.81% |
| Iterations with all advantages zero | 10 / 100 | 10 / 100 |

![Development curves for the two continuations from epoch 1](figures/development.png)

![Training diagnostics across 100 iterations per method](figures/diagnostics.png)

Vector figures for the report — [test results](figures/held_out.pdf) · [development curves](figures/development.pdf) · [training diagnostics](figures/diagnostics.pdf).

## Experimental design

- **Task.** One box, 6×6 board, search depth 30, at most 20 moves. The policy samples from the four digit logits representing up, down, left and right. Development seeds are 2000–2023 and test seeds are 3000–3047. Evaluation uses sampling seed 123.
- **Demonstrations.** Breadth-first search (BFS) supplies solution paths. The generator searches seeds 1000000–1004999 until it has replayed 1,000 successful paths. It skips generation retries, duplicate starts and fixed wall/target layouts in the development or test set. The replay yields 4,181 state–action examples. The model chooses moves unaided during evaluation.
- **Supervision.** Train LoRA adapters on the four-way action cross-entropy for three epochs using AdamW, learning rate 0.0001 and batch size 8. LoRA uses rank 16, alpha 32 and zero dropout on the query, key, value and output projections. Development wins rose from 70 to 84 to 91 out of 96. The epoch 3 development result of 94.79% corresponds to 89.58% on test.
- **RL.** Each method starts from the same epoch 1 adapter and uses a frozen copy as its KL reference. Seed 42, four sampled map seeds per iteration from 10000–999999, four attempts per map, four optimizer updates per batch, AdamW at 0.00001, gradient norm cap 1 and reference KL coefficient 0.01. Advantages standardize returns within each map group. The policy loss averages over episodes.
- **Weighting.** CISPO-style caps the detached action ratio at 1.2. GSPO-style uses the geometric mean of action ratios over the episode and a clipped objective with bounds 0.997 and 1.004. Clip fractions count different events under these rules. Reference KL compares the current policy with epoch 1, and off-policy KL compares the rollout policy with the current policy over the four actions.

This is a small-model extension of the [ARLArena study](https://arxiv.org/abs/2602.21534). It uses solver demonstrations, constrained actions and episode-level trajectories. The team's ALFWorld runs use a different task and evaluation protocol. This comparison has no unclipped control or sequence-masking intervention, so it cannot isolate a causal effect of clipping or identify a collapse mechanism.

## Data and reproducibility

The [data directory](data/) contains 12 original CSV exports from the run. These include the two sets of [CISPO](data/CISPO/) and [GSPO](data/GSPO/) logs, [epoch 1 development episodes](data/sft_epoch1_dev.csv), [final checkpoint scores](data/sft_final_test_results.csv), four test detail files, the eight-policy table and the stability summary. The [earlier run](../results/final_test_results.csv) supplies the initial and two RL-only scores.

Two additional sources are labeled separately. The [SFT history](data/sft_training_history.csv) transcribes the displayed training log with development counts recovered from the reported rates. The [replay files](data/replay/) contain regenerated BFS paths and random episodes. The random replay reproduced 35 wins and mean reward 0.2125. Model weights are excluded.

### Verify the archived results on CPU

Run from this directory with NumPy, pandas and Matplotlib installed.

```bash
python analyze.py
```

The script checks the score tables, episode identities, rewards, development logs and training summaries, then rebuilds all three PNG and PDF figures. It reads the archived CSVs independently of any new training run.

### Run a new experiment

The [runner](sokoban_sft.ipynb) and [Python script](experiment.py) reconstruct the Colab workflow. Use a fresh Python 3.12 environment with CUDA-enabled PyTorch and model download access. The original run used a Colab T4. Hardware, package versions and sampling can affect results. The reconstructed GPU training workflow has not been independently rerun end to end.

```bash
python -m pip install -r requirements.txt
python experiment.py random
python experiment.py demos
python experiment.py sft
python experiment.py CISPO --stop 2
python experiment.py GSPO --stop 2
python experiment.py CISPO --stop 100
python experiment.py GSPO --stop 100
python experiment.py test
```

The first two stages work on CPU. The SFT stage regenerates demonstrations and saves all three adapters. Both RL stages resume from their own checkpoints, checking the method and epoch 1 adapter fingerprint. The final stage writes four fresh test scores and episode files in `runs/`. To store outputs elsewhere, pass the same `--out` directory to every stage. Use a fresh directory for each independent run. The [original notebook](../sokoban_experiment.ipynb) covers the earlier comparison without SFT.
