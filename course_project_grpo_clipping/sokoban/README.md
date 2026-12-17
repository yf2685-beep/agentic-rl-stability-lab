# Small-model Sokoban clipping study

**17 December 2026 update** — A [separate sequence masking experiment](sequence_masking/README.md) compared CISPO and CISPO-SM from the same first-epoch SFT checkpoint. The masked policy solved 165 of 192 test episodes and the control solved 159.

**16 December 2026 update** — See the [SFT study](sft/README.md) for the random baseline, BFS demonstrations, both RL continuations and [all eight held-out scores](sft/data/all_experiment_results.csv). The highest test success was 89.58% after three supervised epochs. Both RL continuations began at epoch 1.

## Original experiment without SFT

Completed 14 December 2026. A complementary small-model experiment for the ARLArena course project ([paper](https://arxiv.org/abs/2602.21534)).

## Motivation

The earlier 0.5B GSM8K pilot showed no obvious collapse. The team's 0.5B ALFWorld run struggled to complete tasks. Sokoban is an ARLArena benchmark with multi-step environment interaction and a small action space. We tested whether a learnable intermediate setting shows differences between token/action-level tolerant weighting and trajectory-level clipping.

## Setup

| Item | Configuration |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, shared initialization |
| Environment | Repository Sokoban, 6×6, one box, generation search depth 30, max 20 actions |
| Policy | Four constrained single-token digit actions, independently prompted with current observation |
| Fine-tuning | LoRA r=16, alpha=32, dropout=0, q/k/v/o projections, FP32 adapter parameters, FP16 base, eager attention |
| Hardware | One Colab Tesla T4 |
| Methods | CISPO-style detached clipped action weights (0–1.2); GSPO-style geometric-mean trajectory ratio (0.997–1.004) |
| Training | 100 rollout iterations each, four maps × four rollouts, four optimizer updates per iteration, seed 42 |
| Optimizer | AdamW, LR 1e-5, weight decay 0, gradient clipping 1, reference KL coefficient 0.01 |
| Evaluation | Development: 24 map seeds × 4 rollouts; test: 48 separate map seeds × 4 rollouts; sampling seed 123 |

The formal objectives both average policy loss within each trajectory and then across episodes. Group-normalized returns provide advantages. Reference KL is KL(current || frozen base) and off-policy KL is KL(behavior || current), computed over the four-action distribution on sampled states. The log aggregates four updates per rollout batch; gradient norm is measured before clipping. Clip fraction is action-weighted: CISPO counts upper-bound weight clipping, GSPO counts active clipped surrogate terms. Their different thresholds and definitions prevent interpreting them as identical quantities. See `config.json` and the notebook for exact implementation.

## Results

Pilot (12 maps × 4 attempts): initial model 18.75% success, uniform random 29.17%. Both five-iteration smoke tests ran successfully. Pilot CISPO used action averaging, unlike the formal episode-mean implementation; pilot and formal runs must not be pooled.

![Development success rate](figures/success_rate.png)

| Development evaluation | CISPO-style | GSPO-style |
|---|---:|---:|
| Initial success | 14.58% | 14.58% |
| Peak success | 30.21% (iter 10) | 25.00% (iter 70) |
| Final success | 12.50% | 21.88% |
| Peak-to-final drop (percentage points) | 17.71 | 3.13 |
| Maximum drawdown (percentage points) | 17.71 | 9.38 |

![Held-out success](figures/final_test_comparison.png)

| Held-out test | Success | Successful episodes | Mean reward |
|---|---:|---:|---:|
| Initial model | 16.15% | 31/192 | -0.0432 |
| CISPO-style | 11.46% | 22/192 | -0.5740 |
| GSPO-style | 19.27% | 37/192 | 0.3563 |

Across all 100 training iterations:

| Diagnostic (iteration mean) | CISPO-style | GSPO-style |
|---|---:|---:|
| Reference KL | 0.477918 | 0.120429 |
| Off-policy KL | 0.001721 | 0.000425 |
| Gradient norm | 1.370676 | 0.890238 |
| Clip fraction | 0.71% | 11.99% |
| Zero-advantage fraction | 69.44% | 55.00% |
| All-zero-advantage iterations | 27/100 | 7/100 |

![Reference KL](figures/reference_kl.png)

**Interpretation:** CISPO-style achieved a higher early development peak but suffered sustained performance degradation. GSPO-style had lower policy drift and smaller peak-to-final loss, although it also fluctuated. The held-out result supports the same final ranking. These observations are directionally consistent with ARLArena's stability finding in this particular simplified small-model setting. They do not establish that clipping alone caused the difference or that the original collapse mechanism was reproduced. CISPO reference KL declined after its early peak; no non-finite gradients were reported. High zero-advantage fractions indicate sparse relative reward signals. Possible contributions of KL regularization, reward sparsity, and optimizer dynamics remain hypotheses.

## Reproduction and files

- `sokoban_experiment.ipynb`: output-cleared Colab notebook. The archived notebook stored only the final loss definition. The pilot action-mean branch was reconstructed during packaging. The archived CSVs remain the evidence for pilot results. Run in a fresh GPU session; after dependency installation restart Python if prompted, not the entire runtime. The formal run first trains two iterations, then resumes to 100 for each method. Avoid overwriting old runs.
- `config.json`: recorded experiment settings, evaluation seeds and provenance limitations.
- `requirements.txt`: observed pins and unpinned dependencies (not a fully resolved lockfile). Original runtime was Python 3.12.12, torch 2.9.0+cu126, PEFT 0.18.1. Repo/model revision and some installed package versions were not captured.
- `pilot/`: original baseline and smoke CSVs; `results/`: original formal CSVs, including iteration 2 evaluation and held-out aggregate results. Training logs include iterations 1–100.
- `results_summary.json`: recalculated statistics from all 100 rows per method (sample SD where reported).
- `plot_results.py`: `python plot_results.py` regenerates PNG and PDF figures using pandas/matplotlib; no model or GPU needed.
- `HANDOFF.md`: concise integration notes for teammates.

The training notebook uses `/content` local storage. The full original backup contains initial adapter, final adapters and optimizer/RNG checkpoints; these are intentionally not in this GitHub package. Keep the original ZIP private for checkpoint recovery. The notebook was structurally validated after cleaning; training was not rerun during packaging.

## Limitations

One training seed; no statistical significance claim. Episodes repeated within a map are clustered, and aggregate evaluation CSVs do not retain per-map outcomes. Different seeds can produce the same layout. On generation failure, the [environment](../../agent_system/environments/env_package/sokoban/sokoban/env.py) derives a retry seed from Python’s string hash. That hash can vary across sessions, so some boards may change on rerun. The original prompt also omits the symbols for a player or box on a target. This is a constrained-action, LoRA, trajectory-based adaptation, not the official distributed ARLArena trainer or an exact full-text objective reproduction. There is no unclipped control, no per-action ratio/advantage-sign history, and no sequence-masking intervention. Mechanism verification and multi-seed replication remain future work. Cross-task and cross-model comparisons also change other settings and cannot isolate task difficulty or scale alone.
