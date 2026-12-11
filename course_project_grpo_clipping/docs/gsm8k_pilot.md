# GSM8K pilot: setup and results

[Project overview](../../README.md) · [中文介绍](../../README.zh-CN.md) · [Documentation](README.md) · [ALFWorld results](../post_midterm/README.md)

This page documents the **completed midterm pilot**: four clipping configurations on Qwen2.5-0.5B-Instruct + LoRA, trained on GSM8K for 300 optimizer steps each with one seed. It records the setup, the reward-design issue found in v1 and the saved v2 results.

The later ALFWorld study compares official CISPO and GSPO with full-parameter training. Its four jobs are a separate experiment; the wider-token pilot is not official CISPO.

## Research question and hypothesis

- **Comparison** (as in the proposal): (a) tolerant token-level clipping (wide upper clip bound) vs. (b) sequence-level clipping (GSPO-style)
- **Hypothesis**: tolerant clipping will produce faster early improvement followed by collapse, while sequence-level clipping will be more stable.
- **Controlled design**: the variants differ only in the clipping rule; model, data, reward, batch size, learning rate, KL coefficient and random seed are identical.

## Experimental setup

| Item | Setting |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (rank 16, alpha 32, dropout 0.05, on q/k/v/o) |
| Data | GSM8K (`openai/gsm8k`): 7,473 training problems (shuffled by seed); evaluation on the first 200 test problems |
| Prompt | "Please reason step by step, and put your final answer within \boxed{}." |
| Reward | 1 if the number in the last `\boxed{}` equals the reference answer; +0.1 if a parsable `\boxed{number}` is present |
| GRPO | 4 questions per step × 8 answers per question (temperature 1.0, up to 400 tokens); advantages normalized within each group |
| Off-policy | `num_iterations = 2`: each rollout batch is used for 2 updates (with TRL's default of 1, the ratio is always 1 and clipping has no effect) |
| Optimization | AdamW, lr 1e-5 (linear decay), KL coefficient β = 0.04, gradient clipping 1.0, 300 steps, bf16 |
| Evaluation | Every 50 steps on the 200 test problems; 8 sampled answers per problem, reporting mean accuracy (not greedy) |
| Environment | NYU Torch, one L40S; torch 2.14.1, TRL 0.23.1, transformers 4.57.6, peft 0.21.2 |

### Clipping variants

| Run | Meaning | Ratio granularity | ε_low / ε_high |
|---|---|---|---|
| **token_wide** | **(a) tolerant token-level** | token | 0.2 / 0.6 |
| **seq_narrow** | **(b) sequence-level (GSPO-style)** | sequence | 3e-4 / 4e-4 |
| token_narrow | extra: standard GRPO | token | 0.2 / 0.2 |
| seq_wide | extra: tolerant sequence-level | sequence | 3e-3 / 1e-2 |

Following the proposal, the main comparison is **token_wide vs. seq_narrow**; the other two runs are additional references.

## Results and development history

| Round | What we ran | Outcome |
|---|---|---|
| Smoke test 1 | 5 steps | System Python lacked `Python.h`; switched to uv's managed Python |
| Smoke test 2 | 5 steps | Pipeline runs at about 16 s/step; clipping fires |
| v1 | 4 runs × 150 steps, `<think>/<answer>` format with partial format reward | **Reward hacking**: the model only emitted `<answer>number</answer>`; answer length fell from about 55 to 10 tokens and accuracy from about 10% to 1% |
| **v2** | 4 runs × 300 steps, `\boxed{}` answer format | The expected wide-clipping collapse was not observed; results below |

### v2 results (single seed; per-answer accuracy, not pass@8)

| Run | Train accuracy (first 30 steps → last 30 steps) | Held-out accuracy (step 50 → step 300) | Fraction clipped | Final KL |
|---|---|---|---|---|
| **token_wide** | 51.7% → 55.2% | 35.9% → 39.1% | 0.02% | 0.0032 |
| **seq_narrow** | 48.1% → 55.8% | 33.1% → 36.9% | 33.3% | 0.0022 |
| token_narrow | 50.6% → 58.8% | 36.6% → 39.7% | 0.06% | 0.0032 |
| seq_wide | 48.8% → 56.7% | 34.2% → 38.4% | 0.94% | 0.0029 |

![v2 training dynamics](../results/v2/v2_dynamics.png)

**What the pilot showed**

- The pipeline is feasible: each run takes about 1.1–1.4 hours on one L40S.
- **Neither main variant showed the expected collapse.** A single training seed does not establish a statistically reliable winner; eight sampled answers per question and evaluations from the same run are not independent training repeats.
- Clipping almost never fires in the tolerant variant (0.02%): with only 2 updates per batch and lr 1e-5, the policy changes very little per step (KL ≈ 0.003), so the wider bound is rarely reached.
- The narrow sequence-level variant has an effective clipping fraction of about 33.26% and the lowest reference KL. Token and sequence clipping fractions use different counting units and should not be interpreted as a common update-magnitude scale.
- The runs share a seed and problem ordering; this alignment does not make observations from one training run independent repetitions.

**Known limitations**

- Only one seed per run (seed 0); the proposal plans multiple seeds.
- About 15% of answers hit the 400-token limit and are truncated (same rate in both variants).
- 300 steps cover only about 8% of the training set.
- "Tolerant" here means a wider ε upper bound (as in the proposal); in ARLArena, tolerant clipping refers to CISPO/SAPO, which keep gradients of out-of-bounds tokens.

## Reproducing the pilot

Run the following commands from **course_project_grpo_clipping/**. They describe the historical Torch setup; the cluster account must be configured for the person submitting the job. The saved experiment records can be reviewed without a GPU.

```bash
# 1. Environment (use uv's managed Python: the system Python lacks Python.h, so Triton fails to compile)
uv python install 3.12
uv venv --python-preference only-managed -p 3.12 venv && source venv/bin/activate
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130
uv pip install "trl==0.23.1" "transformers==4.57.6" "peft==0.21.2" "datasets>=3.0" accelerate matplotlib

# 2. Pre-download the model and data on the login node
export HF_HOME=$SCRATCH/.huggingface
python -c "from huggingface_hub import snapshot_download; from datasets import load_dataset; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'); load_dataset('openai/gsm8k','main')"

# 3. Submit (first change --account in pilot.sbatch to your own)
mkdir -p logs
sbatch pilot.sbatch token_wide --output_root runs_v2
sbatch pilot.sbatch seq_narrow --output_root runs_v2
#    smoke test: sbatch --time=00:20:00 pilot.sbatch token_wide --max_steps 5 --eval_steps 5 --n_eval 16 --output_root smoke
#    list all variants: python grpo_clipping_experiment.py --list

# 4. Plot
python plot_pilot.py runs_v2/*
```

## Notes on the saved artifacts

- `results/v1` was produced with the old reward; the current `grpo_clipping_experiment.py` is the v2 version. When plotting v1 with `plot_pilot.py`, the "Boxed-answer rate" panel label does not apply.
- Full hyperparameters for each run are in `results/*/<run>/run_config.json`; per-step metrics are in `log_history.json`.

## What this led to

The pilot motivated the official ALFWorld comparison and the current task-calibration question: find a setting that a small model can learn, then test clipping with matched controls. The old stress-test ideas remain optional. See the [current research plan](post_midterm_plan.md).

**Code and records:** [training script](../grpo_clipping_experiment.py) · [plotting script](../plot_pilot.py) · [Slurm launcher](../pilot.sbatch) · [v2 configs and logs](../results/v2/) · [v1 reward-failure records](../results/v1/)
