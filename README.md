# GRPO Stability Lab

**An NLP course project on clipping, reward design and stability in language-model reinforcement learning.**

NYU NLP course project — Yuxuan Feng, Yixuan Ma and Lilei Wu. Built on [ARLArena](https://github.com/WillDreamer/ARL-Arena). Our work now includes the completed GSM8K/LoRA pilot and a post-midterm ALFWorld study of official CISPO and GSPO.

## Current progress — December 11, 2026

**Status last verified at 16:49 Asia/Shanghai.** The downloaded small-CISPO log ends at 16:17, iteration 126. This repository update records the latest available evidence; it is not a live cluster query.

| ALFWorld configuration | Current/latest job | Last verified state | Result or remaining work |
| --- | --- | --- | --- |
| 4B GSPO | **25993297** | **COMPLETED** | 200/200 iterations; final success **110/128 = 85.9375%** |
| 4B CISPO | **26185013** | PENDING | Waiting for four H200s on one node; no reliable start estimate |
| 0.5B CISPO | **26185015** | RUNNING | Saved log through 126/200; validation 125 is **0%**, with repeated-action degeneration |
| 0.5B GSPO retry3 | **26279971** | FAILED before training | Startup probe exceeded the Unix socket path limit; another revision is required |

The completed GSPO run improved overall but had a **23.4375 percentage-point mid-training drawdown** before recovering. Small CISPO learned almost always to select the first listed legal action and repeatedly examine objects. These are observations from individual runs. **The method comparison is incomplete; we cannot conclude that GSPO is generally more stable than CISPO.**

**Team handoff and next steps:**

- [Current progress / 当前进度](course_project_grpo_clipping/docs/current_progress.md) — four-run status, results, failures and limitations.
- [Post-midterm plan / 期中后规划](course_project_grpo_clipping/docs/post_midterm_plan.md) — priorities, milestones and analysis criteria.
- [agent.md / 完整交接记录](agent.md) — research discussions, parameters, job history, diagnostics and operational context.
- [ALFWorld public results](course_project_grpo_clipping/post_midterm/README.md) — validation figures, a 40-point CSV and aggregate result summaries; raw cluster records remain local.

![Completed 4B GSPO validation curve and drawdown](course_project_grpo_clipping/post_midterm/gspo_validation_curve.png)

## Research question and the post-midterm change

Our research has two stages: **check whether the larger-model clipping behavior matches the paper, then identify tasks suited to a smaller model and test whether clipping helps—and which clipping designs help most.** The reported stability pattern is a hypothesis to test, not an outcome we require the runs to produce.

The reasoning behind this direction is:

1. **Establish a larger-model reference.** Complete the 4B CISPO/GSPO comparison and examine whether its learning and stability patterns agree with ARLArena. One completed GSPO run cannot establish that comparison.
2. **Explain the limited performance benefit seen in the small-model pilot.** On GSM8K, wide token clipping rarely activated, while narrow sequence clipping activated substantially but showed no accuracy advantage. This is not evidence that clipping has no effect, and there was no no-clipping control.
3. **Test the task-fit hypothesis.** The earlier task or update regime may not have exposed a stability benefit. Calling the task “too easy” is a working hypothesis: roughly 37%–40% accuracy is not a solved-task ceiling, and LoRA, learning rate and update frequency may also matter.
4. **Address the opposite difficulty in multi-turn ALFWorld.** Small CISPO now has very low success and repeated-action degeneration. The task may exceed the current model's usable capability, but sparse rewards, initialization and action-order effects also need investigation.
5. **Find a learnable task with headroom, then compare clipping.** Calibrate tasks on separate data for sufficient success signals and short-run learning before choosing the evaluation setting. Then use matched with/without-clipping ablations and comparisons of clipping granularity or strength to measure success, efficiency and stability. Do not choose tasks according to which method wins.

This task-selection stage is planned, not completed. Changing from GSM8K/LoRA to ALFWorld/full-parameter training changed more than task difficulty, so the two historical experiments do not by themselves identify its causal effect. See the [research rationale and task-calibration plan](course_project_grpo_clipping/docs/post_midterm_plan.md).

The midterm pilot compared wider token-level PPO-style clipping with sequence-level clipping on GSM8K. Its `token_wide` configuration is **not official CISPO**. After the midterm, the main experiment moved to **official CISPO versus GSPO on multi-turn ALFWorld**, with full-parameter training and extra sequence masking disabled in all four runs.

| Setting | Initial model | Training and evaluation |
| --- | --- | --- |
| 4B | `UCLA-SCAI/Qwen3-4B-rft-alfworld` | 4 H200s; ALFWorld train / valid_seen |
| 0.5B | `Qwen/Qwen2.5-0.5B-Instruct` | Current retries use one L40S; same environment splits |

Each configuration has a 200-iteration rollout/update budget, 128 training trajectories per iteration, 128 validation trajectories, a 50-turn environment limit, learning rate 1e-6 and KL coefficient 0.01. Validation runs every five iterations; checkpoints are saved every ten. These are **rollout/update iterations, not 200 optimizer steps**. Full settings and pinned revisions are in [agent.md](agent.md).

Two limits are central to interpretation:

1. Official GSPO uses `seq-mean-token-mean` policy-loss aggregation while CISPO uses `token-mean`. This compares the complete official methods, not clipping alone.
2. The 4B and 0.5B settings differ in model family and task-specific initialization, as well as size and execution settings. They do not isolate a causal parameter-count effect. Each has only one training seed so far.

## Immediate priorities

1. Refresh the existing jobs and prioritize **4B CISPO 26185013** without duplicating or unnecessarily replacing its queued request. It can start before the small run finishes; freeing an L40S does not free an H200.
2. Collect the small-CISPO final state, scheduled final evaluation and checkpoints when available. Its old completion estimate is not a completion result.
3. After the 4B priority work, repair the small-GSPO probe with a short temporary path and validate the real 256-actor startup gate before training.
4. Calibrate tasks to the small model's ability: enough repeatable success signals to learn, with room to improve. Candidate tasks and difficulty levels have not yet been selected.
5. Complete the existing paired comparisons and run matched with/without-clipping and clipping-design experiments on the selected tasks, with independent seeds. Keep behavior diagnostics and reward, initialization or masking interventions separately identified.

The detached cluster watch records status only. It does not automatically repair jobs, change requests, resubmit experiments or notify the team. Detailed completion criteria are in the [current plan](course_project_grpo_clipping/docs/post_midterm_plan.md).

## Completed midterm work: GSM8K clipping pilot

The original pilot used **Qwen2.5-0.5B + LoRA**, one seed, four clipping configurations and **300 optimizer steps per run**. An earlier format-reward failure was diagnosed and the v2 pilot switched to boxed answers.

| GSM8K v2 configuration | Final per-answer accuracy | Mean effective clipping fraction |
| --- | ---: | ---: |
| token_narrow | 39.6875% | 0.0619% |
| token_wide | 39.0625% | 0.0232% |
| seq_narrow | 36.8750% | 33.2604% |
| seq_wide | 38.4375% | 0.9375% |

Evaluation sampled eight answers for each of 200 questions; these accuracies are **not pass@8**. Token and sequence clipping fractions have different counting units. The expected wide-clipping collapse was not observed. Narrow sequence clipping was active and associated with lower reference KL, but did not show an accuracy advantage. There is no multi-seed winner or no-clipping control.

![Training dynamics from the four completed GSM8K pilot runs](course_project_grpo_clipping/results/v2/v2_dynamics.png)

See the [pilot setup and reproduction instructions](course_project_grpo_clipping/README.md), [training code](course_project_grpo_clipping/grpo_clipping_experiment.py), [saved configurations and logs](course_project_grpo_clipping/results/v2/), and [original historical plan](course_project_grpo_clipping/docs/project_planning.md). The earlier stress-test, 1.5B and additional-benchmark ideas remain optional; the current priority is the ALFWorld comparison.

## Repository layout and evidence scope

- `agent.md`: current team handoff, with explicit observation timestamps and research limits.
- `course_project_grpo_clipping/docs/`: current progress and post-midterm plan, alongside the historical proposal.
- `course_project_grpo_clipping/post_midterm/`: public ALFWorld figures and aggregate results. Raw logs, cluster/configuration snapshots, checkpoints and individual trajectories remain in the local/cluster archive.
- `course_project_grpo_clipping/`: original TRL/LoRA pilot scripts and GSM8K results.
- Other directories: inherited ARLArena implementation and documentation.

The cluster ALFWorld runs used official commit `a25a2a229c85431b421ac785fa5f375a99b2072a`, an audited validation-export patch and separate runtime adapters. The handoff documents those deviations; this documentation update does not claim that the repository root is a newly validated, turnkey reproduction environment. Reviewing the saved results does not require GPU access.

## Citation and upstream attribution

```bibtex
@article{wang2026arlarena,
  title={ARLArena: A Unified Framework for Stable Agentic Reinforcement Learning},
  author={Wang, Xiaoxuan and Zhang, Han and Wang, Haixin and others},
  journal={arXiv preprint arXiv:2602.21534},
  year={2026}
}
```

See the [paper](https://arxiv.org/abs/2602.21534) and [upstream repository](https://github.com/WillDreamer/ARL-Arena). ARLArena code retains its original [LICENSE](LICENSE); the `reference` branch preserves the upstream snapshot.
