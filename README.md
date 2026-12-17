# Agentic RL Stability Lab

**When does clipping help small-model reinforcement learning?**

English · [简体中文](README.zh-CN.md) · [Research plan](course_project_grpo_clipping/docs/post_midterm_plan.md) · [Results](course_project_grpo_clipping/post_midterm/README.md) · [Documentation](course_project_grpo_clipping/docs/README.md)

We study how **clipping design, task difficulty and model capability** interact during language-model reinforcement learning. Our goal is to reproduce the larger-model behavior reported in [ARLArena](https://arxiv.org/abs/2602.21534), then identify tasks on which a smaller model can learn and test whether clipping improves its performance or stability.

NYU NLP course project · **Yuxuan Feng, Yixuan Ma and Lilei Wu**

## An ALFWorld task in action

An agent reads the room description, chooses an action and uses the environment's feedback to decide what to do next. Here, the goal is to **find a mug and put it on the side table**.

![Recorded ALFWorld task: find a mug on the dining table, pick it up, move to the side table and place it there](course_project_grpo_clipping/docs/assets/alfworld-task-demo.gif)

A schematic replay of one successful **4B CISPO-SM smoke-test** episode. The four actions are recorded; the room layout, movement and timing are illustrative. This is not simulator footage or evidence of aggregate method performance. [Static image](course_project_grpo_clipping/docs/assets/alfworld-task-demo.png) · [Transcript, source and renderer](course_project_grpo_clipping/demo/README.md)

## What we want to find out

In policy optimization, clipping limits how changes in action probabilities influence an update. Different rules may restrain harmful updates, but may also restrict useful learning. This project studies policy-loss and importance-sampling clipping; gradient-norm clipping is a separate mechanism.

| Research question | How we intend to answer it |
| --- | --- |
| **Can we reproduce the paper's larger-model behavior?** | Compare official CISPO and GSPO in the 4B ALFWorld setting. |
| **Which tasks let a small model learn enough to make the comparison meaningful?** | Calibrate task difficulty using initial capability, successful trajectories and short training runs. |
| **Does clipping help, and which design helps most?** | Run matched with/without-clipping ablations, then compare granularity and strength using success, learning efficiency and stability. |

The intended outcome is an evidence-based account of **when clipping helps a small model, under which task conditions, and with which tradeoffs**. Task calibration and the new ablations are planned; they are not completed results.

## How the research developed

Our completed **0.5B GSM8K/LoRA pilot** did not show the expected wide-clipping collapse. Narrow sequence clipping activated substantially but did not show an accuracy advantage. That raised a question: was the task or update regime insufficient to reveal a stability benefit?

We then moved to **multi-turn ALFWorld**, where an agent must complete a sequence of household actions. The 0.5B CISPO run produced few successes and repeated the same actions. We tested the same model family on **Sokoban**, where the agent chooses among four moves. Both methods solved some puzzles, which let us track how success changed over training.

“Earlier tasks were too easy” and “ALFWorld is too hard” are working explanations, not established causes. Initialization, rewards and update settings changed too. We will select tasks on separate calibration data before comparing methods.


```mermaid
flowchart LR
    A["Check the paper-scale result<br/>4B CISPO vs GSPO"] --> B["Understand small-model behavior<br/>GSM8K pilot and ALFWorld"]
    B --> C["Calibrate learnable tasks<br/>Planned"]
    C --> D["Compare clipping designs<br/>Matched ablations planned"]
```

The current experiments establish the starting evidence for this research path. The [research plan](course_project_grpo_clipping/docs/post_midterm_plan.md) explains the selection criteria, controls and milestones.

## What we have done

| Work | Evidence so far | What it tells us |
| --- | --- | --- |
| **Small-model pilot** — Qwen2.5-0.5B + LoRA on GSM8K | Four 300-step runs; final per-answer accuracy **36.88%–39.69%**. | Clipping behavior differed, but the expected collapse and a clear sequence-clipping accuracy advantage were not observed. [Pilot report](course_project_grpo_clipping/docs/gsm8k_pilot.md) |
| **4B method comparison** — Qwen3-4B RFT on ALFWorld | Both completed 200 iterations. Final success was **46.88% CISPO** and **85.94% GSPO**. Maximum drawdown was **50.78** and **23.44 points**, respectively. | CISPO led early and declined late. GSPO recovered from its mid-run drawdown. [Analysis](course_project_grpo_clipping/post_midterm/4b_comparison/README.md) |
| **Small-model diagnosis** — Qwen2.5-0.5B + CISPO on ALFWorld | Saved through iteration 132. Validation 125 had **0/128 successes** and **99.89% first-listed-action choices**. | Legal actions can become repetitive without accomplishing the task. The cause needs controlled diagnosis. [Progress and diagnosis](course_project_grpo_clipping/docs/current_progress.md) |
| **Small-model Sokoban** — Qwen2.5-0.5B-Instruct + LoRA | After 100 iterations, held-out success was **11.46% for CISPO-style** and **19.27% for GSPO-style**, compared with **16.15% initially**. | CISPO-style reached a higher development peak. GSPO-style had a smaller drawdown and finished ahead on both splits in this single-seed run. [Experiment and curves](course_project_grpo_clipping/sokoban/README.md) |
| **Sokoban with supervised fine-tuning (SFT)** | Random actions solved **18.23%** of test episodes. SFT reached **69.27%** after one epoch and **89.58%** after three. | Starting from epoch 1, CISPO-style solved **140/192** and GSPO-style **143/192**. Maximum development drawdown was **12.50 vs 6.25 points**. [All eight policies and figures](course_project_grpo_clipping/sokoban/sft/README.md) |
| **Sokoban sequence masking** | In a separate paired run from SFT epoch 1, **CISPO solved 159/192** and **CISPO-SM solved 165/192** test episodes. | Masking gave six more wins (+3.125 points) and a smaller maximum development drawdown (9.38 vs 10.42 points) in one run. [Masking experiment](course_project_grpo_clipping/sokoban/sequence_masking/README.md) |

The 4B comparison was completed and archived by December 12, 2026, Asia/Shanghai. The small ALFWorld CISPO run was archived and stopped after iteration 132. The latest small-GSPO attempt on ALFWorld failed before training. [Job status and history](course_project_grpo_clipping/docs/current_progress.md)

<details>
<summary><strong>View both 4B learning curves</strong></summary>

![4B CISPO and GSPO validation success and drawdown](course_project_grpo_clipping/post_midterm/4b_comparison/alfworld_4b_learning_curves.png)

One training seed per method and 40 validation observations per run. [Metrics CSV](course_project_grpo_clipping/post_midterm/4b_comparison/metrics.csv) · [Figure PDF](course_project_grpo_clipping/post_midterm/4b_comparison/alfworld_4b_learning_curves.pdf)

</details>

## What comes next

| Milestone | Deliverable |
| --- | --- |
| **Complete the small-model ALFWorld comparison** | Repair small-GSPO startup and retain incomplete runs and failures in the record. |
| **Find tasks suited to the small model** | A fixed task selection with repeatable success signals, short-run learning and room to improve, chosen independently of which clipping method wins. |
| **Measure the contribution of clipping** | Matched no-clipping controls and comparisons of clipping granularity or strength, with fixed training conditions and independent seeds. |
| **Explain the outcomes** | Full learning curves, success rates, recovery and drawdown, behavior diagnostics and clearly scoped conclusions. |

Detailed task choices and new ablations have not been finalized. The existing four-run ALFWorld study remains part of the record as we develop the next experiments.

## Read or reproduce our work

| I want to… | Start here |
| --- | --- |
| See what the agent actually does | [ALFWorld task demo and transcript](course_project_grpo_clipping/demo/README.md) |
| Understand the motivation and experimental decisions | [Post-midterm research plan](course_project_grpo_clipping/docs/post_midterm_plan.md) |
| Review the available results | [ALFWorld results](course_project_grpo_clipping/post_midterm/README.md) · [Sokoban baseline](course_project_grpo_clipping/sokoban/README.md) · [Sokoban with SFT](course_project_grpo_clipping/sokoban/sft/README.md) · [GSM8K pilot report](course_project_grpo_clipping/docs/gsm8k_pilot.md) |
| Run the historical GSM8K pilot | [Setup and commands](course_project_grpo_clipping/docs/gsm8k_pilot.md#reproducing-the-pilot) |
| Find our code, configs and figures | [Project directory](course_project_grpo_clipping/README.md) |
| Take over an experiment | [Current progress](course_project_grpo_clipping/docs/current_progress.md), then [agent.md](agent.md) for the full handoff |

Our project code and public results live in **[course_project_grpo_clipping/](course_project_grpo_clipping/)**. The surrounding framework directories are inherited from ARLArena. The [documentation guide](course_project_grpo_clipping/docs/README.md) distinguishes current plans, historical experiments and operational records.

## How to interpret the results

- The 0.5B ALFWorld comparison remains incomplete. The separate Sokoban experiment uses constrained actions and one training seed. Without an unclipped control, the results cannot isolate the effect of clipping.
- Official CISPO and GSPO differ in effective loss aggregation as well as clipping. They are a comparison of complete methods; isolating clipping requires separate controls.
- The 4B model is Qwen3 with ALFWorld RFT initialization; the 0.5B model is Qwen2.5 Instruct. Cross-setting differences do not isolate model size or task difficulty.
- The GSM8K pilot has no no-clipping control, and its wider token clipping is not official CISPO. ALFWorld evaluates task success on valid_seen; GSM8K reports per-answer accuracy, not pass@8.

Public material includes the GSM8K code, configs and logs, ALFWorld aggregate results and figures, and the Sokoban notebooks, scripts, settings, CSVs and figures. Raw cluster records, full ALFWorld run configurations and checkpoints remain in the local/cluster archive. The public ALFWorld material supports review; it is not a complete training distribution.

## Team and upstream work

This is an empirical course project by **Yuxuan Feng, Yixuan Ma and Lilei Wu**, building on [ARLArena](https://github.com/WillDreamer/ARL-Arena). We contribute experiment design, the TRL/LoRA pilot, reward and behavior diagnostics, result analysis and the ongoing replication study.

Upstream code retains its original [LICENSE](LICENSE); the `reference` branch preserves the upstream snapshot. Cluster ALFWorld runs used commit `a25a2a229c85431b421ac785fa5f375a99b2072a` plus documented runtime adapters and a validation-export patch; see [agent.md](agent.md).

<details>
<summary>Reference paper</summary>

[ARLArena: A Unified Framework for Stable Agentic Reinforcement Learning](https://arxiv.org/abs/2602.21534)

```bibtex
@article{wang2026arlarena,
  title={ARLArena: A Unified Framework for Stable Agentic Reinforcement Learning},
  author={Wang, Xiaoxuan and Zhang, Han and Wang, Haixin and others},
  journal={arXiv preprint arXiv:2602.21534},
  year={2026}
}
```

</details>
