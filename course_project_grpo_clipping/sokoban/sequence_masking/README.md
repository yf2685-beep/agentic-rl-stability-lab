# Sokoban · Does sequence masking change CISPO performance?

[Reported metrics](reported_summary.csv) · [Figure PDF](comparison.pdf) · [Colab notebook](Sokoban_CISPO_SM_v2.ipynb) · [中文摘要](../../docs/current_progress.md#sokoban-序列遮蔽对照)

For the separate Instruct-initialized Torch comparison, see [the three-seed results and paired test](torch_multiseed.md).

**CISPO-SM solved 165 of 192 test episodes, six more than CISPO (+3.125 percentage points).** Both policies reached the same peak development success of 87.50% at iteration 70. The masked run finished two development wins ahead and had a 1.04 percentage point smaller maximum drawdown.

![Test wins and maximum development drawdown for the paired masking experiment](comparison.png)

## What changed

We ran two CISPO-style policies on 6×6 one-box Sokoban with a 20-move limit. Both used Qwen2.5-0.5B-Instruct with LoRA and started from the same first-epoch supervised fine-tuning (SFT) checkpoint. Its test score was **131/192 (68.23%)**. The [earlier SFT study](../sft/README.md) reported 133/192 for its starting policy. Use the 159/192 control from this run to estimate the masking difference.

Both arms capped the detached action importance ratio at 1.2. At each optimizer update, the notebook identified trajectories with negative group-relative advantage and a mean log probability change below −0.003 across sampled moves. The change is the current log probability minus the rollout log probability. The control recorded qualifying trajectories and kept their gradients. CISPO-SM set their policy-gradient contributions to zero, keeping the original batch denominator and the reference KL penalty.

| Measure | CISPO | CISPO-SM |
|---|---:|---:|
| Held-out success | 159/192 (82.81%) | 165/192 (85.94%) |
| Mean test reward | 8.418229 | 8.783333 |
| Development start | 75/96 | 75/96 |
| Development peak | 84/96 at 70 | 84/96 at 70 |
| Development final | 81/96 (84.38%) | 83/96 (86.46%) |
| Maximum development drawdown | 10.42 pp | 9.38 pp |
| Mean reference KL | 0.262135 | 0.282005 |
| Mean off-policy KL | 0.005023 | 0.002021 |
| Mean gradient norm before clipping | 3.498068 | 1.990497 |
| Checks meeting the masking rule | 498 | 548 |
| Checks with masking applied | 0/6,400 | 548/6,400 (8.56%) |

**Counting masks.** Each arm ran 100 iterations with 4 map seeds and 4 attempts per seed. The optimizer reused each batch for 4 updates, giving 1,600 sampled episodes and 6,400 masking checks per arm. A trajectory can qualify more than once. The policies can sample different actions as training progresses, so candidate counts can differ.

**Interpretation.** The masked policy had lower off-policy KL and gradient norms, while its reference KL was higher. It moved less from its rollout policy on average but further from the frozen SFT reference. The development drawdown difference was about one episode out of 96. With one training seed and repeated attempts on each puzzle, these observations do not establish a general benefit or a mechanism for training collapse. Both arms used clipping.

## Protocol and files

- **Training** used seed 42, AdamW at 0.00001, a gradient norm cap of 1.0 and a reference KL coefficient of 0.01. The notebook compares initial development episodes and checks that both arms used the same training map schedule.
- **Evaluation** used sampling seed 123, development map seeds 2000–2023 and test map seeds 3000–3047, with four attempts per seed. Success counts individual attempts. Development evaluations occurred at iterations 0, 2 and every 10 iterations through 100. Drawdown is the largest fall from an earlier running peak at these observations. The test evaluates both final policies at iteration 100.
- **Provenance.** The CSV transcribes the completed Colab summary at its displayed precision. Blank SFT cells denote metrics that apply only to RL. Development counts above follow from the displayed rates and 96 attempts. The original per-episode records and training logs are absent from this release. The aggregate checks cannot independently verify the reported drawdowns or identify which maps contributed to the six-win difference.
- **Rebuild the figure.** Run `python plot_results.py` from this directory with Matplotlib installed. It checks reported rates against counts, calculates the test gap and masking rate, and regenerates [PNG](comparison.png) and [PDF](comparison.pdf) figures.
- **Repeat the experiment.** Open the output-cleared [v2 notebook](Sokoban_CISPO_SM_v2.ipynb) in a GPU Colab session. Set a fresh `RUN_NAME` for an independent run. Supply an epoch 1 adapter via `EPOCH1` or leave it blank to train one epoch from BFS demonstrations. Reuse the run name for checkpoint recovery. The notebook exports `results.zip` with the logs and per-map counts. Exact numerical results can vary across sessions.
