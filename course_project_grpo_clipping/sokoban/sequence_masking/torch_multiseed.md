# Sokoban sequence masking across three Torch training seeds

CISPO-style with sequence masking averaged **18.92%** held-out success, compared with **15.63%** for CISPO-style. The mean paired difference was **+3.30 percentage points** (95% CI **−12.03 to +18.63**), with a two-sided paired t-test giving **t(2) = 0.926** and **p = 0.452**. The positive difference in seed 42 did not recur in seeds 43 and 44.

| Training seed | CISPO-style | CISPO-style + masking | Difference (pp) |
| --- | ---: | ---: | ---: |
| 42 | 22/192 (11.46%) | 42/192 (21.88%) | +10.42 |
| 43 | 40/192 (20.83%) | 40/192 (20.83%) | 0.00 |
| 44 | 28/192 (14.58%) | 27/192 (14.06%) | −0.52 |

Each arm trained Qwen2.5-0.5B-Instruct with LoRA on a single Torch L40S for 100 rollout iterations. All arms started with the same initial adapter and shared training RNG seeds within each pair. The 48 held-out map seeds, four attempts per map, and evaluation sampling seed 123 were fixed. The initial policy solved 30/192 test episodes. The 192 attempts estimate each final policy's score. The three independent training seed differences are the observations in the t-test.

Both arms cap the detached action importance ratio at 1.2. The intervention removes the policy-gradient contribution of an episode when its group-relative advantage is negative and its mean current-minus-behavior log-probability change is below −0.003. It averages the policy loss over retained episodes and continues to compute the reference KL over the original batch. In seed 42, masking applied in 71 of 100 iterations, averaging 6.17% of episode-update checks across iterations. That pair's maximum development drawdown was 15.63 pp for CISPO-style and 13.54 pp with masking.

The wide interval reflects limited evidence about retraining variability. This result concerns final held-out success, and the seed-42 drawdown difference is descriptive. The separate [Colab SFT-initialized masking experiment](README.md) uses an SFT checkpoint and keeps the original policy-loss denominator.

## Provenance

Torch completed all six runs and the statistics job on December 16, 2026 (Asia/Shanghai). The [paired test JSON](torch_paired_t_test.json) records the verified aggregate output from job `26766308`. Training job IDs in control/masking order are `26762717`/`26763272` (42), `26766304`/`26766305` (43), and `26766306`/`26766307` (44).
