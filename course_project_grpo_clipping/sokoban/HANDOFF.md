# Sokoban experiment handoff

## 17 Dec 2026 · Sequence masking

[Report figure](sequence_masking/comparison.pdf) · [Reported scores](sequence_masking/reported_summary.csv) · [Protocol](sequence_masking/README.md)

Use this pair together. Test wins were 131 for the shared epoch 1 checkpoint, 159 for CISPO and 165 for CISPO-SM out of 192. The six-win gain is relative to this run’s control. Both methods retained clipping. The 548 masks count update-level decisions across 6,400 checks. The masked run had lower off-policy KL and gradient norm but higher reference KL. The single-seed result leaves the general effect uncertain.

## 16 Dec 2026 · SFT extension for the report

[Full analysis](sft/README.md) · [Test table](sft/data/all_experiment_results.csv) · [Stability metrics](sft/data/stability_summary.csv) · [PNG and PDF figures](sft/figures/)

The largest improvement came from supervised demonstrations. Test success increased from 16.15% initially to 69.27% after one epoch, then 89.58% after three. The uniform random baseline reached 18.23%.

Both RL runs started from **epoch 1**. After 100 iterations, CISPO-style and GSPO-style solved 140 and 143 of 192 test episodes, respectively. Their maximum development drawdowns were 12.50 and 6.25 percentage points. GSPO-style showed less drift in this run. The three-win gap and single training seed warrant caution. Use the development curve to discuss stability and the held-out table to discuss performance.

## 14 Dec 2026 · Original study without SFT

## Shared project

See the [experiment README](README.md), [project index](../README.md), [progress record](../docs/current_progress.md) and [team handoff](../../agent.md).

## Experiment summary

Completed a complementary small-model Sokoban experiment on one Colab T4. Qwen2.5-0.5B-Instruct was adapted with LoRA and constrained four-action sampling on 6×6 one-box Sokoban. Both CISPO-style and GSPO-style trained for 100 rollout iterations (seed 42), with fixed development evaluation and separate held-out map seeds. Both formal policy losses use episode-mean aggregation; the earlier CISPO smoke test used action-mean aggregation. Development success: 14.58% initial, CISPO peak 30.21% at iteration 10 and final 12.50%, GSPO peak 25.00% at iteration 70 and final 21.88%. Held-out success (192 episodes per policy): initial 16.15%, CISPO 11.46%, GSPO 19.27%. Full training logs show mean reference KL 0.477918 vs 0.120429 and mean zero-advantage fraction 69.44% vs 55.00%. CISPO exhibits sustained performance degradation; GSPO is relatively more stable and achieves better final performance in this run. These results are preliminary directional support for the paper, not proof of the original low-ratio/negative-advantage collapse mechanism. One seed, simplified action policy and no masking intervention.

## Paper and slides

Use `figures/success_rate.pdf` for the main stability comparison, `figures/final_test_comparison.pdf` for held-out performance, and the reference/off-policy KL, gradient norm, clipping fraction and zero-advantage curves for diagnostics. The raw CSVs are authoritative. Report all 100 rows for training averages, not only iterations 3–100. Distinguish peak-to-final drop from maximum drawdown. No claim of statistical significance or causal mechanism. Keep the original ZIP and original notebook as private backups; the cleaned notebook removes outputs and account-specific metadata.
