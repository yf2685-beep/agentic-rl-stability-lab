# ALFWorld results · 实验结果

[Project overview](../../README.md) · [中文介绍](../../README.zh-CN.md) · [Research plan](../docs/post_midterm_plan.md) · [Run status](../docs/current_progress.md)

这一阶段在多轮 ALFWorld 环境中比较官方 CISPO 与 GSPO，覆盖 **4B 和 0.5B 两种模型设置**。本页集中展示已有结果；作业号、资源请求和故障处理见[运行进度](../docs/current_progress.md)。

**结果更新于 2026-12-12（北京时间）。** 两个 4B 作业均已完成，最终验证和 checkpoint 已核验。

## 目前拿到了什么

| 设置 | 最后核实阶段 | 已有结果 |
|---|---|---|
| **4B GSPO** | 完整完成，200/200 轮 | 最终 **110/128 = 85.9375%**；最大回撤 **23.4375 个百分点**。 |
| **4B CISPO** | 完整完成，200/200 轮 | 最终 **60/128 = 46.875%**；最大回撤 **50.78125 个百分点**。 |
| **0.5B CISPO** | 在归档后取消，已完成 132/200 | 最后一次验证（第 130 步）为 **0/128**。第 125 步轨迹显示明显的重复动作退化。 |
| **0.5B GSPO** | 最近尝试在训练前失败 | 启动失败属于工程问题，不能记为算法成功率为零。 |

## 4B CISPO 与 GSPO

![4B CISPO 和 GSPO 的验证成功率与回撤](4b_comparison/alfworld_4b_learning_curves.png)

CISPO 在前 50 步的每次验证都领先，第 105 步达到 82.81%，第 170 步降至 32.03%。GSPO 有明显中期回撤，但在第 145 步恢复至此前峰值以上，最终领先 CISPO 39.06 个百分点。早期领先和后期差异符合期中预设的方向。两组缺少第 0 步验证，且第 5→50 步净增幅接近，最初学习速度仍无法确定。

[完整分析与训练指标图](4b_comparison/README.md) · [两组汇总指标](4b_comparison/metrics.csv) · [曲线 PDF](4b_comparison/alfworld_4b_learning_curves.pdf)

## 4B GSPO：最终提高，中途有明显回撤

| 验证步 | 成功任务 | 成功率 | 解释 |
|---|---:|---:|---|
| 5 | 34/128 | 26.5625% | 首次训练中验证，不是初始基线。 |
| 95 | 79/128 | 61.71875% | 回撤前峰值。 |
| 135 | 49/128 | 38.28125% | 最大回撤低点。 |
| 145 | 80/128 | 62.5% | 首次恢复并超过第 95 步。 |
| 195 | 111/128 | 86.71875% | 全程最高观测值。 |
| **200** | **110/128** | **85.9375%** | **预定最终评估点。** |

![4B GSPO 成功率与回撤](gspo_validation_curve.png)

从第 95 步到第 135 步下降 **23.4375 个百分点**，随后恢复；第 100–140 步连续 9 次验证都低于此前峰值。这支持“整体改善，但存在明显中期回撤”的描述，不能称为全程平稳。

本次包含一个训练 seed、40 次验证，每次 128 条轨迹，未做 step-0 验证。验证点不是独立训练重复，最高点也不能替代预定最终点。[验证 CSV](gspo_validation.csv) · [曲线 PDF](gspo_validation_curve.pdf)

## 0.5B CISPO：动作合法，不等于完成任务

第 125 步的 128 条验证轨迹全部用完 50 次交互。在 6,400 个动作中：

- **6,393 次（99.89%）**选择候选列表第一项。
- **6,269 次（97.95%）**是 examine，没有一次 take 或 put。
- 所有轨迹都出现至少连续 20 次相同动作；任务成功数为 **0**。

训练前和最早几步曾出现少量成功，之后消失。结合已审计代码与日志，一个有证据支持的解释是：模型学会选择合法动作以避免扣分，却没有保留完成目标的动作链。奖励稀疏、候选顺序、初始化与更新方法的各自作用仍需受控实验区分。

这推动下一步先寻找可学习、仍有挑战的任务，再研究 clipping 的作用。它没有单独证明任务难度是唯一原因，也没有证明 CISPO 一般劣于 GSPO。更详细的分析见[诊断记录](../docs/current_progress.md)与 [agent.md](../../agent.md)。

## 可以直接复核的数据

| 文件 | 内容 |
|---|---|
| [results_summary.json](results_summary.json) | 四组最后确认状态、两组 4B 终点与回撤、小 CISPO 行为计数。 |
| [4B 对照摘要](4b_comparison/summary.json) | 两组逐步验证的描述性统计与源日志校验值。 |
| [gspo_validation.csv](gspo_validation.csv) | 40 个 GSPO 验证点，每个点的 step、success_rate、successes 和 tasks。 |
| [gspo_validation_curve.png](gspo_validation_curve.png) | 供阅读的成功率与回撤图。 |
| [gspo_validation_curve.pdf](gspo_validation_curve.pdf) | 可用于报告的同一张曲线图。 |

CSV 与已审计原始日志的验证序列一致。公开文件不包括原始集群日志、节点快照、完整运行配置、模型 checkpoint 或逐回合原始验证数据；这些材料仍在本地／集群存档，位置见交接记录。

## 下一份证据要回答什么

接下来需要补齐小 GSPO 对照，并对小模型进行任务校准及独立训练重复。当前两种规模还改变了模型家族与初始化，官方两种方法也有 loss 聚合差异。新的 clipping 机制消融需要单独控制这些因素。

[查看任务选择与消融规划](../docs/post_midterm_plan.md) · [查看最后确认的作业状态](../docs/current_progress.md)
