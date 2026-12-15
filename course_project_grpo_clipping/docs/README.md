# Documentation guide · 文档导航

[English overview](../../README.md) · [中文项目介绍](../../README.zh-CN.md) · [Project files](../README.md)

先从项目介绍理解“做什么、为什么、想得到什么结论”，再按需要阅读下面的材料。运行记录中的状态只适用于其标注的查询时刻。

## 推荐阅读顺序

| 顺序 | 文档 | 主要回答 |
|---|---|---|
| 1 | [项目介绍](../../README.zh-CN.md) / [English](../../README.md) | 研究问题、思路演进、已经做的工作和希望实现的目标是什么？ |
| 2 | [期中后研究规划](post_midterm_plan.md) | 为什么要校准小模型任务难度，怎样研究 clipping 有没有帮助、哪种更有效？ |
| 3 | [GSM8K pilot 报告](gsm8k_pilot.md)与 [ALFWorld 结果](../post_midterm/README.md) | 目前有哪些实际证据，分别能说明什么？ |
| 4 | [当前进度](current_progress.md) | 四组作业最后核实到哪里，哪些对照和修复仍未完成？ |
| 5 | [agent.md](../../agent.md) | 接手时需要知道哪些参数、讨论背景、失败沿革和操作约束？ |

## 按用途查找

- **展示或向队友介绍项目**：使用中英文首页；其中已区分完成、进行中和计划中的工作。
- **直观看懂 ALFWorld 任务**：查看[任务动图、四步动作与来源说明](../demo/README.md)，也可使用[静态图](assets/alfworld-task-demo.png)。
- **查看或复核结果**：GSM8K 的[配置与日志](../results/v2/)；ALFWorld 的[结果汇总](../post_midterm/results_summary.json)、[验证 CSV](../post_midterm/gspo_validation.csv)与[曲线](../post_midterm/gspo_validation_curve.png)。
- **核对推箱子实验**　[原实验](../sokoban/README.md) · [SFT 扩展与复现步骤](../sokoban/sft/README.md) · [测试汇总](../sokoban/sft/data/all_experiment_results.csv) · [报告用图](../sokoban/sft/figures/)
- **运行历史 pilot**：查看 [GSM8K 复现步骤](gsm8k_pilot.md#reproducing-the-pilot)，并从项目目录执行命令。
- **接手集群工作**：先核对当前进度的时间，再读取 agent.md；已有作业是否还在运行需要重新查询。
- **回顾最初提案**：[project_planning.md](project_planning.md) 是历史文件，不代表所有想法都已执行或仍是当前优先级。

## 更新时保持一致

研究动机与阶段变化应同时反映在中英文首页和研究规划；运行状态以 current_progress.md 的时间戳为准，并同步 agent.md。发布新的结果时保留定义、分母、评估时点和支持数据。

本目录的当前进度、规划和交接主要使用中文，pilot 技术说明使用英文。公开 ALFWorld 材料包含汇总数据与图表；原始集群日志、内部快照和完整运行配置仍保留在本地存档。
