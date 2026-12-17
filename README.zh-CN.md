# Agentic RL Stability Lab

**Clipping 什么时候能帮助小模型更好、更稳定地学习？**

[English](README.md) · 简体中文 · [研究规划](course_project_grpo_clipping/docs/post_midterm_plan.md) · [实验结果](course_project_grpo_clipping/post_midterm/README.md) · [文档导航](course_project_grpo_clipping/docs/README.md)

我们研究强化学习训练中，**clipping 的设计、任务难度与模型能力如何共同影响学习效果**。目标是先检验 ARLArena 在较大模型上描述的现象，再寻找小模型能够学习的任务，研究 clipping 是否有帮助，以及哪种设计更有效。

NYU NLP 课程项目 · **Yuxuan Feng、Yixuan Ma、Lilei Wu**

## 一个 ALFWorld 任务是怎样完成的

Agent 读取房间描述，选择动作，再根据环境反馈决定下一步。下面的目标是：**找到杯子，把它放到边桌上**。

![ALFWorld 真实任务轨迹：在餐桌找到杯子、拿起杯子、走到边桌、放下杯子完成任务](course_project_grpo_clipping/docs/assets/alfworld-task-demo.gif)

这是历史 **4B CISPO-SM 冒烟测试**中一条成功轨迹的示意回放：四条动作来自实际记录，房间布局、移动过程与时间为演示设计，并非模拟器录像。这个例子用于说明任务形态，不能代表算法的总体表现。[静态图](course_project_grpo_clipping/docs/assets/alfworld-task-demo.png) · [完整动作、来源与生成脚本](course_project_grpo_clipping/demo/README.md)

## 我们想回答什么

在强化学习更新中，clipping 会限制新旧策略概率变化对更新的影响。合适的限制可能减少不稳定更新，也可能限制有用的学习。本项目讨论策略损失／重要性采样中的 clipping，它与梯度范数裁剪是不同机制。

| 研究问题 | 我们准备怎样回答 |
|---|---|
| **较大模型上的现象是否与论文一致？** | 在 4B ALFWorld 设置中比较官方 CISPO 与 GSPO。 |
| **什么任务适合用来研究小模型？** | 根据初始能力、成功轨迹频率和短程学习结果校准难度。 |
| **Clipping 有没有帮助，哪种更有帮助？** | 先做条件匹配的有／无 clipping 对照，再比较粒度和强度，观察成功率、学习效率与稳定性。 |

我们最终希望给出有证据支持的回答：**小模型在什么任务条件下需要 clipping，哪些设计带来收益，又有哪些代价。** 任务校准和新的消融仍是计划，尚未完成。

## 我们的思路是怎样发展到这里的

最初，我们在 **0.5B 模型＋LoRA＋GSM8K** 上做了四组 pilot。没有观察到预期的宽裁剪崩溃；窄序列裁剪虽然明显触发，却没有显示准确率优势。这让我们产生疑问：原先的任务或更新条件，是否不足以体现 clipping 的稳定性价值？

随后，我们转向需要连续执行动作的 **ALFWorld 多轮任务**。小模型 CISPO 成功率很低，且反复执行同一动作。我们在 **Sokoban（推箱子）** 上把动作限制为上下左右四个方向。两种方法都能解出部分关卡，便于观察成功率随训练的变化。

“原任务可能太简单”和“新任务可能太难”都是工作假设。初始化、奖励和更新设置也发生了变化，原因还需要分别检验。我们会先用独立校准数据选择任务，再比较算法。

```mermaid
flowchart LR
    A["检验论文原规模现象<br/>4B CISPO 与 GSPO"] --> B["理解小模型行为<br/>GSM8K pilot 与 ALFWorld"]
    B --> C["校准可学习的任务<br/>计划阶段"]
    C --> D["比较 clipping 设计<br/>受控消融待开展"]
```

现有实验为这条研究路径提供起点证据。具体选择标准、控制变量和完成条件见[研究规划](course_project_grpo_clipping/docs/post_midterm_plan.md)。

## 我们已经做了什么

| 工作 | 当前证据 | 它说明了什么 |
|---|---|---|
| **小模型 pilot**：Qwen2.5-0.5B＋LoRA，GSM8K | 四组各 300 个 optimizer steps；最终逐回答正确率 **36.88%–39.69%**。 | 裁剪行为存在差异，但未观察到预期崩溃，也未发现明确的序列裁剪准确率优势。[Pilot 报告](course_project_grpo_clipping/docs/gsm8k_pilot.md) |
| **4B 方法对照**：Qwen3-4B RFT，ALFWorld | 两组都完成 200 步。CISPO 与 GSPO 最终成功率分别为 **46.88%**、**85.94%**，最大回撤分别为 **50.78**、**23.44 个百分点**。 | CISPO 早期领先、后期退化，GSPO 中期回撤后恢复。[结果分析](course_project_grpo_clipping/post_midterm/4b_comparison/README.md) |
| **小模型行为诊断**：Qwen2.5-0.5B＋CISPO，ALFWorld | 已归档至第 132 步。第 125 步验证 **0/128 成功**，**99.89%** 的动作选择候选列表第一项。 | 合法动作可以退化成无进展的重复，具体诱因仍需受控诊断。[进度与诊断](course_project_grpo_clipping/docs/current_progress.md) |
| **小模型推箱子实验**，Qwen2.5-0.5B-Instruct＋LoRA | 各训练 100 轮后，独立测试集成功率为 **CISPO-style 11.46%**、**GSPO-style 19.27%**，初始模型为 **16.15%**。 | 本次单种子实验中，CISPO-style 的开发集峰值更高，GSPO-style 的最大回撤更小，且在开发集和测试集上的最终成功率均更高。[实验与曲线](course_project_grpo_clipping/sokoban/README.md) |
| **推箱子监督微调（SFT）** | 随机策略测试成功率为 **18.23%**。用 BFS 解题示范训练 1 个 epoch 后达到 **69.27%**，训练 3 个 epoch 后达到 **89.58%**。 | 两组强化学习都从第 1 个 epoch 出发。CISPO-style 和 GSPO-style 分别成功 **140/192** 和 **143/192**，开发集最大回撤分别为 **12.50** 和 **6.25** 个百分点。[八组结果和图表](course_project_grpo_clipping/sokoban/sft/README.md) |
| **推箱子序列遮蔽对照** | 在独立复跑中，两组均从同一个 SFT 第 1 轮检查点出发。测试集上，**CISPO 成功 159/192 局，CISPO-SM 成功 165/192 局**。 | 本次开启遮蔽后多成功 6 局（+3.125 个百分点），开发集最大回撤从 10.42 降至 9.38 个百分点。[实验与图表](course_project_grpo_clipping/sokoban/sequence_masking/README.md) |

两组 4B 对照已于 2026-12-12 完成并归档（北京时间）。ALFWorld 小模型 CISPO 在第 132 步后归档并停止，小 GSPO 最近一次尝试在训练前失败。[运行进度与故障沿革](course_project_grpo_clipping/docs/current_progress.md)

<details>
<summary><strong>展开查看两组 4B 训练曲线</strong></summary>

![4B CISPO 与 GSPO 的验证成功率与回撤](course_project_grpo_clipping/post_midterm/4b_comparison/alfworld_4b_learning_curves.png)

每种方法一个训练 seed，各 40 次验证。[汇总指标 CSV](course_project_grpo_clipping/post_midterm/4b_comparison/metrics.csv) · [曲线 PDF](course_project_grpo_clipping/post_midterm/4b_comparison/alfworld_4b_learning_curves.pdf)

</details>

## 接下来想实现什么

| 阶段 | 具体交付 |
|---|---|
| **补齐 ALFWorld 小模型对照** | 修复小 GSPO 启动，保留未完成和失败记录。 |
| **找到适合小模型的任务** | 固定一组能稳定采到成功轨迹、短程可学、仍有提升空间的任务；选择不依赖哪种 clipping 获胜。 |
| **测量 clipping 的作用** | 条件匹配的无 clipping 对照、不同粒度／强度比较，以及多个独立训练 seed。 |
| **解释结果** | 完整学习曲线、成功率、回撤与恢复、行为诊断，以及适用范围清楚的结论。 |

候选任务与新消融尚未最终确定。原有四组 ALFWorld 实验会继续作为研究记录保留，后续实验在此基础上展开。

## 从哪里开始阅读或复现

| 我想了解…… | 阅读入口 |
|---|---|
| Agent 实际在执行什么任务 | [ALFWorld 动图与动作记录](course_project_grpo_clipping/demo/README.md) |
| 研究动机、实验选择与后续目标 | [期中后研究规划](course_project_grpo_clipping/docs/post_midterm_plan.md) |
| 已有结果及对应数据 | [ALFWorld 结果](course_project_grpo_clipping/post_midterm/README.md) · [推箱子原实验](course_project_grpo_clipping/sokoban/README.md) · [SFT 扩展实验](course_project_grpo_clipping/sokoban/sft/README.md) · [GSM8K pilot 报告](course_project_grpo_clipping/docs/gsm8k_pilot.md) |
| 怎样运行历史 GSM8K pilot | [环境与复现命令](course_project_grpo_clipping/docs/gsm8k_pilot.md#reproducing-the-pilot) |
| 自己实现的代码、配置和图表在哪 | [项目目录说明](course_project_grpo_clipping/README.md) |
| 如何接手实验、避免重复工作 | 先看[当前进度](course_project_grpo_clipping/docs/current_progress.md)，再读 [agent.md](agent.md) |

本组代码和公开结果集中在 **[course_project_grpo_clipping/](course_project_grpo_clipping/)**。根目录其余框架代码继承自 ARLArena；[文档导航](course_project_grpo_clipping/docs/README.md)区分当前规划、历史实验与运行交接。

## 怎样理解现有结论

- 0.5B ALFWorld 对照尚未齐全。单独完成的 Sokoban 实验限制了动作空间，仅使用一个训练种子，缺少无裁剪对照，无法单独判断裁剪的作用。
- 官方两方法的实际 loss 聚合也不同，因此比较的是完整方法；要隔离 clipping，需要额外控制变量。
- 4B 是 Qwen3、ALFWorld RFT 初始化，0.5B 是 Qwen2.5 Instruct；现有差异不能单独归因于参数量或任务难度。
- GSM8K pilot 缺少无 clipping 对照，token_wide 也不等于官方 CISPO。GSM8K 报告逐回答正确率，而非 pass@8；ALFWorld 报告 valid_seen 的任务成功率。

公开材料包括 GSM8K 代码、配置和日志、ALFWorld 汇总结果和图表，以及 Sokoban 笔记本、脚本、配置、CSV 和图表。原始集群记录、ALFWorld 完整运行配置及 checkpoint 保留在本地／集群；公开 ALFWorld 材料支持结果审阅，尚不是完整训练发布包。

## 团队与上游工作

本项目由 **Yuxuan Feng、Yixuan Ma、Lilei Wu** 完成，基于 [ARLArena](https://github.com/WillDreamer/ARL-Arena) 开展实证研究。本组工作包括实验设计、TRL／LoRA pilot、奖励和行为诊断、结果分析及进行中的复现。

上游代码保留原 [LICENSE](LICENSE)，reference 分支保存上游快照。集群 ALFWorld 使用固定官方 commit 与经过记录的运行适配和验证导出补丁，细节见 [agent.md](agent.md)。论文：[ARLArena: A Unified Framework for Stable Agentic Reinforcement Learning](https://arxiv.org/abs/2602.21534)。
