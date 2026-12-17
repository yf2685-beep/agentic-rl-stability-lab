# Agentic RL Stability Lab · 实验与讨论交接记录

[English overview](README.md) · [中文项目介绍](README.zh-CN.md) · [文档导航](course_project_grpo_clipping/docs/README.md)

本文用于接手实验，保留参数、讨论背景、作业沿革和后续约束。首次了解项目可先读中英文首页；当前研究设计以期中后规划为准，运行状态需要按时间戳核对。

项目名称为 **Agentic RL Stability Lab**，突出与环境进行多轮交互、通过动作完成任务的强化学习；GitHub 地址为 [yf2685-beep/agentic-rl-stability-lab](https://github.com/yf2685-beep/agentic-rl-stability-lab)。首页的 [ALFWorld 动图](course_project_grpo_clipping/demo/README.md)取自历史 4B CISPO-SM 冒烟测试的一条成功轨迹，用示意回放展示“找杯子 → 拿起 → 走到边桌 → 放下”；它不是正式 GSPO 或小模型实验的结果展示。

## 2026-12-17 · Sokoban 序列遮蔽对照

[结果与设置](course_project_grpo_clipping/sokoban/sequence_masking/README.md) · [汇总表](course_project_grpo_clipping/sokoban/sequence_masking/reported_summary.csv) · [图表](course_project_grpo_clipping/sokoban/sequence_masking/comparison.pdf)

本次共享起点成功 131/192 局，CISPO 为 159/192，CISPO-SM 为 165/192。报告采用本次配对差值 +3.125 个百分点。上一组 SFT 实验的起点和 CISPO 对照另列。组间均保留裁剪，只切换序列遮蔽开关。

## 2026-12-16 · Sokoban 监督微调与强化学习

[八组对照与复现步骤](course_project_grpo_clipping/sokoban/sft/README.md) · [测试汇总](course_project_grpo_clipping/sokoban/sft/data/all_experiment_results.csv) · [报告用图](course_project_grpo_clipping/sokoban/sft/figures/)

- 小模型经过 1 个 epoch 的监督微调，测试成功率从 16.15% 提升到 69.27%。继续监督训练到第 3 个 epoch 得到本次最高成绩 89.58%。随机策略为 18.23%。
- 两组 RL 都从第 1 个 epoch 开始，各训练 100 轮。CISPO-style 和 GSPO-style 分别成功 140 和 143 局。按 48 个地图种子各自的 4 次尝试统计，GSPO-style 在 6 个种子上赢得更多，35 个持平，7 个更少。
- 开发集最大回撤分别为 12.50 和 6.25 个百分点。只跑了一个训练种子，报告可以描述本次稳定性差异，缺少支持普遍性或因果结论的证据。下方保留未做 SFT 的原实验记录。

## 2026-12-14 补充实验 · Sokoban

[实验记录](course_project_grpo_clipping/sokoban/README.md) · [交接说明](course_project_grpo_clipping/sokoban/HANDOFF.md) · [原始 CSV](course_project_grpo_clipping/sokoban/results/)

Qwen2.5-0.5B-Instruct 在 Colab T4 上使用 LoRA 和四动作策略，两种方法以相同初始化各训练 100 轮。独立测试集每个策略评估 192 局，初始模型成功 31 局（16.15%），CISPO-style 成功 22 局（11.46%），GSPO-style 成功 37 局（19.27%）。本次 GSPO-style 的开发集回撤较小，平均 reference KL 也更低（0.120429 对 0.477918）。

正式训练按轨迹平均策略损失。CISPO 冒烟测试按动作平均，统计时需单独处理。只有一个训练种子，未验证崩溃机制。以下为此前的集群交接快照，ALFWorld 后续结果见[进度记录](course_project_grpo_clipping/docs/current_progress.md)。

> GitHub 同步版（2026-12-11）：快速阅读 [当前进度](course_project_grpo_clipping/docs/current_progress.md)、[期中后规划](course_project_grpo_clipping/docs/post_midterm_plan.md) 和 [公开结果附录](course_project_grpo_clipping/post_midterm/README.md)。本次公开同步文档、验证曲线及汇总指标；原始集群日志、内部配置和节点快照保留在本地／集群，文中相关来源以存档路径标注。

整理日期：**2026-12-11，Asia/Shanghai（北京时间）**。用于向队友同步本轮 ARLArena 研究、实验设置、作业进展、故障处理、分析结论和后续安排。

**时间口径：最近一次远端作业状态确认是 2026-12-11 16:49；0.5B CISPO 的已下载训练日志截至当天 16:17、第 126 步。本文是有时间戳的交接快照，不是实时状态页面。** 本次整理没有重新连接集群。

本文按主题归纳现有对话和本地证据，尽量保留实质内容；它不是逐字聊天导出。重复的“好了”“再认证”等操作合并为登录排障记录，不保留过期认证码或登录凭据。历史预测与已发生事实分别标注；旧报告中的“当前”只指该报告的查询时刻。

## 1. 给队友的一分钟摘要

我们正在做 **4B / 0.5B × CISPO / GSPO** 四组 ALFWorld 强化学习实验，想观察论文中两种方法的学习和稳定性差异，并探索这些现象是否出现在小模型设置中。

- **4B GSPO 已完整完成**：200/200 轮，最终验证 **110/128 = 85.9375%**。中途曾从 61.72% 降到 38.28%，之后恢复，所以不能描述成全程平稳，更不能凭这一组证明 GSPO 比 CISPO 稳定。
- **4B CISPO 已修复早期启动问题并重新提交，仍在排队**：当前作业 **26185013**，需要同一节点的 4 张 H200。最后确认没有开始时间预测；尚无正式训练结果。
- **0.5B CISPO 仍在运行**：作业 **26185015**，已下载日志为 126/200；第 125 步验证仍为 **0%**。逐轮轨迹显示，它很早就退化为几乎总选候选列表第一项，反复查看物体而不完成任务。
- **0.5B GSPO 最近一次重试又在训练前失败**：作业 **26279971**，启动探针的 Unix socket 路径过长；没有进入训练，不能当作算法学习失败。
- **目前可以报告具体观测，尚不能回答哪种方法总体更稳定**：主对照未齐、每组仅一个训练 seed、两种规模的模型家族及初始化也不同。
- 用户最新优先级：等当前小模型实验结束后，优先寻找可用算力让 **4B CISPO 26185013** 开始训练。它已在队列中，可在小模型结束前被 Slurm 调度；不应人为加依赖阻塞它。

## 2. 我们究竟想验证什么

### 2.1 研究问题与原始假设

主问题分两步：**先检验 ARLArena Finding 1 中 clipping 的稳定性现象能否在 4B 设置复现；再找到适合小模型能力的任务，检验 clipping 是否带来收益，以及哪些设计更有效。** 当前 ALFWorld 四组是这条主线的第一轮实验，后续任务选择仍待校准。

期中提出的预期是：宽容的 token 层面裁剪可能前期提升较快、随后退化；序列层面裁剪可能更稳定。这是要检验的假设，不是必须复现的结论。论文提到的约第 130 步附近现象，是需要覆盖的观察区间，不能通过挑 seed、截取曲线或改参数去制造。

现在主比较采用官方 **CISPO vs GSPO**。旧 pilot 的 `token_wide` 只是放宽 PPO 裁剪范围，不等同于 CISPO 的 detached clipped weighting，不能将旧结果重新命名为 CISPO。

### 2.2 比较边界

| 维度 | 本轮实际设置 | 对解释的影响 |
|---|---|---|
| 方法 | 官方 CISPO、官方 GSPO | 是两种完整方法的比较 |
| 有效策略损失聚合 | CISPO：token-mean；GSPO：硬编码 seq-mean-token-mean | 不能声称唯一改变的是 clipping |
| 额外 sequence masking | 四组全部关闭 | sequence clipping 与 sequence masking 是不同机制 |
| 4B 初始化 | Qwen3、ALFWorld RFT checkpoint | 已具备任务相关能力 |
| 0.5B 初始化 | Qwen2.5、通用 Instruct checkpoint | 与 4B 同时存在家族和初始化差异 |
| 训练重复 | 每组一个训练 seed | 未形成多 seed 显著性或普遍稳定性证据 |
| 评估 | ALFWorld valid_seen、采样解码 | 不是 valid_unseen 泛化结果；存在生成随机性 |

“模型规模是否影响两种方法差异”需要比较各模型设置内 CISPO–GSPO 的差值。不能仅以“大模型一组高、小模型一组低”归因为规模，也不能把“一组显著、另一组不显著”当作两组差异显著。

设计依据：期中主线核对（本地存档：`MIDTERM_ALIGNMENT_20261208.md`；未公开上传）、原始路线图（本地存档：`ARL_REPRODUCTION_ROADMAP.md`；未公开上传）、[ARLArena 论文](https://arxiv.org/abs/2602.21534)。路线图含更广的多方法、多任务、多 seed 计划，不代表这些实验已全部执行。

### 2.3 我们的研究思路：先复现较大模型，再找到适合小模型的任务

2026-12-11 补充的研究主线是：**先检验较大模型的 clipping 现象是否与论文描述一致，再找到小模型能够学习、又有挑战性的任务，检验 clipping 是否有帮助，以及哪一种 clipping 更有帮助。**

1. **先做论文原规模的参考比较。** 用当前 4B CISPO／GSPO 实验检查学习曲线、回撤与恢复是否呈现论文描述的差异。我们想验证这个现象是否成立，不能因 GSPO 一组跑完就宣布复现成功，也不要求结果必须符合论文。
2. **小模型早期实验没有显示出明确的 clipping 性能收益。** GSM8K pilot 中，宽 token 裁剪触发很少，窄 sequence 裁剪明显触发并改变了 KL 等指标，但没有显示准确率优势。直观上是“clipping 似乎没帮上多少忙”，准确结论应限制为“现有设置未显示明确性能收益”，不是“clipping 没有作用”；当时没有无 clipping 对照。
3. **任务或训练条件不够有挑战性，是一个待验证解释。** 我们怀疑此前任务可能不足以暴露 clipping 的稳定性价值，或更新太温和，使部分裁剪规则很少生效。但 GSM8K 成功率只有约 37%–40%，并非已经轻松解出全部题目；LoRA、学习率、更新次数等也可能解释现象，尚不能认定“任务太简单”就是原因。
4. **更复杂的 ALFWorld 又暴露出小模型成功信号不足。** 当前 0.5B CISPO 很早退化为重复合法动作，成功率接近零。任务对当前模型／初始化可能过难，但奖励稀疏、候选顺序和行为退化也可能参与；小 GSPO 对照尚未齐全。这还不能单独证明复杂任务必然不适合小模型，更不能据此判定 clipping 无效。
5. **下一步先寻找难度与小模型能力匹配的任务。** 目标是能反复采到足够成功轨迹、短程训练可学，同时仍有提升空间。优先考虑可控制难度、规划链长度或任务类型的设置；候选任务尚未确定。用独立筛选集校准初始能力和学习信号，不依据哪种 clipping 更容易获胜来选择任务。
6. **在合适任务上分开回答两个问题。** “clipping 是否有帮助”需要在同一目标函数下比较有／无 clipping；“哪种 clipping 更有帮助”再比较 token／sequence、裁剪强度或官方 CISPO／GSPO。机制消融应固定 loss 聚合、模型、初始化、奖励、采样和预算；官方方法对照仍按完整方法解释。报告成功率、样本效率和稳定性，而不只看最佳点。

可以向队友概括为：**较大模型上的论文现象复现 → 小模型早期收益不明显 → 怀疑任务／更新压力不匹配 → 复杂任务出现低成功率 → 先校准任务难度，再比较 clipping 的有无及不同设计。**

这一主线提出的是后续研究方向，不是已经完成的消融或已确认的难度因果结论。原四组结果继续保留，4B CISPO 26185013 仍是当前运行优先级；本次只补充规划，没有改变或新启动实验。


## 3. ARL 的任务是什么：当前四组都在做 ALFWorld

这类训练中的模型充当 agent，循环执行：**读取观察 → 推理并生成动作 → 环境执行 → 接收反馈 → 再决策**。许多任务具有执行性质，同时要求理解目标、记住状态和规划多个步骤。

ARLArena 的任务包括 ALFWorld（虚拟家务）、WebShop（模拟购物）、Sokoban（推箱子规划）及结合代码解释器的数学任务；仓库也有搜索相关支持。**本轮四个作业全部是 ALFWorld，不是四种不同任务或四个 benchmark。**

ALFWorld 常见任务包括拿取后放置、拿取两个物体后放置、借助灯光查看物体，以及加热、冷却、清洗后放置。动作可能是 `go to`、`open`、`take`、`put`、`examine` 等。

例如“把热杯子放到边桌”需要找到杯子、拿取、加热并放到指定位置。连续 50 次执行合法的“查看柜子”，格式再正确也不能算完成。因此必须分开看**动作合法率**和**任务成功率**。

## 4. 四组作业的最后确认状态

| 配置 | 当前／最近作业 ID | 最后确认状态 | 进度、结果与下一步 |
|---|---|---|---|
| 4B GSPO | **25993297** | COMPLETED，退出 0:0 | 200/200；最终 85.9375%；保留完整结果 |
| 4B CISPO | **26185013** | PENDING，12/11 16:49 | 没有可靠开始时间；等待同节点 4 H200；当前首要任务 |
| 0.5B CISPO | **26185015** | RUNNING，12/11 16:49 | 下载日志截至 16:17 为 126/200；validation 125 为 0%；已核验 checkpoint 120 |
| 0.5B GSPO retry3 | **26279971** | FAILED，退出 1:0 | 12/11 16:28:43 开始，16:31:29 结束；2 分 46 秒；训练前探针失败 |

4B GSPO 于 **12/9 12:30:16** 开始、**12/10 11:42:01** 结束，实际耗时 **23:11:45**。

0.5B CISPO 于 **12/10 13:21:33** 在 gl038 开始。16:49 的 RUNNING 状态不意味着已知其准确训练步数；126 是 16:17 下载日志的进度。

旧记录曾预测 retry3 在 12/11 18:15 开始，但后来它已于 16:28 开始并失败，该预测已失效。

状态证据：最新优先级记录（本地存档：`reproduction/export_fix_20261207/PRIORITY_4B_CISPO_20261211.md`；未公开上传）、4B 监控快照（本地存档：`reproduction/export_fix_20261207/preflight/4b-cispo-watch-status-20261211.json`；未公开上传）、小模型 GSPO 终态（本地存档：`reproduction/export_fix_20261207/preflight/gspo-retry3-status-20261211.json`；未公开上传）。

## 5. 模型、代码与运行环境

| 项目 | 固定版本／设置 |
|---|---|
| 4B 模型 | UCLA-SCAI/Qwen3-4B-rft-alfworld |
| 4B revision | b1d1c338ad22116eaf63b42edb471283440f9870 |
| 0.5B 模型 | Qwen/Qwen2.5-0.5B-Instruct |
| 0.5B revision | 7ae557604adf67be50417f59c2c2f167def9a775 |
| ARL-Arena 官方 commit | a25a2a229c85431b421ac785fa5f375a99b2072a |
| Python / PyTorch | 3.12.15 / 2.6.0+cu124 |
| Ray / vLLM / FlashAttention | 2.47.1 / 0.8.5 / 2.7.4.post1 |
| 训练类型 | 全参数 BF16；lora_rank=0，非旧 GSM8K pilot 的 LoRA |
| 并行与 rollout | 单节点，FSDP + vLLM，同步 rollout，tensor parallel=1 |
| Offload | actor 参数／optimizer 不 offload；reference 参数 offload |
| 省显存选项 | gradient checkpointing、remove padding 开启 |

官方 checkout 保留的工程改动是已审计的**验证导出补丁**：安全处理可选数组，并对齐每轮真实 prompt、output 与 traj_uid；未改算法或采样。端口、FileStore、分批启动等修复位于独立启动适配器，历史运行和提交源文件按 attempt 归档。

0.5B 是 Qwen2ForCausalLM，hidden size 896、24 层；初始权重约 988,097,824 bytes、290 个 tensor。模型与数据资产检查记录见小模型提交说明（本地存档：`reproduction/export_fix_20261207/SMALL_PAIR_SUBMISSION_20261208.md`；未公开上传）。

## 6. 共同训练与评估参数

以下是主实验实际配置的摘要；完整命令与配置以各作业的 planned_run / manifest 为准。

| 参数 | 数值／含义 |
|---|---|
| 环境与数据划分 | alfworld/AlfredTWEnv；训练 train，验证 valid_seen |
| 资产清单 | train 3,553 games；valid_seen 140 games |
| 每轮训练任务／分组采样 | data.train_batch_size=16；env.rollout.n=8，共 128 条训练轨迹 |
| 验证批量 | 128 条轨迹 |
| 环境交互上限／历史 | max_steps=50；history_length=2 |
| 文本长度上限 | prompt 2,048 tokens；response 512 tokens |
| 学习率／权重衰减 | 1e-6 / 0.01 |
| 学习率日程 | constant；warmup ratio=0 |
| PPO mini-batch／epoch | 256 / 1；shuffle=false |
| 熵系数 | 0.001 |
| KL | use_kl_loss=true；coef=0.01；low_var_kl；kl_loss_update=true |
| KL 与任务奖励 | use_kl_in_reward=false；gamma=0.95 |
| 无效动作惩罚 | 开启，系数 0.1 |
| 训练预算 | total_epochs=200；total_training_steps=null |
| 验证／保存频率 | 每 5 轮验证，每 10 轮保存，保留 2 份 actor checkpoint |
| 恢复策略 | resume 关闭；Requeue=0；未验证精确续训 |
| 种子 | environment=0，data sampler=1，vLLM 官方 fallback=0 |
| 训练采样 | temperature=1，top-p=1，top-k=-1 |
| 验证采样 | do_sample=true，temperature=0.6，top-p=0.95，top-k=20 |
| vLLM rollout.n | 1；与环境侧 env.rollout.n=8 不同 |

当前 carrier loader 长度为 1，因此 200 epochs 对应 **200 次 rollout／更新迭代**，不能称为“200 个 optimizer steps”。每轮包含多条、多回合轨迹。

Parquet 中的 carrier 行是加载框架所需的载体，真正任务由环境 reset 产生；128 条轨迹不保证是 128 个互不重复、统计独立的游戏。固定种子也不等于已经实现完整确定性。

来源：4B CISPO 提交配置（本地存档：`reproduction/export_fix_20261207/attempts/26185013/planned_run.json`；未公开上传）、0.5B CISPO 运行 manifest（本地存档：`reproduction/export_fix_20261207/runs/cispo-small-retry-seed0-26185015/manifest.json`；未公开上传）、0.5B GSPO retry3 配置（本地存档：`reproduction/export_fix_20261207/attempts/26279971/planned_run.json`；未公开上传）。

## 7. 方法差异、规模差异与资源申请

### 7.1 数值配置的差异

| 参数 | 4B | 0.5B |
|---|---|---|
| actor／reference／log-prob microbatch per GPU | 32 | 4 |
| vLLM gpu_memory_utilization | 0.4 | 0.3 |
| val_before_train | false | true |
| 每个环境 actor 的 CPU 预留 | 0.2 | 0.05 |

两组小模型先做 step-0 验证；4B 完整训练没有 step-0 验证，不能把其 step 5 当作训练前基线。初始验证也会推进环境／生成随机流，这是跨模型设置需要披露的差异。

| 参数 | CISPO | GSPO |
|---|---|---|
| clip_ratio_low | 1.0 | 0.003 |
| clip_ratio_high | 0.2 | 0.004 |
| 有效 PG loss 聚合 | token-mean | seq-mean-token-mean |
| use_seq_mask | false | false |

配置仍保留 seq_mask_delta=0.003、tau_pos=1.0、tau_neg=1.05，但 masking 关闭，不能把本轮称为 sequence masking 消融。两方法的 clip 参数用于各自实现，不宜只按数值大小作等价解释。

### 7.2 资源配置

| 作业／阶段 | GPU | CPU | 主机内存 | 时限 |
|---|---|---:|---:|---|
| 已完成 4B GSPO 25993297 | 同节点 4 H200 | 64 | 256G | 48 小时 |
| 当前 4B CISPO 26185013 | 同节点 4 H200 | 64 | **384G** | 48 小时 |
| 当前 0.5B CISPO 26185015 | 1 L40S | 16 | 192G | 48 小时 |
| 0.5B GSPO 后续重试 | 1 L40S | 16 | 192G | 48 小时 |

首轮两组小模型申请的是各 1 H200，12/10 重提时一起切换为 L40S，保持两方法资源一致。正常 public 分区、gpu48 QoS，账号 torch_pr_926_general，用户 yf2685。

4B CISPO 内存从 256G 提高到 384G，是因为已完成 GSPO 的 MaxRSS 约 **255.956 GiB**，非常接近原上限。训练日志的 perf/cpu_memory_used_gb 统计整节点使用量，不能拿它代替作业自己的 MaxRSS。

小模型 256 个环境 actor 预留 12.8 CPU，加 TaskRunner 和 FSDP placement 约 2 CPU，共 14.8，适配 16 CPU。4B 仅环境 actor 就预留 51.2 CPU，因此不能直接把申请改成 32 CPU 而不改并验证运行配置。

## 8. 已完成的 4B GSPO：完整曲线说明了什么

原始日志解析出 **200 个唯一训练步、40 个验证点**，验证在 5、10、…、200 步；没有补点或平滑。

| 验证步 | 完成任务 | 成功率 | 解释 |
|---|---:|---:|---|
| 5 | 34/128 | 26.5625% | 第一次训练中验证，不是初始基线 |
| 95 | 79/128 | 61.71875% | 中期回撤前的历史峰值 |
| 135 | 49/128 | 38.28125% | 最大回撤低点 |
| 145 | 80/128 | 62.5% | 首次恢复并超过 step 95 |
| 195 | 111/128 | 86.71875% | 全程最高观测点 |
| **200** | **110/128** | **85.9375%** | **预定最终评估点，应作为最终成绩** |

最大回撤为 **23.4375 个百分点**，相对 step 95 下降约 37.97%。第 100–140 步连续 **9 次验证**都低于 step 95 的峰值，不能说只是一次偶然下降。到 step 145 恢复，随后达到更高水平。

后 50 步对应 10 次验证，均值 **79.53125%**，范围 **72.65625%–86.71875%**，该窗口最大回撤 9.375 个百分点。后 100 步均值 65.3125%，范围 38.28125%–86.71875%。这些是一个训练 seed 内的描述性统计，不是独立重复实验。

![4B GSPO 验证曲线与回撤](course_project_grpo_clipping/post_midterm/gspo_validation_curve.png)

已解析数值指标均有限，记录的梯度范数约 0.241–1.066；动作及格式有效率早期提高后保持较高。参考 KL 后期上升，但成功率也恢复，不能仅凭这种关联解释回撤原因。

最终分数已按 traj_uid 逐轨迹核对，与日志一致。checkpoint 200 的四 rank 模型、优化器及额外状态文件存在且非空；尚未进行完整张量加载或精确续训验证。

**可向队友表述：本次 4B、seed 0 的 GSPO 训练总体获得性能提升，存在明显中期回撤，之后恢复，最终验证为 85.94%。** “GSPO 全程稳定”“没有持续下降”“已经证明比 CISPO 稳定”都超出现有证据。

是否将回撤称为 collapse，必须先明确持续时间和幅度的判据。此前讨论过“下降 10 个百分点／相对下降 25%、连续 3 次评估”等候选标准，它们未预注册，不能事后描述成预先确定的判据。40 个验证点也不能当作 40 次独立训练做 t-test。

证据：完整曲线分析（本地存档：`reproduction/export_fix_20261207/GSPO_CURVE_REVIEW_20261210.md`；未公开上传）、最终分数与 checkpoint 审计（本地存档：`reproduction/export_fix_20261207/preflight/completed-4b-gspo-final-20261210.json`；未公开上传）、[验证 CSV](course_project_grpo_clipping/post_midterm/gspo_validation.csv)、训练指标 CSV（本地存档：`reproduction/export_fix_20261207/analysis/gspo_4b_25993297/training_metrics.csv`；未公开上传）、[曲线 PDF](course_project_grpo_clipping/post_midterm/gspo_validation_curve.pdf)。

## 9. 0.5B CISPO 为什么一直显示 0%：程序在跑，行为已经退化

审计覆盖训练日志 0–126 步、全部 26 次验证指标，以及 0、5、50、100、125 步的完整验证导出，共 **31,985 个回合**。相关六个本地／远端代码文件的 hash 已核对一致。

### 9.1 直接观察到的原因

| 验证步 | 成功任务数 | 动作合法率 | 选择候选列表第一项 | 每条轨迹平均不同动作数 |
|---|---:|---:|---:|---:|
| 0，训练前 | 1/128（0.78%） | 24.09% | 13.19% | 26.54 |
| 5 | 0/128 | 99.94% | 99.14% | 2.08 |
| 50 | 0/128 | 99.97% | 99.91% | 2.02 |
| 100 | 0/128 | 99.86% | 99.08% | 2.08 |
| 125 | 0/128 | 99.95% | 99.89% | 2.02 |

第 125 步，128 条验证轨迹全部用完 50 次交互：6,400 个动作中 **6,393 个选择第一项**，**6,269 个（97.95%）是 examine**，没有一次 take 或 put。所有轨迹都出现至少连续 20 次相同动作。

真实例子：“把热杯子放到边桌”。模型先执行一次 go to cabinet 1，随后 **49 次 examine cabinet 1**，环境始终提示柜子关闭。候选列表中明明有 open cabinet 1，输入也有目标及近期观察，但模型一直重复查看，直到超时。

训练第 1、2 步曾分别成功 1/128、4/128；第 **3–126 步训练成功率全部为 0**。训练前验证成功 1/128；第 5–125 步共 **25 次验证全部为 0**。因此不是“模型从来没有成功过”，而是很早失去了少量已有成功行为，尚未恢复。

### 9.2 有证据支持的机制解释

环境的任务奖励是 **10 × won**；任务未完成为 0。训练另对非法动作扣 **0.1**。合法但无进展的重复查看通常为 0，不因重复本身扣分。

分组优势计算会对同组奖励做均值／标准差归一化；当同组有负分动作时，合法零分动作也可能获得相对正优势。模型很快学会“选一个确定合法的选项，避免扣分”，但成功轨迹太少、随后消失，缺乏推动完整操作链的正向信号。

训练动作合法率从第 1 步 9.14% 上升到第 5 步 99.33%、第 126 步 99.91%；第 126 步奖励最大值仍为 0、最小值约 −0.1、均值约 −0.00009375，与上述解释一致。

**已确认的是重复动作退化及第一项选择偏向；奖励机制是代码和日志支持的解释，尚未通过控制变量实验确定唯一诱因。** 不能单独归咎于 CISPO，也不能把与 4B 的差异只归咎于参数规模。不同验证快照可能抽到不同任务，也不是逐任务的严格配对实验。

### 9.3 排查了哪些其他可能性

- 按导出奖励重算成功轨迹数，与日志相符；计分代码最终使用环境 won。未发现成功率被固定写成零的证据。导出没有独立原始 won 字段，尚未做环境重放，因此是计分路径一致性检查。
- 所有审计回合均能解析；第 125 步动作合法率约 99.95%，当前主要问题已不是格式不对。
- 日志中的 prompt 最大 1,289 tokens，低于 2,048 上限；第 126 步回复触达 512-token 上限约 0.094%。未见大规模截断解释重复行为的证据。
- 模型更新和 checkpoint 持续推进，指标未出现 NaN/Inf。但后期裁剪前梯度范数有尖峰：step 33 为 118.4、64 为 124.9、114 为 263.0。不能说数值过程完全平稳；这些尖峰又晚于早期退化，不能解释退化起点。

后续可用保存的 checkpoint，在相同状态打乱候选顺序，检查是否仍追随第一项；再分别做成功轨迹预热和无效动作惩罚消融。每次只改一项，对 CISPO／GSPO 使用相同条件。**这些是建议，尚未执行；本次诊断没有修改或取消当前训练。** 只延长训练时间尚不是有证据支持的修复。

证据：零成功率诊断全文（本地存档：`reproduction/export_fix_20261207/CISPO_ZERO_SUCCESS_DIAGNOSIS_20261211.md`；未公开上传）、分析汇总与实例（本地存档：`reproduction/export_fix_20261207/analysis/cispo_05b_zero_26185015/summary.json`；未公开上传）、全部训练指标（本地存档：`reproduction/export_fix_20261207/analysis/cispo_05b_zero_26185015/training_metrics.csv`；未公开上传）、原始日志与验证快照（本地存档：`reproduction/export_fix_20261207/runs/cispo-small-retry-seed0-26185015/`；未公开上传）。

## 10. 0.5B CISPO 还要多久

截至 **12/11 16:17** 的日志为 126/200，尚余 74 轮。当时按最近耗时估算：

| 估算窗口 | 平均每轮 | 从该日志快照起的剩余时间 |
|---|---:|---:|
| 最近 10 轮 | 787.71 秒 | 16.19 小时 |
| 最近 20 轮 | 810.86 秒 | 16.67 小时 |
| 最近 50 轮 | 821.30 秒 | 16.88 小时 |

12/11 约 16:58 向用户同步的口径是“还需约 **15–17 小时**，若保持速度，可能在 **12/12 08:00–10:00** 完成”。这是基于当时日志的估计，不是本文写入时重新查询的进度或完成承诺。

作业 48 小时时限大约到 **12/12 13:21**。验证、保存、节点性能和失败轨迹长度都会影响耗时；是否完成必须查询新日志及 Slurm 终态，不能仅根据时钟推断。

## 11. 所有正式作业与重试的沿革

同一配置可能有多个作业 ID；下表用于防止把旧失败、旧排队状态与新作业混淆。重试不会抹去历史失败。

| 配置／尝试 | 作业 ID | 最后已知结果 | 原因或说明 |
|---|---|---|---|
| 4B GSPO 首轮 | 25993297 | COMPLETED | 完整 200 轮 |
| 4B CISPO 首轮 | 25993296 | FAILED | TCPStore 初始化 EADDRINUSE |
| 4B CISPO retry | **26185013** | PENDING | 独立 FileStore、384G 内存；尚待资源 |
| 0.5B CISPO 首轮 | 25994688 | FAILED | Ray gRPC bind 的 EADDRINUSE |
| 0.5B CISPO retry | **26185015** | RUNNING | 显式端口与 L40S；已到 126 轮日志 |
| 0.5B GSPO 首轮 | 25994689 | CANCELLED | 跑到 step 10 后取消；原因未查明 |
| 0.5B GSPO retry | 26185017 | FAILED | gl064 上 runtime-env 连接问题，未进入训练 |
| 0.5B GSPO retry2 | 26206620 | FAILED，2:0 | gl040；12/10 18:37:12–18:45:58，8 分 46 秒；连接压力 |
| 0.5B GSPO retry3 | 26279971 | FAILED，1:0 | 12/11 16:28:43–16:31:29，2 分 46 秒；探针 socket 路径过长 |

首轮提交时间：4B 两组为 12/8 20:01:12，小模型两组为 12/8 20:34:30–31。三组重提时间为 12/10 12:57:19–21。

**工程失败与研究结果必须分开报告**：启动失败说明系统尚未跑通；作业 CANCELLED 也不自动说明训练崩溃；0.5B CISPO 的重复动作退化才是训练轨迹中直接观测到的行为问题。

## 12. 已完成的工程修复，以及尚未验证的部分

### 12.1 12/10 三组重提的修复

1. **TCPStore 端口占用**：每次运行使用全新的 FileStore rendezvous，避开默认空闲 TCP 端口选择的竞争。
2. **Ray bind 端口占用**：针对 Ray 2.47.1 分配 **512 个 worker 端口和 8 个服务端口**，避开系统临时／保留范围；做 bind 探测，并用同用户节点本地 flock 隔离。
3. **隔离运行时**：每组使用独立 Ray、临时目录、日志和输出目录；不覆盖历史实验。
4. **资源调整**：小模型两组统一改用 L40S；4B CISPO 内存提高到 384G。
5. **保留科学配置**：任务、采样、种子、loss、microbatch 和 200 轮预算保留；小模型重新从固定初始模型训练，不接着旧 step 10 恢复。

端口预留不等于绝对隔离：探测 socket 释放到 Ray 接管之间仍可能与其他用户显式 bind 竞争。修复通过检查不等于每个新 GPU 作业已实测启动成功。

当时 Torch 上 **65 项回归通过**，真实 Ray 与四 rank Gloo FileStore all-reduce 通过，三组真实 Hydra／worker 配置构造通过；另外 4 项提交预测分类检查通过。早期提交阶段也记录了 4B 的 40 项、加入小模型后的 48 项集群测试通过；这些是各阶段工程验证，不是额外训练实验。

### 12.2 retry2：与“端口已占用”不同的连接耗尽迹象

26206620 的 runtime-env agent 仍存活，但 raylet 反复报告 **Cannot assign requested address / EADDRNOTAVAIL**。节点 TIME_WAIT 从 1 上升到 **28,211**；临时端口范围 32768–60999 共 **28,232** 个。还出现大量 worker 启动限速与等待。

这些支持启动突发连接压力的解释，但计数是整节点的，不能把每一个 socket 都归因于该作业；尚未唯一定位所有上游重试环节。这与 EADDRINUSE 的“绑定端口已被使用”不同，不能只换一个节点盲目重提。

### 12.3 retry3：修复方案与实际失败位置

新适配器在远端 TaskRunner 内包装官方 ALFWorld 构造：每批最多启动 **8 个 actor**，调用 Ray 内置 __ray_ready__ 等待就绪，再启动下一批。保留 **128 train + 128 validation**、顺序、种子、CPU 预留和训练配置；就绪探测不 reset／step 环境。

真实 Hydra 入口检查曾发现包配置路径问题，改为指向官方原配置目录的绝对路径后通过；**8 项专项测试**及不启动 Ray 的真实入口检查通过。

该作业强制先在自己的分配内运行 **256 actor CPU 启动探针**，通过后才训练。实际探针继承 Slurm 的长 TMPDIR（/state/partition1/job-26279971/...），令 AF_UNIX socket 完整路径超过 **107 bytes**，在 Ray 真正初始化和 actor 测试之前就失败。

所以这次既没有证明分批启动有效，也没有证明再次出现连接耗尽。训练启动器本已有短 /tmp/arl-ray-... 路径；故障在新探针。

**后续待做、尚未提交**：用单独版本把探针目录明确放到短 /tmp 路径，并验证生成的完整 socket 路径长度，再运行真实启动门槛。不能悄悄修改已归档 retry3 源文件或重复调用已接受的提交器。用户已把 4B CISPO 放在首位，之后没有继续提交小模型 GSPO 重试。

证据：三组修复与提交（本地存档：`reproduction/export_fix_20261207/RETRY_SUBMISSION_20261210.md`；未公开上传）、retry2 记录（本地存档：`reproduction/export_fix_20261207/GSPO_RETRY2_20261210.md`；未公开上传）、retry3 记录（本地存档：`reproduction/export_fix_20261207/GSPO_RETRY3_20261211.md`；未公开上传）、真实运行时检查（本地存档：`reproduction/export_fix_20261207/preflight/retry-real-runtime-20261210.json`；未公开上传）。

## 13. GPU 利用率警告邮件的解释

邮件针对 **4B GSPO 25993297**，节点 gh110，物理 GPU 0、3、4、6。四张卡的邮件平均利用率为 **69.03%、71.25%、71.16%、71.24%**，均值约 **70.67%**。

| 邮件字段 | 数值 | 含义 |
|---|---:|---|
| warning_criteria | 75% | 低于该值会进入告警条件 |
| cancellation_criteria | 60% | 更低且持续满足规则时，可能触发取消 |
| warning | 1 | 本封邮件是警告 |
| cancel_job | 0 | 本封邮件未宣布取消作业 |

通俗理解：系统觉得申请的 GPU 在统计时间内没有足够忙，因此提醒提高使用效率。邮件说明低利用率持续超过 2 小时可能取消；这次四卡均高于 60% 取消阈值，作业继续运行，后来完整完成。

在作业内另做过约 20 秒只读 nvidia-smi 采样，修正 GPU 编号后，后四次采样的四卡都达到 **96%–98%**。这证明那个短时阶段 GPU 很忙，不能拿它否定邮件的长期平均值。物理 0、3、4、6 在分配内映射为 0、1、2、3；第一轮按物理编号只读到两卡的记录单独保留，不用于四卡统计。

ALFWorld 训练交替进行 GPU 生成、CPU 解码和预处理、同步环境 step，还要验证、保存和同步 FSDP／vLLM 权重，可能产生阶段性等待。现有计时不足以拆出每个阶段到底造成多少 GPU 空闲，不能指定其中一个是已确认根因，也没有用无意义的 GPU 负载凑利用率。

关于“为什么以前没有”：没有证据证明集群最近改了政策；训练阶段、负载和统计窗口变化都可能影响是否跨过阈值。不能由以前没收到邮件推断现在代码一定坏了。

邮件中 job_start_time 的时区未明确；本文实际开始／结束时间使用经换算的 Slurm 记录，不直接照抄邮件时间。首轮 0.5B GSPO 的取消原因也没有可靠记录，**不能据此断言同样是利用率导致**。

证据：GPU 告警分析（本地存档：`reproduction/export_fix_20261207/GPU_WARNING_REVIEW_20261210.md`；未公开上传）、四卡采样（本地存档：`reproduction/export_fix_20261207/gpu_utilization_check_20261210_all4.json`；未公开上传）。

## 14. 为尽快启动 4B CISPO，查过哪些 request 配置

用户已要求“尽可能快地运行 4B CISPO，必要时改 request”。已检查公共资源与正常提交预测；没有发现经过验证且确实更快的替代资源形状。

| 方案 | 检查结果／未采用原因 |
|---|---|
| 4 H200、64 CPU、384G、48h | 正式作业已接受；test-only 无可用预测，不等于正式提交被拒 |
| 内存降为 320G、48h | 12/10 预测没有改善 |
| 384G、36h 或 30h | 12/10、12/11 检查没有更早分配预测；完整 CISPO 用时也未验证 |
| 缩到 24h | 历史预测约 12/20 01:47；GSPO 实跑 23h11m，余量不足 |
| CPU 降到 32、48h 或 36h | 12/11 预测仍不成功；现有 actor 预留也超出 32 CPU，需另改配置 |
| 正常 H100／B200 申请 | 站点正常准入拒绝 |
| 直接换更小 GPU | 4B GSPO 记录 GPU allocated／reserved 峰值约 109.58／116.19 GiB，适配未经验证 |
| 排除 gh110 | 站点拒绝该请求；没有绕过策略 |

公共 H200 池 gh109–gh111 共 24 张卡。12/10 检查全部分配；12/11 16:15 为 **8/8、7/8、8/8**，即只有一张空闲，没有任何单节点空出所需四张卡。此占用情况是当时快照。

因此保留原作业 **26185013** 的 **4 H200 / 64 CPU / 384G / 48h** 和 12/10 起的排队时间，没有取消重排、重复提交、固定节点或使用私有 QoS。当前有 checkpoint 保存机制，但没有验证精确恢复，不能随意压低时限并假定可无损续跑。

证据：资源建议（本地存档：`reproduction/export_fix_20261207/preflight/cispo-resource-recommendation-20261210.md`；未公开上传）、12/11 资源刷新（本地存档：`reproduction/export_fix_20261207/preflight/cispo-resource-refresh-20261211.json`；未公开上传）、32 CPU 预测（本地存档：`reproduction/export_fix_20261207/preflight/cispo-cpu-preview-20261211.json`；未公开上传）。

## 15. 当前优先级与后台监控能做什么

最新安排是优先让 **4B CISPO 26185013** 启动。当前小模型 CISPO 结束只会释放 **L40S**，不会直接释放它所需的 H200。4B 作业已 eligible、没有依赖，小模型还没结束也可以被调度；用户设定的是工作优先级，不等于提高 Slurm 调度优先级。

已在 Torch 登录节点启动独立监控脚本，**12/11 16:49** 验证进程存在、持有单例 flock、写入新状态；当时 PID 为 **3554248**。

- 每 5 分钟检查两个作业。
- 每 15 分钟检查公共 H200 节点；小模型首次结束时再检查一次。
- 小模型结束后，若 4B 仍排队，每小时做正常 48／36／30h 预测，不自动修改请求。
- 发现 4B 第一条训练步记录后写 TARGET_TRAINING_CONFIRMED 并退出；若目标终态失败，写 TARGET_TERMINAL_REVIEW_REQUIRED 并退出；最长观察 14 天。

**这个脚本只读、记录状态；不会自动修复、重新提交、改资源、发送通知或唤醒下一轮助手。** 真正分配资源并启动已排队作业的是 Slurm。后续会话应读取新报告并处理发现，不能将其理解为已经实现全自动运维。

远端监控目录：

    /scratch/yf2685/arlarena/reproduction_20261207_exportfix/monitoring/4b-cispo-26185013/

包含 status.json、watch.log、events.jsonl、watch.lock、launch.json。此后本地 SSH master socket 消失，最后一次文档同步 SCP 失败；本地记录完整，不能声称最终文档已同步远端。监控最后一次确认正常仍是 16:49，下次应检查进程、锁和心跳的新鲜程度，避免重复启动。Slurm 作业本身不依赖本地 SSH 连接。

实现与说明：监控脚本（本地存档：`reproduction/export_fix_20261207/watch_4b_cispo_20261211.py`；未公开上传）、优先级记录（本地存档：`reproduction/export_fix_20261207/PRIORITY_4B_CISPO_20261211.md`；未公开上传）。

## 16. 多次认证的背景与下次连接注意事项

对话中多次要求重新打开登录、发送认证码，是因为 Torch 登录会话过期，或 SSH 在取得认证结果前关闭。用户曾明确暂停认证，之后又恢复；这些登录尝试本身不表示训练重启或停止。

后来采用本地原生 Terminal 的分阶段流程：

1. 在终端按回车，生成新的设备认证码。
2. 打开 https://login.microsoft.com/device，完成学校登录。
3. 浏览器认证完成后，回终端再按一次回车，等连接成功提示。

不要在浏览器认证完成前提前按后一个回车，否则可能拒绝仍待确认的设备登录。历史认证码均已过时，本交接不转载；需要连接时再生成。

最近使用的本地登录脚本为 /tmp/arl-torch-retry3-login.command；控制 socket 为 /tmp/arl-torch-yf2685-retry3.sock，曾设置 ControlPersist=7200。**整理时该 socket 已不存在**，这两个路径仅供定位旧流程，不代表当前可用。后续若需实时状态，先检查现有连接再决定是否重认证。

本文写入是本地文档操作，不需要再认证。用户反复完成登录的记录不应被理解为授权重复提交相同作业；提交前仍应核对接受记录和当前队列。

## 17. 重要时间线（均为 Asia/Shanghai）

| 时间 | 已发生事项 |
|---|---|
| 早期／期中 | GSM8K clipping pilot；ALFWorld 0.5B GSPO 三轮 smoke |
| 12/7 约 21:17 | 4B CISPO-SM 单轮 smoke 完成；确认训练、导出与保存路径 |
| 12/8 | 对齐期中假设与官方 CISPO／GSPO，明确有效 loss 聚合差异 |
| 12/8 20:01 | 首轮 4B 两组提交 |
| 12/8 20:34 | 首轮 0.5B 两组提交，形成四组矩阵 |
| 12/9 12:30 | 4B GSPO 25993297 实际开始 |
| 12/10 11:32 | 查询 GPU 告警；GSPO 已至 198/200，四卡短时采样正常 |
| 12/10 11:42 | 4B GSPO 完整完成，最终 110/128 |
| 12/10 12:57 | 三组停止任务修复后重提：26185013、26185015、26185017 |
| 12/10 13:21 | 0.5B CISPO 26185015 在 gl038 开始 |
| 12/10 18:37–18:45 | 0.5B GSPO retry2 26206620 运行并在启动阶段失败 |
| 12/10 20:38 | 获取并审计 4B GSPO 完整曲线；小模型 CISPO 当时 33/200 |
| 12/10–12/11 | 检查 4B CISPO 替代资源请求；准备 GSPO 分批启动修复 |
| 12/11 16:13 | 提交 0.5B GSPO retry3 26279971 |
| 12/11 16:15 | 公共 H200 已分配 23/24；仍无同节点四卡可用 |
| 12/11 16:17 | 下载的小模型 CISPO 日志到 126/200 |
| 12/11 16:28–16:31 | retry3 启动探针因 socket 路径过长失败 |
| 12/11 16:49 | 核实小 CISPO RUNNING、大 CISPO PENDING；验证后台监控 |
| 12/11 约 16:58 | 告知小 CISPO 历史 ETA：若维持速度，12/12 08:00–10:00 |
| 12/11 本文整理 | 汇总研究、参数、进度、故障与后续优先级供队友同步 |

## 18. 早期 GSM8K pilot 和 smoke：与正式实验的关系

### 18.1 GSM8K v2 pilot

设置为 **Qwen2.5-0.5B + LoRA、seed 0、300 optimizer steps**，评估 200 道题，每题采样 8 个回答。

| 方法 | 最终逐回答正确率 | 平均有效裁剪比例 |
|---|---:|---:|
| token_narrow | 39.6875% | 0.0619% |
| token_wide | 39.0625% | 0.0232% |
| seq_narrow | 36.8750% | 33.2604% |
| seq_wide | 38.4375% | 0.9375% |

这些是**逐回答正确率，不是 pass@8**。token 与 sequence 的裁剪比例使用不同计数单位，不能直接当作共同尺度的更新幅度。

当时未观察到预期的宽裁剪崩溃；窄序列裁剪触发明显，伴随较低 reference KL，但没有准确率优势。四组都启用了 clipping，缺少完全关闭 clipping 的对照，所以不能推出“clipping 对小模型没用”。该 pilot 也不是 sequence masking 实验，更不能代替 ALFWorld 结果。

### 18.2 历史 ALFWorld 检查

- 旧 0.5B GSPO smoke **22302550** 只完成 3 轮，没有验证及 checkpoint；证明部分工程可运行，未证明学会任务或可完整跑完。
- 4B **CISPO-SM** 单轮 smoke **25891896** 已完成，验证 **17/128 = 13.28125%**；它包含 masking 且预算很短，不能填成正式 CISPO／GSPO 的对照成绩。
- 独立冻结 4B 评估 **25987683** 曾保留排队，用于起点评估；本文没有新的终态／最终分数证据，不计入四组正式训练，也不把它假定为已完成。

证据：期中对齐报告（本地存档：`MIDTERM_ALIGNMENT_20261208.md`；未公开上传）、旧 ALFWorld 审计（本地存档：`reproduction/PREVIOUS_ALFWORLD_AUDIT.md`；未公开上传）、4B smoke 记录（本地存档：`reproduction/export_fix_20261207/ORIGINAL_SMOKE_RESULTS_20261208.md`；未公开上传）。

## 19. 对话中的关键问题，现在可以怎样回答

| 问题 | 目前最准确的回答 |
|---|---|
| 四个任务都完成了吗？ | 只有 4B GSPO 完整完成；4B CISPO 排队、小 CISPO 运行、小 GSPO 最近重试失败。 |
| 4B GSPO 完整跑完能说明它更稳定吗？ | 只能说明这次运行完成并获得较高最终成绩；存在明显中期回撤，也缺完整 CISPO 对照。 |
| 目前对研究完全不能形成结论吗？ | 可形成单次运行和行为机制的描述性观察，尚不能形成两方法优劣、稳定性或规模效应的总体结论。 |
| 0% 是日志坏了吗？ | 当前轨迹与计分路径一致，直接问题是反复执行合法但不推进目标的动作。 |
| 0.5B 是不是完全不会任务？ | 初始及训练最早阶段有极少成功，训练后很快消失；不应写成从未成功。 |
| ARL 都是执行类任务吗？ | 多数是与环境交互并完成目标，也包括推理、规划、工具数学；我们当前只做 ALFWorld。 |
| 为什么收到 GPU 邮件？ | 当时长窗口利用率约 70.67%，低于 75% 告警线；邮件未取消任务，后来任务完成。 |
| 修改 request 能马上开跑吗？ | 已测试正常资源选项，没有找到已验证且更早的方案；四张同节点 H200 是当前限制。 |
| 小模型结束，大模型就能马上开吗？ | 不能保证；小模型释放 L40S，大模型需要 H200，仍由 Slurm 调度。 |
| 后台会自动修好并通知我吗？ | 现有脚本只读监测和写记录；不会修复、提交或主动发消息。 |

## 20. 接下来按什么顺序做

### 20.1 实验执行与交接

1. 恢复可用连接后，先查询 **26185015、26185013、26279971** 的实时状态及后台监控心跳；不要照旧文档重复提交。
2. 小 CISPO 若已结束，获取最终日志、validation 200、checkpoint 和 Slurm 终态；若仍运行，用最新步数和近期耗时重估剩余时间。
3. 优先推进 **4B CISPO 26185013**：先看是否已分配、启动器是否通过、是否出现第一条真实训练步。保留排队时间；只有新证据支持更好资源方案时才作具体调整。
4. 若 4B 启动失败，保留 attempt、stdout／stderr 和运行时证据，按实际故障修复；排队、分配成功、进入训练、完整完成是四个不同状态。
5. 4B 优先事项处理后，再做小 GSPO 新版本探针修复、完整路径检查和真实 256 actor 启动验证；成功后再进入训练。不覆盖 retry3 的归档。
6. 任一新作业接受后立即持久化 ID、资源、配置及 source hash；遇到提交结果不明确先查队列，避免重复占用。

### 20.2 科学分析

1. 补齐同一模型设置内的 CISPO／GSPO 曲线、最终点和逐任务结果，再比较最终成功率、最大回撤、恢复时间、KL、梯度及合法动作比例。
2. 保留完整曲线和所有失败记录；使用预定最终评估点，不能只挑各组最好 checkpoint 对比。
3. 新实验前约定稳定性／退化判据、评估任务与解码协议；现有探索结果不能包装成预注册验证。
4. 增加独立训练 seeds。此前讨论各 3 次可作为初步重复预算，但最终数量取决于方差和关心的差异；尚未执行多 seed。
5. 先在独立筛选集上校准小模型任务难度与短程可学习性，选择有足够成功信号、仍有提升空间的任务，再安排完整 clipping 比较；候选顺序、初始化预热和动作惩罚诊断分别编号。
6. 在选定任务上用匹配的有／无 clipping 消融回答是否有帮助，再比较 token／sequence 或裁剪强度；固定目标函数与聚合等因素。官方 CISPO／GSPO 保留为完整方法对照；masking 留作另一个配对问题。上述新消融均未执行。

## 21. 文件、日志与复核入口

本文的本地原件位于 Final Project/agent.md。GitHub 版保留公开文档和曲线链接；其余原始证据以本地存档路径标注，未上传。大 checkpoint 多数仍只在远端，本地也不是完整镜像。

### 21.1 先看这些材料

| 内容 | 入口 |
|---|---|
| 当前优先级及监控边界 | PRIORITY_4B_CISPO_20261211.md（本地存档：`reproduction/export_fix_20261207/PRIORITY_4B_CISPO_20261211.md`；未公开上传） |
| 四组设计与首轮提交 | FULL_PAIR_SUBMISSION（本地存档：`reproduction/export_fix_20261207/FULL_PAIR_SUBMISSION_20261208.md`；未公开上传）、SMALL_PAIR_SUBMISSION（本地存档：`reproduction/export_fix_20261207/SMALL_PAIR_SUBMISSION_20261208.md`；未公开上传） |
| 三组修复重提 | RETRY_SUBMISSION（本地存档：`reproduction/export_fix_20261207/RETRY_SUBMISSION_20261210.md`；未公开上传） |
| GSPO 曲线 | 完整分析（本地存档：`reproduction/export_fix_20261207/GSPO_CURVE_REVIEW_20261210.md`；未公开上传）、统计 JSON（本地存档：`reproduction/export_fix_20261207/analysis/gspo_4b_25993297/summary.json`；未公开上传） |
| 小 CISPO 退化 | 诊断报告（本地存档：`reproduction/export_fix_20261207/CISPO_ZERO_SUCCESS_DIAGNOSIS_20261211.md`；未公开上传）、源文件清单（本地存档：`reproduction/export_fix_20261207/analysis/cispo_05b_zero_26185015/source_manifest.json`；未公开上传） |
| 小 GSPO 重试 | retry2（本地存档：`reproduction/export_fix_20261207/GSPO_RETRY2_20261210.md`；未公开上传）、retry3（本地存档：`reproduction/export_fix_20261207/GSPO_RETRY3_20261211.md`；未公开上传） |
| 告警与性能 | GPU_WARNING_REVIEW（本地存档：`reproduction/export_fix_20261207/GPU_WARNING_REVIEW_20261210.md`；未公开上传） |
| 复算程序 | GSPO 曲线分析脚本（本地存档：`reproduction/export_fix_20261207/analyze_gspo_curve_25993297.py`；未公开上传）、CISPO 行为分析脚本（本地存档：`reproduction/export_fix_20261207/analyze_cispo_zero_26185015.py`；未公开上传） |

### 21.2 远端位置

    实验根目录：/scratch/yf2685/arlarena/reproduction_20261207_exportfix
    Python：/scratch/yf2685/arlarena/venv/bin/python
    ALFWorld 数据：/scratch/yf2685/arlarena/alfworld_data

实验根目录下的关键相对路径：

| 作业 | 运行目录／证据 |
|---|---|
| 25993297 | runs/gspo-full-seed0-25993297；完整日志 logs/full-gspo-25993297.out |
| 26185013 | runs/cispo-full-retry-seed0-26185013；最后检查尚未创建训练运行目录 |
| 26185015 | runs/cispo-small-retry-seed0-26185015 |
| 26206620 | runs/gspo-small-retry2-seed0-26206620 及对应启动诊断 |
| 26279971 | attempts/26279971；探针失败，不能假定完整训练目录已生成 |
| 每次提交 | attempts/<job_id>/ 保存 planned_run、接受记录和源文件快照 |

已接受的提交器有持久化意图、作业 ID 和源文件校验，避免重复提交。恢复工作应先读归档，不直接重新运行旧提交命令。

### 21.3 结果校验标识

4B GSPO 完整日志 SHA256：

    bb9fb41adf870f4418070935636350d06959d603c0e61d54913fa454f66aa6f3

4B GSPO 最终验证文件 SHA256：

    5329d154cc814716aa5f929b316be8c698f2ca208e3c1d9fdd9510cab36dbd8b

本地完整日志：full-gspo-25993297.out（本地存档：`reproduction/export_fix_20261207/preflight/full-gspo-25993297.out`；未公开上传）。小 CISPO 数据与代码来源清单、远端核对结果见源文件清单（本地存档：`reproduction/export_fix_20261207/analysis/cispo_05b_zero_26185015/source_manifest.json`；未公开上传）和远端核对（本地存档：`reproduction/export_fix_20261207/analysis/cispo_05b_zero_26185015/remote_source_check.json`；未公开上传）。

**队内汇报口径：现阶段已拿到一个有明显回撤但最终提升的完整 4B GSPO 结果，并定位了一个小模型 CISPO 的重复动作退化现象；关键 4B CISPO 对照仍待运行，小模型 GSPO 仍受启动故障影响。下一步先补齐对照，再讨论方法稳定性与模型设置差异。**

## 22. 后续讨论：0.5B 能否在本地或 Google Colab 运行

补充日期：2026-12-11。用户询问能否用本地电脑或 Colab 运行小模型；此轮进行了本地硬件与现有配置检查，没有迁移、重启或新提交训练。

system_profiler 的实际结果：本机为 **MacBook Pro，Apple M5 Pro，48GB 统一内存，arm64**。这不是 48GB NVIDIA 显存，也没有提供当前 CUDA 训练栈所需的 NVIDIA GPU。

| 用途 | 本地 Mac | Google Colab |
|---|---|---|
| 加载 Qwen2.5-0.5B 并生成回答 | 内存足够，可使用 MPS 或 MLX；尚未实际部署验证 | GPU 运行时可行，需配置依赖 |
| 少量 ALFWorld 任务或固定提示诊断 | 可做，需要适配环境和推理接口 | 可做，需要验证环境依赖 |
| 短程 CISPO／GSPO 训练 | 现有 CUDA／vLLM／FlashAttention 路径不能直接搬到 Apple GPU，需要较多适配 | 可探索，需按实际 GPU、主机内存和运行时限制配置 |
| 原样执行当前 200 轮正式实验 | 当前机器与软件路径不适合直接运行 | 未验证；不能保证原配置装得下或单次会话跑完 |

0.5B 模型初始权重约 1GB，不代表完整强化学习流程只占 1GB。当前配置还包含训练状态、推理引擎与 **128 train + 128 validation 环境 actor**；历史小模型 smoke 的主机内存 MaxRSS 约 **120.84 GiB**，因此集群申请 192G。192G 是当前申请量，不是模型本身或所有实现的最低需求。已有日志推算的完整运行时间约四十多小时，尚不是该小模型作业的最终实测耗时。

Colab 的 GPU、主机内存、会话时长需要查看实际分配；本次没有连接用户的 Colab 或核实其套餐资源。即使拿到 A100，也不能只凭 GPU 型号保证原配置可完成。可研究降低同时驻留的环境数、分批执行并保持全局采样预算；这种等价性仍需验证。若直接减少训练批量、改变奖励或切换 LoRA，则是新实验配置，应单独记录并对两方法保持一致。

建议分工：Mac／Colab 优先承担短程诊断，例如固定状态下打乱候选动作顺序，检查模型是否仍选择第一项；当前正式 CISPO／GSPO 对照继续优先使用集群。该建议没有替代用户此前的 **4B CISPO 26185013 优先**安排，也没有取消任何作业。

项目已有的 colab_pilot.ipynb（本地存档：`colab_pilot.ipynb`；未公开上传） 属于早期 **GSM8K + LoRA** pilot，不是当前完整 ALFWorld 训练的现成 Colab 入口，需要另行适配。

## 23. 保存与继续工作的口径

截至上述补充，研究目标、参数、四组状态、分析、故障沿革、优先级以及本地／Colab 可行性讨论已按主题整理到本文件。它是实际写入项目目录的交接文档，不是逐字聊天存档；认证码不收录。没有另外执行应用层长期记忆的写入操作，也不把文档保存等同于所有未来会话必然自动加载。

继续工作时，在可访问此项目目录的会话中明确要求读取仓库根目录 **agent.md**（本地原项目路径为 **Final Project/agent.md**）；先核对文中状态时间戳，再按需查询远端实时进度。最新状态仍需证据更新，不能因本文件被再次读取就当作已经重新查询。
