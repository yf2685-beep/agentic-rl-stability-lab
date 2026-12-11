# ALFWorld 期中后实验：公开结果附录

更新日期：**2026-12-11，Asia/Shanghai**。最近远端状态核实于 **12/11 16:49**；小 CISPO 下载日志截至 **16:17、126/200**。这些是有时间戳的研究记录，不是实时状态。

先读[当前进度](../docs/current_progress.md)、[期中后规划](../docs/post_midterm_plan.md)和[完整交接 agent.md](../../agent.md)。

本次公开同步限于进度、规划、团队交接及直接支持结果说明的汇总数据。原始集群日志、内部配置和节点快照、登录资料、模型 checkpoint 与逐回合原始验证文件不在本次公开包中，继续保留在本地／集群。

| 内容 | 文件 |
|---|---|
| 四组最后确认状态及结果汇总 | [results_summary.json](results_summary.json) |
| 4B GSPO 的 40 个验证点 | [gspo_validation.csv](gspo_validation.csv) |
| 4B GSPO 成功率及回撤图 | [PNG](gspo_validation_curve.png)、[PDF](gspo_validation_curve.pdf) |
| 完整参数说明、诊断和故障沿革 | [agent.md](../../agent.md) |

4B GSPO 完成 200 次 rollout／更新迭代，最终 110/128 = **85.9375%**，峰值 111/128 = 86.71875%，最大回撤 **23.4375 个百分点**。公开 CSV 与已审计原始日志的验证序列一致；图来自相同 40 个验证点。

小 CISPO 的汇总记录了第 125 步验证的 128 条轨迹、6,400 个动作、6,393 次首选项选择和 6,269 次 examine。它说明本次运行的重复动作退化，不单独证明 CISPO 一般劣于 GSPO。

完整方法对照仍未齐全，每组只有一个训练 seed，模型家族与初始化也随规模设置改变。请勿将单次曲线、最高点或工程启动失败解释成已经成立的总体稳定性结论。
