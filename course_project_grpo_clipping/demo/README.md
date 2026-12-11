# ALFWorld task demo

[Project overview](../../README.md) · [中文介绍](../../README.zh-CN.md) · [Static image](../docs/assets/alfworld-task-demo.png)

This example shows the interaction loop behind our ALFWorld experiments: **observe → act → receive feedback → act again**. The agent must find a mug, carry it to a side table and place it there. Other ALFWorld tasks can require opening containers, cleaning, heating or cooling objects before placement.

![Four recorded actions complete an ALFWorld mug-placement task](../docs/assets/alfworld-task-demo.gif)

中文说明：这是一条真实成功轨迹的示意回放，展示“找到杯子 → 拿起杯子 → 走到边桌 → 放下杯子”。动作和观察来自历史 **4B CISPO-SM 冒烟测试**；房间布局、移动路径与时间为可视化设计，并非模拟器录像。它用于解释任务形态，不代表整体成功率，也不是已完成的正式 GSPO 或当前小模型实验。

## Recorded task and actions

Original instruction: `put a mug in sidetable.` The animation uses the natural-language caption “Put a mug on the side table.”

| Step | Exact recorded action | Recorded feedback or outcome |
| --- | --- | --- |
| 1 | `go to diningtable 1` | The table contains several objects, including mug 1. |
| 2 | `take mug 1 from diningtable 1` | The agent picks up mug 1. |
| 3 | `go to sidetable 1` | The agent arrives at the side table, which has a keychain. |
| 4 | `move mug 1 to sidetable 1` | The exported episode is successful, with episode score 10. |

The [curated episode JSON](alfworld_episode.json) contains the exact actions, original observations, shortened display text and provenance. The export has no separate observation after the terminal action; the final panel therefore reports the **exported episode outcome**. Score/reward 10 is repeated on every exported turn and must not be interpreted as a reward of 10 for each action.

## Source and visual interpretation

The selected episode comes from **Qwen3-4B ALFWorld RFT + CISPO-SM**, a historical one-iteration smoke test (job `25891896`, validation step 1). Its trajectory ID is `f7712f0d-59cf-4e47-8d95-12f14317d622`. The source validation file's SHA-256 is recorded in the JSON for archive verification.

That validation had **17 successful trajectories out of 128**. This is one deliberately selected success for explaining the task. It is separate from the completed formal 4B GSPO run and the 0.5B experiments; method comparisons belong on the [results page](../post_midterm/README.md).

- **Recorded:** task instruction, action order, observations and exported episode score.
- **Illustrative:** room geometry, furniture positions, the agent marker, movement paths, timing and completion effects. Only task-relevant objects are emphasized.
- **Display edits:** shortened observations and an English caption for the original goal. Full selected observations remain in the JSON.

The GIF is a schematic replay, not ALFWorld simulator footage. It includes no model reasoning or full validation dump.

## Regenerate the animation

From the repository root, with Python 3.9 or newer:

```sh
python3 -m venv /tmp/agent-rl-demo-venv
/tmp/agent-rl-demo-venv/bin/python -m pip install Pillow==11.3.0
/tmp/agent-rl-demo-venv/bin/python course_project_grpo_clipping/demo/render_alfworld_demo.py
```

The [renderer](render_alfworld_demo.py) uses Pillow and the local JSON; it does not run a model or connect to the simulator. It creates:

- [alfworld-task-demo.gif](../docs/assets/alfworld-task-demo.gif): looping 1200 × 770 animation, about 14 seconds.
- [alfworld-task-demo.png](../docs/assets/alfworld-task-demo.png): static final state.

Use `--contact-sheet /tmp/alfworld-demo-contact.png` to inspect four key stages. `--output`, `--poster` and `--font` override output paths and the regular font. The renderer supports this particular four-action example; using a different task requires adapting the schematic. Font fallback may change text appearance across systems.
