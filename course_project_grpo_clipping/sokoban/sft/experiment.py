"""Sokoban SFT and RL reproduction, reconstructed from the Colab cells.
Use one process for each stage. See README for data provenance and limitations.
"""

import argparse
import copy
import hashlib
import os
import random
import sys
import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
    get_peft_model,
    LoraConfig,
)
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from agent_system.environments.env_package.sokoban.sokoban import SokobanEnv
from agent_system.environments.env_package.sokoban.sokoban.room_utils import (
    get_shortest_action_path,
)

DEV_SEEDS = list(range(2000, 2024))
TEST_SEEDS = list(range(3000, 3048))
BASE = "Qwen/Qwen2.5-0.5B-Instruct"


def make_env(seed):
    env = SokobanEnv(
        mode="tiny_rgb_array",
        dim_room=(6, 6),
        num_boxes=1,
        search_depth=30,
        max_steps=20,
        reset=False,
    )
    return env, env.reset(seed=int(seed))[0]


def random_test(out):
    """Independent uniform actions, drawn serially in map, attempt, step order."""
    rng = np.random.default_rng(123)
    rows = []
    for seed in TEST_SEEDS:
        for attempt in range(1, 5):
            env, _ = make_env(seed)
            total = 0.0
            for step in range(1, 21):
                _, r, done, info = env.step(int(rng.integers(1, 5)))
                total += float(r)
                if done:
                    break
            rows.append((seed, env.seed, attempt, int(info["won"]), total, step))
            env.close()
    df = pd.DataFrame(
        rows, columns="map_seed actual_seed attempt success reward steps".split()
    )
    df.to_csv(out / "random_episode_results.csv", index=False, float_format="%.10g")
    print("Random test", df.success.sum(), len(df), df.reward.mean())


def demonstrations(out):
    """Exclude all fixed wall/target layouts in dev and test, and duplicate initial states."""
    blocked = set()
    for seed in DEV_SEEDS + TEST_SEEDS:
        env, _ = make_env(seed)
        if env.seed != seed:
            raise RuntimeError(
                f"Holdout generation retried for {seed}. Check environment."
            )
        blocked.add(env.room_fixed.tobytes())
        env.close()
    data, seen, paths = [], set(), []
    for seed in range(1000000, 1005000):
        env, initial = make_env(seed)
        try:
            if (
                env.seed != seed
                or env.room_fixed.tobytes() in blocked
                or initial in seen
            ):
                continue
            path = get_shortest_action_path(
                env.room_fixed, env.room_state, MAX_DEPTH=20
            )
            if not path:
                continue
            demo = []
            obs = initial
            for step, a in enumerate(path):
                demo.append(
                    dict(map_seed=seed, step=step, observation=obs, action=int(a))
                )
                obs, _, done, info = env.step(int(a))
                if done:
                    break
            if not info["won"]:
                continue
            data.extend(demo)
            paths.append((seed, " ".join(str(x["action"]) for x in demo)))
            seen.add(initial)
            if len(paths) == 1000:
                break
        finally:
            env.close()
    assert len(paths) == 1000
    pd.DataFrame(paths, columns=["map_seed", "actions"]).to_csv(
        out / "demonstrations.csv", index=False
    )
    pd.DataFrame(data).to_json(
        out / "training_data.jsonl", orient="records", lines=True
    )
    print(len(paths), "verified paths and", len(data), "state-action samples")
    return data


def setup():
    global device, tokenizer, model, action_ids, params
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    assert torch.cuda.is_available(), "Use a GPU for training or model evaluation"
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 5)]
    assert all(len(x) == 1 for x in ids)
    action_ids = [x[0] for x in ids]
    base = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.float16, attn_implementation="eager"
    ).to(device)
    base.config.use_cache = False
    torch.manual_seed(42)
    model = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    model.eval()


def restore(weights):
    set_peft_model_state_dict(model, weights)
    got = get_peft_model_state_dict(model)
    assert got.keys() == weights.keys() and all(
        torch.equal(got[k].cpu(), weights[k].cpu()) for k in got
    )
    model.zero_grad(set_to_none=True)
    model.eval()


def load_epoch1(out):
    global ref, w0, fingerprint
    p = out / "epoch_1" / "adapter_model.safetensors"
    w0 = load_file(str(p))
    fingerprint = hashlib.sha256(p.read_bytes()).hexdigest()
    restore(w0)
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    assert not any(p.requires_grad for p in ref.parameters())


def make_prompt(obs):
    return f"""Solve the Sokoban puzzle.
# = wall, _ = floor, P = player,
X = box, O = target.
Push the box onto the target.
You can push boxes but cannot pull them.

Current map:
{obs}

Choose one action:
1 = Up
2 = Down
3 = Left
4 = Right

Answer with one number only."""


def logits(net, obs):
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": make_prompt(o)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for o in obs
    ]
    x = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    pos = (x.attention_mask.cumsum(-1) - 1).clamp(min=0)
    z = net(**x, position_ids=pos, use_cache=False, logits_to_keep=1)
    return z.logits[:, -1, action_ids].float()


def logp(net, obs):
    return logits(net, obs).log_softmax(-1)


@torch.no_grad()
def collect(seeds, gen):
    eps = []
    for s in seeds:
        for _ in range(4):
            env, obs = make_env(int(s))
            eps.append(
                dict(
                    env=env,
                    obs=obs,
                    states=[],
                    actions=[],
                    old=[],
                    reward=0.0,
                    won=False,
                    done=False,
                )
            )
    for _ in range(20):
        live = [e for e in eps if not e["done"]]
        if not live:
            break
        lp = logp(model, [e["obs"] for e in live])
        acts = torch.multinomial(lp.exp(), 1, generator=gen).flatten().tolist()
        for e, a, row in zip(live, acts, lp):
            e["states"].append(e["obs"])
            e["actions"].append(a)
            e["old"].append(row)
            e["obs"], r, e["done"], info = e["env"].step(a + 1)
            e["reward"] += float(r)
            e["won"] = bool(info["won"])
    for i in range(0, len(eps), 4):
        group = eps[i : i + 4]
        r = np.array([e["reward"] for e in group])
        adv = (r - r.mean()) / (r.std(ddof=1) + 1e-6)
        for e, a in zip(group, adv):
            e["adv"] = float(a)
            e["old"] = torch.stack(e["old"])
            e["ref"] = logp(ref, e["states"])
            e["env"].close()
    return eps


def update(eps, method, opt):
    opt.zero_grad(set_to_none=True)
    n = sum(len(e["actions"]) for e in eps)
    stats = torch.zeros(4, device=device)
    for i in range(0, len(eps), 2):
        chunk = eps[i : i + 2]
        lp = logp(model, [s for e in chunk for s in e["states"]])
        loss = 0.0
        for e, cur in zip(chunk, lp.split([len(e["states"]) for e in chunk])):
            old, adv = e["old"], e["adv"]
            ix = torch.tensor(e["actions"], device=device)[:, None]
            new = cur.gather(1, ix).flatten()
            d = new - old.gather(1, ix).flatten()
            if method == "CISPO":
                ratio = d.clamp(-20, 20).exp()
                pg = -(ratio.clamp(max=1.2).detach() * adv * new).mean()
                clipped = ratio > 1.2
            elif method == "GSPO":
                ratio = (d.mean().detach() + new - new.detach()).clamp(max=10).exp()
                raw = ratio * adv
                bound = ratio.clamp(0.997, 1.004) * adv
                pg = -torch.minimum(raw, bound).mean()
                clipped = bound < raw
            else:
                raise ValueError(method)
            kl = (cur.exp() * (cur - e["ref"])).sum() / n
            drift = (old.exp() * (old - cur.detach())).sum() / n
            loss = loss + pg / len(eps) + 0.01 * kl
            stats += torch.stack(
                [pg.detach() / len(eps), kl.detach(), drift, clipped.sum() / n]
            )
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    return stats.tolist() + [norm.item()]


@torch.no_grad()
def evaluate(seeds, path, uniform=False):
    """Batches of four seeds, with four attempts per seed."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(123)
    rng = np.random.default_rng(123)
    rows = []
    for start in range(0, len(seeds), 4):
        eps = []
        for s in seeds[start : start + 4]:
            for attempt in range(1, 5):
                env, obs = make_env(s)
                eps.append(
                    dict(
                        seed=s,
                        attempt=attempt,
                        env=env,
                        obs=obs,
                        done=False,
                        won=False,
                        reward=0.0,
                    )
                )
        for _ in range(20):
            live = [e for e in eps if not e["done"]]
            if not live:
                break
            if uniform:
                acts = rng.integers(1, 5, size=len(live)).tolist()
            else:
                probs = logits(model, [e["obs"] for e in live]).softmax(-1)
                acts = (
                    torch.multinomial(probs, 1, generator=gen).flatten() + 1
                ).tolist()
            for e, a in zip(live, acts):
                e["obs"], r, e["done"], info = e["env"].step(int(a))
                e["reward"] += float(r)
                e["won"] = bool(info["won"])
        for e in eps:
            rows.append(
                (e["seed"], e["env"].seed, e["attempt"], int(e["won"]), e["reward"])
            )
            e["env"].close()
    df = pd.DataFrame(
        rows, columns="map_seed actual_seed attempt success reward".split()
    )
    df.to_csv(path, index=False)
    assert len(df) == len(seeds) * 4
    return dict(
        success_rate=float(df.success.mean()),
        mean_reward=float(df.reward.mean()),
        episodes=len(df),
        success_count=int(df.success.sum()),
    )


def supervised(out, data, epochs=3):
    loader = torch.utils.data.DataLoader(
        data, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(42)
    )
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = correct = n = 0
        t = time.time()
        for batch in loader:
            y = batch["action"].to(device).long() - 1
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=device.type == "cuda"
            ):
                z = logits(model, batch["observation"])
                loss = torch.nn.functional.cross_entropy(z, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite SFT loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (z.argmax(-1) == y).sum().item()
            n += len(y)
        metrics = evaluate(DEV_SEEDS, out / f"dev_epoch_{epoch}.csv")
        history.append(
            dict(
                epoch=epoch,
                train_loss=loss_sum / n,
                train_accuracy=correct / n,
                seconds=time.time() - t,
                **{"dev_" + k: v for k, v in metrics.items()},
            )
        )
        model.save_pretrained(out / f"epoch_{epoch}")
        pd.DataFrame(history).to_csv(out / "sft_training_history.csv", index=False)
        print(history[-1], flush=True)


def train(out, method, stop):
    """Run paired 100-iteration experiments, resuming the latest saved update."""
    assert method in ("CISPO", "GSPO") and 1 <= stop <= 100
    restore(w0)
    folder = out / method
    folder.mkdir(exist_ok=True)
    ck = folder / "checkpoint.pt"
    rng = np.random.default_rng(42)
    gen = torch.Generator(device=device).manual_seed(42)
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)

    def dev(i):
        return dict(iteration=i, **evaluate(DEV_SEEDS, folder / f"dev_{i}.csv"))

    rows = []
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=True)
        if (c["method"], c["start"]) != (method, fingerprint):
            raise ValueError("Wrong initialization or method")
        restore(c["weights"])
        opt.load_state_dict(c["opt"])
        rng.bit_generator.state = c["rng"]
        gen.set_state(c["gen"])
        rows, vals = c["rows"], c["vals"]
        if stop < len(rows):
            raise ValueError("Checkpoint is already past the requested step")
    else:
        vals = [dev(0)]
    keys = [
        "policy_loss",
        "reference_kl",
        "off_policy_kl",
        "clip_fraction",
        "gradient_norm",
    ]
    for i in range(len(rows) + 1, stop + 1):
        t = time.time()
        eps = collect(rng.integers(10000, 1000000, size=4), gen)
        avg = np.mean([update(eps, method, opt) for _ in range(4)], axis=0)
        if not np.isfinite(avg).all():
            raise RuntimeError("Non-finite metric")
        rows.append(
            dict(
                method=method,
                seed=42,
                iteration=i,
                success_rate=sum(e["won"] for e in eps) / 16,
                mean_reward=sum(e["reward"] for e in eps) / 16,
                zero_advantage_fraction=sum(abs(e["adv"]) < 1e-8 for e in eps) / 16,
                seconds=time.time() - t,
                **dict(zip(keys, avg.tolist())),
            )
        )
        print(method, i, rows[-1], flush=True)
        if i == 2 or i % 10 == 0:
            vals.append(dev(i))
            print("Dev", vals[-1], flush=True)
        if i == 2 or i % 5 == 0 or i == stop:
            tmp = folder / "checkpoint.tmp"
            torch.save(
                dict(
                    method=method,
                    start=fingerprint,
                    weights=get_peft_model_state_dict(model),
                    opt=opt.state_dict(),
                    rng=rng.bit_generator.state,
                    gen=gen.get_state(),
                    rows=rows,
                    vals=vals,
                ),
                tmp,
            )
            os.replace(tmp, ck)
            pd.DataFrame(rows).to_csv(folder / "training_log.csv", index=False)
            pd.DataFrame(vals).to_csv(folder / "evaluation_log.csv", index=False)
    if len(rows) == 100:
        model.save_pretrained(folder / "adapter")
    return rows, vals


def final_test(out):
    runs = {
        "SFT Epoch 1": "epoch_1",
        "SFT Epoch 3": "epoch_3",
        "SFT + CISPO": "CISPO/adapter",
        "SFT + GSPO": "GSPO/adapter",
    }
    results = []
    for name, path in runs.items():
        restore(load_file(str(out / path / "adapter_model.safetensors")))
        stem = name.replace(" ", "_").replace("+", "plus")
        metrics = evaluate(TEST_SEEDS, out / f"{stem}_test_details.csv")
        results.append(dict(method=name, **metrics))
        pd.DataFrame(results).to_csv(out / "sft_final_test_results.csv", index=False)
        print(name, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["random", "demos", "sft", "CISPO", "GSPO", "test"]
    )
    parser.add_argument("--out", type=Path, default=HERE / "runs")
    parser.add_argument("--stop", type=int, default=100)
    args = parser.parse_args()
    out = args.out.resolve()
    if out == HERE or out.is_relative_to(HERE / "data"):
        parser.error("Choose a fresh output directory outside the published data")
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "random":
        random_test(out)
    elif args.stage == "demos":
        demonstrations(out)
    else:
        setup()
        if args.stage == "sft":
            if any(out.glob("epoch_*")) or any(out.glob("*/checkpoint.pt")):
                raise FileExistsError("Choose a fresh --out for a new SFT run")
            print("Random dev", evaluate(DEV_SEEDS, out / "dev_random.csv", True))
            print("Initial dev", evaluate(DEV_SEEDS, out / "dev_initial.csv"))
            supervised(out, demonstrations(out))
        elif args.stage == "test":
            final_test(out)
        else:
            load_epoch1(out)
            train(out, args.stage, args.stop)
