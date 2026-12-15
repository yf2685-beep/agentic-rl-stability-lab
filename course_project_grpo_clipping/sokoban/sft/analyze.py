"""Cross-check the archived results and generate paper and slide figures on CPU."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

P = Path(__file__).resolve().parent
D = P / "data"
F = P / "figures"
methods = ["CISPO", "GSPO"]
ink, muted, teal = "#172D41", "#506577", "#087968"
colors = dict(CISPO="#C05A27", GSPO="#245C9F")
A = pd.read_csv(D / "all_experiment_results.csv").set_index("method")
S = pd.read_csv(D / "stability_summary.csv").set_index("Method")
T = {m: pd.read_csv(D / m / "training_log.csv") for m in methods}
E = {m: pd.read_csv(D / m / "evaluation_log.csv") for m in methods}


def equal(a, b, atol=1e-9):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def check_details(path, row, start, n):
    df = pd.read_csv(path)
    assert len(df) == n * 4 and df.success.isin([0, 1]).all()
    assert df.map_seed.eq(df.actual_seed).all()
    assert set(zip(df.map_seed, df.attempt)) == {
        (s, i) for s in range(start, start + n) for i in range(1, 5)
    }
    equal(
        [df.success.sum(), len(df), df.success.mean(), df.reward.mean()],
        row[["success_count", "episodes", "success_rate", "mean_reward"]].to_numpy(
            dtype=float
        ),
    )
    return df.groupby("map_seed").success.sum()


def validate():
    assert len(A) == 8 and A.index.is_unique and A.episodes.eq(192).all()
    equal(A.success_rate, A.success_count / A.episodes)
    old = pd.read_csv(P.parent / "results" / "final_test_results.csv").set_index(
        "method"
    )
    equal(old, A.loc[old.index, old.columns])
    random = check_details(
        D / "replay/random_episode_results.csv", A.loc["Random Policy"], 3000, 48
    )
    post = pd.read_csv(D / "sft_final_test_results.csv").set_index("method")
    assert len(post) == 4
    equal(post, A.loc[post.index, post.columns])
    wins = {"Random Policy": random}
    for name, row in post.iterrows():
        f = name.replace(" ", "_").replace("+", "plus")
        wins[name] = check_details(D / (f + "_test_details.csv"), row, 3000, 48)
    by_seed = pd.DataFrame(wins)
    delta = by_seed["SFT + GSPO"] - by_seed["SFT + CISPO"]
    print(
        "GSPO higher / tied / lower by map seed:",
        (delta > 0).sum(),
        (delta == 0).sum(),
        (delta < 0).sum(),
    )
    check_details(D / "sft_epoch1_dev.csv", E["CISPO"].iloc[0], 2000, 24)
    h = pd.read_csv(D / "sft_training_history.csv")
    equal(h.dev_success_rate, h.dev_success_count / h.dev_episodes)
    paths = pd.read_csv(D / "replay/demonstrations.csv")
    assert paths.map_seed.nunique() == len(paths) == 1000
    assert paths.actions.str.fullmatch(r"[1-4]( [1-4]){0,19}").all()
    assert paths.actions.str.split().str.len().sum() == 4181
    for m in methods:
        t, e = T[m], E[m]
        assert (
            t.iteration.tolist() == list(range(1, 101))
            and t.method.eq(m).all()
            and t.seed.eq(42).all()
        )
        assert np.isfinite(t.select_dtypes("number")).all().all()
        assert (
            e.iteration.tolist() == [0, 2, *range(10, 101, 10)]
            and e.episodes.eq(96).all()
        )
        equal(e.success_rate, e.success_count / e.episodes)
        equal(e.iloc[0], E["CISPO"].iloc[0])
        sr = e.success_rate
        vals = [
            sr.iloc[0],
            sr.max(),
            e.iteration[sr.idxmax()],
            sr.iloc[-1],
            sr.max() - sr.iloc[-1],
            (sr.cummax() - sr).max(),
            t.reference_kl.mean(),
            t.off_policy_kl.mean(),
            t.gradient_norm.mean(),
            t.clip_fraction.mean(),
            t.zero_advantage_fraction.mean(),
            t.zero_advantage_fraction.eq(1).sum(),
        ]
        equal(S.loc["SFT + " + m], vals)
        print(m, "peak, final, max drawdown:", sr.max(), sr.iloc[-1], vals[5])
    print(
        "Verified all eight test totals, 200 rollout iterations and 24 development evaluations."
    )


def page(title, subtitle, rows=1, cols=1, h=5.75):
    fig, axes = plt.subplots(rows, cols, figsize=(10, h))
    fig.text(0.035, 0.94, title, fontsize=18, weight="bold", color=ink)
    fig.text(0.035, 0.882, subtitle, fontsize=11, color=muted)
    fig.subplots_adjust(
        left=0.09, right=0.95, top=0.80, bottom=0.17, hspace=0.55, wspace=0.23
    )
    for a in np.atleast_1d(axes).flat:
        a.set_axisbelow(True)
        a.grid(axis="y", color="#E0E7ED")
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6, labelsize=10, colors=ink)
    return fig, axes


def save(fig, name, footer):
    fig.text(0.035, 0.033, footer, fontsize=9, color=muted)
    for ext in ["pdf", "png"]:
        fig.savefig(
            F / f"{name}.{ext}",
            dpi=220,
            facecolor="white",
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


def plots():
    F.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "text.color": ink,
            "axes.labelcolor": muted,
            "font.size": 10,
        }
    )
    fig, ax = page(
        "Sokoban   /   Held-out success across eight policies",
        "Each policy played 192 episodes on 48 map seeds. The two RL continuations began at SFT epoch 1.",
        h=6.15,
    )
    fig.subplots_adjust(left=0.195, right=0.94, bottom=0.145, top=0.818)
    ax.grid(False)
    ax.grid(axis="x", color="#E0E7ED")
    order = [
        "Random Policy",
        "Initial Model",
        "CISPO",
        "GSPO",
        "SFT Epoch 1",
        "SFT Epoch 3",
        "SFT + CISPO",
        "SFT + GSPO",
    ]
    y = [8, 7, 6, 5, 3.7, 2.7, 1.35, 0.35]
    for label, pos in zip(order, y):
        r = A.loc[label]
        col = colors.get(
            label.split()[-1], teal if label.startswith("SFT") else "#8396A6"
        )
        ax.barh(pos, r.success_rate, color=col, height=0.60)
        ax.text(
            r.success_rate + 0.012,
            pos,
            f"{r.success_rate:.2%}   ({int(r.success_count)})",
            va="center",
            fontsize=10,
            weight="bold",
        )
    ax.set_yticks(y, order)
    ax.set_xlim(0, 1.09)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save(
        fig,
        "held_out",
        "Labels show success rate and wins. SFT epoch 3 used two more supervised epochs. Training budgets differ.",
    )
    fig, ax = page(
        "Sokoban   /   Development success after SFT",
        "Both methods started at 70/96. Maximum drawdown was 12.50 points for CISPO-style and 6.25 for GSPO-style.",
    )
    fig.subplots_adjust(right=0.80)
    ax.axhline(E["CISPO"].success_rate.iloc[0], ls="--", lw=1.25, color=muted)
    for m, d in E.items():
        ax.plot(
            d.iteration,
            d.success_rate,
            lw=2.1,
            marker="o" if m == "GSPO" else "s",
            ms=5,
            color=colors[m],
        )
        ax.text(
            102,
            d.success_rate.iloc[-1],
            f"{m}-style\n{d.success_rate.iloc[-1]:.2%}",
            va="center",
            color=colors[m],
            weight="bold",
        )
    ax.set(ylim=(0.68, 0.88), xlim=(-1, 100), xlabel="Rollout iteration")
    ax.set_yticks([0.70, 0.75, 0.80, 0.85])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.text(2, 0.697, "Dashed line: SFT epoch 1 (72.92%)", fontsize=9, color=muted)
    save(
        fig,
        "development",
        "24 development seeds × 4 attempts. Points show actual evaluations. The vertical axis is zoomed. One training seed.",
    )
    fig, axes = page(
        "Sokoban   /   Training diagnostics after SFT",
        "CISPO-style and GSPO-style each ran for 100 rollout iterations. Lines show the raw iteration means.",
        2,
        2,
        7.35,
    )
    fig.subplots_adjust(top=0.77, bottom=0.135)
    for ax, (k, title) in zip(
        axes.flat,
        [
            ("reference_kl", "KL to the frozen epoch-1 policy"),
            ("off_policy_kl", "KL from the behavior policy"),
            ("gradient_norm", "Gradient norm before clipping"),
            ("zero_advantage_fraction", "Episodes with zero advantage"),
        ],
    ):
        for m, t in T.items():
            ax.plot(t.iteration, t[k], color=colors[m], label=m + "-style", lw=1.4)
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=10)
        ax.set_xlim(1, 100)
        ax.set_ylim(bottom=0)
        ax.set_xticks([1, 20, 40, 60, 80, 100])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if k == "zero_advantage_fraction":
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.025, 0.874),
        frameon=False,
        ncol=2,
    )
    save(
        fig,
        "diagnostics",
        "Horizontal axes show rollout iterations. Each batch contains 16 episodes and supplies four optimizer updates.",
    )


if __name__ == "__main__":
    validate()
    plots()
