"""Check the displayed aggregates and rebuild the report figure with Matplotlib."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
with (ROOT / "reported_summary.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
assert [r["method"] for r in rows] == ["SFT Epoch 1", "CISPO", "CISPO-SM"]
checks = 100 * 4 * 4 * 4  # iterations × maps × attempts × updates
for row in rows:
    assert None not in row and int(row["episodes"]) == 192
    assert abs(int(row["success_count"]) / 192 - float(row["success_rate"])) < 1e-6
    if row["masked_count"]:
        masked = int(row["masked_count"])
        assert 0 <= masked <= int(row["candidate_count"]) <= checks
        assert abs(masked / checks - float(row["mask_rate"])) < 1e-6
        for name in ("dev_initial", "dev_peak", "dev_final"):
            n = float(row[name]) * 96
            assert 0 <= n <= 96 and abs(n - round(n)) < 1e-4
assert rows[1]["dev_initial"] == rows[2]["dev_initial"]
assert int(rows[1]["masked_count"]) == 0
assert rows[2]["candidate_count"] == rows[2]["masked_count"]
wins = [int(row["success_count"]) for row in rows]
gap = wins[2] - wins[1]
print(f"SM minus control: {gap:+d} wins ({100 * gap / 192:+.3f} pp)")
print(f"Mask checks: {rows[2]['masked_count']} / {checks}")

ink, muted = "#172D41", "#506577"
colors = ["#8192A2", "#BF592B", "#05776F"]
plt.rcParams.update({"font.size": 11, "text.color": ink, "pdf.fonttype": 42})
fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.65), gridspec_kw={"width_ratios": [1.35, 1]}
)
fig.subplots_adjust(left=0.148, right=0.97, top=0.67, bottom=0.23, wspace=0.48)
fig.text(
    0.04, 0.9, "Sokoban   /   Sequence masking in CISPO", fontsize=19, weight="bold"
)
fig.text(
    0.04,
    0.815,
    f"With masking, the policy solved {gap} more test episodes out of 192. Both runs started from SFT epoch 1.",
    fontsize=12,
    color=muted,
)
for i, ax in enumerate(axes):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E1E8EE")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=muted, labelsize=10)
    ax.set_title(
        ["Held-out success", "Maximum dev drawdown"][i],
        loc="left",
        weight="bold",
        pad=14,
    )
    ax.set_yticks([2, 1, 0], [r["method"] for r in rows])
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlim(0, [100, 15][i])
    ax.set_xticks([0, 25, 50, 75, 100] if not i else [0, 5, 10, 15])
    ax.set_xlabel(["Success rate (%)", "Percentage points"][i], color=muted, labelpad=8)
    for j, row in enumerate(rows):
        if i and not j:
            ax.text(
                0.6,
                2,
                "Single checkpoint",
                color=muted,
                va="center",
                style="italic",
                fontsize=10,
            )
            continue
        x = float(row["max_drawdown_pp"]) if i else 100 * wins[j] / 192
        ax.barh(2 - j, x, color=colors[j], height=0.56)
        label = f"{x:.2f} pp" if i else f"{wins[j]}/192   {x:.2f}%"
        ax.text(
            x - (0.42 if i else 1.7),
            2 - j,
            label,
            color="white",
            weight="bold",
            ha="right",
            va="center",
            fontsize=10,
        )
fig.text(
    0.04,
    0.04,
    "Qwen2.5-0.5B-Instruct    /    100 iterations per method    /    One training seed    /    48 test seeds × 4 attempts",
    color=muted,
    fontsize=10,
)
for fmt in ("pdf", "png"):
    fig.savefig(
        ROOT / f"comparison.{fmt}",
        dpi=200,
        metadata={"CreationDate": None} if fmt == "pdf" else {},
    )
plt.close(fig)
