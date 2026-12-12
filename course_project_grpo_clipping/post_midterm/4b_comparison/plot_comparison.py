#!/usr/bin/env python3
"""Plot the 4B ALFWorld comparison from the published aggregate metrics."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


HERE = Path(__file__).resolve().parent
STYLES = {"CISPO": ("#D55E00", "--", "s"), "GSPO": ("#0072B2", "-", "o")}
METRICS = {
    "validation_success": "val/success_rate",
    "rollout_success": "episode/success_rate",
    "valid_action_ratio": "episode/valid_action_ratio",
    "reference_kl_loss": "actor/kl_loss",
    "gradient_norm": "actor/grad_norm",
}
VALIDATION_STEPS = list(range(5, 201, 5))


def export_metrics(logs, destination):
    sources = json.loads((HERE / "summary.json").read_text())["source_sha256"]
    with destination.open("w", newline="") as stream:
        fields = ["method", "step", *METRICS]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for method, path in logs.items():
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != sources[method.lower()]:
                raise ValueError(f"{method} log does not match the audited source.")
            log = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", raw).decode(errors="replace")
            rows = {}
            for match in re.finditer(r"\bstep:(\d+) - ([^\r\n]+)", log):
                step = int(match[1])
                values = dict(item.split(":", 1) for item in match[2].split(" - "))
                if float(values["training/global_step"]) != step:
                    raise ValueError(f"{method} log has an inconsistent step {step}.")
                row = {"method": method, "step": step,
                       **{name: values.get(key, "") for name, key in METRICS.items()}}
                if step in rows and rows[step] != row:
                    raise ValueError(f"{method} log has conflicting values at step {step}.")
                rows[step] = row
            writer.writerows(rows[step] for step in sorted(rows))


def read_metrics(path):
    runs = {method: [] for method in STYLES}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            values = {key: float(row[key]) if row[key] else None for key in METRICS}
            if any(value is not None and not math.isfinite(value) for value in values.values()):
                raise ValueError(f"Nonfinite metric at {row['method']} step {row['step']}")
            runs[row["method"]].append({"step": int(row["step"]), **values})
    for rows in runs.values():
        if [row["step"] for row in rows] != list(range(1, 201)):
            raise ValueError("Expected all 200 training steps.")
        if [row["step"] for row in rows if row["validation_success"] is not None] != VALIDATION_STEPS:
            raise ValueError("Expected one validation observation every five steps.")
        for row in rows:
            for metric in ("validation_success", "rollout_success", "valid_action_ratio"):
                value = row[metric]
                if value is not None and not 0 <= value <= 1:
                    raise ValueError(f"Invalid rate for {metric} at step {row['step']}.")
            if row["gradient_norm"] is None or row["gradient_norm"] <= 0:
                raise ValueError(f"Missing or nonpositive gradient norm at step {row['step']}.")
    return runs


def draw_series(ax, runs, metric, *, marks=False, drawdown=False):
    for method, rows in runs.items():
        points = [(row["step"], row[metric]) for row in rows if row[metric] is not None]
        steps, values = zip(*points)
        if drawdown:
            best = 0.0
            declines = []
            for value in values:
                best = max(best, value)
                declines.append(100 * (best - value))
            values = declines
        color, linestyle, marker = STYLES[method]
        line, = ax.plot(steps, values, label=method, color=color, linestyle=linestyle,
                        marker=marker if marks else None, markersize=3, linewidth=1.25)
        if method == "CISPO":
            line.set_dashes((4.5, 2.5))


def save_pair(fig, output, basename):
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{basename}.{suffix}", dpi=400, facecolor="white")
    plt.close(fig)


def plot(runs, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 9,
        "axes.titlesize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.65, "pdf.fonttype": 42, "savefig.bbox": None,
    })
    fig, (success, decline) = plt.subplots(
        2, 1, figsize=(6.9, 4.35), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [1.65, 1]},
    )
    draw_series(success, runs, "validation_success", marks=True)
    draw_series(decline, runs, "validation_success", marks=True, drawdown=True)
    success.set(title="A  Validation success", ylabel="Success rate", ylim=(0, 1))
    success.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    success.legend(loc="upper left", ncols=2, frameon=False)
    decline.set(title="B  Decline from the best earlier evaluation", ylabel="Drawdown (pp)",
                xlabel="Completed training iteration", ylim=(0, 55))
    decline.yaxis.set_major_locator(MultipleLocator(10))
    for ax in (success, decline):
        ax.set_xlim(0, 203)
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.grid(axis="y", color="#d7dde3", alpha=0.7, linewidth=0.5)
        ax.set_axisbelow(True)
    save_pair(fig, output, "alfworld_4b_learning_curves")

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.8), sharex=True, layout="constrained")
    panels = (
        ("A  Training rollout success", "rollout_success", "Success rate"),
        ("B  Valid training actions", "valid_action_ratio", "Valid action rate"),
        ("C  KL loss against reference", "reference_kl_loss", "Logged KL loss"),
        ("D  Gradient norm", "gradient_norm", "Logged norm (log scale)"),
    )
    for ax, (title, metric, label) in zip(axes.flat, panels):
        draw_series(ax, runs, metric)
        ax.set(title=title, ylabel=label, xlim=(0, 202))
        ax.xaxis.set_major_locator(MultipleLocator(50))
        ax.grid(axis="y", color="#d7dde3", alpha=0.7, linewidth=0.5)
        ax.set_axisbelow(True)
        if metric.endswith("ratio") or metric.endswith("success"):
            ax.set_ylim(0, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if metric == "gradient_norm":
            ax.set_yscale("log")
    axes[0, 0].legend(loc="lower right", frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Completed training iteration")
    save_pair(fig, output, "alfworld_4b_diagnostics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=HERE / "metrics.csv")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--cispo-log", type=Path)
    parser.add_argument("--gspo-log", type=Path)
    args = parser.parse_args()
    if bool(args.cispo_log) != bool(args.gspo_log):
        parser.error("Provide both log paths to regenerate the metrics.")
    if args.cispo_log:
        export_metrics({"CISPO": args.cispo_log, "GSPO": args.gspo_log}, args.metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    plot(read_metrics(args.metrics), args.output)


if __name__ == "__main__":
    main()
