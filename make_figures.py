"""Regenerate every figure on the page from the CSV and JSON files in data/.

    uv run --with matplotlib --with pandas python make_figures.py

Each figure makes one point, stated in its title, and shows only the data that supports it.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "figures"

# Colour by role (validated for colour-vision deficiency): Claude Sonnet is the blue reference agent; the open
# model is teal, pale before post-training and full after; textbook Fama-MacBeth is orange, the method that
# fails; the scripted checklist is a neutral dark grey.
COLOR = {"Sonnet": "#257de0", "careful": "#4b5563", "fama_macbeth": "#f47230",
         "Qwen3.5-9B": "#8fd3c4", "Qwen3.5-9B RFT": "#00a888"}
MARKER = {"Sonnet": "o", "careful": "s", "fama_macbeth": "D"}
LABEL = {"Sonnet": "Claude Sonnet", "careful": "Scripted checklist", "fama_macbeth": "Textbook Fama-MacBeth",
         "Qwen3.5-9B": "Before post-training", "Qwen3.5-9B RFT": "After post-training"}
INK, QUIET, GRID, AXIS, MUTED = "#191919", "#666666", "#e6e6e6", "#bbbbbb", "#c9ccd1"
WEB_FONTS = "-apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "axes.edgecolor": AXIS, "axes.labelcolor": QUIET,
                     "xtick.color": QUIET, "ytick.color": QUIET, "svg.fonttype": "none"})


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left" if grid_axis == "x" else "bottom"].set_visible(grid_axis == "y")
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def title(fig, text, sub=None):
    fig.text(0.01, 0.995, text, ha="left", va="top", fontsize=13.5, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 0.93, sub, ha="left", va="top", fontsize=10.5, color=QUIET)


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    # Text stays text in the SVG; point it at the page's system fonts instead of matplotlib's DejaVu Sans,
    # which most browsers lack (they would fall back to a serif font).
    path = OUT / name
    path.write_text(path.read_text().replace("'DejaVu Sans'", WEB_FONTS).replace('"DejaVu Sans"', WEB_FONTS))


def traps(per_task):
    """Result A1: the textbook test collapses on leaks and decay; Sonnet and the checklist hold up."""
    runs = ["Sonnet", "careful", "fama_macbeth"]
    order = ["all", "clean", "proxy", "leak", "outliers", "decay"]
    names = {"all": "All 96 tasks", "clean": "No data problem", "proxy": "Proxy characteristic",
             "leak": "Look-ahead leak", "outliers": "Data-error outliers", "decay": "Decayed signal"}
    d = per_task[per_task.run.isin(runs)]
    means = d.groupby(["trap", "run"]).reward.mean().unstack()
    means.loc["all"] = d.groupby("run").reward.mean()
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    fig.subplots_adjust(top=0.78)
    title(fig, "The textbook test collapses on leaks and decayed signals; Claude Sonnet holds up",
          "Average score per task (higher is better)")
    style(ax)
    ax.axvspan(-1.15, 0, color="#fdf1f1", zorder=0)
    ax.axvline(0, color="#d9a5a5", lw=1, zorder=1)
    ax.text(-1.1, -0.42, "Below zero: worse than answering \"don't know\"", ha="left", va="center", fontsize=9.5,
            color="#a33a3a")
    for i, row in enumerate(order):
        y = len(order) - 1 - i
        if row == "all":
            ax.axhspan(y - 0.45, y + 0.45, color="#f4f5f7", zorder=0)
        for k, run in enumerate(runs):
            ax.scatter(means.loc[row, run], y + (1 - k) * 0.17, s=85, color=COLOR[run], marker=MARKER[run],
                       edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[r] for r in reversed(order)], color=INK)
    ax.set_xlim(-1.15, 0.85)
    ax.set_ylim(-0.75, len(order) - 0.4)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], ls="", marker=MARKER[r], color=COLOR[r], markersize=8.5, markeredgecolor="white",
                          label=LABEL[r]) for r in runs]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.885), ncol=3, frameon=False, fontsize=10.5,
               handletextpad=0.3, columnspacing=1.4)
    save(fig, "traps.svg")


def tradeoff(summary):
    """Result A1: the textbook test is credulous, Claude Sonnet skeptical, the checklist closest to ideal."""
    s = summary.set_index("run")
    pts = [("fama_macbeth", "Textbook Fama-MacBeth", "finds real effects,\nbut also many that aren't there", (12, -34), "right"),
           ("Sonnet", "Claude Sonnet", "rarely raises a false alarm,\nbut misses real effects", (14, -6), "left"),
           ("careful", "Scripted checklist", "closest to ideal", (14, 8), "left")]
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    fig.subplots_adjust(top=0.83)
    title(fig, "Two opposite failure modes",
          "The textbook test is credulous; Claude Sonnet is skeptical. One point per method, 96 tasks.")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.add_patch(plt.Rectangle((0, 0.8), 0.2, 0.2, color="#eef6ee", zorder=0))
    ax.text(0.015, 0.985, "ideal", fontsize=10, color="#3c7a3c", va="top", fontweight="bold")
    for run, name, note, off, ha in pts:
        x, y = s.loc[run, "false_pos"], s.loc[run, "power"]
        ax.scatter(x, y, s=170, color=COLOR[run], marker=MARKER[run], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{name}\n", (x, y), textcoords="offset points", xytext=off, ha=ha, va="center", fontsize=11,
                    fontweight="bold", color=INK)
        ax.annotate(note, (x, y), textcoords="offset points", xytext=(off[0], off[1] - 15), ha=ha, va="center",
                    fontsize=9.5, color=QUIET)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:.0%}" for t in ticks])
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:.0%}" for t in ticks])
    ax.set_xlabel("False alarms: tasks with no effect where it claimed one", color=INK)
    ax.set_ylabel("Real effects found", color=INK)
    save(fig, "tradeoff.svg")


def rft(summary):
    """Result B1: after post-training, more real effects found and fewer false alarms."""
    s = summary.set_index("run")
    bars = [("Qwen3.5-9B", "Before"), ("Qwen3.5-9B RFT", "After"), ("Sonnet", "Claude Sonnet")]
    panels = [("power", "Real effects found", "share of tasks with a real effect where the agent said p > 0.5"),
              ("false_pos", "False alarms", "share of tasks with no effect where the agent said p > 0.5")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True)
    fig.subplots_adjust(top=0.74, wspace=0.12)
    title(fig, "After one round of post-training: more real effects found, fewer false alarms",
          "Open model Qwen3.5-9B before and after expert iteration, with Claude Sonnet for reference")
    for ax, (col, name, note) in zip(axes, panels):
        style(ax, "y")
        vals = [s.loc[r, col] for r, _ in bars]
        colors = [COLOR[r] for r, _ in bars]
        xs = range(len(bars))
        ax.bar(xs, vals, color=colors, width=0.62, zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=11.5, color=INK, fontweight="bold")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([b for _, b in bars], color=INK)
        ax.tick_params(axis="x", length=0)
        ax.set_title(name, loc="left", fontsize=12, color=INK, fontweight="bold", pad=10)
        ax.set_ylim(0, 0.7)
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        ax.set_yticklabels(["0%", "20%", "40%", "60%"])
    axes[1].tick_params(axis="y", length=0)
    save(fig, "rft.svg")


def invalid(causes):
    """Result B2: post-training cut crashes on missing data; the training-file crashes are a harness artifact."""
    t = causes.pivot(index="cause", columns="run", values="n").fillna(0)
    order = ["Missing values: NaN predictions", "Output file missing", "Other crash", "predict.py reads /app/data"]
    names = {"Missing values: NaN predictions": "Missing values left as NaN", "Output file missing": "Output file never written",
             "Other crash": "Other crash", "predict.py reads /app/data": "Training file read at grading\n(harness artifact)"}
    focus = "Missing values: NaN predictions"
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    fig.subplots_adjust(top=0.76, left=0.34)
    title(fig, "Post-training cut crashes on missing data from 15 to 9",
          "Answers that could not be graded, out of 96 tasks, by cause")
    style(ax)
    h = 0.36
    for i, cause in enumerate(order):
        y = len(order) - 1 - i
        for k, run in enumerate(["Qwen3.5-9B", "Qwen3.5-9B RFT"]):
            v = t.loc[cause, run]
            ax.barh(y + (0.5 - k) * h, v, height=h - 0.05, color=COLOR[run] if cause == focus else MUTED, zorder=2,
                    hatch="///" if cause == "predict.py reads /app/data" else None, edgecolor="white", linewidth=0)
            ax.text(v + 0.25, y + (0.5 - k) * h, f"{int(v)}  {'before' if k == 0 else 'after'}", va="center",
                    fontsize=9.5, color=INK if cause == focus else QUIET)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[c] for c in reversed(order)])
    for lbl, cause in zip(ax.get_yticklabels(), reversed(order)):
        lbl.set_color(INK if cause == focus else QUIET)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 18.5)
    ax.set_xticks([0, 5, 10, 15])
    save(fig, "invalid.svg")


def loss(log):
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    fig.subplots_adjust(top=0.8)
    title(fig, "Training loss fell over two epochs", "Loss per trained token, by optimizer step (8 trajectories each)")
    style(ax, "y")
    steps, y = [r["step"] for r in log], [r["loss"] for r in log]
    ax.plot(steps, y, color=COLOR["Qwen3.5-9B RFT"], lw=2, marker="o", ms=5, markeredgecolor="white", zorder=3)
    ax.axvline(8.5, color=QUIET, lw=1, ls=(0, (3, 3)))
    ax.text(8.7, max(y), "epoch 2", color=QUIET, fontsize=9, va="top")
    for i in (0, len(y) - 1):
        ax.annotate(f"{y[i]:.3f}", (steps[i], y[i]), textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=9.5, color=INK)
    ax.set_ylim(min(y) - 0.005, max(y) + 0.012)
    ax.set_xticks(range(1, 17, 3))
    save(fig, "loss.svg")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tradeoff(pd.read_csv(DATA / "summary.csv"))
    rft(pd.read_csv(DATA / "summary.csv"))
    invalid(pd.read_csv(DATA / "invalid_causes.csv"))
    loss([json.loads(l) for l in open(DATA / "rft_round1_train_log.jsonl")])
    print("figures written to", OUT)
