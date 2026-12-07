"""Regenerate every figure on the page from the CSV and JSON files in data/.

    uv run --with matplotlib --with pandas python make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "figures"

# Categorical slots in fixed order (validated for colour-vision deficiency); each entity keeps its colour.
COLOR = {"Sonnet": "#257de0", "careful": "#f47230", "fama_macbeth": "#00b894",
         "Qwen3.5-9B": "#f2a600", "Qwen3.5-9B RFT": "#ee7fac"}
MARKER = {"Sonnet": "o", "careful": "s", "fama_macbeth": "D", "Qwen3.5-9B": "^", "Qwen3.5-9B RFT": "v"}
LABEL = {"Sonnet": "Claude Sonnet (agent)", "careful": "careful (scripted checks)",
         "fama_macbeth": "Fama-MacBeth (textbook)", "Qwen3.5-9B": "Qwen3.5-9B (agent)",
         "Qwen3.5-9B RFT": "Qwen3.5-9B after RFT"}
INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bbbbbb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": QUIET,
                     "xtick.color": QUIET, "ytick.color": QUIET, "svg.fonttype": "none"})


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


WEB_FONTS = "-apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    # Text stays text in the SVG; point it at the page's system fonts instead of matplotlib's DejaVu Sans,
    # which most browsers lack (they would fall back to a serif font).
    path = OUT / name
    path.write_text(path.read_text().replace("'DejaVu Sans'", WEB_FONTS).replace('"DejaVu Sans"', WEB_FONTS))


def traps(per_task):
    """Mean reward by trap type: two agents and two scripted baselines."""
    runs = ["Sonnet", "careful", "fama_macbeth", "Qwen3.5-9B"]
    order = ["clean", "proxy", "leak", "outliers", "decay"]
    names = {"clean": "no trap", "proxy": "proxy", "leak": "look-ahead leak", "outliers": "data-error outliers",
             "decay": "decayed signal"}
    d = per_task[per_task.run.isin(runs)]
    means = d.groupby(["trap", "run"]).reward.mean().unstack()
    overall = d.groupby("run").reward.mean()
    counts = d[d.run == "Sonnet"].groupby("trap").size()
    rows = ["all"] + order
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    style(ax)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    for i, row in enumerate(rows):
        y = len(rows) - 1 - i
        for k, run in enumerate(runs):
            x = overall[run] if row == "all" else means.loc[row, run]
            ax.scatter(x, y + (k - 1.5) * 0.12, s=46, color=COLOR[run], marker=MARKER[run], edgecolor="white",
                       linewidth=1, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([("all 96 tasks" if r == "all" else f"{names[r]} (n={counts[r]})") for r in reversed(rows)])
    ax.axhspan(len(rows) - 1.5, len(rows) - 0.5, color="#f5f5f5", zorder=0)
    ax.set_xlabel("mean reward per task (higher is better; an invalid answer scores -2)")
    ax.set_xlim(-1.15, 0.85)
    handles = [plt.Line2D([], [], ls="", marker=MARKER[r], color=COLOR[r], markersize=7, markeredgecolor="white",
                          label=LABEL[r]) for r in runs]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=2, frameon=False, fontsize=10)
    save(fig, "traps.svg")


def rft(summary):
    """Base model vs after one round of rejection-sampling fine-tuning, with Sonnet as reference."""
    s = summary.set_index("run")
    panels = [
        ("Scores (higher is better)", [("reward", "mean reward"), ("verdict", "verdict skill"),
                                       ("effect", "effect-interval skill"), ("forecast", "forecast skill")], (-0.6, 0.95)),
        ("Rates", [("valid_share", "valid answers"), ("power", "real effects found (power)"),
                   ("false_pos", "false positives (lower is better)")], (0, 1.02)),
    ]
    s = s.assign(valid_share=s.valid / s.n)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), gridspec_kw={"height_ratios": [4, 3]})
    for ax, (title, metrics, lim) in zip(axes, panels):
        style(ax)
        for i, (col, name) in enumerate(metrics):
            y = len(metrics) - 1 - i
            a, b, ref = s.loc["Qwen3.5-9B", col], s.loc["Qwen3.5-9B RFT", col], s.loc["Sonnet", col]
            ax.plot([a, b], [y, y], color=QUIET, lw=1.5, zorder=2)
            ax.scatter(a, y, s=70, color=COLOR["Qwen3.5-9B"], marker=MARKER["Qwen3.5-9B"], edgecolor="white", zorder=3)
            ax.scatter(b, y, s=70, color=COLOR["Qwen3.5-9B RFT"], marker=MARKER["Qwen3.5-9B RFT"], edgecolor="white",
                       zorder=3)
            ax.scatter(ref, y, s=70, color=COLOR["Sonnet"], marker="|", linewidths=2, zorder=3)
            fmt = (lambda v: f"{v:.0%}") if title == "Rates" else (lambda v: f"{v:+.2f}")
            ax.text(max(a, b, ref) + (lim[1] - lim[0]) * 0.03, y, f"{fmt(a)} → {fmt(b)}", va="center",
                    fontsize=11, color=INK)
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels([m[1] for m in reversed(metrics)])
        ax.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.32)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        if title == "Rates":
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        else:
            ax.set_xticks([-0.5, 0, 0.5, 1.0])
        if title != "Rates":
            ax.axvline(0, color=AXIS, lw=1, zorder=1)
    handles = [plt.Line2D([], [], ls="", marker=MARKER[r], color=COLOR[r], markersize=7, markeredgecolor="white",
                          label=LABEL[r]) for r in ("Qwen3.5-9B", "Qwen3.5-9B RFT")]
    handles.append(plt.Line2D([], [], ls="", marker="|", color=COLOR["Sonnet"], markersize=10, markeredgewidth=2,
                              label="Claude Sonnet (reference)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, "rft.svg")


def invalid(causes):
    """Why answers were invalid, before and after fine-tuning."""
    t = causes.pivot(index="cause", columns="run", values="n").fillna(0)
    t = t.loc[t.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    style(ax)
    h = 0.36
    for k, run in enumerate(["Qwen3.5-9B", "Qwen3.5-9B RFT"]):
        ys = [i + (0.5 - k) * h for i in range(len(t))]
        ax.barh(ys, t[run], height=h - 0.04, color=COLOR[run], label=LABEL[run])
        for y, v in zip(ys, t[run]):
            ax.text(v + 0.2, y, f"{int(v)}", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index)
    ax.set_xlabel("invalid answers out of 96 eval tasks")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    save(fig, "invalid.svg")


def loss(log):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    style(ax, "y")
    steps, y = [r["step"] for r in log], [r["loss"] for r in log]
    ax.plot(steps, y, color=COLOR["Qwen3.5-9B RFT"], lw=2, marker="v", ms=6, markeredgecolor="white", zorder=3)
    ax.axvline(8.5, color=QUIET, lw=1, ls=(0, (3, 3)))
    ax.text(8.7, max(y), "epoch 2", color=QUIET, fontsize=9.5, va="top")
    for i in (0, len(y) - 1):
        ax.annotate(f"{y[i]:.3f}", (steps[i], y[i]), textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=11, color=INK)
    ax.set_ylim(min(y) - 0.005, max(y) + 0.012)
    ax.set_xlabel("optimizer step (8 trajectories each)")
    ax.set_ylabel("loss (nats per trained token)")
    ax.set_xticks(range(1, 17, 3))
    save(fig, "loss.svg")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    traps(pd.read_csv(DATA / "per_task_eval_v2.csv"))
    rft(pd.read_csv(DATA / "summary.csv"))
    invalid(pd.read_csv(DATA / "invalid_causes.csv"))
    loss([json.loads(l) for l in open(DATA / "rft_round1_train_log.jsonl")])
    print("figures written to", OUT)
