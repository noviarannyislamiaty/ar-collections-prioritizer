"""Static PNG charts (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
SEQ = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#0f4a96"]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def calibration_plot(metrics: dict, path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=130)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle="--", linewidth=1.2, label="Perfect calibration")
    for name, color, label in (("model", BLUE, "Calibrated gradient boosting"),
                               ("logistic_baseline", ORANGE, "Logistic baseline")):
        c = metrics[name]["calibration"]
        ax.plot(c["mean_pred"], c["frac_pos"], color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5,
                label=f"{label} (AUC {metrics[name]['roc_auc']:.3f}, Brier {metrics[name]['brier']:.3f})")
    ax.set_xlabel("Predicted P(paid > 30 days late)")
    ax.set_ylabel("Observed share paid > 30 days late")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Calibration on time-based hold-out (n={metrics['model']['n']:,})", color=INK, loc="left",
                 fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def aging_plot(aging_summary, path, as_of: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=130)
    vals = aging_summary["open_amount"].to_numpy() / 1e6
    labels = [str(b) for b in aging_summary["bucket"]]
    bars = ax.bar(labels, vals, color=SEQ, width=0.62, edgecolor="white", linewidth=2)
    for b, v, n in zip(bars, vals, aging_summary["invoices"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"${v:.2f}M\n{n} inv.", ha="center", va="bottom", fontsize=8,
                color=INK)
    ax.set_ylabel("Open AR (USD millions)")
    ax.set_xlabel("Days past due")
    ax.set_ylim(0, vals.max() * 1.25)
    ax.set_title(f"AR aging as of {as_of}", color=INK, loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def forecast_backtest_plot(bt: dict, path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=130)
    x = np.arange(1, len(bt["actual_weekly"]) + 1)
    w = 0.26
    series = [("actual_weekly", INK2, "Actual collections"),
              ("forecast_weekly", BLUE, f"Model forecast (WAPE {bt['forecast_wape']:.1%})"),
              ("due_date_baseline_weekly", ORANGE, f"Due-date baseline (WAPE {bt['due_date_baseline_wape']:.1%})")]
    for i, (k, c, lab) in enumerate(series):
        ax.bar(x + (i - 1) * w, np.array(bt[k]) / 1e6, width=w - 0.02, color=c, label=lab, edgecolor="white",
               linewidth=1)
    ax.set_xticks(x, [f"Week {i}" for i in x])
    ax.set_ylabel("Cash collected (USD millions)")
    ax.set_title(f"4-week collection forecast backtest (as of {bt['backtest_as_of']})", color=INK, loc="left",
                 fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def capture_plot(bt: dict, path) -> Path:
    cap = bt["capture_all_late_cash"]
    names = {"model_worklist": "Model worklist", "largest_balance_first": "Largest balance first",
             "oldest_first": "Oldest item first", "random_mean": "Random order (mean of 200)"}
    keys = ["random_mean", "oldest_first", "largest_balance_first", "model_worklist"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=130)
    vals = [cap[k] * 100 for k in keys]
    colors = ["#cccccc", "#cccccc", "#cccccc", BLUE]
    bars = ax.barh([names[k] for k in keys], vals, color=colors, height=0.55, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of eventually-late open cash covered by day-1 worklist")
    ax.set_title(f"Same collector capacity, different ordering ({bt['backtest_as_of']})", color=INK, loc="left",
                 fontsize=11)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
