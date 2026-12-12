from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": "#172839",
        "axes.labelcolor": "#172839",
        "xtick.color": "#364d61",
        "ytick.color": "#364d61",
    }
)
fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.2))
colors = ["#006e84", "#d86437", "#46358f", "#739536"]


def plot(ax, x, y, c, name, ls="-"):
    ax.plot(x, y, "o", linestyle=ls, lw=2, ms=4, color=c, label=name)


for ax in axes.flat:
    ax.grid(axis="y", alpha=0.21)
    ax.set_axisbelow(True)
v = pd.read_csv(root / "stream_summary.csv")
ax = axes[0, 0]
for i, mode in enumerate(["read4", "write4", "tma", "scatter4"]):
    for g in (2, 3):
        z = v[(v.scope == -1) & (v.gpu == g) & (v["mode"] == mode)]
        plot(
            ax,
            z.remote_pct,
            z["median"] / 1000,
            colors[i],
            ["LDG x4", "STG x4", "TMA bulk", "Scatter LDG"][i] if g == 2 else None,
            "-" if g == 2 else "--",
        )
ax.set(xlabel="Requests to opposite group (%)", ylabel="Useful throughput (TB/s)", ylim=(3, 7.8))
ax.set_title("A    Streaming traffic", loc="left", weight="bold")
ax.legend(ncol=2, frameon=False, fontsize=9, loc="lower left")
ax = axes[0, 1]
y = pd.read_csv(root / "energy_windows.csv")
for i, (mode, rate) in enumerate([("read4", 2000), ("read4", 3500), ("write4", 3500)]):
    for g in (2, 3):
        z = y[(y.gpu == g) & (y["mode"] == mode) & (y.target_GBps == rate)]
        ax.scatter(z.remote_pct, z.watts, alpha=0.28, s=13, color=colors[i])
        t = z.groupby("remote_pct").watts.median()
        plot(
            ax,
            t.index,
            t,
            colors[i],
            ["Read 2.0 TB/s", "Read 3.5 TB/s", "Write 3.5 TB/s"][i] if g == 2 else None,
            "-" if g == 2 else "--",
        )
ax.set(
    xlabel="Requests to opposite group (%)",
    xticks=[0, 50, 100],
    ylabel="Energy-counter mean power (W)",
)
ax.set_title("B    Rate-matched power", loc="left", weight="bold")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax = axes[1, 0]
v = pd.read_csv(root / "footprint.csv")
for j, home in enumerate([0, 1, 2]):
    t = v[(v["test"] == "footprint") & (v.home == home)]
    plot(ax, t.MiB, t.third, colors[j], ["Same group", "Opposite group", "Evenly split"][j])
ax.set(xlabel="Ring footprint (MiB)", ylabel="Cycles per dependent load")
ax.set_title("C    Third full traversal, 32 B spacing", loc="left", weight="bold")
ax.legend(frameon=False, fontsize=9)
ax = axes[1, 1]
v = pd.read_csv(root / "rewrite_summary.csv")
t = v[(v.MiB == 4) & (v.remote_writer)]
x = np.arange(3)
for i, (remote, phase) in enumerate([(False, 0), (True, 0), (True, 1)]):
    z = t[(t.remote_home == remote) & (t["pass"] == phase)].sort_values("spacing")
    ax.bar(
        x + (i - 1) * 0.24,
        z["median"],
        0.22,
        color=colors[i],
        label=["Same, first", "Opposite, first", "Opposite, second"][i],
    )
    for j, n in enumerate(z["median"]):
        ax.text(x[j] + (i - 1) * 0.24, n + 9, f"{n:.0f}", ha="center", fontsize=9)
ax.set(
    xticks=x,
    xticklabels=["32", "64", "128"],
    xlabel="Node spacing (B)",
    ylabel="Cycles per dependent load",
    ylim=(0, 830),
)
ax.set_title("D    4 MiB after rewrite by the other group", loc="left", weight="bold")
ax.legend(frameon=False, fontsize=9, ncol=1, loc="upper left")
fig.suptitle(
    "B300  /  Address locality, energy and dependent reads",
    x=0.065,
    y=0.965,
    ha="left",
    fontsize=17,
    fontweight="bold",
)
fig.text(
    0.065,
    0.914,
    "A, B   GPU 2 solid and GPU 3 dashed.     C, D   GPU 3.     Labels use measured atomic latency classes.",
    fontsize=10,
)
fig.subplots_adjust(left=0.08, right=0.975, bottom=0.08, top=0.85, hspace=0.42, wspace=0.25)
fig.savefig(root / "locality.png", dpi=165)
