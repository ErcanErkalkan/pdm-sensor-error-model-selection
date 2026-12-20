"""Graphical abstract generated from the decision ledger."""

from prepare import ROOT
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv(ROOT / "results" / "decisions.csv").query(
    "dataset=='TIME' and policy=='plain_clean'"
)
q = pd.concat(
    [
        d.query("fold==3 and family=='clean'"),
        d.query("fold==3 and family=='outage' and channel=='DV_pressure'"),
        d.query("fold==3 and family=='increment' and channel=='H1' and level==-1"),
        d.query("fold==4 and family=='clean'"),
    ]
)
assert len(q) == 4
fig = plt.figure(figsize=(12, 4.8))
blue = "#123655"
orange = "#b84720"
teal = "#04766e"
grey = "#4b6172"
fig.text(
    0.04,
    0.89,
    "When would a different fault classifier help?",
    color=blue,
    weight="bold",
    size=22,
)
fig.text(
    0.04,
    0.805,
    "Railway compressor  /  Two later air leaks  /  Ten candidates with fixed thresholds",
    size=13,
    color=grey,
)
ax = fig.add_axes([0.32, 0.23, 0.565, 0.47])
ax.set_xlim(-0.06, 1.06)
ax.set_ylim(-0.48, 3.48)
ax.set_yticks(
    [3, 2, 1, 0],
    [
        "F3    Clean input",
        "F3    Loss of DV pressure",
        "F3    H1 offset of −0.266 bar",
        "F4    Clean input",
    ],
)
ax.set_xticks([0, 0.25, 0.50, 0.75, 1])
ax.grid(axis="x", color="#d1dde5")
ax.set_axisbelow(True)
ax.tick_params(length=0, labelsize=12, labelcolor=blue, pad=6)
for spine in ax.spines.values():
    spine.set_visible(False)
for pos, row in zip([3, 2, 1, 0], q.itertuples()):
    ax.plot([row.mcc, row.best_mcc], [pos, pos], color="#c5d3da", lw=6)
    ax.plot(
        row.best_mcc,
        pos,
        "s",
        color=teal,
        ms=15,
        label="Best available MCC" if pos == 3 else None,
    )
    ax.plot(
        row.mcc,
        pos,
        "o",
        color=orange,
        ms=10,
        markeredgecolor="white",
        label="Selected MCC" if pos == 3 else None,
    )
    ax.text(
        1.15,
        pos,
        f"{row.psr:.3f}",
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
        color=blue,
    )
ax.text(1.15, 3.75, "Gap", ha="center", color=blue, weight="bold", size=13)
ax.legend(
    ncol=2, loc="lower center", bbox_to_anchor=(0.44, 1.01), fontsize=12, frameon=False
)
fig.text(
    0.04,
    0.055,
    "Both pressure changes gave the selected model zero MCC. Only the H1 offset left a strong alternative.",
    weight="bold",
    color=blue,
    fontsize=12.2,
)
(ROOT / "submission").mkdir(exist_ok=True)
fig.savefig(ROOT / "submission" / "Graphical_Abstract.png", dpi=220)
plt.close(fig)
