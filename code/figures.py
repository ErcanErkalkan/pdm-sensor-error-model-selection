"""Render the manuscript data tables and vector graphics from the checked condition CSVs."""

from prepare import ROOT
import pandas as pd, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = ROOT / "paper"
R = ROOT / "results"
d = pd.read_csv(R / "decisions.csv")
s = pd.read_csv(R / "fold_families.csv")
z = pd.read_csv(R / "pooled_families.csv")
c = pd.read_csv(R / "clean.csv")
dec = d.query("dataset=='TIME' and policy=='plain_clean'").copy()
blue = "#104D70"
teal = "#008172"
orange = "#BB4A20"
gray = "#516575"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": "#18364b",
        "axes.labelcolor": "#18364b",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#9db0bf",
        "xtick.color": gray,
        "ytick.color": gray,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
    }
)


def save(fig, k):
    fig.savefig(P / (k + ".pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def rowfile(name, rows):
    (P / (name + ".tex")).write_text(
        "".join(" & ".join(str(x) for x in r) + r" \\" + chr(10) for r in rows)
    )


def num(x):
    return f"{x:.3f}" if abs(x) >= 0.0005 else "0.000"


policies = ["plain_clean", "plain_minimax", "aug_clean", "aug_minimax"]
labels = ["Plain, clean", "Plain, minimax", "Aug., clean", "Aug., minimax"]
short = ["PC", "PM", "AC", "AM"]
fig, axs = plt.subplots(1, 2, figsize=(6.65, 3.15), sharey=True)
families = [
    "clean",
    "positive",
    "negative",
    "noise",
    "mixed",
    "mcar",
    "outage",
    "gain",
    "bitflip",
]
for i, f in enumerate([3, 4]):
    q = (
        s.query("dataset=='TIME' and fold==@f and policy=='plain_clean'")
        .set_index("family")
        .loc[families]
    )
    ax = axs[i]
    y = np.arange(len(q))
    ax.hlines(y, q.psr, q.max_psr, lw=2.5, color="#bbced7")
    ax.scatter(q.psr, y, color=blue, s=25, zorder=4, label="Median")
    ax.scatter(q.max_psr, y, color=orange, marker="|", s=74, zorder=3, label="Maximum")
    ax.axvline(0.02, ls="--", lw=1, color=teal, zorder=1, label="Tolerance 0.02")
    ax.set_title(["F3   /   XGB", "F4   /   CAT"][i], loc="left")
    ax.set_xlim(-0.04, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.tick_params(axis="both", length=0)
    ax.set_yticks(
        y,
        [
            "Clean",
            "Positive",
            "Negative",
            "Noise",
            "Mixed",
            "Missing",
            "Outage",
            "Gain",
            "Bit flips",
        ],
    )
    ax.grid(axis="x", color="#e1eaee")
    ax.set_axisbelow(True)
axs[0].invert_yaxis()
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="upper center",
    ncol=3,
    bbox_to_anchor=(0.54, 0.015),
    frameon=False,
)
fig.subplots_adjust(wspace=0.09)
save(fig, "regret")
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.15), sharey=True)
for i, f in enumerate([3, 4]):
    ax = axs[i]
    base = dec.query("fold==@f and family=='clean'").iloc[0]
    for sign, fam in [(-1, "negative"), (1, "positive")]:
        q = dec.query("fold==@f and family==@fam").sort_values("level")
        for key, col, mark, lab in [
            ("best_mcc", teal, "s", "Best available"),
            ("mcc", orange, "o", "Selected"),
        ]:
            ax.plot(
                [0, *list(sign * q.level)],
                [base[key], *list(q[key])],
                marker=mark,
                lw=1.7,
                ms=4.5,
                color=col,
                label=lab if sign == 1 else None,
            )
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_ylim(-0.06, 1.06)
    ax.set_title("F" + str(f), loc="left")
    ax.grid(axis="y", color="#dde6ec")
    ax.set_xlabel("Signed offset (training SD)")
axs[0].set_ylabel("MCC")
fig.legend(
    *axs[0].get_legend_handles_labels(),
    ncol=2,
    bbox_to_anchor=(0.53, -0.095),
    loc="upper center",
    frameon=False,
)
fig.subplots_adjust(wspace=0.1)
save(fig, "offset")
fig, ax = plt.subplots(figsize=(6.25, 3.55))
families = ["clean", "noise", "negative", "positive", "mcar", "mixed", "outage"]
m = []
yt = []
for f in [3, 4]:
    for fam, label in zip(
        families,
        ["Clean", "Noise", "Negative", "Positive", "Missing", "Mixed", "Outage"],
    ):
        g = s.query("dataset=='TIME' and fold==@f and family==@fam").set_index("policy")
        m.append(g.loc[policies].psr)
        yt.append("F" + str(f) + "  " + label)
m = np.array(m)
from matplotlib.colors import LinearSegmentedColormap

ax.imshow(
    m,
    vmin=0,
    vmax=1,
    aspect="auto",
    cmap=LinearSegmentedColormap.from_list("risk", ["#eff6f7", "#8ebec0", "#004d63"]),
)
for (j, i), val in np.ndenumerate(m):
    ax.text(
        i,
        j,
        num(val),
        ha="center",
        va="center",
        fontsize=9.7,
        color="#fff" if val > 0.68 else "#102e42",
    )
ax.axhline(6.5, color="white", lw=3)
ax.set_yticks(range(14), yt)
ax.set_xticks(range(4), short)
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=5)
save(fig, "policies")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True)
for f, ax in zip([3, 4], axs):
    g = dec.query("fold==@f and family=='increment'").pivot(
        index="channel", columns="level", values="loss"
    )
    y = np.arange(len(g))
    ax.scatter(g[-1], y - 0.12, color=orange, marker="s", label="Negative", s=27)
    ax.scatter(g[1], y + 0.12, color=blue, label="Positive", s=27)
    ax.set_yticks(y, [x.replace("_", " ") for x in g.index])
    ax.set_title("F" + str(f), loc="left")
    ax.axvline(0, color="#94a7b1", lw=0.7)
    ax.grid(axis="x", color="#dee7ed")
    ax.set_axisbelow(True)
    ax.set_xlabel("MCC loss")
    ax.tick_params(length=0)
    ax.margins(y=0.1, x=0.14)
axs[0].invert_yaxis()
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="upper center",
    ncol=2,
    bbox_to_anchor=(0.55, -0.075),
    frameon=False,
)
save(fig, "channels")
v = c.query("dataset=='TIME' and candidate.str.startswith('plain')")
rowfile(
    "clean_rows",
    [
        [
            f"F{u.fold}",
            u.candidate[6:],
            *[
                num(getattr(u, k))
                for k in ["mcc", "recall", "fpr", "ap", "brier", "ece"]
            ],
        ]
        for u in v.itertuples()
    ],
)
rows = []
for ds, nm in [("BAL", "Railway"), ("AI", "AI4I"), ("RIG", "Rig")]:
    for fam, n in [
        ("clean", "Clean"),
        ("positive", "Positive"),
        ("negative", "Negative"),
        ("noise", "Noise"),
    ]:
        g = z.query("dataset==@ds and family==@fam and policy=='plain_clean'").iloc[0]
        rows.append(
            [
                nm,
                n,
                num(g.mcc),
                num(g.psr),
                num(g.tau),
                str(int(g.tau_defined)) + "/" + str(int(g.n)),
                num(g.delta_ece),
            ]
        )
rowfile("comp_rows", rows)
rows = []
for f in [3, 4]:
    for u in pd.read_csv(R / f"TIME_{f}" / "scale.csv").itertuples():
        channel = u.channel
        g = dec.query(
            "family=='increment' and fold==@f and channel==@channel"
        ).set_index("level")
        unit = {"Motor_current": "A", "Oil_temperature": r"$^\circ$C"}.get(
            channel, "bar"
        )
        rows.append(
            [
                "F" + str(f),
                channel.replace("_", " "),
                unit,
                num(u.sigma),
                num(u.increment95),
                num(g.at[-1, "mcc"]),
                num(g.at[1, "mcc"]),
                num(g.psr.max()),
            ]
        )
rowfile("channel_rows", rows)
rows = []
for f in [3, 4]:
    for p, label in zip(policies, short):
        g = d.query("dataset=='TIME' and fold==@f and policy==@p and family!='clean'")
        rows.append(
            [
                "F" + str(f),
                label,
                g.selected.iloc[0].split("_")[1],
                *[
                    str(int(g[k].sum()))
                    for k in ["within01", "within02", "within05", "within10"]
                ],
                num(g.mcc.min()),
            ]
        )
rowfile("margin_rows", rows)
