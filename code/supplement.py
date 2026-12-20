"""Diagnostics for temporal proximity, joint performance and physical channel increments."""

from experiment import load, roles, RESULT, seed
import pandas as pd
import numpy as np


def audit():
    neighbours = []
    exposure = []
    for ds, folds in [("TIME", [3, 4]), ("BAL", range(1, 6))]:
        X, y, t, cols, a = load(ds)
        for f in folds:
            tr, cal, va, te = roles(ds, f, y, t)
            train = np.sort(t[tr])
            k = train.searchsorted(t[te])
            near = np.minimum(
                abs(t[te] - train[np.maximum(k - 1, 0)]),
                abs(t[te] - train[np.minimum(k, len(train) - 1)]),
            )
            for radius in [15, 60, 300, 3600, 86400]:
                for group, mask in [
                    ("all", np.ones(len(te), dtype=bool)),
                    ("positive", y[te] == 1),
                ]:
                    neighbours.append(
                        dict(
                            dataset=ds,
                            fold=f,
                            seconds=radius,
                            group=group,
                            n=mask.sum(),
                            near=(near[mask] <= radius).sum(),
                            min_gap_sec=near[mask].min(),
                        )
                    )
            if ds != "TIME":
                continue
            times = t[te]
            for fam in ["block", "stuck"]:
                for duration in [600, 3600, 21600]:
                    for rep in range(5):
                        rng = np.random.default_rng(
                            seed(ds, f, "test", fam, duration, "GLOBAL", rep)
                        )
                        for ch in cols if fam == "block" else cols[:a]:
                            start = rng.choice(times[times <= times[-1] - duration])
                            ix = (times >= start) & (times < start + duration)
                            exposure.append(
                                dict(
                                    fold=f,
                                    family=fam,
                                    duration_seconds=duration,
                                    rep=rep,
                                    channel=ch,
                                    start_unix_s=start,
                                    n=ix.sum(),
                                    positive=y[te][ix].sum(),
                                )
                            )
    n = pd.DataFrame(neighbours)
    assert n.query("dataset=='TIME'").near.sum() == 0
    n.to_csv(RESULT / "proximity.csv", index=False)
    e = pd.DataFrame(exposure)
    assert len(e) == 630
    e.to_csv(RESULT / "exposure.csv", index=False)
    d = pd.read_csv(RESULT / "decisions.csv")
    g = d.query("family=='increment'").copy()
    sc = pd.concat(
        [pd.read_csv(RESULT / f"TIME_{f}" / "scale.csv").assign(fold=f) for f in [3, 4]]
    )
    g = g.merge(sc, on=["fold", "channel"], validate="many_to_one")
    g["unit"] = g.channel.map(
        {"Oil_temperature": "deg C", "Motor_current": "A"}
    ).fillna("bar")
    g["offset"] = g.increment95 * g.level
    assert len(g) == 112
    g[
        [
            "fold",
            "channel",
            "unit",
            "offset",
            "sigma",
            "policy",
            "selected",
            "mcc",
            "loss",
            "best",
            "best_mcc",
            "psr",
            "excess",
            "recall",
            "fpr",
            "delta_ece",
            "brier",
        ]
    ].to_csv(RESULT / "channel_audit.csv", index=False)
    raw = pd.concat(
        [
            pd.read_csv(RESULT / f"TIME_{f}" / "metrics.csv").assign(fold=f)
            for f in [3, 4]
        ]
    )
    z = raw.merge(
        d.query("dataset=='TIME' and policy=='plain_clean'")[
            ["fold", "selected"]
        ].drop_duplicates(),
        left_on=["fold", "candidate"],
        right_on=["fold", "selected"],
        validate="many_to_one",
    )
    a = (
        z.groupby(["fold", "candidate", "family", "level", "channel"])
        .mcc.agg(["count", "min", "median", "max"])
        .reset_index()
    )
    assert len(a) == 182
    a.to_csv(RESULT / "repeat_ranges.csv", index=False)
    print(n.query("dataset=='BAL'").groupby(["group", "seconds"])[["near", "n"]].sum())
    print(
        e.assign(hit=e.positive > 0)
        .groupby(["fold", "family", "duration_seconds"])
        .hit.agg(["sum", "size"])
    )
    print(a.query("family=='noise'"))


if __name__ == "__main__":
    audit()
