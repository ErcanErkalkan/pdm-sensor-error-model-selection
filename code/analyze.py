"""Aggregate repetitions within each model before comparison. No condition-level tests."""

from experiment import (
    load,
    model,
    maps,
    threshold,
    metrics,
    MODELS,
    RESULT,
    EVENTS,
    sec,
)
import json
import pandas as pd, numpy as np
from scipy.stats import kendalltau

KEY = ["family", "level", "channel"]


def grouped(d):
    return d.groupby(KEY + ["candidate"], as_index=False, dropna=False)[
        [
            "mcc",
            "f1",
            "precision",
            "recall",
            "fpr",
            "brier",
            "ece",
            "adaptive_ece",
            "residual",
        ]
    ].median()


def legacy():
    # Non-chronological, legacy forensic check only. Never used to rank V4 candidates.
    X, y, t, cols, a = load("BAL")
    order = np.argsort(t)
    X = X[order]
    t = t[order]
    y = y[order]
    masks = []
    for a, b in EVENTS:
        lo, hi = sec(a), sec(b)
        masks.append(
            ((y == 1) & (t >= lo) & (t <= hi))
            | ((y == 0) & (t >= lo - 7 * 86400) & (t < lo))
        )
    rows = []
    for f, test in enumerate(masks):
        val = masks[(f + 1) % 4] & ~test
        tr = ~(val | test)
        z = (X - X[tr].mean(0)) / X[tr].std(0)
        lr = model("LR", y[tr])
        lr.fit(z[tr], y[tr])
        v = lr.predict_proba(z[val])[:, 1]
        w = lr.predict_proba(z[test])[:, 1]
        fun, params, main = maps(v, y[val])
        for k, fn in fun.items():
            th = threshold(y[val], fn(v))
            rows.append(
                dict(
                    event=f + 1,
                    method=k,
                    threshold=th,
                    slope=params[k][0],
                    intercept=params[k][1],
                    **metrics(y[test], fn(w), th, True),
                )
            )
    pd.DataFrame(rows).to_csv(RESULT / "legacy_lr.csv", index=False)


def analyze():
    rankings = []
    corr = []
    clean = []
    ag = []
    cal = []
    native = []
    continuous = []
    counts = []
    for ds, folds in [
        ("TIME", [3, 4]),
        ("BAL", range(1, 6)),
        ("AI", range(1, 6)),
        ("RIG", range(1, 6)),
    ]:
        for f in folds:
            d = RESULT / f"{ds}_{f}"
            picks = json.loads((d / "picks.json").read_text())
            raw = pd.read_csv(d / "metrics.csv")
            c = grouped(raw)
            c0 = c[c.family == "clean"].set_index("candidate")
            for met in ["mcc", "brier", "ece", "adaptive_ece"]:
                c["change_" + met] = c[met] - c.candidate.map(c0[met])
            c["dataset"] = ds
            c["fold"] = f
            ag.append(c)
            clean.append(raw[raw.family == "clean"].assign(dataset=ds, fold=f))
            n = grouped(pd.read_csv(d / "native.csv"))
            m = n.merge(
                c,
                on=KEY + ["candidate"],
                suffixes=["_native", "_median"],
                validate="one_to_one",
            )
            m["advantage"] = m.mcc_native - m.mcc_median
            native.append(m)
            ca = pd.read_csv(d / "calibration.csv")
            cal.append(
                ca.groupby(KEY + ["candidate", "method"], as_index=False)[
                    ["mcc", "brier", "ece", "adaptive_ece"]
                ]
                .median()
                .assign(dataset=ds, fold=f)
            )
            if ds == "TIME":
                w = pd.read_csv(d / "continuous.csv").set_index("candidate")
                for policy, win in picks.items():
                    continuous.append(
                        dict(
                            fold=f,
                            policy=policy,
                            selected=win,
                            psr=w.mcc.max() - w.at[win, "mcc"],
                            **w.loc[win].to_dict(),
                        )
                    )
            for (fam, level, ch), g in c.groupby(KEY):
                g = g.set_index("candidate")
                pool = ["plain_" + mn for mn in MODELS]
                tau = kendalltau(
                    c0.loc[pool, "mcc"], g.loc[pool, "mcc"], variant="b"
                ).statistic
                k = dict(dataset=ds, fold=f, family=fam, level=level, channel=ch)
                corr.append(dict(**k, tau=tau, defined=np.isfinite(tau)))
                for policy, win in picks.items():
                    z = g.loc[win]
                    psr = g.mcc.max() - z.mcc
                    rankings.append(
                        dict(
                            **k,
                            policy=policy,
                            selected=win,
                            best=g.mcc.idxmax(),
                            best_mcc=g.mcc.max(),
                            mcc=z.mcc,
                            loss=-z.change_mcc,
                            psr=psr,
                            clean_psr=c0.mcc.max() - c0.at[win, "mcc"],
                            excess=psr - (c0.mcc.max() - c0.at[win, "mcc"]),
                            within01=int(psr < 0.01),
                            within02=int(psr < 0.02),
                            within05=int(psr < 0.05),
                            within10=int(psr < 0.10),
                            delta_vs_plain=z.mcc - g.at[picks["plain_clean"], "mcc"],
                            plain_pool_gap=g.loc[pool, "mcc"].max() - z.mcc,
                            ece=z.ece,
                            delta_ece=z.change_ece,
                            brier=z.brier,
                            recall=z.recall,
                            fpr=z.fpr,
                        )
                    )
            counts.append(
                dict(
                    dataset=ds,
                    fold=f,
                    rows=len(raw),
                    cal_rows=len(ca),
                    conditions=len(c) // 10,
                    families=c.family.nunique() - 1,
                )
            )
    r = pd.DataFrame(rankings)
    r.to_csv(RESULT / "decisions.csv", index=False)
    pd.DataFrame(counts).to_csv(RESULT / "sizes.csv", index=False)
    pd.DataFrame(continuous).to_csv(RESULT / "followup.csv", index=False)
    tau = pd.DataFrame(corr)
    tau.to_csv(RESULT / "rank.csv", index=False)
    for nm, arr in [
        ("model_conditions", ag),
        ("clean", clean),
        ("matched_native", native),
        ("calibration_conditions", cal),
    ]:
        pd.concat(arr, ignore_index=True).to_csv(RESULT / (nm + ".csv"), index=False)
    for key, keys in [
        ("fold", ["dataset", "fold", "family"]),
        ("pooled", ["dataset", "family"]),
    ]:
        s = (
            r.groupby(keys + ["policy"])
            .agg(
                n=("psr", "size"),
                mcc=("mcc", "median"),
                min_mcc=("mcc", "min"),
                loss=("loss", "median"),
                psr=("psr", "median"),
                max_psr=("psr", "max"),
                excess=("excess", "median"),
                within01=("within01", "mean"),
                within02=("within02", "mean"),
                within05=("within05", "mean"),
                within10=("within10", "mean"),
                delta_vs_plain=("delta_vs_plain", "median"),
                ece=("ece", "median"),
                delta_ece=("delta_ece", "median"),
                plain_pool_gap=("plain_pool_gap", "median"),
            )
            .reset_index()
        )
        ranks = (
            tau.groupby(keys)
            .agg(tau=("tau", "median"), tau_defined=("defined", "sum"))
            .reset_index()
        )
        s.merge(ranks, on=keys, validate="many_to_one").to_csv(
            RESULT / (key + "_families.csv"), index=False
        )
    legacy()


if __name__ == "__main__":
    analyze()
