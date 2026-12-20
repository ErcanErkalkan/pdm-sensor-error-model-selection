"""Post hoc sensitivity to threshold grids on unaugmented forward candidates."""

from experiment import *


def best_observed(y, p):
    ix = np.argsort(p)
    r = p[ix]
    inds = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
    tp = y.sum() - np.r_[0, np.cumsum(y[ix])][inds]
    fp = len(p) - inds - tp
    z = mcc(tp, fp, y.sum(), len(p) - y.sum())
    return r[inds[np.flatnonzero(z >= z.max() - 1e-12)[-1]]]


def check():
    x, y, t, cols, a = load("TIME")
    rows = []
    for f in (3, 4):
        tr, cal, va, te = roles("TIME", f, y, t)
        train = x[tr]
        mu = train.mean(0)
        sd = train.std(0)
        sd[sd == 0] = 1
        for mn in MODELS:

            def mat(k):
                return (x[k] - mu) / sd if mn == "LR" else x[k]

            clf = model(mn, y[tr])
            clf.fit(mat(tr), y[tr])

            def raw(k):
                return clf.predict_proba(
                    mat(k), **({"thread_count": 1} if mn == "CAT" else {})
                )[:, 1]

            maps_, params, main = maps(raw(cal), y[cal])
            pv = raw(va)
            pt = raw(te)
            for method, fn in maps_.items():
                z = fn(pv)
                p = fn(pt)
                for kind, t0 in [
                    ("grid", threshold(y[va], z)),
                    ("observed", best_observed(y[va], z)),
                ]:
                    rows.append(
                        dict(
                            fold=f,
                            candidate="plain_" + mn,
                            method=method,
                            threshold_rule=kind,
                            threshold=t0,
                            val_mcc=metrics(y[va], z, t0)["mcc"],
                            **metrics(y[te], p, t0, True),
                        )
                    )
    d = pd.DataFrame(rows)
    for f in (3, 4):
        g = pd.read_csv(RESULT / f"TIME_{f}" / "calibration.csv").query(
            "family=='clean' and candidate.str.startswith('plain')"
        )
        m = d.query("fold==@f and threshold_rule=='grid'").merge(
            g, on=["candidate", "method"], validate="one_to_one"
        )
        assert len(m) == 20 and np.allclose(m.mcc_x, m.mcc_y)
    d.to_csv(RESULT / "threshold_sensitivity.csv", index=False)
    print(
        d.query("fold==4 and candidate=='plain_CAT'")[
            ["method", "threshold_rule", "threshold", "val_mcc", "mcc", "auc"]
        ]
    )


if __name__ == "__main__":
    check()
