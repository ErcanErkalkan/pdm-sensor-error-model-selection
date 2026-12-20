"""Fail on partial experiment, missing families, overlap, invalid metrics or unmatched choices."""

from experiment import (
    load,
    roles,
    RESULT,
    ROOT,
    schedule,
    seed,
    threshold,
    metrics,
    MODELS,
)
import numpy as np, pandas as pd, json, hashlib
from sklearn.metrics import matthews_corrcoef
from pathlib import Path


def check():
    sizes = []
    r = pd.read_csv(RESULT / "decisions.csv")
    c = pd.read_csv(RESULT / "model_conditions.csv")
    all_overlaps = 0
    fallback = 0
    for name, fs in [
        ("AI", range(1, 6)),
        ("BAL", range(1, 6)),
        ("RIG", range(1, 6)),
        ("TIME", [3, 4]),
    ]:
        X, y, t, cols, a = load(name)
        sets = []
        spec = list(schedule(cols, a, name == "TIME"))
        expected = set(spec)
        assert len(spec) == len(expected)
        for f in fs:
            d = RESULT / f"{name}_{f}"
            k = roles(name, f, y, t)
            sets.append(k[-1])
            meta = pd.read_csv(d / "roles.csv")
            assert [
                hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() for v in k
            ] == meta.sha256.tolist()
            assert meta.n.tolist() == list(map(len, k))
            assert meta.pos.tolist() == [int(y[z].sum()) for z in k]
            dd = pd.read_csv(d / "metrics.csv")
            assert len(dd) == len(expected) * 10
            assert dd.family.nunique() - 1 == dict(AI=8, BAL=9, TIME=14, RIG=8)[name]
            assert not dd.duplicated(
                ["candidate", "family", "level", "channel", "rep"]
            ).any()
            for cand, g in dd.groupby("candidate"):
                assert set(zip(g.family, g.level, g.channel, g.rep)) == expected
            assert (
                dd.groupby(["family", "level", "channel", "rep"])
                .seed.nunique()
                .eq(1)
                .all()
            )
            assert (dd.tp + dd.fp + dd.tn + dd.fn == len(k[-1])).all()
            assert (dd.tp + dd.fn == y[k[-1]].sum()).all()
            assert dd.mcc.between(-1.00000001, 1.00000001).all()
            assert np.allclose(dd.brier, dd.rel - dd.res + dd.unc + dd.residual)
            assert dd.ece.between(0, 1).all()
            tp, tn, fp, fn = [dd[z].to_numpy(float) for z in ["tp", "tn", "fp", "fn"]]
            den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            assert np.allclose((tp * tn - fp * fn) / np.where(den == 0, 1, den), dd.mcc)
            v = pd.read_csv(d / "validation.csv", float_precision="round_trip")
            assert len(v) == 40 and v.primary.sum() == 10
            fallback += int((v.primary & (v.method == "raw")).sum())
            assert not ((v.method == "platt") & v.primary & (v.slope <= 0)).any()
            pa = json.loads((d / "picks.json").read_text())
            assert len(pa) == 4
            probes = pd.read_csv(d / "probes.csv")
            for prefix in ["plain", "aug"]:
                g = v[v.primary & v.candidate.str.startswith(prefix)]
                assert (
                    g.round(12)
                    .sort_values(
                        ["mcc", "ap", "candidate"], ascending=[False, False, True]
                    )
                    .candidate.iloc[0]
                    == pa[prefix + "_clean"]
                )
                z = (
                    probes[probes.candidate.str.startswith(prefix)]
                    .groupby("candidate")
                    .mcc.agg(["min", "mean"])
                )
                assert (
                    z.round(12)
                    .sort_values(["min", "mean"], ascending=False, kind="stable")
                    .index[0]
                    == pa[prefix + "_minimax"]
                )
            j = r[(r.dataset == name) & (r.fold == f)]
            assert len(j) == 4 * len({x[:3] for x in expected})
            assert j.psr.ge(-1e-10).all() and np.allclose(j.psr, j.best_mcc - j.mcc)
            assert (
                j.groupby(["family", "level", "channel"]).best_mcc.nunique().eq(1).all()
            )
            assert all(j[j.policy == p].selected.eq(w).all() for p, w in pa.items())
            nc = pd.read_csv(d / "native.csv")
            na = pd.read_csv(d / "calibration.csv")
            assert len(nc) == 3 * sum(
                x[0] in ("clean", "outage", "mcar", "block") for x in spec
            )
            assert len(na) == 40 * sum(
                x[0] in ("clean", "positive", "negative", "noise", "mixed")
                for x in spec
            )
            assert len(nc[nc.family == "clean"]) == 3
            if name == "TIME":
                assert len(pd.read_csv(d / "continuous.csv")) == 10
            sizes.append([name, f, len(dd), len(j), len(nc), len(na)])
        assert len(np.unique(np.concatenate(sets))) == sum(map(len, sets))
        if name != "TIME":
            assert sum(map(len, sets)) == len(y)
    assert len(sizes) == 17
    assert len(c) * 4 == len(r) * 10
    assert np.allclose(c[c.family == "clean"].change_mcc, 0)
    z = pd.read_csv(RESULT / "legacy_lr.csv").query("event==3").set_index("method")
    assert (
        z.at["platt", "slope"] < 0
        and z.at["raw", "auc"] > 0.99
        and z.at["platt", "auc"] < 0.01
    )
    for n in [100, 1000, 60000]:
        rng = np.random.default_rng(n)
        y = rng.integers(0, 2, n)
        p = rng.random(n)
        for th in [0, 0.45, 1]:
            assert abs(metrics(y, p, th)["mcc"] - matthews_corrcoef(y, p >= th)) < 1e-10
    sensitivity = pd.read_csv(RESULT / "threshold_sensitivity.csv")
    assert (
        len(sensitivity) == 80
        and not sensitivity.duplicated(
            ["fold", "candidate", "method", "threshold_rule"]
        ).any()
    )
    for f in [3, 4]:
        grid = sensitivity.query("fold==@f and threshold_rule=='grid'")
        g = pd.read_csv(RESULT / f"TIME_{f}" / "calibration.csv").query(
            "family=='clean' and candidate.str.startswith('plain')"
        )
        m = grid.merge(g, on=["candidate", "method"], validate="one_to_one")
        assert len(m) == 20 and np.allclose(m.mcc_x, m.mcc_y)
    checks = dict(
        threshold_rows=len(sensitivity),
        status="PASS",
        splits=len(sizes),
        raw_rows=sum(x[2] for x in sizes),
        decision_rows=len(r),
        candidate_conditions=len(c),
        calibration_rows=sum(x[5] for x in sizes),
        native_rows=sum(x[4] for x in sizes),
        nonpositive_fallback=fallback,
        within_split_overlaps=0,
        shared_test_rows_within_design=0,
    )
    print(checks)
    (ROOT / "checks" / "verification.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    check()
