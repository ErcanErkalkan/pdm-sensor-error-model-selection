"""V4: separate fit, calibration, tuning and evaluation roles. All time tests are unfiltered."""

from prepare import *
import sys, os, json, warnings
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from scipy.stats import kendalltau

warnings.filterwarnings("ignore", message="X does not have valid feature names")
MODELS = ["LR", "RF", "XGB", "LGBM", "CAT"]
RESULT = ROOT / "results"


def seed(*args):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, ("V4", SEED, *args))).encode()).digest()[:4],
        "big",
    )


def load(name):
    if name == "RIG":
        from hydraulic import HYD

        d = pd.read_csv(DATA / "rig.csv")
        return d[HYD].to_numpy(float), d.leak.to_numpy(int), None, HYD, 14
    if name == "AI":
        a = pd.read_csv(DATA / "ai4i2020.csv")
        x = np.c_[
            a[AI].to_numpy(float),
            pd.get_dummies(a.Type, columns=None, dtype=float).to_numpy(),
        ]
        return x, a["Machine failure"].to_numpy(int), None, AI, 5
    m = pd.read_pickle(DATA / "source.pkl")
    if name == "BAL":
        ids = np.loadtxt(DATA / "derivative_rows.txt", dtype=int)
        m = m.iloc[ids].reset_index(drop=True)
    return (
        m[METRO].to_numpy(float),
        m.status.to_numpy(int),
        m.timestamp.to_numpy(dtype="datetime64[s]").astype("int64"),
        METRO,
        7,
    )


def sec(x):
    return int(x.to_datetime64().astype("datetime64[s]").astype(int))


def stamp(s):
    return str(np.datetime64(int(s), "s"))


def roles(name, f, y, t):
    if name == "RIG":
        from sklearn.model_selection import StratifiedGroupKFold

        group = pd.read_csv(DATA / "rig.csv").group.to_numpy()
        bin_id = np.zeros(len(y), int)
        for j, (_, i) in enumerate(
            StratifiedGroupKFold(10, shuffle=True, random_state=SEED).split(y, y, group)
        ):
            bin_id[i] = j
        shift = (bin_id - 2 * (f - 1)) % 10
        fit, cal, valid, test = [
            np.flatnonzero(q) for q in [shift >= 4, shift == 2, shift == 3, shift <= 1]
        ]
        assert sum(len(np.unique(group[z])) for z in (fit, cal, valid, test)) == len(
            np.unique(group)
        )
    elif name == "TIME":
        # Fit through the early part of an earlier event. A gap on both sides of its midpoint separates calibration.
        a, b = map(sec, EVENTS[f - 3])
        mid = (a + b) // 2
        va, vb = map(sec, EVENTS[f - 2])
        ta, tb = map(sec, EVENTS[f - 1])
        fit = np.flatnonzero(t < mid - 3600)[::10]
        cal = np.flatnonzero(
            (t >= mid + 3600) & (t <= min(b + 3 * 86400, va - 5 * 86400 - 3600))
        )
        valid = np.flatnonzero((t >= va - 5 * 86400) & (t <= vb))
        test = np.flatnonzero((t >= ta - 5 * 86400) & (t <= tb))
        assert (
            t[fit].max()
            < t[cal].min()
            < t[cal].max()
            < t[valid].min()
            < t[valid].max()
            < t[test].min()
        )
    else:
        tv, test = list(
            StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y)
        )[f - 1]
        fit, rest = train_test_split(
            tv, test_size=0.25, stratify=y[tv], random_state=SEED + f
        )
        cal, valid = train_test_split(
            rest, test_size=0.5, stratify=y[rest], random_state=SEED + 100 + f
        )
        if t is not None:
            test = test[np.argsort(t[test])]
    sets = [fit, cal, valid, test]
    assert len(np.unique(np.concatenate(sets))) == sum(map(len, sets))
    assert all(len(np.unique(y[k])) == 2 for k in sets)
    return sets


def model(m, y):
    pw = (y == 0).sum() / y.sum()
    if m == "LR":
        return LogisticRegression(
            C=1, max_iter=3000, class_weight="balanced", random_state=SEED
        )
    if m == "RF":
        return RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=SEED,
        )
    if m == "XGB":
        return XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=1,
            reg_lambda=1.0,
            scale_pos_weight=pw,
            n_jobs=1,
            random_state=SEED,
            eval_metric="logloss",
            tree_method="hist",
        )
    if m == "LGBM":
        return LGBMClassifier(
            n_estimators=250,
            num_leaves=31,
            learning_rate=0.05,
            max_depth=-1,
            class_weight="balanced",
            n_jobs=1,
            random_state=SEED,
            verbosity=-1,
            force_col_wise=True,
        )
    if m == "CAT":
        return CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            verbose=False,
            random_seed=SEED,
            thread_count=1,
            allow_writing_files=False,
        )
    raise ValueError(m)


def mcc(tp, fp, P, N):
    d = np.sqrt((tp + fp) * (P + N - tp - fp) * float(P) * N)
    return (tp * N - fp * P) / np.where(d > 0, d, 1.0)


def threshold(y, p):
    o = np.argsort(p)
    cp = np.r_[0, np.cumsum(y[o])]
    ts = np.unique(
        np.r_[np.linspace(0.01, 0.99, 199), np.quantile(p, np.linspace(0, 1, 101))]
    )
    i = np.searchsorted(p[o], ts)
    tp = y.sum() - cp[i]
    fp = len(y) - i - tp
    sc = mcc(tp, fp, y.sum(), len(y) - y.sum())
    j = np.flatnonzero(sc >= sc.max() - 1e-12)[-1]
    return float(ts[j])


def metrics(y, p, thr, detail=False):
    pos = p >= thr
    P = float(y.sum())
    N = len(y) - P
    tp = float(y[pos].sum())
    fp = pos.sum() - tp
    bs = np.mean((y - p) ** 2)

    def dec(b):
        w = np.bincount(b)
        q = w > 0
        den = w[q]
        w = den / len(y)
        obs = np.bincount(b, weights=y)[q] / den
        avg = np.bincount(b, weights=p)[q] / den
        return (
            np.dot(w, abs(obs - avg)),
            np.dot(w, (obs - avg) ** 2),
            np.dot(w, (obs - P / len(y)) ** 2),
        )

    ece, rel, res = dec(np.minimum((p * 10).astype(int), 9))
    unc = P * N / len(y) ** 2
    adaptive = dec(
        np.searchsorted(
            np.unique(np.quantile(p, np.linspace(0, 1, 11)))[1:-1], p, side="right"
        )
    )[0]
    r = dict(
        mcc=float(mcc(tp, fp, P, N)),
        f1=2 * tp / max(1, P + tp + fp),
        precision=tp / max(1, tp + fp),
        recall=tp / P,
        fpr=fp / N,
        brier=bs,
        ece=ece,
        adaptive_ece=adaptive,
        rel=rel,
        res=res,
        unc=unc,
        residual=bs - (rel - res + unc),
        tp=int(tp),
        fp=int(fp),
        tn=int(N - fp),
        fn=int(P - tp),
    )
    if detail:
        r.update(auc=roc_auc_score(y, p), ap=average_precision_score(y, p))
    return r


def maps(raw, y):
    z = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))
    fun = {"raw": lambda p: p}
    params = {"raw": (1.0, 0.0), "iso": (None, None)}
    for key, C in [("platt", 1000.0), ("regular", 1.0)]:
        fit = LogisticRegression(C=C, max_iter=1000).fit(z(raw)[:, None], y)
        w, h = float(fit.coef_[0, 0]), float(fit.intercept_[0])
        fun[key] = lambda p, w=w, h=h: expit(w * z(p) + h)
        params[key] = (w, h)
    fun["iso"] = (
        IsotonicRegression(y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip")
        .fit(raw, y)
        .predict
    )
    return fun, params, "platt" if params["platt"][0] > 0 else "raw"


def schedule(cols, a, temporal, probes=False):
    if probes:
        for fam, s in [
            ("clean", 0),
            ("noise", 0.15),
            ("positive", 0.5),
            ("negative", 0.5),
            ("mcar", 0.15),
        ]:
            yield fam, s, "GLOBAL", 0
        return
    yield "clean", 0, "GLOBAL", 0
    for fam, levels, reps in [
        ("mcar", [0.1, 0.2, 0.3, 0.4], 5),
        ("noise", [0.1, 0.25, 0.5], 5),
        ("positive", [0.5, 1, 2], 1),
        ("negative", [0.5, 1, 2], 1),
        ("mixed", [0.5, 1, 2], 5),
        ("gain", [-0.25, -0.1, 0.1, 0.25], 1),
        ("bitflip", [0.05, 0.1, 0.2], 5),
        ("block", [600, 3600, 21600], 5),
        ("stuck", [600, 3600, 21600], 5),
        ("ramp", [0.5, 1, 2], 1),
    ]:
        if fam == "bitflip" and len(cols) == a:
            continue
        if fam in ["block", "stuck", "ramp"] and not temporal:
            continue
        for s in levels:
            for r in range(reps):
                yield fam, s, "GLOBAL", r
    for col in cols:
        yield "outage", 1, col, 0
    for col in cols[:a]:
        for s in [-2, -1, 1, 2]:
            yield "partial", s, col, 0
    if temporal:
        for col in cols[:a]:
            for s in [-1, 1]:
                yield "increment", s, col, 0
        for s in [-1, 1]:
            yield "paired", s, "Oil_temperature+DV_pressure", 0


def inject(x, cs, sd, med, q90, inc, cols, a, rng, t=None):
    fam, s, sensor, rep = cs
    u = x.copy()
    n = len(u)
    d = len(cols)
    if fam == "clean":
        return u
    if fam == "mcar":
        u[:, :d][rng.random((n, d)) < s] = np.nan
    elif fam == "noise":
        u[:, :a] += rng.normal(size=(n, a)) * sd[:a] * s
    elif fam in ["positive", "negative", "mixed"]:
        sign = 1 if fam == "positive" else -1
        if fam == "mixed":
            sign = rng.choice([-1, 1], a)
            if abs(sign.sum()) == a:
                sign[0] *= -1
        u[:, :a] += sign * s * sd[:a]
    elif fam == "gain":
        u[:, :a] += s * (x[:, :a] - med[:a])
    elif fam == "bitflip":
        bits = u[:, a:d]
        m = rng.random(bits.shape) < s
        bits[m] = 1 - bits[m]
    elif fam == "outage":
        u[:, cols.index(sensor)] = np.nan
    elif fam in ["partial", "paired", "increment"]:
        for col in sensor.split("+"):
            j = cols.index(col)
            u[:, j] += s * (inc[j] if fam == "increment" else sd[j])
    elif fam in ["block", "stuck"]:
        assert t is not None and np.all(np.diff(t) > 0)
        for j in range(d if fam == "block" else a):
            start = rng.choice(t[t <= t[-1] - s])
            idx = (t >= start) & (t < start + s)
            u[idx, j] = np.nan if fam == "block" else q90[j]
    elif fam == "ramp":
        u[:, :a] += s * sd[:a] * ((t - t[0]) / (t[-1] - t[0]))[:, None]
    else:
        raise ValueError(fam)
    return u


def run(name, f):
    print("start", name, f, flush=True)
    x, y, t, cols, a = load(name)
    fit, cal, va, te = roles(name, f, y, t)
    base = x[fit]
    time = name == "TIME"
    out = RESULT / f"{name}_{f}"
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for role, k in zip(
        ["fit", "calibration", "validation", "test"], [fit, cal, va, te]
    ):
        records.append(
            dict(
                role=role,
                n=len(k),
                pos=y[k].sum(),
                start=stamp(t[k].min()) if time else "",
                end=stamp(t[k].max()) if time else "",
                sha256=hashlib.sha256(k.astype("<i8").tobytes()).hexdigest(),
            )
        )
    pd.DataFrame(records).to_csv(out / "roles.csv", index=False)
    sd = base.std(axis=0)
    med = np.median(base, axis=0)
    q90 = np.quantile(base, 0.9, axis=0)
    inc = np.zeros(a)
    if time:
        ts = t[fit]
        pairs = (
            (np.diff(ts) <= 120)
            & (y[fit][1:] == 0)
            & (y[fit][:-1] == 0)
            & (np.diff(base[:, a:], axis=0) == 0).all(axis=1)
        )
        inc = np.quantile(abs(np.diff(base[:, :a], axis=0)[pairs]), 0.95, axis=0)
        assert np.all(inc > 0)
    pd.DataFrame(
        dict(
            channel=cols[:a],
            sigma=sd[:a],
            increment95=inc if time else np.nan,
            pairs=pairs.sum() if time else 0,
        )
    ).to_csv(out / "scale.csv", index=False)

    def perturb(X, cs, phase, ts=None):
        key = seed(name, f, phase, *cs)
        return inject(
            X, cs, sd, med, q90, inc, cols, a, np.random.default_rng(key), ts
        ), key

    # Fit copy generation is subsequent to assignment, with no reuse in any held-out role.
    aug = np.concatenate(
        [base]
        + [
            perturb(base, (family, s, "GLOBAL", 0), "augment")[0]
            for family, s in [("mcar", 0.1), ("noise", 0.15), ("mixed", 0.35)]
        ]
    )
    assert not np.intersect1d(np.tile(fit, 4), np.r_[cal, va, te]).size
    models = {}
    val = []
    plans = {}
    ablation = []
    diag = []
    coef = []

    def predict(artifact, X, native=False):
        m, mod, mu, scale = artifact
        z = X if native else np.where(np.isnan(X), med, X)
        if m == "LR":
            z = (z - mu) / scale
        if m == "CAT":
            return mod.predict_proba(z, thread_count=1)[:, 1]
        return mod.predict_proba(z)[:, 1]

    for mode, X, Y in [("plain", base, y[fit]), ("aug", aug, np.tile(y[fit], 4))]:
        z = np.where(np.isnan(X), med, X)
        mu = z.mean(axis=0)
        scale = z.std(axis=0)
        scale[scale == 0] = 1
        for m in MODELS:
            mod = model(m, Y)
            mod.fit((z - mu) / scale if m == "LR" else z, Y)
            key = mode + "_" + m
            art = (m, mod, mu, scale)
            models[key] = art
            if m == "LR":
                w = mod.coef_.ravel()[:a] * sd[:a] / scale[:a]
                coef.extend(
                    dict(
                        candidate=key,
                        channel=col,
                        scaled_coef=ww,
                        ratio=abs(w.sum()) / abs(w).sum(),
                    )
                    for col, ww in zip(cols[:a], w)
                )
            else:
                coef.extend(
                    dict(candidate=key, channel=col, importance=ww)
                    for col, ww in zip(cols, mod.feature_importances_)
                )
            fun, params, main = maps(predict(art, x[cal]), y[cal])
            pv = predict(art, x[va])
            thr = {}
            for method, fn in fun.items():
                p = fn(pv)
                th = threshold(y[va], p)
                thr[method] = th
                val.append(
                    dict(
                        candidate=key,
                        method=method,
                        primary=method == main,
                        slope=params[method][0],
                        intercept=params[method][1],
                        threshold=th,
                        **metrics(y[va], p, th, True),
                    )
                )
            plans[key] = (fun, main, thr)
    pd.DataFrame(val).to_csv(out / "validation.csv", index=False)
    pd.DataFrame(coef).to_csv(out / "diagnostics.csv", index=False)
    for cs in schedule(cols, a, time, True):
        u, key = perturb(x[va], cs, "probe")
        for cand, art in models.items():
            fun, main, thr = plans[cand]
            p = fun[main](predict(art, u))
            diag.append(
                dict(
                    candidate=cand,
                    family=cs[0],
                    seed=key,
                    **metrics(y[va], p, thr[main]),
                )
            )
    diag = pd.DataFrame(diag)
    diag.to_csv(out / "probes.csv", index=False)
    summary = diag.groupby("candidate").mcc.agg(["min", "mean"])
    picks = {}
    for mode in ["plain", "aug"]:
        pool = [k for k in models if k.startswith(mode)]
        clean = sorted(
            [r for r in val if r["candidate"] in pool and r["primary"]],
            key=lambda r: (-round(r["mcc"], 12), -round(r["ap"], 12), r["candidate"]),
        )[0]
        picks[mode + "_clean"] = clean["candidate"]
        picks[mode + "_minimax"] = (
            summary.loc[sorted(pool)]
            .round(12)
            .sort_values(["min", "mean"], ascending=False, kind="stable")
            .index[0]
        )
    (out / "picks.json").write_text(json.dumps(picks, indent=2))
    print("locked", name, f, picks, flush=True)
    rows = []
    native = []
    for cs in schedule(cols, a, time):
        fam, s, channel, r = cs
        u, key = perturb(x[te], cs, "test", t[te] if time else None)
        for cand, art in models.items():
            fun, main, thr = plans[cand]
            pr = predict(art, u)
            desc = dict(
                candidate=cand, family=fam, level=s, channel=channel, rep=r, seed=key
            )
            mainp = fun[main](pr)
            rows.append(
                dict(
                    **desc,
                    method=main,
                    **metrics(y[te], mainp, thr[main], fam == "clean"),
                )
            )
            if fam in ["clean", "positive", "negative", "noise", "mixed"]:
                for method, fn in fun.items():
                    ablation.append(
                        dict(
                            **desc,
                            method=method,
                            **metrics(y[te], fn(pr), thr[method], fam == "clean"),
                        )
                    )
            if cand in ["plain_XGB", "plain_LGBM", "plain_CAT"] and fam in [
                "outage",
                "block",
                "mcar",
                "clean",
            ]:
                native.append(
                    dict(
                        **desc,
                        method=main,
                        **metrics(y[te], fun[main](predict(art, u, True)), thr[main]),
                    )
                )
    for fn, arr in [("metrics", rows), ("native", native), ("calibration", ablation)]:
        pd.DataFrame(arr).to_csv(out / (fn + ".csv"), index=False)
    # Complete untouched next interval at observed prevalence, including all records after validation + 1 hour.
    if time:
        ids = np.flatnonzero(
            (t > t[va].max() + 3600)
            & (t <= (sec(EVENTS[f - 1][1]) if f == 3 else t[-1]))
        )
        follow = []
        for cand, art in models.items():
            fun, main, thr = plans[cand]
            pp = fun[main](predict(art, x[ids]))
            follow.append(
                dict(
                    candidate=cand,
                    start=stamp(t[ids[0]]),
                    end=stamp(t[ids[-1]]),
                    n=len(ids),
                    pos=y[ids].sum(),
                    **metrics(y[ids], pp, thr[main], True),
                )
            )
        pd.DataFrame(follow).to_csv(out / "continuous.csv", index=False)
    print("finished", name, f, len(rows), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
