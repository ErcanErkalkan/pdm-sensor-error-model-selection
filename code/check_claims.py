"""Check reported values against experiment ledgers, including table joins and stress coverage."""

from prepare import ROOT
import pandas as pd, numpy as np, json, re

R = ROOT / "results"
d = pd.read_csv(R / "decisions.csv")
t = d.query("dataset=='TIME' and policy=='plain_clean'")
c = pd.read_csv(R / "model_conditions.csv")
j = ["dataset", "fold", "family", "level", "channel"]
b = c.groupby(j, as_index=False).mcc.max().rename(columns={"mcc": "recalculated_best"})
a = d.merge(b, on=j, validate="many_to_one").merge(
    c[j + ["candidate", "mcc"]].rename(
        columns={"candidate": "selected", "mcc": "recalculated_selected"}
    ),
    on=j + ["selected"],
    validate="many_to_one",
)
assert len(a) == len(d) == 4788 and len(b) == 1197
assert np.allclose(a.recalculated_best, a.best_mcc) and np.allclose(
    a.recalculated_selected, a.mcc
)
assert np.allclose(
    a.psr, a.recalculated_best - a.recalculated_selected
) and np.allclose(a.excess, a.psr - a.clean_psr)
for f, sc, pc, am in [(3, 0.984429, 55, 73), (4, 0.251974, 31, 1)]:
    u = t[t.fold == f]
    assert len(u) == 91 and u.family.nunique() == 15
    assert abs(u[u.family == "clean"].mcc.item() - sc) < 1e-6
    assert u[u.family != "clean"].within02.sum() == pc
    assert (
        d.query(
            "dataset=='TIME' and fold==@f and policy=='aug_minimax' and family!='clean'"
        ).within02.sum()
        == am
    )
q = t.query("fold==3 and family=='increment' and channel=='H1' and level==-1").iloc[0]
assert abs(q.psr - 0.988573) < 1e-6 and q.mcc == 0
w = t.query("fold==3 and family=='outage' and channel=='DV_pressure'").iloc[0]
assert w.best_mcc == w.mcc == w.recall == w.fpr == 0
z = pd.read_csv(R / "rank.csv").query("dataset=='TIME' and family=='noise'")
assert (
    len(z) == 6
    and (z.tau > 0).all()
    and np.allclose(z.groupby("fold").tau.median(), [0.4, 0.6])
)
m = pd.read_csv(R / "threshold_sensitivity.csv").query(
    "fold==4 and candidate=='plain_CAT' and method in ['raw','platt']"
)
assert np.allclose(m.query("threshold_rule=='observed'").mcc, 0.158195, atol=1e-6)
assert np.allclose(
    m.query("threshold_rule=='grid'").sort_values("method").mcc,
    [0.251974, 0.670144],
    atol=1e-6,
)
r = pd.read_csv(R / "exposure.csv").query("duration_seconds==21600 and family=='block'")
assert list(r.assign(hit=r.positive > 0).groupby("fold").hit.sum()) == [19, 4]
n = pd.read_csv(R / "proximity.csv").query(
    "dataset=='BAL' and group=='positive' and seconds==15"
)
assert (n.near.sum(), n.n.sum()) == (24788, 29607)
fu = pd.read_csv(R / "followup.csv").query("fold==4 and policy=='plain_clean'").iloc[0]
assert (fu.n, fu.tp, fu.fp) == (608823, 189, 2227)
paper = ROOT / "paper"
keys = re.findall(r"@\w+\{([^,]+),", (paper / "references.bib").read_text())
refs = {
    k
    for path in paper.glob("*.tex")
    for s in re.findall(r"\\cite\{([^}]+)\}", path.read_text())
    for k in s.split(",")
}
assert len(keys) == len(refs) == 39 and set(keys) == refs
checks = dict(
    status="PASS",
    compared_decisions=len(a),
    condition_keys=len(b),
    cited_references=len(refs),
    primary_noise_correlations=len(z),
    physical_channel_rows=len(pd.read_csv(R / "channel_audit.csv")),
)
print(checks)
(ROOT / "checks" / "claims.json").write_text(json.dumps(checks, indent=2))
