"""Recompute the configuration summaries and all paired statistical comparisons
from results/FINAL_RESULTS.csv (624 runs = 39 configurations x 16 splits).

Usage (from the repository root):
    python analysis/compute_statistics.py            # writes tables/
    python analysis/compute_statistics.py --check    # also compares with the shipped tables

Outputs (tables/):
    T_all_configs_W4.csv     every model x balancing strategy at W = 4 (manuscript Table 4)
    T_window_length.csv      CNN and CNN-BiLSTM by window length (Table 2)
    T_labelling.csv          per-flow targets vs window-majority labels (Table 3)
    T_paired_statistics.csv  all 62 pre-specified paired comparisons (Table 5, Supplementary Table S1)

Confidence intervals use the corrected resampled t statistic of Nadeau and Bengio
with variance factor (1/n + 1/3), n = 16 splits, test/train ratio 1/3 for 4 folds.
Holm correction is applied within each of the five comparison families.
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "tables")
CLS = ["Benign", "DDoS", "DoS", "Reconnaissance", "Theft"]
RATIO = 1 / 3  # test-to-training ratio with four folds


def load():
    R = pd.read_csv(os.path.join(RES, "FINAL_RESULTS.csv"))
    g = R.groupby(["family", "model", "W", "balancing", "labelling"]).size()
    assert len(R) == 624 and len(g) == 39 and (g == 16).all(), "results file incomplete"
    assert not R.duplicated(["model", "W", "balancing", "labelling", "seed", "fold"]).any()
    R["pc"] = R.per_class_f1.apply(lambda s: np.array(json.loads(s)))
    return R


def holm(ps):
    ps = np.asarray(ps, float); k = len(ps); order = np.argsort(ps)
    out = np.empty(k); running = 0.0
    for r, i in enumerate(order):
        running = max(running, (k - r) * ps[i]); out[i] = min(1.0, running)
    return out


def pair(sub, key, a, b):
    A = sub[sub[key] == a].set_index(["seed", "fold"]).macro_f1
    B = sub[sub[key] == b].set_index(["seed", "fold"]).macro_f1
    j = pd.concat([A, B], axis=1, join="inner", keys=["a", "b"]).dropna()
    d = (j.a - j.b).values; n = len(d); s2 = d.var(ddof=1)
    se = np.sqrt((1 / n + RATIO) * s2); h = tdist.ppf(0.975, n - 1) * se
    return dict(a=a, b=b, n=n, delta=d.mean(), nb_lo=d.mean() - h, nb_hi=d.mean() + h,
                cohen_dz=d.mean() / d.std(ddof=1), a_wins=int((d > 0).sum()),
                p_wilcoxon=wilcoxon(d).pvalue, p_nb=2 * tdist.sf(abs(d.mean() / se), n - 1))


def family(rows, name):
    F = pd.DataFrame(rows)
    F["p_wilcoxon_holm"] = holm(F.p_wilcoxon); F["p_nb_holm"] = holm(F.p_nb)
    F.insert(0, "family", name)
    return F


def summarise(df, keys):
    out = []
    for k, g in df.groupby(keys):
        x = g.macro_f1.values; n = len(x); s = x.std(ddof=1)
        h = tdist.ppf(0.975, n - 1) * s * np.sqrt(1 / n + RATIO)
        out.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), n_runs=n, macro_f1=x.mean(), sd=s,
                        ci95_lo=x.mean() - h, ci95_hi=x.mean() + h,
                        **{f"F1_{c}": v for c, v in zip(CLS, np.vstack(g.pc).mean(0))}))
    return pd.DataFrame(out)


def main(check=False):
    os.makedirs(OUT, exist_ok=True)
    R = load()
    w4 = R[(R.W == 4) & (R.labelling == "per_flow")]

    rows = []
    for (fam, m, b), g in w4.groupby(["family", "model", "balancing"]):
        x = g.macro_f1.values; n = len(x); s = x.std(ddof=1)
        h = tdist.ppf(0.975, n - 1) * s * np.sqrt(1 / n + RATIO)
        rows.append(dict(family=fam, model=m, balancing=b, n_runs=n, macro_f1=x.mean(), sd=s,
                         ci95_lo=x.mean() - h, ci95_hi=x.mean() + h, accuracy=g.accuracy.mean(),
                         mcc=g.mcc.mean(), **{f"F1_{c}": v for c, v in zip(CLS, np.vstack(g.pc).mean(0))},
                         train_s=g.seconds.mean()))
    tables = {"T_all_configs_W4": pd.DataFrame(rows).sort_values("macro_f1", ascending=False)}
    tables["T_window_length"] = summarise(
        R[(R.labelling == "per_flow") & R.model.isin(["CNN", "CNN-BiLSTM"])], ["model", "balancing", "W"])
    tables["T_labelling"] = summarise(
        R[(R.W == 4) & (R.balancing == "class_weight") & R.model.isin(["CNN", "CNN-BiLSTM"])], ["model", "labelling"])

    w4c = w4.assign(cfg=w4.model + "|" + w4.balancing)
    A = []  # family A: architecture under matched balancing
    for arm in ["none", "class_weight", "focal"]:
        s = w4c[w4c.balancing == arm]
        for a, b in [("CNN-BiLSTM", "CNN"), ("CNN-BiLSTM", "CNN-LSTM"), ("CNN-BiLSTM", "BiLSTM"),
                     ("BiLSTM", "LSTM"), ("CNN", "LSTM"), ("CNN-LSTM", "CNN")]:
            r = pair(s, "model", a, b); r["arm"] = arm; A.append(r)
    SA = family(A, "A_architecture")
    SB = family([pair(w4c, "cfg", a, b) for a, b in [  # family B: deep vs single-flow learners
        ("CNN-BiLSTM|none", "XGBoost|class_weight"), ("BiLSTM|none", "XGBoost|class_weight"),
        ("CNN-LSTM|none", "XGBoost|class_weight"), ("CNN|none", "XGBoost|class_weight"),
        ("CNN-BiLSTM|none", "Ensemble|none"), ("CNN-BiLSTM|none", "XGBoost|none"),
        ("CNN-BiLSTM|none", "LogisticRegression|borderline")]], "B_deep_vs_classical")
    C = []  # family C: each balancing strategy vs none
    for m in ["CNN", "LSTM", "BiLSTM", "CNN-LSTM", "CNN-BiLSTM"]:
        for a in ["class_weight", "focal"]:
            r = pair(w4c[w4c.model == m], "balancing", a, "none"); r["model"] = m; C.append(r)
    for m in ["XGBoost", "LogisticRegression", "Ensemble"]:
        for a in ["class_weight", "smote", "borderline"]:
            r = pair(w4c[w4c.model == m], "balancing", a, "none"); r["model"] = m; C.append(r)
    SC = family(C, "C_balancing_vs_none")
    D = []  # family D: window length
    pf = R[R.labelling == "per_flow"]
    for arm in ["class_weight", "none"]:
        for m in ["CNN", "CNN-BiLSTM"]:
            s = pf[(pf.model == m) & (pf.balancing == arm)]; Ws = sorted(s.W.unique())
            for W in [w for w in Ws if w != 1]:
                r = pair(s, "W", W, 1); r.update(model=m, arm=arm); D.append(r)
            for W in [w for w in Ws if w not in (1, 4)]:
                r = pair(s, "W", 4, W); r.update(model=m, arm=arm); D.append(r)
    SD = family(D, "D_window_length")
    lb = R[(R.W == 4) & (R.balancing == "class_weight")]  # family E: labelling
    SE = family([dict(pair(lb[lb.model == m], "labelling", "per_flow", "majority"), model=m)
                 for m in ["CNN", "CNN-BiLSTM"]], "E_labelling")
    tables["T_paired_statistics"] = pd.concat([SA, SB, SC, SD, SE], ignore_index=True)

    ok = True
    for name, df in tables.items():
        path = os.path.join(OUT, name + ".csv")
        if check and os.path.exists(path):
            old = pd.read_csv(path); new = df.reset_index(drop=True)
            num = old.select_dtypes("number").columns
            same = old.shape == new.shape and np.allclose(old[num].values, new[num].values, rtol=1e-9, atol=1e-12, equal_nan=True)
            print(f"{name}: {'matches shipped table' if same else 'DIFFERS from shipped table'}"); ok &= same
        df.to_csv(path, index=False)
    print(f"wrote {len(tables)} tables to {OUT}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(check="--check" in sys.argv) else 1)
