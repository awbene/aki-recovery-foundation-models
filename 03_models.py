"""
Step 3: train on the development years, test on the later years (temporal validation), MIMIC-IV / reprodICU.

Outcome: kidney recovery by day 7 after AKI onset (y = 1). Models
  M1 LR reference          KDIGO stage at L, log creatinine at L, creatinine slope, baseline eGFR, age
  M2 LR + urine            M1 + mean urine 24-48 h, hours <0.5 ml/kg/h 24-48 h, urine slope last 24 h
  M3 LR + t0               M1 + t0-alpha forecast features (P[creatinine <1.5x baseline], P[urine >0.5], log ratio)
  M4 LR + urine + t0       M2 + t0 features
  M5 XGBoost               all tabular features (reference, all urine features, landmark labs); tuned by 5-fold CV
  M6 TabPFN                same features, TabPFN v2.5 default (in-context learning, no tuning)
  M7 TabPFN + t0           M6 + t0 features
  M8 t0 zero-shot          P[creatinine <1.5x baseline] x P[urine >0.5]; no fitted parameter
                           (creatinine-only endpoint: P[creatinine <1.5x baseline])
  M9 Mitra                 same features as M5, Mitra classifier 1.1 (AutoGluon; in-context learning, no fine-tuning)
  M10 Mitra + t0           M9 + t0 features
Endpoint (env OUTCOME): "cr7" (creatinine-based recovery at a fixed day 7, ICU + ward creatinine, in-hospital death),
"recovery" (composite assessed at day 7 or ICU discharge: creatinine <1.5x baseline and no KDIGO urine stage in the last
24 h, alive, no KRT), "cr" (ICU creatinine only, legacy), and sensitivity variants "cr7_imp", "recovery_imp" (missing
creatinine counted as recovered), "recovery_ibw" (urine per ideal body weight), "recovery_cov80" (>=80% hourly urine
coverage in the 24 h before assessment). Patients with a missing outcome are dropped per endpoint.
Internal validation (development set): 10 x repeated 5-fold CV (primary internal estimate for all models) and, for the
logistic models only, Harrell bootstrap optimism correction (B = N_BOOT, whole model building incl. imputation and
scaling). Harrell's correction is not valid for in-context learners and is not computed for them.
Temporal test: AUROC (2,000 bootstrap CIs), paired dAUROC vs M1, AUPRC, Brier, calibration intercept and slope,
decision curves. Only aggregate results are written.
"""
import json
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
LM = int(os.environ.get("LANDMARK_H", 48))
OUTCOME = os.environ.get("OUTCOME", "recovery")
SUFFIX = ("" if LM == 48 else f"_L{LM}") + os.environ.get("DATA_TAG", "")   # e.g. "_all" (all ICU AKI)
DSUFFIX = SUFFIX                                   # data files depend on the landmark only
if OUTCOME != "recovery":
    SUFFIX += f"_{OUTCOME}"
N_BOOT = int(os.environ.get("N_BOOT", 500))
N_CI = 2000
N_CV_REP = int(os.environ.get("N_CV_REP", 10))   # repeated 5-fold CV (internal validation for all models)
RNG = np.random.default_rng(2026)
OUT = HERE / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

EXT = os.environ.get("EXTERNAL_TAG", "")          # e.g. "_eicu": train on all MIMIC-IV patients, test on that dataset
SUFFIX += EXT


def load(tag=""):
    return pd.read_parquet(HERE / "data" / f"cohort{DSUFFIX}{tag}.parquet").merge(
        pd.read_parquet(HERE / "data" / f"t0_features{DSUFFIX}{tag}.parquet"), on="sid")


c = load()
if EXT:
    c = pd.concat([c.assign(split="development"), load(EXT).assign(split="test")], ignore_index=True)
YCOL = {"recovery": "y", "cr7": "y_cr7", "cr7_imp": "y_cr7_imp", "recovery_imp": "y_imp", "recovery_ibw": "y_ibw",
        "recovery_cov80": "y"}
if OUTCOME == "cr":
    c = c[c.y.notna()].copy()
    c["y"] = np.where(c.outcome_detail.isin(["death", "rrt"]), 0, c.cr_recovered.fillna(0)).astype(int)
else:
    c["y"] = c[YCOL[OUTCOME]]
    if OUTCOME == "recovery_cov80":
        c = c[(c.uo_cov_last24 >= 0.8) | c.outcome_detail.isin(["death", "rrt"])]
c = c[c.y.notna()].copy()
c["y"] = c.y.astype(int)
if OUTCOME.startswith("cr"):
    c["t0_zero_shot"] = c.t0_p_cr_lt15                 # creatinine endpoints: P(creatinine <1.5x baseline) only
for v in ["cr_L", "bun_L", "lac_L", "diuretic_total_mg", "t0_cr_end_ratio", "diuretic_response_ml_per_mg"]:
    c[f"log_{v}"] = np.log1p(c[v].clip(lower=0))
c["female"] = c.female.astype(int)
c["aki_uo_only"] = (c.aki_type == "urine").astype(int)
c["aki_cr_only"] = (c.aki_type == "creatinine").astype(int)
nb = LM // 6

REF = ["stage_L", "log_cr_L", "cr_slope_per_day", "baseline_egfr", "age"]
UR3 = [f"uo_mean_{LM - 24}_{LM}", f"h_lt05_{LM - 24}_{LM}", "uo_slope_last24"]   # last 24 h before L
T0F = ["t0_p_cr_lt15", "t0_p_uo_gt05", "log_t0_cr_end_ratio"]
URALL = ([f"uo_blk{b + 1}" for b in range(nb)]
         + [x for x in c.columns if x.split("_")[0] in ("h", "longest") or x.startswith("uo_mean")]
         + ["uo_slope_last24", "log_diuretic_total_mg", "diuretic_response_ml_per_mg", "cum_balance_ml",
            "uo_under_vaso", "vasopressor_hours", "inotrope_hours", "map_mean"])
LABS = ["bun_L", "k_L", "hco3_L", "lac_L", "hb_L", "cr_L_ratio", "cr_peak_ratio", "female", "aki_uo_only",
        "aki_cr_only"]
TAB = list(dict.fromkeys(REF + URALL + LABS))
MODELS = {"M1": ("LR reference", REF), "M2": ("LR + urine", REF + UR3), "M3": ("LR + t0-alpha", REF + T0F),
          "M4": ("LR + urine + t0-alpha", REF + UR3 + T0F), "M5": ("XGBoost", TAB), "M6": ("TabPFN", TAB),
          "M7": ("TabPFN + t0-alpha", TAB + T0F), "M8": ("t0-alpha zero-shot", ["t0_zero_shot"]),
          "M9": ("Mitra", TAB), "M10": ("Mitra + t0-alpha", TAB + T0F)}

dev, test = c[c.split == "development"].reset_index(drop=True), c[c.split == "test"].reset_index(drop=True)
y_dev, y_test = dev.y.to_numpy(), test.y.to_numpy()


def lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1e4, max_iter=5000))


XGB_GRID = [dict(max_depth=d, learning_rate=lr_, n_estimators=n, min_child_weight=m)
            for d in (2, 3, 4) for lr_ in (0.03, 0.1) for n in (100, 300) for m in (1, 5)]


def xgb(p):
    return XGBClassifier(**p, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=1, n_jobs=8)


def tune_xgb(X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=1)
    best, bp = -1, None
    for p in XGB_GRID:
        a = np.mean([roc_auc_score(y[te], xgb(p).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
                     for tr, te in cv.split(X, y)])
        if a > best:
            best, bp = a, p
    return bp, best


_tab = None


def tabpfn():
    global _tab
    if _tab is None:
        from tabpfn import TabPFNClassifier
        _tab = TabPFNClassifier
    return _tab(device="cuda", random_state=1)


def mitra():
    from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier
    return MitraClassifier(device="cuda", fine_tune=False, hf_model="autogluon/mitra-classifier-1.1", seed=1)


def fit_predict(key, Xtr, ytr, Xte, xgb_params):
    if key == "M8":
        return Xte[:, 0]
    if key in ("M1", "M2", "M3", "M4"):
        m = lr()
    elif key == "M5":
        m = xgb(xgb_params)
    elif key in ("M9", "M10"):
        m = mitra()
    else:
        m = tabpfn()
    m.fit(Xtr, ytr)
    if key in ("M1", "M2", "M3", "M4", "M5"):
        return m.predict_proba(Xte)[:, 1]
    # in-context learners score each test row against the training rows independently, so chunked prediction gives
    # the same result with less GPU memory (needed for >7,000 training rows on an 8 GB GPU)
    return np.concatenate([m.predict_proba(Xte[i:i + 500])[:, 1] for i in range(0, len(Xte), 500)])


def cal(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return citl, slope


def net_benefit(y, p, thr):
    n = len(y)
    return np.array([((p >= t) & (y == 1)).sum() / n - ((p >= t) & (y == 0)).sum() / n * t / (1 - t) for t in thr])


Xd = {k: dev[v].to_numpy(float) for k, (_, v) in MODELS.items()}
Xt = {k: test[v].to_numpy(float) for k, (_, v) in MODELS.items()}
xgb_params, xgb_cv = tune_xgb(Xd["M5"], y_dev)
print("XGBoost CV-selected:", xgb_params, f"CV AUROC {xgb_cv:.3f}", flush=True)

# ---- development: apparent and optimism-corrected AUROC ---------------------------------------------------------
rows = []
boot_idx = [RNG.integers(0, len(dev), len(dev)) for _ in range(N_BOOT)]
for k, (name, _) in MODELS.items():
    app = roc_auc_score(y_dev, fit_predict(k, Xd[k], y_dev, Xd[k], xgb_params))
    opt = []
    if k in ("M1", "M2", "M3", "M4"):                  # Harrell correction for the logistic models only
        for b in boot_idx:
            if len(np.unique(y_dev[b])) < 2:
                continue
            pb = fit_predict(k, Xd[k][b], y_dev[b], np.vstack([Xd[k][b], Xd[k]]), xgb_params)
            opt.append(roc_auc_score(y_dev[b], pb[:len(b)]) - roc_auc_score(y_dev, pb[len(b):]))
    cvs = []
    for rep in range(N_CV_REP):
        pcv = np.empty(len(dev))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(Xd[k], y_dev):
            pcv[te] = fit_predict(k, Xd[k][tr], y_dev[tr], Xd[k][te], xgb_params)
        cvs.append(roc_auc_score(y_dev, pcv))
    rows.append(dict(model=k, name=name, n_params=len(MODELS[k][1]), dev_apparent=app,
                     dev_optimism=np.mean(opt) if opt else np.nan, dev_corrected=app - np.mean(opt) if opt else np.nan,
                     dev_cv=np.mean(cvs), dev_cv_sd=np.std(cvs)))
    print(f"{k} {name}: dev apparent {app:.3f}, Harrell-corrected {rows[-1]['dev_corrected']:.3f}, "
          f"repeated CV {np.mean(cvs):.3f}", flush=True)

# ---- temporal test ------------------------------------------------------------------------------------------------
P = {k: fit_predict(k, Xd[k], y_dev, Xt[k], xgb_params) for k in MODELS}
ci_idx = [RNG.integers(0, len(test), len(test)) for _ in range(N_CI)]
ci_idx = [b for b in ci_idx if 0 < y_test[b].sum() < len(b)]
ref_boot = np.array([roc_auc_score(y_test[b], P["M1"][b]) for b in ci_idx])
for r in rows:
    k, p = r["model"], P[r["model"]]
    a = roc_auc_score(y_test, p)
    ab = np.array([roc_auc_score(y_test[b], p[b]) for b in ci_idx])
    d = ab - ref_boot
    r.update(test_auroc=a, test_auroc_lo=np.percentile(ab, 2.5), test_auroc_hi=np.percentile(ab, 97.5),
             d_auroc_vs_ref=a - roc_auc_score(y_test, P["M1"]), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5),
             d_p=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if k != "M1" else np.nan,
             test_auprc=average_precision_score(y_test, p))
    if k != "M8":
        citl, slope = cal(y_test, p)
        br = brier_score_loss(y_test, p)
        prev_t = y_test.mean()
        r.update(test_brier=br, scaled_brier=1 - br / (prev_t * (1 - prev_t)), cal_intercept=citl, cal_slope=slope)
res = pd.DataFrame(rows)
res.to_csv(OUT / f"performance{SUFFIX}.csv", index=False)
pd.set_option("display.width", 220)
print(res[["model", "name", "dev_corrected", "dev_cv", "test_auroc", "test_auroc_lo", "test_auroc_hi", "d_auroc_vs_ref", "d_lo",
           "d_hi", "d_p", "test_auprc", "test_brier", "cal_intercept", "cal_slope"]].round(3).to_string(index=False))

# planned paired comparisons (test set, bootstrap)
CMP = [("M2", "M1", "urine features vs reference"), ("M3", "M1", "t0-alpha features vs reference"),
       ("M4", "M2", "t0-alpha beyond tabular urine features"), ("M8", "M6", "t0-alpha zero-shot vs TabPFN"),
       ("M8", "M1", "t0-alpha zero-shot vs reference LR"), ("M7", "M6", "TabPFN + t0-alpha vs TabPFN"),
       ("M6", "M5", "TabPFN vs XGBoost"), ("M9", "M6", "Mitra vs TabPFN"),
       ("M10", "M9", "Mitra + t0-alpha vs Mitra")]
cmp = []
for a_, b_, lab in CMP:
    d = np.array([roc_auc_score(y_test[i], P[a_][i]) - roc_auc_score(y_test[i], P[b_][i]) for i in ci_idx])
    cmp.append(dict(comparison=lab, a=a_, b=b_, d_auroc=roc_auc_score(y_test, P[a_]) - roc_auc_score(y_test, P[b_]),
                    lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                    p=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
cmp = pd.DataFrame(cmp)
cmp.to_csv(OUT / f"comparisons{SUFFIX}.csv", index=False)
print(cmp.round(3).to_string(index=False))

# subgroups (test): AKI type
sub = []
for g in ["both", "urine", "creatinine"]:
    m = (test.aki_type == g).to_numpy()
    if m.sum() > 20 and 0 < y_test[m].sum() < m.sum():
        sub.append({"aki_type": g, "n": int(m.sum()), "recovered": int(y_test[m].sum()),
                    **{k: roc_auc_score(y_test[m], P[k][m]) for k in MODELS}})
pd.DataFrame(sub).to_csv(OUT / f"subgroups_aki_type{SUFFIX}.csv", index=False)

# subgroups (test): sex, ethnicity, type of baseline creatinine (TRIPOD+AI fairness / robustness)
ETH = {"White": "White", "Black or African American": "Black", "Hispanic or Latino": "Hispanic or Latino",
       "Asian": "Asian"}
grp = {"sex": np.where(test.female == 1, "female", "male"),
       "ethnicity": test.get("ethnicity", pd.Series(["Unknown"] * len(test))).map(ETH).fillna("Other or unknown")
       .to_numpy(),
       "baseline": np.where(test.baseline_pre_admission, "pre-admission", "in-hospital minimum")}
sg = []
for var, lab in grp.items():
    for g in pd.unique(lab):
        m = lab == g
        if m.sum() >= 30 and 5 <= y_test[m].sum() <= m.sum() - 5:
            sg.append({"variable": var, "group": g, "n": int(m.sum()), "recovered": int(y_test[m].sum()),
                       **{k: roc_auc_score(y_test[m], P[k][m]) for k in ("M1", "M2", "M3", "M6", "M8", "M9")}})
pd.DataFrame(sg).to_csv(OUT / f"subgroups_fairness{SUFFIX}.csv", index=False)

# logistic regression equations (refitted on the development set; original scale, after median imputation)
coef = []
for k in ("M1", "M2", "M3", "M4"):
    m = lr().fit(Xd[k], y_dev)
    imp, sc, lrm = m.named_steps["simpleimputer"], m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    b = lrm.coef_[0] / sc.scale_
    coef.append({"model": k, "term": "intercept", "coefficient": lrm.intercept_[0] - (lrm.coef_[0] * sc.mean_ / sc.scale_).sum(),
                 "median_for_imputation": np.nan})
    coef += [{"model": k, "term": v, "coefficient": bi, "median_for_imputation": md}
             for v, bi, md in zip(MODELS[k][1], b, imp.statistics_)]
pd.DataFrame(coef).to_csv(OUT / f"lr_coefficients{SUFFIX}.csv", index=False)

# missing data per predictor (development and test, before imputation)
miss = pd.DataFrame({"predictor": TAB + T0F,
                     "missing_dev_pct": [100 * dev[v].isna().mean() for v in TAB + T0F],
                     "missing_test_pct": [100 * test[v].isna().mean() for v in TAB + T0F]})
miss.to_csv(OUT / f"missing_predictors{SUFFIX}.csv", index=False)

# hospital-level external validation: random-effects summary of hospital AUROCs (DerSimonian-Laird, logit scale)
if EXT and "care_site" in test:
    def auc_se(a, n1, n0):                                # Hanley & McNeil
        q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
        return np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
    hm = []
    for k in ("M1", "M3", "M6", "M8", "M9"):
        est = []
        for h, idx in test.groupby("care_site").groups.items():
            ii = np.asarray(list(idx))
            yy = y_test[ii]
            n1, n0 = int(yy.sum()), int(len(yy) - yy.sum())
            if n1 >= 5 and n0 >= 5:
                a = np.clip(roc_auc_score(yy, P[k][ii]), 0.01, 0.99)
                se = auc_se(a, n1, n0)
                est.append((np.log(a / (1 - a)), se / (a * (1 - a)), len(yy)))
        if len(est) < 3:
            continue
        th, se, nn = map(np.array, zip(*est))
        w = 1 / se ** 2
        mu_f = (w * th).sum() / w.sum()
        qq = (w * (th - mu_f) ** 2).sum()
        tau2 = max(0.0, (qq - (len(th) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        ws = 1 / (se ** 2 + tau2)
        mu = (ws * th).sum() / ws.sum()
        se_mu = np.sqrt(1 / ws.sum())
        from scipy.stats import t as tdist
        tq = tdist.ppf(0.975, len(th) - 2)
        ex = lambda z: 1 / (1 + np.exp(-z))
        hm.append({"model": k, "n_hospitals": len(th), "n_patients": int(nn.sum()), "pooled_auroc": ex(mu),
                   "ci_lo": ex(mu - 1.96 * se_mu), "ci_hi": ex(mu + 1.96 * se_mu),
                   "pi_lo": ex(mu - tq * np.sqrt(tau2 + se_mu ** 2)), "pi_hi": ex(mu + tq * np.sqrt(tau2 + se_mu ** 2)),
                   "tau2": tau2, "i2": max(0.0, (qq - (len(th) - 1)) / qq) if qq > 0 else 0.0,
                   "hospital_auroc_min": ex(th.min()), "hospital_auroc_max": ex(th.max())})
    pd.DataFrame(hm).to_csv(OUT / f"hospital_meta{SUFFIX}.csv", index=False)
    print(pd.DataFrame(hm).round(3).to_string(index=False))

summ = {"landmark_h": LM, "outcome": OUTCOME, "n_dev": len(dev), "n_test": len(test), "recovered_dev": int(y_dev.sum()),
        "recovered_test": int(y_test.sum()), "xgb_params": xgb_params, "xgb_cv_auroc": xgb_cv, "n_boot": N_BOOT,
        "n_ci": len(ci_idx)}
json.dump(summ, open(OUT / f"summary{SUFFIX}.json", "w"), indent=1)
np.savez(OUT / f"test_predictions{SUFFIX}.npz", y=y_test, **P)     # aggregate use only, stays local

# ---- figures (test set) -------------------------------------------------------------------------------------------
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#7F7F7F", "#882255"]
COL = dict(zip(MODELS, OI))
plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
for k, (name, _) in MODELS.items():
    fpr, tpr, _ = roc_curve(y_test, P[k])
    ax[0].plot(fpr, tpr, color=COL[k], lw=2 if k in ("M1", "M3", "M8") else 1.3,
               label=f"{name} ({res.set_index('model').test_auroc[k]:.2f})")
ax[0].plot([0, 1], [0, 1], ls=":", c="grey")
ax[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="a  ROC curves (test set)")
ax[0].legend(fontsize=9, loc="lower right")
for k in [m for m in MODELS if m != "M8"]:
    q = pd.qcut(P[k], 10, duplicates="drop")
    g = pd.DataFrame({"p": P[k], "y": y_test, "q": q}).groupby("q", observed=True).mean()
    ax[1].plot(g.p, g.y, "o-", color=COL[k], ms=4, lw=1.2, label=MODELS[k][0])
ax[1].plot([0, 1], [0, 1], ls=":", c="grey")
ax[1].set(xlabel="Predicted probability of recovery", ylabel="Observed proportion recovered",
          title="b  Calibration (deciles, test set)", xlim=(0, 1), ylim=(0, 1))
thr = np.linspace(0.05, 0.6, 56)
prev = y_test.mean()
for k in [m for m in MODELS if m != "M8"]:
    ax[2].plot(thr, net_benefit(y_test, P[k], thr), color=COL[k], lw=1.3, label=MODELS[k][0])
ax[2].plot(thr, prev - (1 - prev) * thr / (1 - thr), c="grey", ls="--", label="Treat all as recovering")
ax[2].axhline(0, c="grey", ls=":", label="Treat none")
ax[2].set(xlabel="Threshold probability", ylabel="Net benefit", title="c  Decision curves (test set)",
          ylim=(-0.05, prev + 0.03))
ax[2].legend(fontsize=8)
sns.despine()
plt.tight_layout()
plt.savefig(FIG / f"figure_test_performance{SUFFIX}.png", dpi=300, bbox_inches="tight")
print(json.dumps(summ))
