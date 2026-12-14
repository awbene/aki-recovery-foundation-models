"""
Step 5: descriptive statistics and manuscript figures (main analysis, 48-h landmark). Aggregate output only.

Table 1     baseline and landmark characteristics, overall / development / test / recovered / not recovered.
            Continuous variables: median (IQR), Mann-Whitney U test (recovered vs not recovered); distribution checked
            visually (histograms, supplement; no normality tests). Categorical variables: n (%), Pearson chi-square test
            without continuity correction (N > 1000; Lydersen et al., Stat Med 2009).
Comorbidities from ICD-9/10 codes of the index hospital stay (reprodICU diagnoses).
Figures     flow diagram; mean hourly urine output and creatinine (observed vs t0-alpha median forecast) by outcome;
            t0-alpha zero-shot recovery probability by outcome (violin + strip, Mann-Whitney).
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from scipy import stats
from statannotations.Annotator import Annotator

HERE = Path(__file__).resolve().parent
P = Path(os.environ.get("REPRODICU_DIR", Path.home() / "reprodICU_output" / "reprodICU_mimic4"))
FIG, OUT = HERE / "figures", HERE / "results"
S = 3600.0
ID, T = "Global ICU Stay ID", "Time Relative to Admission (seconds)"
plt.rcParams.update({"font.size": 12})
PAL = sns.color_palette("colorblind")
TAG = os.environ.get("DATA_TAG", "")                 # "" = MI cohort, "_all" = all ICU patients with AKI
ALL = TAG == "_all"
OUTCOME = os.environ.get("OUTCOME", "recovery")       # endpoint defining recovered / not recovered (cr7 | recovery)
YCOL = {"recovery": "y", "cr7": "y_cr7"}[OUTCOME]
OSUF = "" if OUTCOME == "recovery" else f"_{OUTCOME}"

c_all = pd.read_parquet(HERE / "data" / f"cohort{TAG}.parquet").merge(
    pd.read_parquet(HERE / "data" / f"t0_features{TAG}.parquet"), on="sid")
c = c_all[c_all[YCOL].notna()].copy()
c["y"] = c[YCOL].astype(int)
c["female"] = c.female.astype(bool)

# ---- comorbidities (ICD codes, index hospital stay) ------------------------------------------------------------------
pi = pl.read_parquet(P / "patient_information.parquet", columns=[ID, "Global Hospital Stay ID"])
hs = pi.filter(pl.col(ID).is_in(c.sid.tolist()))
dx = (pl.scan_parquet(P / "diagnoses.parquet")
      .filter(pl.col("Global Hospital Stay ID").is_in(hs["Global Hospital Stay ID"].implode()))
      .select("Global Hospital Stay ID", pl.col("Diagnosis ICD-9 Code").fill_null("").alias("i9"),
              pl.col("Diagnosis ICD-10 Code").fill_null("").alias("i10")).collect()
      .with_columns(pl.col("i9").str.replace_all(r"\.", ""), pl.col("i10").str.replace_all(r"\.", "")))
CODES = {
    **({"Acute myocardial infarction": (r"^410", r"^I2[12]")} if ALL else
       {"STEMI": (r"^410[0-68]", r"^I21[0-3]|^I22[0-8]")}),
    "Cardiogenic shock": (r"^78551", r"^R570"),
    "Heart failure": (r"^428", r"^I50"),
    "Diabetes mellitus": (r"^250", r"^E1[0-4]"),
    "Hypertension": (r"^40[1-5]", r"^I1[0-5]"),
    "Chronic kidney disease": (r"^585", r"^N18"),
    "Sepsis": (r"^99591|^99592|^78552", r"^A4[01]|^R652"),
    "Cardiac arrest": (r"^4275", r"^I46"),
}
for k, (a, b) in CODES.items():
    hit = dx.filter(pl.col("i9").str.contains(a) | pl.col("i10").str.contains(b))["Global Hospital Stay ID"].unique()
    ids = set(hs.filter(pl.col("Global Hospital Stay ID").is_in(hit.implode()))[ID].to_list())
    c[k] = c.sid.isin(ids)

c["Recovered"] = c.y == 1
c["Pre-admission baseline creatinine"] = c.baseline_pre_admission.astype(bool)
c["ICU death"] = c.icu_death.astype(bool)
c["Hospital death"] = c.hosp_death.astype(bool)
c["ICU LOS (days)"] = c.los_h / 24
c["t0 after ICU admission (h)"] = c.t0
CONT = [("age", "Age (years)"), ("weight", "Weight (kg)"), ("baseline_cr", "Baseline creatinine (mg/dl)"),
        ("baseline_egfr", "Baseline eGFR (ml/min/1.73 m²)"), ("t0 after ICU admission (h)", "AKI onset after ICU admission (h)"),
        ("cr_L", "Creatinine at landmark (mg/dl)"), ("cr_peak_ratio", "Peak creatinine / baseline"),
        ("uo_mean_0_24", "Urine output 0–24 h (ml/kg/h)"), ("uo_mean_24_48", "Urine output 24–48 h (ml/kg/h)"),
        ("h_lt05_24_48", "Hours <0.5 ml/kg/h, 24–48 h"), ("diuretic_total_mg", "Furosemide equivalents t0–L (mg)"),
        ("vasopressor_hours", "Vasopressor hours t0–L"), ("inotrope_hours", "Inotrope hours t0–L"),
        ("cum_balance_ml", "Cumulative fluid balance t0–L (ml)"), ("map_mean", "Mean arterial pressure (mmHg)"),
        ("lac_L", "Lactate at landmark (mmol/l)"), ("bun_L", "Urea nitrogen at landmark (mg/dl)"),
        ("ICU LOS (days)", "ICU length of stay (days)")]
CAT = [("female", "Female sex")] + [(k, k) for k in CODES] + [("Pre-admission baseline creatinine",
                                                                 "Pre-admission baseline creatinine available")]


def med(x):
    x = x.dropna()
    return f"{x.median():.1f} ({x.quantile(.25):.1f}–{x.quantile(.75):.1f})" if len(x) else "–"


def pct(x):
    return f"{int(x.sum())} ({100 * x.mean():.1f})"


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


groups = {"Overall": c, "Development (≤2016)": c[c.split == "development"],
          "Test (≥2017)": c[c.split == "test"], "Recovered": c[c.y == 1], "Not recovered": c[c.y == 0]}
rows = [{"Characteristic": "n", **{g: str(len(d)) for g, d in groups.items()}, "p": ""}]
for v, lab in CONT:
    r = {"Characteristic": f"{lab}, median (IQR)", **{g: med(d[v]) for g, d in groups.items()}}
    a, b = c.loc[c.y == 1, v].dropna(), c.loc[c.y == 0, v].dropna()
    r["p"] = pfmt(stats.mannwhitneyu(a, b).pvalue)
    rows.append(r)
for v, lab in CAT:
    r = {"Characteristic": f"{lab}, n (%)", **{g: pct(d[v].astype(bool)) for g, d in groups.items()}}
    tab = pd.crosstab(c[v].astype(bool), c.y)
    r["p"] = pfmt(stats.chi2_contingency(tab, correction=False)[1]) if tab.shape == (2, 2) else "–"
    rows.append(r)
# AKI type and stage at landmark (r x c, Pearson chi-square)
for v, lab, levels in [("aki_type", "AKI criterion at onset", {"both": "Creatinine and urine", "urine": "Urine only",
                                                                 "creatinine": "Creatinine only"}),
                       ("stage_L", "KDIGO stage at landmark", {1: "Stage 1", 2: "Stage 2", 3: "Stage 3"})]:
    tab = pd.crosstab(c[v], c.y)
    rows.append({"Characteristic": f"{lab}, n (%)", **{g: "" for g in groups},
                 "p": pfmt(stats.chi2_contingency(tab, correction=False)[1])})
    for k, name in levels.items():
        rows.append({"Characteristic": f"   {name}", **{g: pct(d[v] == k) for g, d in groups.items()}, "p": ""})
t1 = pd.DataFrame(rows)
t1.to_csv(OUT / f"table1{TAG}{OSUF}.csv", index=False)

# outcome components (aggregate), per endpoint among patients with an assessable outcome
if "y_cr7" in c_all:
    cc = c_all[c_all.y_cr7.notna()]
    pd.crosstab(cc.outcome7_detail, cc.split, margins=True).to_csv(OUT / f"outcome_components{TAG}_cr7.csv")
ca = c_all[c_all.y.notna()]
pd.crosstab(ca.outcome_detail, ca.split, margins=True).to_csv(OUT / f"outcome_components{TAG}.csv")
death = {"icu_death_overall": float(c.icu_death.mean()), "hosp_death_overall": float(c.hosp_death.mean())}
json.dump(death, open(OUT / f"mortality{TAG}{OSUF}.json", "w"), indent=1)

# outcome assessment, missing outcomes and fluid balance by period (aggregate; reviewer questions)
if "y_cr7" in c_all:
    at = c_all
    miss7, miss_c = at[at.y_cr7.isna()], at[at.y.isna()]
    q = lambda x: [float(x.median()), float(x.quantile(.25)), float(x.quantile(.75))]  # noqa: E731
    asmt = {
        "n_at_risk_eligible": int(len(at)),
        "icu_discharge_before_day7": int(at.icu_discharge_before_day7.sum()),
        "hosp_discharge_before_day7_alive": int(at.hosp_discharge_before_day7_alive.sum()),
        "composite_assessed_at_icu_discharge": int((at.discharged_before_day7 & at.y.notna()).sum()),
        "composite_assessable": int(at.y.notna().sum()), "cr7_assessable": int(at.y_cr7.notna().sum()),
        "cr7_last_value_from_ward": int(at.cr7_from_ward.sum()),
        "cr7_hours_last_value_before_day7": q(at.loc[at.y_cr7.notna() & ~at.outcome7_detail.isin(["death", "rrt"]),
                                                     "cr7_last_h_before_day7"].dropna()),
        "missing_cr7": int(len(miss7)), "missing_composite": int(len(miss_c)),
        "missing_composite_icu_discharge_before_day7": int(miss_c.icu_discharge_before_day7.sum()),
        "missing_cr7_hosp_discharge_before_day7": int(miss7.hosp_discharge_before_day7_alive.sum()),
        "missing_vs_analysed": {
            lab: {"n": int(len(g)), "age": q(g.age), "stage3_pct": float(100 * (g.stage_L == 3).mean()),
                  "cr_L": q(g.cr_L), "cr_L_ratio": q(g.cr_L_ratio), "uo_mean_last24": q(g.uo_mean_24_48),
                  "icu_los_days": q(g.los_h / 24)}
            for lab, g in [("missing_cr7", miss7), ("analysed_cr7", at[at.y_cr7.notna()]),
                           ("missing_composite", miss_c)]},
        "composite_vs_cr7_agreement": pd.crosstab(at.y, at.y_cr7).to_dict(),
        "urine_coverage_last24_below80_pct": float(100 * (at.loc[at.y.notna(), "uo_cov_last24"] < 0.8).mean()),
        "ibw_available_pct": float(100 * at.ibw_used.mean()),
        "composite_changed_by_ibw": int(((at.y_ibw != at.y) & at.y.notna() & at.y_ibw.notna()).sum()),
        "pre_admission_baseline_pct": {"recovered_cr7": float(100 * at.loc[at.y_cr7 == 1, "baseline_pre_admission"].mean()),
                                       "not_recovered_cr7": float(100 * at.loc[at.y_cr7 == 0, "baseline_pre_admission"].mean())},
    }
    mi_file = HERE / "data" / "cohort.parquet"
    if ALL and mi_file.exists():
        asmt["overlap_with_mi_cohort"] = int(c.sid.isin(pd.read_parquet(mi_file, columns=["sid"]).sid).sum())
    # intake and output (t0 to landmark) by period, to explain the change in fluid balance
    iof = P / "timeseries_intakeoutput_balanced.parquet"
    names = pl.scan_parquet(iof).collect_schema().names()
    inc = [x for x in names if "intake" in x.lower()]
    outc = [x for x in names if "output" in x.lower()]
    win = pl.DataFrame({ID: c.sid.tolist(), "lo": (c.t0 * S).tolist(), "hi": ((c.t0 + 48) * S).tolist()})
    io2 = (pl.scan_parquet(iof).filter(pl.col(ID).is_in(c.sid.tolist()))
           .select(ID, pl.col(T).alias("t"), *inc, *outc).collect().join(win, on=ID)
           .filter((pl.col("t") > pl.col("lo")) & (pl.col("t") <= pl.col("hi"))))
    per = (io2.group_by(ID).agg(pl.sum_horizontal(*[pl.col(x).fill_null(0) for x in inc]).sum().alias("intake"),
                                pl.sum_horizontal(*[pl.col(x).fill_null(0) for x in outc]).sum().alias("output"),
                                *[pl.col(x).fill_null(0).sum().alias(x) for x in inc])
           .to_pandas().merge(c[["sid", "split"]], left_on=ID, right_on="sid"))
    fb = {sp: {"intake_ml": q(g.intake), "output_ml": q(g.output),
               "records_per_patient": float(io2.filter(pl.col(ID).is_in(g.sid.tolist())).height / max(len(g), 1))}
          for sp, g in per.groupby("split")}
    top = (per.groupby("split")[inc].mean().T.assign(diff=lambda d_: d_.get("development", 0) - d_.get("test", 0))
           .sort_values("diff", ascending=False).head(6))
    fb["largest_mean_intake_drop_items_dev_minus_test_ml"] = {k: float(v) for k, v in top["diff"].items()}
    asmt["fluid_by_period"] = fb
    json.dump(asmt, open(OUT / f"assessment{TAG}.json", "w"), indent=1, default=float)

# ---- histograms (supplement; visual distribution check) ---------------------------------------------------------------
fig, axes = plt.subplots(int(np.ceil(len(CONT) / 3)), 3, figsize=(15, 3.2 * np.ceil(len(CONT) / 3)))
for ax, (v, lab) in zip(axes.flat, CONT):
    x = c[v].dropna()
    ax.hist(x.clip(upper=x.quantile(0.99)), bins=30, edgecolor="black", color=PAL[0])
    ax.set_title(lab, fontsize=11)
    ax.set_ylabel("Count")
for ax in axes.flat[len(CONT):]:
    ax.set_visible(False)
sns.despine()
plt.tight_layout()
plt.savefig(FIG / f"supp_histograms{TAG}{OSUF}.png", dpi=300, bbox_inches="tight")
plt.close()

# ---- Figure 1: flow diagram -------------------------------------------------------------------------------------------
flow = {d["step"]: d["n"] for d in json.load(open(OUT / f"flow{TAG}.json"))["flow"]}
f = list(flow.items())
g = lambda s: [n for k, n in f if k.startswith(s)][0]  # noqa: E731
boxes = [
    (f"ICU stays in MIMIC-IV v3.1 (reprodICU)\nn = {g('ICU stays'):,}", None),
    (f"Adult ICU stays, all diagnoses\nn = {g('ICU stays (all'):,}" if ALL else
     f"ICU stays during a hospital stay with acute MI\nn = {g('ICU stays during'):,}",
     None),
    (f"Eligible ICU stays\nn = {g('after excluding missing ICU'):,}",
     f"Excluded: kidney failure / chronic dialysis / kidney transplant,\nnephrostomy or irrigation, missing weight or LOS "
     f"(n = {g('ICU stays (all' if ALL else 'ICU stays during') - g('after excluding missing ICU'):,})"),
    (f"Patients with AKI in the ICU (first stay)\nn = {g('first ICU stay'):,}",
     f"No creatinine/urine data (n = {g('excluded: no creatinine'):,}); no AKI in the ICU (n = {g('excluded: no AKI'):,});\n"
     f"not the first ICU stay with AKI (n = {g('excluded: not the first'):,})"),
    (f"AKI persisting at the 48-h landmark\nn = {g('at risk'):,}",
     f"Died (n = {g('not at risk at landmark: died'):,}), KRT (n = {g('not at risk at landmark: rrt'):,}), "
     f"left ICU (n = {g('not at risk at landmark: left'):,}),\n"
     f"recovered before the landmark (n = {g('not at risk at landmark: recovered'):,})"),
    (f"Eligible at the landmark\nn = {g('after excluding <80'):,}",
     f"Irrigation/nephrostomy output (n = {g('at risk') - g('after excluding bladder'):,}); <80% hourly urine coverage "
     f"(n = {g('after excluding bladder') - g('after excluding <80'):,})"),
    (f"Analysed\nn = {len(c):,} (recovered by day 7: {int(c.y.sum()):,})",
     f"Outcome not assessable: no creatinine after the landmark\n"
     + ("up to day 7 (ICU or ward), alive, no KRT" if OUTCOME == "cr7" else "in the ICU, alive, no KRT")
     + f" (n = {g('after excluding <80') - len(c):,})"),
]
fig, ax = plt.subplots(figsize=(12, 12.5))
ax.axis("off")
ys = np.linspace(0.96, 0.2, len(boxes))
for i, ((txt, exc), y) in enumerate(zip(boxes, ys)):
    ax.text(0.27, y, txt, ha="center", va="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", fc="#D5E8F0", ec="black"))
    if i:
        ax.annotate("", xy=(0.27, y + 0.035), xytext=(0.27, ys[i - 1] - 0.035),
                    arrowprops=dict(arrowstyle="->", lw=1.2))
    if exc:
        ym = (y + ys[i - 1]) / 2
        ax.annotate("", xy=(0.52, ym), xytext=(0.27, ym), arrowprops=dict(arrowstyle="->", lw=1))
        ax.text(0.53, ym, exc, ha="left", va="center", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="grey"))
nd, nt = (c.split == "development").sum(), (c.split == "test").sum()
yd, yt = int(c.y[c.split == "development"].sum()), int(c.y[c.split == "test"].sum())
for x, txt in [(0.12, f"Development\n(admission year ≤2016)\nn = {nd:,} (recovered {yd:,})"),
               (0.42, f"Temporal test\n(admission year ≥2017)\nn = {nt:,} (recovered {yt:,})")]:
    ax.annotate("", xy=(x, 0.1), xytext=(0.27, ys[-1] - 0.035), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text(x, 0.06, txt, ha="center", va="center", fontsize=11, bbox=dict(boxstyle="round,pad=0.5", fc="#F3F3F3", ec="black"))
plt.savefig(FIG / f"figure1_flow{TAG}{OSUF}.png", dpi=300, bbox_inches="tight")
plt.close()

# ---- Figure 3: observed vs forecast trajectories by outcome (means ± SE) -----------------------------------------------
LM = 48
Q = np.load(HERE / "data" / f"t0_quantiles{TAG}.npy").astype(np.float32)[c_all[YCOL].notna().to_numpy()]
X = np.load(HERE / "data" / f"series{TAG}.npz")["X"][c.series_idx.to_numpy().astype(int)]
H = Q.shape[2]
src = (HERE / "01_build_cohort.py").read_text()
ns = {"np": np, "pl": pl, "S": S}
exec(src[src.index("def hourly_urine"):src.index("def uo_stage")], ns)
io = (pl.scan_parquet(P / "timeseries_intakeoutput_balanced.parquet").filter(pl.col(ID).is_in(c.sid.tolist()))
      .select(ID, pl.col(T).alias("t"), pl.col("Urine output").alias("uo")).collect())
io_d = {k[0]: gdf for k, gdf in io.partition_by(ID, as_dict=True).items()}
labs = (pl.scan_parquet(P / "timeseries_labs.parquet").filter(pl.col(ID).is_in(c.sid.tolist()))
        .select(ID, pl.col(T).alias("t"), pl.col("Creatinine").struct.field("value").alias("cr"))
        .filter(pl.col("cr").is_not_null() & (pl.col("cr") > 0.1) & (pl.col("cr") < 25)).collect())
lab_d = {k[0]: gdf for k, gdf in labs.partition_by(ID, as_dict=True).items()}
NT = X.shape[2] + H                                      # t0-24 .. t0+168
obs_u = np.full((len(c), NT), np.nan)
obs_c = np.full((len(c), NT), np.nan)
obs_u[:, :X.shape[2]] = X[:, 0]
obs_c[:, :X.shape[2]] = X[:, 1]
for i, r in enumerate(c.itertuples()):
    L, E = int(r.t0) + LM, int(np.floor(r.E))
    if r.sid in io_d and E > L:
        obs_u[i, X.shape[2]:X.shape[2] + E - L] = ns["hourly_urine"](io_d[r.sid], L, E, r.weight)
    if r.sid in lab_d:
        for t, v in lab_d[r.sid].filter((pl.col("t") > L * S) & (pl.col("t") <= E * S)).select("t", "cr").iter_rows():
            k = min(int(np.ceil(t / S)) - 1 - L, H - 1)
            obs_c[i, X.shape[2] + k] = v
hrs = np.arange(NT) - 24
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
for j, (obs, q, lab, unit) in enumerate([(obs_u, Q[:, 0, :, 3], "Urine output", "ml/kg/h"),
                                         (obs_c, Q[:, 1, :, 3], "Serum creatinine", "mg/dl")]):
    for k, (grp, name) in enumerate([(1, "Recovered"), (0, "Not recovered")]):
        m = (c.y == grp).to_numpy()
        ser = obs[m]
        if j == 1:   # carry the last creatinine forward for display (sparse measurements)
            ser = pd.DataFrame(ser).ffill(axis=1).to_numpy()
        mu = np.nanmean(ser, 0)
        se = np.nanstd(ser, 0) / np.sqrt(np.maximum((~np.isnan(ser)).sum(0), 1))
        ax[j].plot(hrs, mu, color=PAL[k], lw=2, label=f"{name}, observed (n={m.sum()})")
        ax[j].fill_between(hrs, mu - 1.96 * se, mu + 1.96 * se, color=PAL[k], alpha=0.2)
        ax[j].plot(hrs[X.shape[2]:], np.nanmean(q[m], 0), color=PAL[k], lw=2, ls="--",
                   label=f"{name}, t0-alpha median forecast")
    ax[j].axvline(0, c="grey", ls=":")
    ax[j].axvline(LM, c="black", ls=":")
    ax[j].text(LM + 2, ax[j].get_ylim()[1] * 0.97, "landmark", va="top", fontsize=10)
    ax[j].set(xlabel="Hours after AKI onset (t0)", ylabel=f"{lab} ({unit})",
              title=f"{'ab'[j]}  {lab}: mean (95% CI) and mean forecast")
    ax[j].legend(fontsize=9, loc="upper right" if j else "lower right")
sns.despine()
plt.tight_layout()
plt.savefig(FIG / f"figure3_trajectories{TAG}{OSUF}.png", dpi=300, bbox_inches="tight")
plt.close()

# ---- Figure 4: zero-shot probability by outcome (violin + strip) ------------------------------------------------------
ZS = c.t0_p_cr_lt15 if OUTCOME.startswith("cr") else c.t0_zero_shot
ZS_LAB = ("t0-alpha P(creatinine <1.5× baseline at day 7)" if OUTCOME.startswith("cr")
          else "t0-alpha zero-shot recovery score")
d = pd.DataFrame({"p": ZS, "g": np.where(c.y == 1, "Recovered", "Not recovered"), "split": c.split})
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
for ax, sp, ttl in zip(axs, ["development", "test"], ["a  Development", "b  Temporal test"]):
    dd = d[d.split == sp].copy()
    n = dd.g.value_counts()
    lab = {k: f"{k}\n(n={n[k]})" for k in ["Recovered", "Not recovered"]}
    dd["gl"] = dd.g.map(lab)
    order = [lab["Recovered"], lab["Not recovered"]]
    sns.violinplot(data=dd, x="gl", y="p", order=order, hue="gl", hue_order=order, legend=False, palette=PAL[:2], inner=None, cut=0, ax=ax, linewidth=1.2)
    sns.stripplot(data=dd, x="gl", y="p", order=order, color="black", alpha=0.35, size=2.5, jitter=0.25, ax=ax)
    for i, o in enumerate(order):
        ax.hlines(dd.loc[dd.gl == o, "p"].median(), i - 0.25, i + 0.25, color="white", lw=2.5)
    an = Annotator(ax, [tuple(order)], data=dd, x="gl", y="p", order=order)
    an.configure(test="Mann-Whitney", text_format="star", loc="inside", verbose=0,
                 pvalue_thresholds=[[1e-3, "***"], [1e-2, "**"], [0.05, "*"], [1, "ns"]])
    an.apply_and_annotate()
    ax.set(xlabel="", ylabel=ZS_LAB if sp == "development" else "", title=ttl)
sns.despine()
plt.tight_layout()
plt.savefig(FIG / f"figure4_zero_shot{TAG}{OSUF}.png", dpi=300, bbox_inches="tight")
plt.close()
print("Table 1 rows:", len(t1), "| figures written")
