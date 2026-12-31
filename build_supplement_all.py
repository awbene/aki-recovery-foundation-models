"""
Supplement for the all-ICU AKI manuscript: Supplementary Methods, Tables S1-S10, Figure S1 and the complete analysis
code (local paths anonymised). Output: t0_all_aki_recovery_manuscript_supplement.docx
"""
import datetime
import json
import re
from pathlib import Path

import pandas as pd

from docx_style import Doc

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
T, P7 = "_all", "_all_cr7"
OUT = HERE / "t0_all_aki_recovery_manuscript_supplement.docx"
summ = json.load(open(RES / f"summary{P7}.json"))
sg = lambda x, d=3: (lambda t: t[1:] if float(t) == 0 else t.replace("-", "−"))(f"{x:+.{d}f}")  # noqa: E731
fp = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"  # noqa: E731

D = Doc(body_pt=11)
D.para("**Supplementary File: Statistical Analysis Code and Supplementary Material**", size=16)
D.para("Urine Output and Foundation Models for Predicting Recovery from Acute Kidney Injury: A Cohort Study", size=12)
D.para(f"Version of {datetime.date.today():%d %B %Y}.", size=10)

D.h1("Supplementary Methods")
D.para("Exclusions by code: kidney failure, chronic dialysis or kidney transplant (diagnosis codes); nephrostomy, "
       "kidney transplantation or bladder irrigation (procedure codes; irrigation intake or nephrostomy output in the "
       "predictor window). Kidney replacement therapy: time-stamped continuous kidney replacement therapy, "
       "haemodialysis, peritoneal dialysis or ultrafiltration procedures and extracorporeal records in reprodICU. "
       "Medications: furosemide equivalents (furosemide 1, bumetanide 40, torsemide 2); vasopressors norepinephrine, "
       "epinephrine, vasopressin, dopamine, phenylephrine, angiotensin II; inotropes dobutamine, milrinone. Net fluid "
       "balance per record: all intake minus all output items (the reprodICU column 'Fluid balance' is a running total "
       "and was not used). Laboratory values: last value in the 24 hours before the landmark.")
D.para("Hourly urine output: each recorded volume was spread over the interval since the previous record (at most "
       "six hours) and divided by admission weight; hours without a record were missing and could not contribute to an "
       "oliguria criterion. KDIGO urine criteria: <0.5 ml/kg/h for at least 6 hours (stage 1) or 12 hours (stage 2), "
       "and <0.3 ml/kg/h for at least 24 hours or anuria for at least 12 hours (stage 3). Temporal split: MIMIC-IV "
       "shifts dates and reports the admission period only as three-year anchor-year groups; reprodICU derives an "
       "approximate admission year from the midpoint of the group, so the split at 2016/2017 is approximate near its "
       "boundary. Paired comparisons: two-sided P values are twice the smaller proportion of paired bootstrap "
       "differences on either side of zero. Differences between periods: the lower net fluid balance before the "
       "landmark in the test period came from documented intravenous intake, with similar urine output, which suggests "
       "a change in charting rather than in fluid therapy.")
D.para("Primary endpoint (creatinine-based recovery at a fixed day 7, t0 + 168 hours): alive at day 7, no kidney "
       "replacement therapy (KRT) after the landmark and last creatinine between the landmark and day 7 below 1.5 times "
       "baseline. Creatinine came from the ICU time series and from all MIMIC-IV hospital laboratory measurements "
       "(itemid 50912) between hospital admission and discharge. Death: ICU death at ICU discharge time, in-hospital "
       "death at hospital discharge time, otherwise the recorded date of death after ICU discharge. KRT after ICU "
       "discharge: ICD-9-CM procedure codes 39.95 and 54.98 and ICD-10-PCS 5A1D (date-level resolution), dated after "
       "the day of ICU discharge and up to day 7. In eICU, no ward laboratory values or ward procedures are available, "
       "so creatinine and KRT were assessed up to ICU discharge, and only in-hospital deaths are recorded.")
D.para("Secondary composite endpoint: alive at E = min(t0 + 7 days, ICU discharge), no KRT, last ICU creatinine in "
       "(L, E] below 1.5 times baseline and no KDIGO urine criterion (<0.5 ml/kg/h over 6 consecutive hours) in the 24 "
       "hours before E. Hours without urine records were missing and could not count towards an oliguria run. "
       "Sensitivity variants: (1) missing outcome counted as recovered; (2) urine output per ideal body weight (Devine: "
       "50 kg [men] or 45.5 kg [women] + 0.91 kg per cm above 152.4 cm; heights 120–220 cm), otherwise admission "
       "weight; (3) restriction to patients with at least 80% of hours with urine records in the last 24 hours (death "
       "and KRT always kept); (4) back-calculated baseline: when no pre-admission creatinine was available, the "
       "creatinine giving an eGFR of 75 ml/min/1.73 m² by CKD-EPI 2021 for the patient's age and sex (solved "
       "numerically); AKI onset, landmark eligibility and all features were then recomputed.")
D.para("Internal validation: 10 times repeated stratified five-fold cross-validation for all models (primary). "
       "Harrell's bootstrap optimism correction (200 replicates; the code default of 500 was overridden in the run "
       "script) for the logistic models only: in-context learners such as TabPFN and Mitra condition on the training "
       "rows at prediction time, so duplicated rows in a bootstrap sample can be recalled when the original sample is "
       "scored, which biases the optimism estimate. Scaled Brier score = 1 − Brier / (p × (1 − p)), with p the test-set "
       "outcome proportion. Decision curves for non-recovery use risk = 1 − predicted probability of recovery.")
xp = summ["xgb_params"]
D.para("Models: logistic regression (median imputation, standardisation, effectively unpenalised); XGBoost tuned on "
       "a 24-setting grid by five-fold cross-validation (selected: depth "
       f"{xp['max_depth']}, learning rate {xp['learning_rate']}, {xp['n_estimators']} trees, minimum child weight "
       f"{xp['min_child_weight']}); TabPFN 2.5 (tabpfn 6.2, defaults); Mitra 1.1 (autogluon.tabular 1.6.3, no "
       "fine-tuning); t0-alpha (tfc-t0 0.6.1) zero-shot with a 72-hour context, 120-hour horizon and seven "
       "quantiles. reprodICU (commit 1dfb0c2) was used with a one-line local compatibility patch for polars 2.x "
       "(laboratory harmonisation, struct columns only), which does not change harmonised values."
       + (" For the eICU external validation (eICU-CRD 2.0), two further local patches were needed: the full joins of "
          "the vital-sign tables were written in eight chunks of ICU stays to stay within 31 GB of memory (rows are "
          "sorted by stay afterwards, so the output is identical), and an empty extracorporeal table was created "
          "because eICU provides no extracorporeal-circuit data. In eICU, kidney replacement therapy was identified "
          "from treatment entries (hemodialysis, CVVH(D), CAVHD, SLED, peritoneal dialysis, and dialysis for "
          "hyperkalaemia, hyperphosphataemia or drug removal); dialysis 'for chronic renal failure', arteriovenous "
          "shunts and dialysis access surgery were treated as chronic dialysis and excluded. Models were refitted on "
          "all MIMIC-IV patients and applied unchanged to eICU."
          if (RES / f"performance{T}_eicu.csv").exists() else ""))

D.h1("Supplementary Tables")
NAMES = {"M1": "LR reference", "M2": "LR + urine features", "M3": "LR + t0-alpha features",
         "M4": "LR + urine + t0-alpha features", "M5": "XGBoost", "M6": "TabPFN", "M7": "TabPFN + t0-alpha features",
         "M8": "t0-alpha zero-shot score", "M9": "Mitra", "M10": "Mitra + t0-alpha features"}
for k, (suf, lab) in enumerate([(P7, "primary endpoint: creatinine-based recovery at day 7"),
                                (T, "secondary composite endpoint")], 1):
    cm = pd.read_csv(RES / f"comparisons{suf}.csv")
    rows = [[r.comparison, f"{r.a} vs {r.b}", sg(r.d_auroc), f"{sg(r.lo)} to {sg(r.hi)}", fp(r.p)]
            for r in cm.itertuples()]
    D.table(["Comparison", "Models", "ΔAUROC", "95% CI", "P"], rows, [2.8, 0.9, 0.8, 1.3, 0.6],
            f"**Supplementary Table S{k}.** Planned paired comparisons in the test set ({lab})",
            footnote="Paired bootstrap, 2,000 replicates; two-sided P = twice the smaller proportion of bootstrap "
                     "differences on either side of zero.")
sub = pd.read_csv(RES / f"subgroups_aki_type{P7}.csv")
rows = [[{"both": "Creatinine and urine", "urine": "Urine only", "creatinine": "Creatinine only"}[r.aki_type],
         f"{r.n:,} ({r.recovered:,})"] + [f"{getattr(r, m):.3f}" for m in ["M1", "M2", "M3", "M6", "M9", "M8"]]
        for r in sub.itertuples()]
D.table(["AKI criterion at onset", "n (recovered)", "LR reference", "LR + urine", "LR + t0-alpha", "TabPFN", "Mitra",
         "Zero-shot"], rows, [1.45, 0.95, 0.8, 0.7, 0.7, 0.65, 0.6, 0.65],
        "**Supplementary Table S3.** Test AUROC by AKI criterion at onset (primary endpoint)")
rows = [[r.target, f"{r.n_obs:,}", f"{r.mae_t0:.3f}", f"{r.mae_persistence:.3f}", f"{100 * r.coverage_80:.1f}%"]
        for r in pd.read_csv(RES / f"forecast_accuracy{T}.csv").itertuples()]
D.table(["Target", "Observations", "MAE t0-alpha", "MAE persistence", "80% interval coverage"], rows,
        [1.8, 1.0, 1.0, 1.1, 1.1], "**Supplementary Table S4.** Accuracy of t0-alpha forecasts after the landmark",
        footnote="MAE, mean absolute error of the median forecast; persistence, last creatinine before the landmark or "
                 "mean urine output of the last 6 hours.")
fair = pd.read_csv(RES / f"subgroups_fairness{P7}.csv")
VLAB = {"sex": "Sex", "ethnicity": "Ethnicity", "baseline": "Baseline creatinine"}
rows = [[VLAB[r.variable], r.group, f"{r.n:,} ({r.recovered:,})"]
        + [f"{getattr(r, m):.3f}" for m in ["M1", "M2", "M3", "M6", "M9", "M8"]] for r in fair.itertuples()]
D.table(["Variable", "Group", "n (recovered)", "LR reference", "LR + urine", "LR + t0-alpha", "TabPFN", "Mitra",
         "Zero-shot"], rows, [0.95, 1.2, 0.85, 0.6, 0.55, 0.6, 0.55, 0.5, 0.6],
        "**Supplementary Table S5.** Test AUROC by sex, ethnicity and type of baseline creatinine (primary endpoint)",
        footnote="Groups with at least 30 patients and at least five patients with and without recovery. Ethnicity as "
                 "recorded in MIMIC-IV. Baseline: lowest creatinine 7–365 days before admission (pre-admission) or "
                 "lowest value from hospital admission to AKI onset (in-hospital minimum).", font=8)
OC_LAB = {"recovered": "Recovered", "death": "Death", "rrt": "Kidney replacement therapy",
          "creatinine": "Persistent AKI: creatinine (primary) / creatinine only (composite)",
          "urine": "Persistent AKI: urine output criterion only", "both": "Persistent AKI: urine output and creatinine"}
oc7 = pd.read_csv(RES / f"outcome_components{P7}.csv").set_index("outcome7_detail")
occ = pd.read_csv(RES / f"outcome_components{T}.csv").set_index("outcome_detail")
rows = []
for k_, lab in OC_LAB.items():
    a_ = oc7.loc[k_] if k_ in oc7.index else None
    b_ = occ.loc[k_] if k_ in occ.index else None
    rows.append([lab] + ([f"{a_.development:,}", f"{a_.test:,}"] if a_ is not None else ["–", "–"])
                + ([f"{b_.development:,}", f"{b_.test:,}"] if b_ is not None else ["–", "–"]))
rows.append(["Total assessable", f"{oc7.loc['All'].development:,}", f"{oc7.loc['All'].test:,}",
             f"{occ.loc['All'].development:,}", f"{occ.loc['All'].test:,}"])
D.table(["Outcome category", "Primary: development", "Primary: test", "Composite: development", "Composite: test"],
        rows, [2.5, 1.0, 1.0, 1.0, 1.0], "**Supplementary Table S6.** Outcome categories for both endpoints",
        footnote="Categories are mutually exclusive: death took precedence over kidney replacement therapy, and both over "
                 "persistent AKI, which refers to patients alive and free of kidney replacement therapy at assessment. "
                 "Primary endpoint at day 7 with ICU and ward creatinine; composite at the earlier of day 7 and ICU "
                 "discharge.")
miss = pd.read_csv(RES / f"missing_predictors{P7}.csv")
miss = miss[(miss.missing_dev_pct > 0) | (miss.missing_test_pct > 0)]
rows = [[r.predictor, f"{r.missing_dev_pct:.1f}", f"{r.missing_test_pct:.1f}"] for r in miss.itertuples()]
D.table(["Predictor (variable name in the code)", "Missing, development (%)", "Missing, test (%)"], rows,
        [3.0, 1.5, 1.5], "**Supplementary Table S7.** Missing data per predictor (primary endpoint cohort)",
        footnote="Only predictors with any missing values are listed; all others were complete. Logistic regression "
                 "used median imputation (development-set medians); XGBoost, TabPFN and Mitra handle missing values "
                 "natively.", font=8)
TERM = {"intercept": "Intercept", "stage_L": "KDIGO stage at landmark (1–3)",
        "log_cr_L": "ln(1 + creatinine at landmark, mg/dl)", "cr_slope_per_day": "Creatinine slope (mg/dl per day)",
        "baseline_egfr": "Baseline eGFR (ml/min/1.73 m²)", "age": "Age (years)",
        "uo_mean_24_48": "Mean urine output 24–48 h after t0 (ml/kg/h)",
        "h_lt05_24_48": "Hours <0.5 ml/kg/h, 24–48 h after t0",
        "uo_slope_last24": "Urine output slope, last 24 h (ml/kg/h per hour)",
        "t0_p_cr_lt15": "t0-alpha P(creatinine <1.5 × baseline at day 7)",
        "t0_p_uo_gt05": "t0-alpha mean P(urine output >0.5 ml/kg/h), last 24 h",
        "log_t0_cr_end_ratio": "ln(1 + t0-alpha forecast creatinine/baseline at day 7)"}
lc = pd.read_csv(RES / f"lr_coefficients{P7}.csv")
rows, grp = [], []
for m_, g in lc.groupby("model", sort=False):
    grp.append(len(rows))
    rows.append([f"{m_} {NAMES[m_]}", "", ""])
    rows += [[TERM.get(r.term, r.term), f"{r.coefficient:.4f}".replace("-", "−"),
              "" if pd.isna(r.median_for_imputation) else f"{r.median_for_imputation:.3g}".replace("-", "−")] for r in g.itertuples()]
D.table(["Term", "Coefficient (log odds)", "Median used for imputation"], rows, [3.4, 1.4, 1.5],
        "**Supplementary Table S8.** Logistic regression equations (primary endpoint; fitted on the development set)",
        footnote="Predicted probability of recovery = 1 / (1 + exp(−LP)), where LP is the intercept plus the sum of "
                 "each coefficient times the predictor value on its original scale. Missing values are replaced by the "
                 "median shown. The models were fitted with negligible penalisation (inverse regularisation strength C = 10⁴ on standardised predictors).", group_rows=grp,
        font=8)
hm = RES / f"hospital_meta{P7}_eicu.csv"
if hm.exists():
    rows = [[f"{r.model} {NAMES[r.model]}", f"{r.n_hospitals}", f"{r.n_patients:,}",
             f"{r.pooled_auroc:.3f} ({r.ci_lo:.3f}–{r.ci_hi:.3f})", f"{r.pi_lo:.2f}–{r.pi_hi:.2f}",
             f"{r.tau2:.3f}", f"{100 * r.i2:.0f}%", f"{r.hospital_auroc_min:.2f}–{r.hospital_auroc_max:.2f}"]
            for r in pd.read_csv(hm).itertuples()]
    D.table(["Model", "Hospitals", "Patients", "Pooled AUROC (95% CI)", "95% PI", "τ²", "I²", "Range"], rows,
            [1.55, 0.75, 0.65, 1.25, 0.75, 0.45, 0.4, 0.7],
            "**Supplementary Table S9.** Hospital-level external validation in eICU (primary endpoint)",
            footnote="DerSimonian-Laird random-effects meta-analysis of hospital AUROCs on the logit scale (Hanley-McNeil "
                     "standard errors) for hospitals with at least five patients with and five without recovery. PI, "
                     "prediction interval (t distribution, k − 2 degrees of freedom); τ², between-hospital variance on "
                     "the logit scale; Range, lowest and highest hospital AUROC.", font=8)
ssf = RES / f"sample_size{T}_cr7.json"
if ssf.exists():
    ss = json.load(open(ssf))
    LAB = {"reference_LR": "Reference model (M1)", "largest_LR": "Largest logistic model (M4)",
           "full_tabular_set": "All tabular predictors"}
    rows = [[LAB[k_], f"{v['parameters']}", f"{v['n_criterion1_shrinkage_0.9']:,}", f"{v['n_criterion2_optimism_0.05']:,}",
             f"{v['n_criterion3_intercept']:,}", f"{v['n_required']:,}", f"{v['events_required']:,}"]
            for k_, v in ss.items() if k_ in LAB]
    D.table(["Model", "Parameters", "Criterion 1", "Criterion 2", "Criterion 3", "Required n", "Required events"], rows,
            [1.9, 0.8, 0.8, 0.8, 0.8, 0.75, 0.75],
            "**Supplementary Table S10.** Minimum sample size for model development (Riley criteria)",
            footnote=f"Primary endpoint; outcome proportion {ss['outcome_proportion']:.3f} in the development set; "
                     f"anticipated C statistic {ss['anticipated_c']:.2f}, corresponding to a Cox-Snell R² of "
                     f"{ss['anticipated_r2cs']:.3f} (simulation, Riley et al. 2021; maximum R² "
                     f"{ss['max_r2cs']:.3f}). Criterion 1: expected uniform shrinkage ≥0.9; criterion 2: difference "
                     "between apparent and adjusted Nagelkerke R² ≤0.05; criterion 3: overall risk estimated within "
                     f"±0.05. The development set contained {ss['n_dev_available']:,} patients and "
                     f"{ss['events_dev']:,} recoveries. Riley RD, et al. BMJ 2020;368:m441.", font=8)

D.h1("Supplementary Figure")
D.figure(FIG / f"supp_histograms{P7}.png", "**Supplementary Figure S1.** Distributions of continuous variables (values "
         "above the 99th percentile shown at the 99th percentile). Distributions were inspected visually; no "
         "normality tests were used.", width=6.5)

D.h1("Supplementary Code S1. Complete analysis code")
D.para("Run order: 00_build_reprodicu.py; run_eicu.sh (reprodICU build for eICU); run_revision_all.sh (cohorts, "
       "t0-alpha forecasts, forecast accuracy and models for the primary and secondary endpoints, external validation "
       "and sensitivity analyses); then 05_descriptives.py (DATA_TAG=_all OUTCOME=cr7 and OUTCOME=recovery), "
       "08_sample_size.py and 07_figure2.py (SUFFIX_RUN=_all_cr7 DCA=nonrecovery).", size=10)


def anon(t):
    t = re.sub(r"~/miniconda3/envs/\w+/bin/python", "python", t)
    return re.sub(r"/home/[^/\s\"']+", "~", t)


for f in ["00_build_reprodicu.py", "01_build_cohort.py", "02_t0_forecast.py", "03_models.py",
          "04_forecast_accuracy.py", "05_descriptives.py", "07_figure2.py", "08_sample_size.py", "run_eicu.sh", "run_revision_all.sh"]:
    D.h2(f)
    D.code(anon((HERE / f).read_text()))
D.save(OUT)
print("saved", OUT.name)
