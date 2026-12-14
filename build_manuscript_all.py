"""
Builds the manuscript for the ALL-ICU AKI cohort (MIMIC-IV, 48-h landmark; files tagged "_all"), revised after peer
review: the primary endpoint is creatinine-based recovery at a fixed day 7 (ICU and ward creatinine, in-hospital
death, ward KRT; files "_all_cr7"); the composite endpoint with urine criteria (files "_all") is secondary.
Wording that depends on results (improved / did not improve) is chosen from the saved P values.
Output: t0_all_aki_recovery_manuscript.docx (+ word counts printed).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH

from docx_style import Doc

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
T, P7 = "_all", "_all_cr7"
OUT = HERE / "t0_all_aki_recovery_manuscript.docx"     # formatted for Kidney360 (Original Investigation)


def rcsv(name, idx=None):
    f = RES / name
    if not f.exists():
        return None
    d = pd.read_csv(f)
    return d.set_index(idx) if idx else d


def rjson(name):
    f = RES / name
    return json.load(open(f)) if f.exists() else None


# primary (day-7 creatinine) and secondary (composite) endpoint
perf, cmp_, summ = rcsv(f"performance{P7}.csv", "model"), rcsv(f"comparisons{P7}.csv"), rjson(f"summary{P7}.json")
pcm, ccm, scm = rcsv(f"performance{T}.csv", "model"), rcsv(f"comparisons{T}.csv"), rjson(f"summary{T}.json")
t1 = pd.read_csv(RES / f"table1{P7}.csv").drop(columns=["p"])
fa = pd.read_csv(RES / f"forecast_accuracy{T}.csv").set_index("target")
oc = pd.read_csv(RES / f"outcome_components{P7}.csv").set_index("outcome7_detail")
occ = pd.read_csv(RES / f"outcome_components{T}.csv").set_index("outcome_detail")
mort = json.load(open(RES / f"mortality{P7}.json"))
asm = json.load(open(RES / f"assessment{T}.json"))
flow = {d["step"]: d["n"] for d in json.load(open(RES / f"flow{T}.json"))["flow"]}
fair = rcsv(f"subgroups_fairness{P7}.csv")
ss = rjson(f"sample_size{T}_cr7.json")
npz = np.load(RES / f"test_predictions{P7}.npz")
HAS_EXT = (RES / f"performance{P7}_eicu.csv").exists() and (RES / f"performance{T}_eicu.csv").exists()
if HAS_EXT:                                          # external validation in eICU-CRD (models trained on all MIMIC-IV)
    ext7, ext = rcsv(f"performance{P7}_eicu.csv", "model"), rcsv(f"performance{T}_eicu.csv", "model")
    sext7, sext = rjson(f"summary{P7}_eicu.json"), rjson(f"summary{T}_eicu.json")
    hm7 = rcsv(f"hospital_meta{P7}_eicu.csv", "model")
    fa_ext = pd.read_csv(RES / f"forecast_accuracy{T}_eicu.csv").set_index("target")
    n_hosp_ext = pd.read_parquet(HERE / "data" / f"cohort{T}_eicu.parquet", columns=["care_site", "y_cr7"]) \
        .dropna(subset=["y_cr7"]).care_site.nunique()

# sensitivity analyses (test AUROC of selected models)
SENS = [("Primary: creatinine-based recovery at day 7", P7),
        ("Missing day-7 creatinine counted as recovered", f"{P7}_imp"),
        ("Back-calculated baseline (eGFR 75) when no pre-admission value", "_all_bc_cr7"),
        ("Secondary: composite endpoint (creatinine and urine output)", T),
        ("Composite, missing creatinine counted as recovered", f"{T}_recovery_imp"),
        ("Composite, urine output per ideal body weight", f"{T}_recovery_ibw"),
        ("Composite, ≥80% urine-output coverage in the last 24 hours", f"{T}_recovery_cov80")]
SENS = [(lab, suf, rcsv(f"performance{suf}.csv", "model"), rjson(f"summary{suf}.json")) for lab, suf in SENS]
SENS = [s for s in SENS if s[2] is not None]


def F(step):
    return [n for k, n in flow.items() if k.startswith(step)][0]


NAMES = {"M1": "LR reference", "M2": "LR + urine features", "M3": "LR + t0-alpha features",
         "M4": "LR + urine + t0-alpha features", "M5": "XGBoost", "M6": "TabPFN", "M7": "TabPFN + t0-alpha features",
         "M8": "t0-alpha zero-shot score", "M9": "Mitra", "M10": "Mitra + t0-alpha features"}

def _pages(pg):
    """AMA uses full page ranges: 774-81 -> 774-781, c179-84 -> c179-c184."""
    if "-" not in pg:
        return pg
    a, b = pg.split("-", 1)
    pre = "".join(ch for ch in a if not ch.isdigit())
    da, db = a[len(pre):], b.lstrip(pre)
    if da.isdigit() and db.isdigit() and len(db) < len(da):
        db = da[:len(da) - len(db)] + db
    return f"{a}-{pre}{db}"


def ama(r, pmid):
    """AMA style (Kidney360): authors (first 3 + et al if >6). Title. Journal (italic). Year;Vol(Issue):pages. doi. PMID."""
    loc = r["loc"]
    if ":" in loc:
        head, pg = loc.rsplit(":", 1)
        loc = f"{head}:{_pages(pg)}"
    title = r["title"].replace("R(2)", "R²")
    return (f"{r['authors']}. {title}. _{r['journal']}_. {loc}." + (f" doi:{r['doi']}" if r["doi"] else "")
            + f" PMID: {pmid}")


pm = {k: ama(v, k) for k, v in json.load(open(HERE / "refs" / "ama_refs.json")).items()}
REFS = {
    "hoste": pm["26162677"], "kellum_rev": pm["34267223"], "kdigo": pm["22890468"], "adqi": pm["28239173"],
    "kellum_rec": pm["27635668"], "kellum_uo": pm["25568178"], "fst": pm["24053972"], "koyner": pm["25655065"],
    "haredasht": pm["37161365"], "lin": pm["39758155"], "tabpfn": pm["39780007"],
    "mitra": "Zhang X, Maddix DC, Yin J, et al. Mitra: mixed synthetic priors for enhancing tabular foundation models. "
             "_arXiv_. Preprint posted online 2025. arXiv:2510.21204 [Not indexed in PubMed; verified on arXiv]",
    "t0": "Meyer L, Sole C, Xiang H, et al. t0: a time-series foundation model for forecasting with context. _arXiv_. "
          "Preprint posted online 2026. arXiv:2609.24559 [Not indexed in PubMed; verified on arXiv]",
    "mimic4": pm["36596836"], "eicu": pm["30204154"],
    "reprodicu": "CUB-CORR. reprodICU: harmonisation of international intensive care databases. GitHub. Commit "
                 "1dfb0c2. Accessed December 7, 2026. https://github.com/CUB-CORR/reprodICU [Software; no "
                 "peer-reviewed publication identified]",
    "tripod": pm["38626948"], "riley": pm["32188600"], "riley_c": pm["33283904"], "inker": pm["34554658"],
    "steyerberg": pm["11470385"], "calster": pm["31842878"], "vickers": pm["17099194"],
    "finlayson": pm["34260843"], "ruby": pm["32025755"], "zhao": pm["35930309"], "luo": pm["34642418"],
    "jiang": pm["40200699"],
}
order = []


def cite(keys):
    nums = []
    for k in [x.strip() for x in keys.split(",")]:
        if k not in order:
            order.append(k)
        nums.append(order.index(k) + 1)
    nums = sorted(set(nums))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(map(str, nums[i:j + 1])))
        i = j + 1
    return ",".join(parts)


th = lambda n: f"{int(round(n)):,}"  # noqa: E731
pc = lambda x, d=1: f"{100 * x:.{d}f}%"  # noqa: E731


def sg(x, d=3):
    t = f"{x:+.{d}f}"
    return t[1:] if float(t) == 0 else t.replace("-", "−")


def fp(p):
    return "P < 0.001" if p < 0.001 else f"P = {p:.3f}"


def A(m, df=None):
    r = (perf if df is None else df).loc[m]
    return f"{r.test_auroc:.3f} (95% CI {r.test_auroc_lo:.3f}–{r.test_auroc_hi:.3f})"


def dref(m, df=None):
    r = (perf if df is None else df).loc[m]
    return f"{sg(r.d_auroc_vs_ref)}; 95% CI {sg(r.d_lo)} to {sg(r.d_hi)}; {fp(r.d_p)}"


def crow(a, b, df=None):
    d = cmp_ if df is None else df
    return d[(d.a == a) & (d.b == b)].iloc[0]


def C(a, b, df=None):
    r = crow(a, b, df)
    return f"{sg(r.d_auroc)}; 95% CI {sg(r.lo)} to {sg(r.hi)}; {fp(r.p)}"


def sig(m, df=None):
    """'significantly better than', 'significantly worse than' or 'not significantly different from' the reference."""
    r = (perf if df is None else df).loc[m]
    if r.d_p >= 0.05:
        return "not significantly different from"
    return "significantly better than" if r.d_auroc_vs_ref > 0 else "significantly worse than"


def better(a, b, df=None):
    r = crow(a, b, df)
    return r.p < 0.05 and r.d_auroc > 0


def better_ref(m, df=None):
    r = (perf if df is None else df).loc[m]
    return r.d_p < 0.05 and r.d_auroc_vs_ref > 0


# ---- key numbers ------------------------------------------------------------------------------------------------------
N = int(oc.loc["All", "All"])
n_rec = int(oc.loc["recovered", "All"])
nd, nt, ed, et = summ["n_dev"], summ["n_test"], summ["recovered_dev"], summ["recovered_test"]
Nc, nrc = int(occ.loc["All", "All"]), int(occ.loc["recovered", "All"])
urine_helps, t0_helps, t0_beyond = better("M2", "M1"), better("M3", "M1"), better("M4", "M2")
t0_tab = better("M7", "M6") or better("M10", "M9")
zs_worse = perf.loc["M8"].d_p < 0.05 and perf.loc["M8"].d_auroc_vs_ref < 0
fm_better = [m for m in ["M6", "M9"] if better_ref(m)]
fm_diff = crow("M9", "M6")
pre_adm = t1[t1.Characteristic.str.startswith("Pre-admission")]["Overall"].iloc[0].split("(")[1].rstrip(")")
mi_pct = t1[t1.Characteristic.str.startswith("Acute myocardial")]["Overall"].iloc[0].split("(")[1].rstrip(")")
sep_pct = t1[t1.Characteristic.str.startswith("Sepsis")]["Overall"].iloc[0].split("(")[1].rstrip(")")
n_elig = asm["n_at_risk_eligible"]
agr = asm["composite_vs_cr7_agreement"]                     # outer key: day-7 creatinine endpoint; inner: composite
both_n = sum(sum(v.values()) for v in agr.values())
fl = asm["fluid_by_period"]
cb = t1[t1.Characteristic.str.startswith("Cumulative fluid")].iloc[0]
cb_dev, cb_test = (float(cb[c].split(" ")[0]) for c in ("Development (≤2016)", "Test (≥2017)"))


def t0_sentence():
    """Plain statement of the t0-alpha result (reviewer: state the negative finding plainly)."""
    if not t0_helps and not t0_tab:
        s = ("Zero-shot t0-alpha forecasts did not improve prediction: added to logistic regression or to the tabular "
             "foundation models, they did not increase discrimination")
    elif t0_helps and not t0_tab:
        s = ("Zero-shot t0-alpha forecasts slightly improved logistic regression but added nothing to the tabular "
             "foundation models")
    else:
        s = "Zero-shot t0-alpha forecasts added modest information"
    s += (", and the stand-alone zero-shot score discriminated worse than the reference model." if zs_worse else
          ", and the stand-alone zero-shot score did not outperform the reference model.")
    return s


def nb(y, risk, t):
    """Net benefit of acting on patients with risk >= t (risk = predicted probability of non-recovery)."""
    tp, fp_ = ((risk >= t) & (y == 1)).mean(), ((risk >= t) & (y == 0)).mean()
    return tp - fp_ * t / (1 - t)


y_nr = 1 - npz["y"]                                   # non-recovery
NB = {t: {m: nb(y_nr, 1 - npz[m], t) for m in ("M1", "M6", "M9")} | {"all": nb(y_nr, np.ones_like(y_nr), t)}
      for t in (0.2, 0.4)}

D_ = Doc(body_pt=12)
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402

_sp = D_.doc.sections[0]._sectPr                       # continuous line numbers (for reviewers)
_ln = OxmlElement("w:lnNumType")
_ln.set(qn("w:countBy"), "1"); _ln.set(qn("w:restart"), "continuous")
_after = [c for c in _sp if c.tag in {qn(t) for t in ("w:pgNumType", "w:cols", "w:formProt", "w:vAlign", "w:noEndnote",
                                                      "w:titlePg", "w:textDirection", "w:bidi", "w:rtlGutter",
                                                      "w:docGrid")}]
(_after[0].addprevious(_ln) if _after else _sp.append(_ln))
D_.cite = cite
para, h1, h2 = D_.para, D_.h1, D_.h2
WC, cur = {}, [None]


def P_(text, **kw):
    if cur[0]:
        WC[cur[0]] = WC.get(cur[0], 0) + len(re.sub(r"\[\[[^\]]+\]\]|\*\*|\^|_", " ", text).split())
    return para(text, **kw)


# ---- title page -------------------------------------------------------------------------------------------------------
TITLE = ("Hourly Urine Output and Foundation Models for Predicting Kidney Recovery after Acute Kidney Injury in "
         "Critically Ill Adults: A Landmark Cohort Study")
CEN = WD_ALIGN_PARAGRAPH.CENTER
for _ in range(2):
    para("")
para(f"**{TITLE}**", size=16, align=CEN)
para("")
para("Running title: Predicting kidney recovery after AKI in the ICU", size=11, align=CEN)
para("")
para("Benedikt Marahrens^1,2^, Noa Zeiß^1,2^, Oliver Ritter^1,2^, Daniel Patschan^1,2^, Stefan Erfurt^1,2^", align=CEN)
para("^1^University Hospital Brandenburg an der Havel, Internal Medicine 1, Brandenburg an der Havel, Germany", size=11,
     space_after=0)
para("^2^Brandenburg Medical School Theodor Fontane, Neuruppin, Germany", size=11)
para("")
para("**Correspondence:** Dr. med. Benedikt Marahrens, M. Sc., University Hospital Brandenburg an der Havel, Internal "
     "Medicine 1, Hochstr. 29, 14770 Brandenburg, Germany. Telephone: 0049 3381 41 1521; fax: 0049 3381 41 1509; "
     "e-mail: b.marahrens@uk-brandenburg.de", size=11)
WCP = para("Word count: [filled in below]", size=11)
D_.doc.add_page_break()

# ---- abstract ---------------------------------------------------------------------------------------------------------
h1("Abstract")
cur[0] = "abstract"
P_("**Background:** Many critically ill patients with acute kidney injury (AKI) do not recover within a week. Whether "
   "hourly urine-output trajectories and foundation models improve early prediction of recovery is unknown.")
P_("**Methods:** In MIMIC-IV, we included adults whose AKI persisted 48 hours after onset in the ICU (landmark). The "
   "primary outcome was creatinine-based recovery at day 7: alive, free of kidney replacement therapy and last "
   "creatinine <1.5 times baseline, using ICU and ward values. We compared a reference logistic regression with models "
   "adding urine features or zero-shot forecasts of the time-series foundation model t0-alpha, XGBoost, and the "
   "tabular foundation models TabPFN and Mitra. Models were developed on admissions up to 2016 and tested on later "
   "admissions" + (" and in the multicentre eICU database." if HAS_EXT else "."))
P_(f"**Results:** Of {th(N)} patients, {th(n_rec)} ({pc(n_rec / N)}) recovered. In the test set (n = {th(nt)}), the "
   f"reference model reached an area under the ROC curve (AUROC) of {perf.loc['M1'].test_auroc:.2f}, urine features "
   f"{perf.loc['M2'].test_auroc:.2f} ({fp(perf.loc['M2'].d_p)}), t0-alpha features {perf.loc['M3'].test_auroc:.2f} "
   f"({fp(perf.loc['M3'].d_p)}), TabPFN {perf.loc['M6'].test_auroc:.2f} and Mitra {perf.loc['M9'].test_auroc:.2f}. "
   f"The t0-alpha zero-shot probability reached {perf.loc['M8'].test_auroc:.2f}. Adding t0-alpha features "
   + ("improved" if better("M7", "M6") else "did not improve")
   + f" TabPFN (ΔAUROC {sg(crow('M7', 'M6').d_auroc)}; {fp(crow('M7', 'M6').p)})."
   + (f" In eICU (n = {th(sext7['n_test'])}), the reference reached {ext7.loc['M1'].test_auroc:.2f} and TabPFN "
      f"{ext7.loc['M6'].test_auroc:.2f}." if HAS_EXT else ""))
concl = (t0_sentence() + " "
         + ("Tabular foundation models discriminated better than logistic regression, but the gain was modest."
            if fm_better else "Tabular foundation models did not clearly outperform logistic regression."))
P_("**Conclusions:** Creatinine-based kidney recovery after persistent AKI was moderately predictable at 48 hours. "
   + concl)
cur[0] = None
para("**Keywords:** acute kidney injury; kidney recovery; critical illness; urine output; foundation model; "
     "prediction model", size=11)
KP = [("Zero-shot time-series foundation-model forecasts added little to logistic regression and nothing to tabular "
       "foundation models." if t0_helps and not t0_tab else
       "Zero-shot time-series foundation-model forecasts did not improve the prediction of kidney recovery."
       if not t0_helps and not t0_tab else
       "Zero-shot time-series foundation-model forecasts added modest information to the prediction of kidney recovery."),
      (f"TabPFN predicted creatinine-based recovery at day 7 better than logistic regression (AUROC "
       f"{perf.loc['M6'].test_auroc:.2f} vs {perf.loc['M1'].test_auroc:.2f})"
       + (", also in eICU." if HAS_EXT and ext7.loc["M6"].d_p < 0.05 and ext7.loc["M6"].d_auroc_vs_ref > 0 else ".")
       if better_ref("M6") else
       "Tabular foundation models did not predict creatinine-based recovery better than logistic regression."),
      ("Hourly urine-output features improved the prediction of a urine-defined endpoint but not of creatinine-based "
       "recovery." if better("M2", "M1", ccm) and not urine_helps else
       "Hourly urine-output features " + ("improved" if urine_helps else "did not improve")
       + " the prediction of creatinine-based recovery.")]
for k in KP:
    assert len(k) <= 140, (len(k), k)
h2("Key Points")
for k in KP:
    para(f"•  {k}", size=11)
D_.doc.add_page_break()

# ---- introduction -----------------------------------------------------------------------------------------------------
h1("Introduction")
cur[0] = "main"
P_("Acute kidney injury (AKI) affects more than half of patients in intensive care units (ICUs) and is associated "
   "with higher mortality, longer stays and later chronic kidney disease.[[hoste,kellum_rev]] Its course varies "
   "widely: some patients recover within days, others progress to acute kidney disease or need kidney replacement "
   "therapy (KRT).[[adqi,kellum_rec]] The Acute Disease Quality Initiative distinguishes rapid reversal, persistent "
   "AKI and acute kidney disease, in which kidney dysfunction lasts beyond seven days.[[adqi]] Recognising early which "
   "patients will not recover could support decisions on nephrology referral, drug dosing, avoidance of nephrotoxins "
   "and follow-up after discharge. Published prognostic models for AKI outcomes, however, show moderate "
   "discrimination and are rarely validated externally.[[haredasht,lin]]")
P_("Urine output is measured hourly in the ICU, and oliguria carries prognostic information beyond serum "
   "creatinine.[[kellum_uo]] The urinary response to furosemide predicts progression of AKI.[[fst,koyner]] Most "
   "prediction models condense these dense trajectories into a few summary numbers. Foundation models offer new "
   "options: time-series foundation models such as t0-alpha produce probabilistic forecasts for unseen series without "
   "task-specific training,[[t0]] and tabular foundation models such as TabPFN and Mitra learn in context from "
   "tabular data.[[tabpfn,mitra]] Whether these models improve the prediction of kidney recovery has not been studied.")
P_("We therefore asked, in critically ill adults whose AKI persisted 48 hours after onset, whether (1) features of the "
   "hourly urine-output trajectory, (2) zero-shot forecasts of urine output and creatinine by t0-alpha and (3) tabular "
   "foundation models improve the prediction of kidney recovery at day 7 beyond a creatinine-based reference model. "
   "A companion analysis, in preparation, applies the same design to patients with acute myocardial infarction.")

# ---- methods ----------------------------------------------------------------------------------------------------------
h1("Methods")
h2("Study design and data source")
P_("This retrospective landmark prognostic study used MIMIC-IV version 3.1, which contains de-identified records of "
   "patients admitted to the ICUs of a tertiary hospital in Boston, USA, from 2008 to 2022.[[mimic4]] Data were "
   "harmonised with the open-source reprodICU framework.[[reprodicu]] Reporting follows the TRIPOD+AI "
   "statement.[[tripod]] "
   + ("External validation used the multicentre eICU Collaborative Research Database (US hospitals, 2014–2015), "
      "processed with the same pipeline.[[eicu]] " if HAS_EXT else "")
   + "Use of these de-identified public databases is covered by the approvals of the data provider; individual "
   "consent was not required. All data were processed locally. The research questions, models and comparisons were "
   "planned in the study proposal before the analysis, but the protocol was not registered. Patients and the public "
   "were not involved in the design or conduct of this study.")
P_("The cohort overlaps with that of our companion analysis of AKI after myocardial infarction (Marahrens B, et "
   f"al., unpublished data): {th(asm['overlap_with_mi_cohort'])} patients of the present cohort are also included "
   "there. Both "
   "analyses used the same predictors, models and code; the present study addresses the general ICU population.")
h2("Study population")
P_("We included adults (≥18 years) with an ICU stay, regardless of admission diagnosis. We excluded patients with "
   "kidney failure, chronic dialysis or a kidney transplant; nephrostomy or bladder irrigation; and missing or "
   "implausible weight (<30 or >300 kg). Only the first ICU stay with AKI of each patient was used.")
h2("AKI onset, baseline creatinine and landmark")
P_("AKI was defined by KDIGO creatinine and urine-output criteria.[[kdigo]] Hourly urine output (ml/kg/h) was derived "
   "by spreading each recorded volume over the interval since the previous record (at most six hours) and dividing by "
   "admission weight. Hours without a record were treated as missing and could not contribute to an oliguria "
   "criterion. The urine criteria were <0.5 ml/kg/h for ≥6 hours (stage 1), ≥12 hours (stage 2), and <0.3 ml/kg/h for "
   "≥24 hours or anuria for ≥12 hours (stage 3). Baseline creatinine was the lowest value 7–365 days before hospital "
   "admission; otherwise the lowest value from hospital admission to AKI onset. AKI onset (t0) was the first time in "
   "the ICU at which a creatinine criterion (increase ≥0.3 mg/dl within 48 hours or ≥1.5 times baseline) or a urine "
   "criterion was met. The prediction time (landmark, L) was 48 hours after t0. Patients were eligible if AKI "
   "persisted at L (any KDIGO stage), they were alive, had not received KRT and were still in the ICU. We excluded "
   "patients with bladder irrigation or nephrostomy output in the predictor window and those with <80% of hours with "
   "urine data between t0 and L, because their urine predictors could not be derived reliably.")
h2("Outcomes")
P_("The primary outcome was creatinine-based kidney recovery at a fixed day 7 after t0: alive at day 7, no KRT between "
   "L and day 7, and last creatinine between L and day 7 <1.5 times baseline.[[adqi]] Creatinine values came from the "
   "ICU and from all hospital laboratory measurements during the stay, so the endpoint could be assessed after ICU "
   "discharge. Deaths in the ICU, in hospital and, in MIMIC-IV, after discharge were counted; KRT included ICU records "
   "and ward procedure codes. Death and KRT counted as non-recovery. Patients discharged alive before day 7 were "
   "classified by their last in-hospital creatinine.")
P_("The secondary outcome was a composite endpoint that also required the absence of a "
   "KDIGO urine criterion in the last 24 hours. Because urine output is recorded only in the ICU, it was assessed at "
   "the earlier of day 7 and ICU discharge. We chose the creatinine endpoint as primary for three reasons: the composite "
   "was assessed at different times in different patients, missing urine hours cannot trigger oliguria, and urine "
   "predictors would partly predict their own continuation. To test robustness, we repeated the analyses with missing "
   "outcomes counted as recovered, with urine output per ideal body weight (Devine formula), restricted to patients "
   "with ≥80% urine-output coverage in the last 24 hours, and with a baseline back-calculated from an eGFR of 75 "
   "ml/min/1.73 m² (CKD-EPI 2021[[inker]]) when no pre-admission value was available.")
h2("Predictors, foundation models and prediction models")
P_("The reference logistic regression (M1) contained KDIGO stage at L, log creatinine at L, creatinine slope, baseline "
   "eGFR and age. M2 added three urine features (mean urine output and hours <0.5 ml/kg/h in the 24 hours before L, "
   "urine slope over the last 24 hours). The full tabular set (42 variables) added urine output in 6-hour blocks, "
   "oliguria and anuria hours, diuretic dose and response, vasopressor and inotrope hours, fluid balance, mean "
   "arterial pressure and laboratory values at L. Missing predictor values were imputed with development-set medians "
   "for logistic regression; the other models handle missing values natively.")
P_("t0-alpha (about 102 million parameters; Apache 2.0 licence) was used zero-shot.[[t0]] The hourly context from "
   "t0 − 24 hours to L contained urine output and creatinine as forecast targets and diuretic, vasopressor and "
   "inotrope exposure, net fluid balance and mean arterial pressure as covariates, with their future values set to "
   "missing. From the quantile forecasts we derived the probability that creatinine at day 7 would be <1.5 times "
   "baseline, the mean probability that hourly urine output would exceed 0.5 ml/kg/h in the last 24 hours and the log "
   "forecast creatinine ratio (added to M1 in M3, to M2 in M4, to TabPFN in M7 and to Mitra in M10). For the primary "
   "endpoint, the zero-shot score (M8) was the forecast probability of creatinine <1.5 times baseline, without fitted "
   "parameters. For the composite endpoint, M8 was the product of the creatinine and urine probabilities. The product "
   "assumes that the two forecasts are independent, which they are not, because both reflect kidney function; it is "
   "therefore a ranking score, not a probability, and was evaluated by discrimination only. XGBoost (M5) was tuned by "
   "five-fold cross-validation; TabPFN 2.5 (M6, M7)[[tabpfn]] and Mitra 1.1 (M9, M10)[[mitra]] were used with "
   "default settings and without fine-tuning.")
h2("Validation and statistical analysis")
P_("Data were split temporally. MIMIC-IV shifts dates and reports the admission period only as three-year anchor-year "
   "groups; reprodICU derives an approximate admission year from the midpoint of this group, so the split is "
   f"approximate near its boundary. Admissions up to 2016 formed the development set (n = {th(nd)}; {th(ed)} "
   f"recoveries) and later admissions the test set (n = {th(nt)}; {th(et)} recoveries).")
if ss:
    P_(f"We assessed the sample size with the criteria of Riley et al.[[riley]] Assuming a C statistic of "
       f"{ss['anticipated_c']:.2f} (Cox-Snell R² {ss['anticipated_r2cs']:.3f}, derived as described by Riley et "
       f"al.[[riley_c]]) and an outcome proportion of {ss['outcome_proportion']:.2f}, the reference model (5 parameters) "
       f"required {th(ss['reference_LR']['n_required'])} patients, the largest logistic model "
       f"({ss['largest_LR']['parameters']} parameters) {th(ss['largest_LR']['n_required'])} and a model with all "
       f"{ss['full_tabular_set']['parameters']} tabular predictors {th(ss['full_tabular_set']['n_required'])}; the "
       f"development set contained {th(ss['n_dev_available'])} patients.")
P_(f"Repeated cross-validation (10 times five-fold) of the development set was the primary internal validation for all "
   f"models. For the logistic models, we also report Harrell's bootstrap optimism correction ({summ['n_boot']} "
   "replicates).[[steyerberg]] We did not apply it to the tabular foundation models, because in-context learners "
   "that see duplicated rows of a bootstrap sample can recall them, which invalidates the optimism estimate. In the "
   "test set we report the AUROC with percentile bootstrap 95% confidence intervals (2,000 replicates), the area under "
   "the precision-recall curve, the Brier score and scaled Brier score, calibration intercept and slope[[calster]] "
   "and decision curves.[[vickers]] The intended use is to identify, at 48 hours, patients at high risk of "
   "non-recovery for nephrology consultation, closer monitoring and follow-up after discharge. Decision curves "
   "therefore show net benefit for non-recovery; we considered risk thresholds of 10–50% clinically plausible for "
   "these low-risk actions. Planned paired comparisons used the paired bootstrap; two-sided P values are twice the "
   "smaller proportion of bootstrap differences on either side of zero. We report performance by sex, ethnicity and "
   "type of baseline creatinine, the logistic regression equations and missing data per predictor (Supplementary "
   "Material). Continuous variables were assessed by visual inspection of histograms and, being mostly skewed, are "
   "summarised as median (interquartile range); Table 1 is descriptive and has no P values. P < 0.05 (two-sided) was "
   "considered significant. We also measured the accuracy of the t0-alpha forecasts after L against a persistence "
   "forecast."
   + (" For external validation, all models were refitted on all MIMIC-IV patients with the same settings and applied "
      "unchanged to eICU patients selected with the same criteria. eICU provides no pre-admission creatinine and no "
      "ward laboratory values, so the baseline was the lowest value from hospital admission to AKI onset and "
      "creatinine was assessed up to ICU discharge; deaths after hospital discharge are not recorded. KRT was "
      "identified from charted treatment entries. Hospital-level AUROCs (hospitals with ≥5 patients with and without "
      "recovery) were summarised with a DerSimonian-Laird random-effects model on the logit scale, with a 95% "
      "prediction interval." if HAS_EXT else ""))

# ---- results ----------------------------------------------------------------------------------------------------------
h1("Results")
h2("Study population")
excl_irr = F("at risk at the 48-h") - F("after excluding bladder irrigation")
excl_cov = F("after excluding bladder irrigation") - F("after excluding <80%")
P_(f"Of {th(F('after excluding missing ICU'))} eligible ICU stays, {th(F('first ICU stay'))} patients developed AKI "
   f"in the ICU. By the 48-hour landmark, {th(F('not at risk at landmark: died'))} had died, "
   f"{th(F('not at risk at landmark: rrt'))} had started KRT, {th(F('not at risk at landmark: left'))} had left the "
   f"ICU and {th(F('not at risk at landmark: recovered'))} had recovered; {th(F('at risk'))} had persistent AKI. We "
   f"excluded {th(excl_irr)} patients with bladder irrigation or nephrostomy output and {th(excl_cov)} with <80% "
   f"urine-output coverage, leaving {th(n_elig)}. The primary endpoint could be assessed in {th(N)} "
   f"({pc(N / n_elig)}); the {th(asm['missing_cr7'])} others had no creatinine after the landmark, "
   f"{th(asm['missing_cr7_hosp_discharge_before_day7'])} of them because they left hospital early (Figure 1). Median "
   f"age was {float(t1.iloc[1]['Overall'].split(' ')[0]):g} years; {sep_pct}% had a sepsis code and {mi_pct}% acute myocardial "
   "infarction (Table 1).")
hrs = asm["cr7_hours_last_value_before_day7"]
P_(f"Before day 7, {th(asm['icu_discharge_before_day7'])} patients ({pc(asm['icu_discharge_before_day7'] / n_elig)}) "
   f"left the ICU and {th(asm['hosp_discharge_before_day7_alive'])} "
   f"({pc(asm['hosp_discharge_before_day7_alive'] / n_elig)}) left hospital alive. The last creatinine before day 7 "
   f"came from ward laboratories in {th(asm['cr7_last_value_from_ward'])} patients and was measured a median of "
   f"{hrs[0]:.0f} hours (IQR {hrs[1]:.0f}–{hrs[2]:.0f}) before day 7. At day 7, {th(n_rec)} patients "
   f"({pc(n_rec / N)}) had recovered; non-recovery was due to death in {th(oc.loc['death', 'All'])} "
   f"({pc(oc.loc['death', 'All'] / N)}), KRT in {th(oc.loc['rrt', 'All'])} ({pc(oc.loc['rrt', 'All'] / N)}) and "
   f"persistent creatinine elevation in {th(oc.loc['creatinine', 'All'])} ({pc(oc.loc['creatinine', 'All'] / N)}). "
   f"In-hospital mortality was {pc(mort['hosp_death_overall'])}. Patients who recovered had lower creatinine, urea "
   "nitrogen and lactate at the landmark and less often had stage 3 AKI (Table 1).")
P_(f"The composite endpoint could be assessed in {th(Nc)} patients, of whom {th(nrc)} ({pc(nrc / Nc)}) recovered; "
   f"in {th(asm['composite_assessed_at_icu_discharge'])} ({pc(asm['composite_assessed_at_icu_discharge'] / Nc)}) it "
   f"was assessed at ICU discharge rather than at day 7. Of the {th(both_n)} patients with both endpoints, "
   f"{th(agr['1.0']['0.0'])} met the creatinine criterion for recovery at day 7 but not the composite, mostly because "
   f"of a urine criterion before ICU discharge; {th(agr['0.0']['1.0'])} showed the reverse. Median net fluid balance "
   f"from t0 − 24 hours to L was lower in the test period ({th(cb_test)} versus {th(cb_dev)} ml). Urine output was "
   f"similar, and the difference came from documented intravenous intake (mean difference "
   f"{th(fl['largest_mean_intake_drop_items_dev_minus_test_ml']['Fluid intake intravascular'])} ml), which suggests a "
   "change in charting rather than in fluid therapy.")
h2("Prediction of the primary endpoint")
lr_boot = perf.loc[["M1", "M2", "M3", "M4"]].dev_corrected
txt = (f"In repeated cross-validation of the development set, AUROCs ranged from {perf.dev_cv.min():.2f} to "
       f"{perf.dev_cv.max():.2f} (Table 2); optimism-corrected AUROCs of the logistic models (Harrell bootstrap, "
       f"{summ['n_boot']} replicates) were "
       f"{lr_boot.min():.2f}–{lr_boot.max():.2f}. In the test set, the reference model reached {A('M1')}. Urine "
       f"features were {sig('M2')} the reference ({dref('M2')}), and t0-alpha features were {sig('M3')} it "
       f"({dref('M3')}); t0-alpha features {'added' if t0_beyond else 'did not add'} discrimination beyond urine "
       f"features ({C('M4', 'M2')}). XGBoost reached {A('M5')}, TabPFN {A('M6')} and Mitra {A('M9')}; compared with "
       f"the reference, the differences were {sg(perf.loc['M5'].d_auroc_vs_ref)} ({fp(perf.loc['M5'].d_p)}), "
       f"{sg(perf.loc['M6'].d_auroc_vs_ref)} ({fp(perf.loc['M6'].d_p)}) and {sg(perf.loc['M9'].d_auroc_vs_ref)} "
       f"({fp(perf.loc['M9'].d_p)}). ")
txt += (f"Mitra and TabPFN did not differ significantly ({C('M9', 'M6')})." if fm_diff.p >= 0.05 else
        f"Mitra discriminated slightly {'better' if fm_diff.d_auroc > 0 else 'worse'} than TabPFN ({C('M9', 'M6')}).")
P_(txt)
P_(f"Adding t0-alpha features {'improved' if better('M7', 'M6') else 'did not improve'} TabPFN ({C('M7', 'M6')}) "
   f"and {'improved' if better('M10', 'M9') else 'did not improve'} Mitra ({C('M10', 'M9')}). The t0-alpha "
   f"zero-shot probability of creatinine <1.5 times baseline reached {A('M8')} and was {sig('M8')} the reference "
   f"({dref('M8')}).")
nb2, nb4 = NB[0.2], NB[0.4]
P_(f"Calibration slopes in the test set ranged from {perf.cal_slope.min():.2f} to {perf.cal_slope.max():.2f} and "
   f"calibration intercepts from {sg(perf.cal_intercept.min(), 2)} to {sg(perf.cal_intercept.max(), 2)}; scaled "
   f"Brier scores ranged from {perf.scaled_brier.min():.2f} to {perf.scaled_brier.max():.2f} (Table 2, Figure 2B). "
   f"Decision curves for non-recovery are shown in Figure 2C. At a risk threshold of 20%, net benefit was "
   f"{nb2['M1']:.3f} for the reference model, {nb2['M6']:.3f} for TabPFN and {nb2['all']:.3f} for referring all "
   f"patients; at 40%, it was {nb4['M1']:.3f}, {nb4['M6']:.3f} and {nb4['all']:.3f}.")
if fair is not None:
    fs = fair.set_index(["variable", "group"])
    rng_ = lambda m: f"{fair[m].min():.2f} to {fair[m].max():.2f}"  # noqa: E731
    pre = fs.loc[("baseline", "pre-admission")] if ("baseline", "pre-admission") in fs.index else None
    P_(f"Across subgroups by sex, ethnicity and type of baseline creatinine, test AUROCs ranged from {rng_('M1')} for "
       f"the reference model and from {rng_('M6')} for TabPFN (Supplementary Table S5)."
       + (f" In the {th(pre.n)} test patients with a pre-admission baseline, the reference model reached "
          f"{pre.M1:.3f}, urine features {pre.M2:.3f}, t0-alpha features {pre.M3:.3f} and TabPFN {pre.M6:.3f}."
          if pre is not None else ""))
h2("Secondary endpoint and sensitivity analyses")
P_(f"For the composite endpoint ({th(scm['recovered_test'])} of {th(scm['n_test'])} test patients recovered), the "
   f"reference model reached {A('M1', pcm)}, urine features {pcm.loc['M2'].test_auroc:.3f} "
   f"({fp(pcm.loc['M2'].d_p)}), t0-alpha features {pcm.loc['M3'].test_auroc:.3f} ({fp(pcm.loc['M3'].d_p)}), TabPFN "
   f"{pcm.loc['M6'].test_auroc:.3f} ({fp(pcm.loc['M6'].d_p)}) and Mitra {pcm.loc['M9'].test_auroc:.3f} "
   f"({fp(pcm.loc['M9'].d_p)}); the zero-shot product score reached {pcm.loc['M8'].test_auroc:.3f} (Table 3).")
SP = {suf: p for _, suf, p, _ in SENS}
if len(SP) == 7:
    imp7, bc, cimp, ibw_, cov = (SP[k] for k in (f"{P7}_imp", "_all_bc_cr7", f"{T}_recovery_imp", f"{T}_recovery_ibw",
                                                 f"{T}_recovery_cov80"))
    bc_n = [x for x in SENS if x[1] == "_all_bc_cr7"][0][3]["n_test"]
    sens_word = lambda r: "significantly improved" if (r.d_p < 0.05 and r.d_auroc_vs_ref > 0) else "did not improve"  # noqa: E731
    P_(f"Counting missing outcomes as recovered changed the reference AUROC by "
       f"{abs(imp7.loc['M1'].test_auroc - perf.loc['M1'].test_auroc):.3f} for the primary and "
       f"{abs(cimp.loc['M1'].test_auroc - pcm.loc['M1'].test_auroc):.3f} for the composite endpoint (Table 5). With a "
       "back-calculated baseline, more patients met the AKI criteria and the cohort changed "
       f"(test set n = {th(bc_n)}); all AUROCs were higher (reference {bc.loc['M1'].test_auroc:.3f}, TabPFN "
       f"{bc.loc['M6'].test_auroc:.3f}), but urine features {sens_word(bc.loc['M2'])} the reference model "
       f"({fp(bc.loc['M2'].d_p)}), t0-alpha features {sens_word(bc.loc['M3'])} it ({fp(bc.loc['M3'].d_p)}) and TabPFN "
       f"{'remained' if bc.loc['M6'].d_p < 0.05 and bc.loc['M6'].d_auroc_vs_ref > 0 else 'was not'} better "
       f"({fp(bc.loc['M6'].d_p)}). Measuring urine output per ideal body weight changed the composite outcome in "
       f"{th(asm['composite_changed_by_ibw'])} patients; urine features then {sens_word(ibw_.loc['M2'])} the reference "
       f"model ({fp(ibw_.loc['M2'].d_p)}). Restricting the composite to patients with ≥80% urine coverage in the last "
       f"24 hours gave a reference AUROC of {cov.loc['M1'].test_auroc:.3f} and urine features "
       f"{cov.loc['M2'].test_auroc:.3f} ({fp(cov.loc['M2'].d_p)}).")
h2("Accuracy of the t0-alpha forecasts")
cr_, uo_ = fa.loc["creatinine (mg/dl)"], fa.loc["urine output (ml/kg/h)"]
P_(f"After the landmark, the median t0-alpha creatinine forecast had a mean absolute error of {cr_.mae_t0:.2f} mg/dl "
   f"versus {cr_.mae_persistence:.2f} mg/dl for carrying the last value forward, with {pc(cr_.coverage_80, 0)} of "
   f"observed values inside the 80% forecast interval. For urine output, the error was {uo_.mae_t0:.2f} versus "
   f"{uo_.mae_persistence:.2f} ml/kg/h ({pc(uo_.coverage_80, 0)} coverage). Mean forecast and observed trajectories "
   "are shown in Figure 3 and the zero-shot probability by outcome in Figure 4.")
if HAS_EXT:
    h2("External validation")

    def ed_(m, df):
        r = df.loc[m]
        return f"{sg(r.d_auroc_vs_ref)}; 95% CI {sg(r.d_lo)} to {sg(r.d_hi)}; {fp(r.d_p)}"

    hm_txt = ""
    if hm7 is not None and "M1" in hm7.index:
        h1_ = hm7.loc["M1"]
        h6_ = hm7.loc["M6"] if "M6" in hm7.index else None
        hm_txt = (f" Across the {int(h1_.n_hospitals)} hospitals with enough events, the pooled reference AUROC was "
                  f"{h1_.pooled_auroc:.3f} (95% CI {h1_.ci_lo:.3f}–{h1_.ci_hi:.3f}; 95% prediction interval "
                  f"{h1_.pi_lo:.2f}–{h1_.pi_hi:.2f}; I² {100 * h1_.i2:.0f}%)"
                  + (f" and that of TabPFN {h6_.pooled_auroc:.3f} ({h6_.ci_lo:.3f}–{h6_.ci_hi:.3f}; prediction "
                     f"interval {h6_.pi_lo:.2f}–{h6_.pi_hi:.2f}; I² {100 * h6_.i2:.0f}%)" if h6_ is not None else "")
                  + " (Supplementary Table S9).")
    P_(f"In eICU, {th(sext7['n_test'])} patients from {n_hosp_ext} hospitals met the same criteria and had an "
       f"assessable primary endpoint; {th(sext7['recovered_test'])} ({sext7['recovered_test'] / sext7['n_test']:.0%}) "
       f"recovered (Table 4). With models trained on all {th(sext7['n_dev'])} MIMIC-IV patients, the reference model "
       f"reached {A('M1', ext7)}, urine features {ext7.loc['M2'].test_auroc:.3f} ({ed_('M2', ext7)}), t0-alpha "
       f"features {ext7.loc['M3'].test_auroc:.3f} ({ed_('M3', ext7)}), XGBoost {ext7.loc['M5'].test_auroc:.3f}, "
       f"TabPFN {ext7.loc['M6'].test_auroc:.3f} ({ed_('M6', ext7)}) and Mitra {ext7.loc['M9'].test_auroc:.3f} "
       f"({ed_('M9', ext7)}); the zero-shot probability reached {ext7.loc['M8'].test_auroc:.3f} "
       f"({fp(ext7.loc['M8'].d_p)} versus the reference). Calibration slopes ranged from {ext7.cal_slope.min():.2f} "
       f"to {ext7.cal_slope.max():.2f}.{hm_txt} For the composite endpoint ({th(sext['recovered_test'])} of "
       f"{th(sext['n_test'])} recovered), the reference model reached {A('M1', ext)} and TabPFN "
       f"{ext.loc['M6'].test_auroc:.3f} ({fp(ext.loc['M6'].d_p)}). The t0-alpha creatinine forecast error in eICU was "
       f"{fa_ext.loc['creatinine (mg/dl)'].mae_t0:.2f} versus {fa_ext.loc['creatinine (mg/dl)'].mae_persistence:.2f} "
       "mg/dl for persistence.")

# ---- discussion -------------------------------------------------------------------------------------------------------
h1("Discussion")
P_(f"In {th(N)} critically ill adults whose AKI persisted 48 hours after onset, {pc(n_rec / N, 0)} recovered by "
   f"creatinine criteria at day 7. A creatinine-based logistic regression reached a test AUROC of "
   f"{perf.loc['M1'].test_auroc:.2f}. "
   + ("Urine-trajectory features improved it modestly" if urine_helps else
      "Urine-trajectory features did not improve it")
   + ". " + t0_sentence() + " "
   + ("The tabular foundation models " + " and ".join(NAMES[m] for m in fm_better)
      + " discriminated better than logistic regression, but by a small margin"
      + (", and neither was clearly better than the other." if fm_diff.p >= 0.05 else ".")
      if fm_better else "Tabular foundation models were not significantly better than logistic regression."))
P_("Our findings agree with the high frequency and poor prognosis of AKI in the ICU[[hoste]] and with the close link "
   "between non-recovery and mortality.[[kellum_rec]] Systematic reviews have found moderate discrimination and "
   "scarce validation of prognostic models for AKI outcomes.[[haredasht,lin]] In MIMIC-IV, Zhao et al. predicted "
   "recovery after AKI with an AUROC of 0.83 using random forests, from the time of AKI diagnosis and with "
   "cross-validation only.[[zhao]] Models for persistent sepsis-associated AKI reached AUROCs of 0.76 in "
   "MIMIC-III[[luo]] and 0.87–0.93 in a multicohort study whose predictors included KRT and AKI stage.[[jiang]] The "
   "urinary biomarker CCL14 predicted persistent stage 3 AKI with an AUROC of 0.83 in the prospective RUBY "
   "study.[[ruby]] These figures are not directly comparable with ours: they refer to other prediction times, "
   "endpoints and populations, and our landmark excludes patients who had already recovered, died or started KRT, "
   "which removes the easiest cases. Our temporal validation also shows how performance shifts across "
   "periods.[[finlayson]] "
   + (f"In eICU, the reference model reached {ext7.loc['M1'].test_auroc:.2f} and TabPFN "
      f"{ext7.loc['M6'].test_auroc:.2f}"
      + (", so the advantage of the tabular foundation models was preserved in other hospitals. "
         if ext7.loc['M6'].d_p < 0.05 and ext7.loc['M6'].d_auroc_vs_ref > 0 else ". ") if HAS_EXT else "")
   + "Urine output adds information when AKI is diagnosed[[kellum_uo]] and the urinary response to furosemide "
   "predicts progression;[[fst,koyner]] "
   + ("in this broad ICU population, hourly urine trajectories still added a little information 48 hours after AKI "
      "onset." if urine_helps else "once AKI has persisted for 48 hours, however, creatinine level and kinetics carry "
      "most of the prognostic signal."))
P_("t0-alpha was pretrained on general time series and has no knowledge of creatinine kinetics or treatment effects. "
   + ("Its creatinine forecasts were less accurate than simply carrying the last value forward"
      if cr_.mae_t0 > cr_.mae_persistence else "Its creatinine forecasts were only slightly more accurate than "
      "carrying the last value forward")
   + f", and its 80% intervals covered only {pc(cr_.coverage_80, 0)} of observed creatinine values. Sparse creatinine "
   "measurements, unknown future treatments and urine output driven by diuretics and fluid strategy limit what a "
   "zero-shot forecaster can learn from 72 hours of context. The choice of endpoint also mattered. The composite "
   f"endpoint was assessed at ICU discharge in {pc(asm['composite_assessed_at_icu_discharge'] / Nc, 0)} of patients, "
   f"and it classified {pc(agr['1.0']['0.0'] / both_n, 0)} of patients with both endpoints as not recovered although "
   "creatinine had recovered by day 7, mostly because of oliguria before ICU discharge. "
   + ("Urine features improved the prediction of the composite endpoint but not of the creatinine endpoint, which "
      "suggests that much of their apparent value came from predicting the urine component of the outcome itself"
      + (", and their benefit disappeared when urine output was indexed to ideal body weight. "
         if len(SENS) == 7 and not (SP[f"{T}_recovery_ibw"].loc["M2"].d_p < 0.05) else ". ")
      if better("M2", "M1", ccm) and not urine_helps else "")
   + "A creatinine endpoint at a fixed time, with ward values, is easier to interpret and to reproduce.")
P_("Strengths include the landmark design, which aligns all patients at a common prediction time and avoids using "
   "information from after that time, but conditions on persistent AKI without death or KRT at 48 hours; a large "
   "cohort; planned comparisons; temporal " + ("and multicentre external " if HAS_EXT else "")
   + "validation; competing events handled as non-recovery; sensitivity analyses of the endpoint and baseline; "
   "assessment of calibration and clinical utility; and a reproducible pipeline based on harmonised open data.")
P_("This study has limitations. "
   + ("External validation in eICU covered an earlier period (2014–2015), lacked pre-admission and ward creatinine, "
      "and diuretic doses appeared under-recorded there. " if HAS_EXT else
      "All data came from a single US centre, and external validation is needed. ")
   + f"A pre-admission baseline creatinine was available in only {pre_adm}% of patients; an in-hospital minimum may "
   "misclassify recovery. A back-calculated baseline changed the cohort and raised all AUROCs, but not the comparisons "
   "between models. Patients discharged before day 7 "
   "were classified by their last in-hospital creatinine, and those without any creatinine after the landmark were "
   "excluded. Missing urine hours could not trigger oliguria, which may underestimate the urine criteria. The temporal "
   "split relies on approximate admission years, and charting of intravenous intake changed between periods. The "
   "protocol was not registered. t0-alpha was used zero-shot; fine-tuned or clinical-domain forecasting models might "
   "perform better. The TabPFN 2.5 weights are licensed for non-commercial use only, which would restrict clinical "
   "deployment of M6 and M7.")
P_("In conclusion, creatinine-based kidney recovery after persistent AKI in critically ill adults was moderately "
   f"predictable from routine ICU data at 48 hours. {concl} Future work should evaluate fine-tuned forecasting models, "
   "kidney biomarkers and functional tests in prospective multicentre cohorts, with endpoints assessed after ICU "
   "discharge.")
cur[0] = None

h1("Disclosures")
para("All authors declare no competing interests. [To be confirmed by all authors; complete the ICMJE/ASN disclosure "
     "forms in the submission system]")
h1("Funding")
para("This work received no funding.")
h1("Acknowledgments")
para("None.")
h1("Author Contributions")
para("[Draft in CRediT format — please confirm each author's roles] Conceptualization: B. Marahrens, S. Erfurt; "
     "Data curation: B. Marahrens; Formal analysis: B. Marahrens; Methodology: B. Marahrens, N. Zeiß; Software: "
     "B. Marahrens; Validation: N. Zeiß; Supervision: O. Ritter, D. Patschan, S. Erfurt; Writing – original draft: "
     "B. Marahrens, N. Zeiß, S. Erfurt; Writing – review & editing: B. Marahrens, N. Zeiß, O. Ritter, D. Patschan, S. Erfurt.")
h1("Data Sharing Statement")
para(("MIMIC-IV and eICU are" if HAS_EXT else "MIMIC-IV is") + " available to credentialed users from PhysioNet "
     "(https://physionet.org). The complete analysis code is provided in the Supplementary Material and will be "
     "available at https://github.com/awbene/aki-recovery-foundation-models (archived on Zenodo, DOI: [to be added]). "
     "Derived "
     "patient-level data cannot be shared under the PhysioNet data use agreement. Model licences: t0-alpha and Mitra, "
     "Apache 2.0; TabPFN code, Apache 2.0; TabPFN 2.5 weights, non-commercial licence (tabpfn-2.5-license-v1.1).")
h1("Use of Artificial Intelligence")
para("An AI assistant (Claude, Anthropic) was used to write analysis code and draft the manuscript under the authors' "
     "direction; no patient data were shared with the assistant. The authors checked all code, results and text and "
     "take full responsibility for the content. [Wording to be confirmed according to journal policy]")
h1("Supplementary Material")
para("Supplementary File (Word). Supplementary Methods, Supplementary Tables S1–S10 (paired comparisons, AKI-type "
     "subgroups, forecast accuracy, outcome categories, performance by sex, ethnicity and baseline, missing data, "
     "logistic regression equations, eICU hospital-level summary, sample size), Supplementary Figure S1 and the "
     "complete analysis code.")

h1("References")
for i, k in enumerate(order, 1):
    para(f"{i}. {REFS[k]}", size=10, space_after=3)
D_.doc.add_page_break()

# ---- tables -----------------------------------------------------------------------------------------------------------
h1("Tables")


def t1cell(x, first=False, integer=False):
    """Table 1 cell: integers in rows with any value >=10, thousands separators, true minus, 'to' for negative ranges."""
    x = str(x)
    if first:
        return x.replace(", median (IQR)", "").replace(", n (%)", "")
    m = re.fullmatch(r"(-?[\d.]+) \((-?[\d.]+)–(-?[\d.]+)\)", x)
    if m:                                               # median (IQR)
        v = [float(g) for g in m.groups()]
        f = (lambda z: f"{z:,.0f}") if integer else (lambda z: f"{z:.1f}")
        sep = " to " if min(v) < 0 else "–"
        return f"{f(v[0])} ({f(v[1])}{sep}{f(v[2])})".replace("-", "−")
    m = re.fullmatch(r"(\d+) \(([\d.]+)\)", x)
    if m:                                               # n (%)
        return f"{int(m.group(1)):,} ({m.group(2)})"
    return f"{int(x):,}" if x.isdigit() else x


def _row_int(r):
    nums = [abs(float(z)) for v in r[1:] for z in re.findall(r"-?\d+\.?\d*", str(v))]
    return "hours" in str(r[0]).lower() or (bool(nums) and max(nums) >= 10)


rows = [[t1cell(v, i == 0, _row_int(r)) for i, v in enumerate(r)] for r in t1.fillna("").itertuples(index=False)]
grp = [i for i, r in enumerate(rows) if r[1] == "" and r[0] != "n"]
D_.table(["Characteristic", "Overall", "Development (≤2016)", "Test (≥2017)", "Recovered at day 7",
          "Not recovered at day 7"], rows, [2.1, 0.88, 0.88, 0.88, 0.88, 0.88],
         "**Table 1.** Characteristics of critically ill adults with persistent AKI at the 48-hour landmark",
         footnote="Values are median (interquartile range) or n (%). Patients with an assessable primary endpoint; "
                  "recovery refers to creatinine-based recovery at day 7. Comorbidities from ICD-9-CM/ICD-10-CM codes "
                  "of the index hospital stay. AKI, acute kidney injury; eGFR, estimated glomerular filtration rate "
                  "(CKD-EPI 2021); ICU, intensive care unit; KDIGO, Kidney Disease: Improving Global Outcomes; L, "
                  "landmark; t0, AKI onset.", font=8, group_rows=grp)


def perf_rows(df):
    rows = []
    na = lambda v, f: "–" if pd.isna(v) else f(v)  # noqa: E731
    for m in df.index:
        r = df.loc[m]
        rows.append([f"{m} {NAMES[m]}", f"{r.dev_cv:.3f}",
                     f"{r.test_auroc:.3f} ({r.test_auroc_lo:.3f}–{r.test_auroc_hi:.3f})",
                     "Reference" if m == "M1" else f"{sg(r.d_auroc_vs_ref)} ({sg(r.d_lo)} to {sg(r.d_hi)})",
                     "" if m == "M1" else ("<0.001" if r.d_p < 0.001 else f"{r.d_p:.3f}"), f"{r.test_auprc:.3f}",
                     na(r.get("scaled_brier", np.nan), lambda v: f"{v:.3f}"),
                     na(r.cal_intercept, lambda v: sg(v, 2)), na(r.cal_slope, lambda v: f"{v:.2f}")])
    return rows


HDR = ["Model", "CV", "Test AUROC (95% CI)", "ΔAUROC vs M1 (95% CI)", "P", "AUPRC", "sBrier", "CITL", "Slope"]
W = [1.2, 0.42, 1.08, 1.47, 0.45, 0.5, 0.48, 0.45, 0.45]
FOOT = ("CV, development-set mean AUROC of 10 times repeated five-fold cross-validation (primary internal validation); "
        "optimism-corrected AUROCs of the logistic models are given in the text. Test confidence intervals and paired differences from 2,000 bootstrap replicates. AUPRC, area under the "
        "precision-recall curve; AUROC, area under the receiver operating characteristic curve; CITL, calibration "
        "intercept; LR, logistic regression; sBrier, scaled Brier score (1 minus the ratio of the Brier score to that "
        "of a model predicting the outcome prevalence); Slope, calibration slope.")
D_.table(HDR, perf_rows(perf), W, "**Table 2.** Performance for predicting creatinine-based kidney recovery at day 7 "
         "(primary endpoint; 48-hour landmark)",
         footnote=f"Development: admission year ≤2016 (n = {th(nd)}; {th(ed)} recoveries); test: ≥2017 (n = {th(nt)}; "
                  f"{th(et)} recoveries). M8 is the t0-alpha forecast probability of creatinine <1.5 times baseline "
                  "at day 7, without fitted parameters. " + FOOT, font=7)
D_.table(HDR, perf_rows(pcm), W, "**Table 3.** Performance for predicting the composite endpoint (secondary endpoint)",
         footnote=f"Composite: alive, no kidney replacement therapy, creatinine <1.5 times baseline and no KDIGO urine "
                  f"criterion in the last 24 hours, assessed at the earlier of day 7 and ICU discharge. Development: "
                  f"{th(scm['recovered_dev'])} of {th(scm['n_dev'])} recovered; test: {th(scm['recovered_test'])} of "
                  f"{th(scm['n_test'])}. M8 is the product of the creatinine and urine forecast probabilities, a "
                  "ranking score that is not a probability. " + FOOT, font=7)
if HAS_EXT:
    def ext_row(m):
        a_, b_ = ext7.loc[m], ext.loc[m]
        st = lambda r: ("*" if r.d_auroc_vs_ref > 0 else "†") if r.d_p < 0.05 else ""  # noqa: E731
        return [f"{m} {NAMES[m]}", f"{a_.test_auroc:.3f} ({a_.test_auroc_lo:.3f}–{a_.test_auroc_hi:.3f}){st(a_)}",
                "–" if pd.isna(a_.cal_slope) else f"{a_.cal_slope:.2f}",
                f"{b_.test_auroc:.3f} ({b_.test_auroc_lo:.3f}–{b_.test_auroc_hi:.3f}){st(b_)}",
                "–" if pd.isna(b_.cal_slope) else f"{b_.cal_slope:.2f}"]
    D_.table(["Model", "Primary endpoint: AUROC (95% CI)", "Cal. slope", "Composite: AUROC (95% CI)", "Cal. slope"],
             [ext_row(m) for m in perf.index], [2.0, 1.3, 0.6, 1.3, 0.6],
             "**Table 4.** External validation in eICU (48-hour landmark)",
             footnote=f"Models trained on all MIMIC-IV patients (n = {th(sext7['n_dev'])}). eICU: "
                      f"{th(sext7['recovered_test'])} of {th(sext7['n_test'])} patients recovered (primary endpoint) "
                      f"and {th(sext['recovered_test'])} of {th(sext['n_test'])} (composite). *Higher and †lower "
                      "AUROC than the reference model (paired bootstrap P < 0.05, 2,000 replicates). eICU has no "
                      "pre-admission or ward creatinine: baseline creatinine was the lowest value from hospital "
                      "admission to AKI onset, and creatinine was assessed up to ICU discharge. Cal., calibration.",
             font=8)
if len(SENS) > 1:
    MS = ["M1", "M2", "M3", "M6", "M9", "M8"]
    fsi = fair.set_index(["variable", "group"]) if fair is not None else None
    srows = []
    for lab, suf, p, s in SENS:
        srows.append([lab, f"{th(s['n_test'])} ({th(s['recovered_test'])})"] + [f"{p.loc[m].test_auroc:.3f}" for m in MS])
        if suf == P7 and fsi is not None and ("baseline", "pre-admission") in fsi.index:
            r = fsi.loc[("baseline", "pre-admission")]
            srows.append(["Primary, patients with a pre-admission baseline (subgroup)",
                          f"{th(r.n)} ({th(r.recovered)})"] + [f"{r[m]:.3f}" for m in MS])
    D_.table(["Analysis (test set)", "n (recovered)", "M1 Reference", "M2 + urine", "M3 + t0-alpha", "M6 TabPFN",
              "M9 Mitra", "M8 Zero-shot"], srows, [1.95, 0.95, 0.65, 0.6, 0.65, 0.6, 0.55, 0.6],
             "**Table 5.** Sensitivity analyses: test-set AUROC",
             footnote="Models refitted on the development set of each analysis; the subgroup row uses the models of the "
                      "primary analysis. Zero-shot: t0-alpha probability of creatinine <1.5 times baseline (creatinine "
                      "endpoints) or the product score (composite endpoints). Back-calculated baseline: creatinine "
                      "corresponding to an eGFR of 75 ml/min/1.73 m² (CKD-EPI 2021) when no pre-admission value was "
                      "available. Ideal body weight by the Devine formula where height was recorded, otherwise "
                      "admission weight. LR, logistic regression.", font=8)

# ---- figures ----------------------------------------------------------------------------------------------------------
h1("Figure legends")
STAR = "∗"                                       # asterisk operator: plain '*' pairs are parsed as bold markup
LEG = [
    (f"figure1_flow{P7}.png", "**Figure 1.** Selection of the study population. AKI, acute kidney injury; ICU, intensive "
     "care unit; KRT, kidney replacement therapy; LOS, length of stay."),
    (f"figure2_test_performance{P7}.png", f"**Figure 2.** Performance for the primary endpoint in the temporal test set "
     f"(n = {th(nt)}). (A) Receiver operating characteristic curves. (B) Calibration: mean predicted probability versus "
     "observed proportion recovered in deciles of predicted risk; the dotted line is perfect calibration. (C) Decision "
     "curves for identifying non-recovery (predicted risk = 1 − predicted probability of recovery): net benefit across "
     "risk thresholds compared with referring all or no patients; the shaded band marks the plausible threshold range "
     "of 10–50%. The legend (D) gives each model's test AUROC. The zero-shot probability has no fitted parameters and "
     "is shown in (A) only."),
    (f"figure3_trajectories{P7}.png", "**Figure 3.** Observed and forecast trajectories by outcome. Lines show the mean "
     "and shaded bands the 95% confidence interval of hourly urine output (A) and serum creatinine (B; last value "
     f"carried forward) in patients who recovered (n = {th(n_rec)}) and who did not (n = {th(N - n_rec)}) by the "
     "primary endpoint. Dashed lines show the mean t0-alpha median forecast made at the 48-hour landmark. Group means "
     "are shown instead of individual trajectories to protect patient privacy."),
    (f"figure4_zero_shot{P7}.png", "**Figure 4.** t0-alpha zero-shot probability of creatinine <1.5 times baseline at "
     "day 7 by outcome in the development (A) and test set (B). Individual data points are shown over violin plots; "
     "the white line represents the median. Group sample sizes are shown on the x-axis. Significance brackets indicate "
     f"the Mann-Whitney U test: {STAR}P < 0.05, {STAR * 2}P < 0.01, {STAR * 3}P < 0.001; ns, not significant."),
]
for _, leg in LEG:
    para(leg, size=11)
D_.doc.add_page_break()
h1("Figures")
for f, leg in LEG:
    D_.figure(FIG / f, leg.split(".")[0] + "." + leg.split(".")[1] + ".", width=6.5)

main_wc, abs_wc = WC.get("main", 0), WC.get("abstract", 0)
n_tab = 3 + int(HAS_EXT) + int(len(SENS) > 1)
WCP.text = ""
WCP.add_run(f"Word count: abstract {abs_wc}; main text {main_wc:,} (Introduction to Discussion). Tables: {n_tab}. "
            "Figures: 4.")
D_.save(OUT)
print(f"saved {OUT.name}: abstract {abs_wc} words, main text {main_wc} words, references {len(order)}")
