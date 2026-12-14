"""
Minimum sample size for model development (Riley et al., BMJ 2020; binary outcome), with the anticipated Cox-Snell R2
derived from an anticipated C statistic by simulation (Riley, Van Calster, Collins, Stat Med 2021).
Anticipated C = 0.75 (published ICU models of persistent AKI / non-recovery, e.g. Luo et al. 2021: 0.76).
Outcome proportion = development-set proportion of the analysed endpoint. Only aggregate numbers are written.
Env: DATA_TAG (default _all), OUTCOME (cr7 | recovery). Output: results/sample_size{TAG}_{OUTCOME}.json
"""
import json
import os
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
TAG = os.environ.get("DATA_TAG", "_all")
OUTCOME = os.environ.get("OUTCOME", "cr7")
C_ANT = float(os.environ.get("C_ANTICIPATED", 0.75))
YCOL = {"cr7": "y_cr7", "recovery": "y"}[OUTCOME]

import pandas as pd  # noqa: E402

c = pd.read_parquet(HERE / "data" / f"cohort{TAG}.parquet")
dev = c[(c.split == "development") & c[YCOL].notna()]
phi = float(dev[YCOL].mean())


def r2cs_from_c(cstat, prev, n=1_000_000, seed=1):
    """Simulate a normal linear predictor with equal variances whose C statistic equals cstat; return Cox-Snell R2."""
    rng = np.random.default_rng(seed)
    mu = np.sqrt(2) * norm.ppf(cstat)                  # C = Phi(mu / sqrt(2)) for unit variances
    y = rng.random(n) < prev
    lp = np.where(y, mu, 0) + rng.standard_normal(n)
    fit = sm.GLM(y.astype(float), sm.add_constant(lp), family=sm.families.Binomial()).fit()
    null = sm.GLM(y.astype(float), np.ones((n, 1)), family=sm.families.Binomial()).fit()
    lr = 2 * (fit.llf - null.llf)
    return 1 - np.exp(-lr / n)


r2 = r2cs_from_c(C_ANT, phi)
max_r2 = 1 - (phi ** phi * (1 - phi) ** (1 - phi)) ** 2


def n_shrink(p, s):
    return p / ((s - 1) * np.log(1 - r2 / s))


res = {"outcome": OUTCOME, "outcome_proportion": phi, "anticipated_c": C_ANT, "anticipated_r2cs": r2,
       "max_r2cs": max_r2, "n_dev_available": int(len(dev)), "events_dev": int(dev[YCOL].sum())}
mp = HERE / "results" / f"missing_predictors{TAG}{'' if OUTCOME == 'recovery' else '_' + OUTCOME}.csv"
n_tab = (len(pd.read_csv(mp)) - 3) if mp.exists() else 42          # tabular predictors (excl. 3 t0-alpha features)
for lab, p in [("reference_LR", 5), ("largest_LR", 11), ("full_tabular_set", n_tab)]:
    s2 = r2 / (r2 + 0.05 * max_r2)                    # criterion 2: optimism in Nagelkerke R2 <= 0.05
    n1, n2 = n_shrink(p, 0.9), n_shrink(p, s2)
    n3 = (1.96 / 0.05) ** 2 * phi * (1 - phi)          # criterion 3: intercept within +/-0.05
    res[lab] = {"parameters": p, "n_criterion1_shrinkage_0.9": int(np.ceil(n1)),
                "n_criterion2_optimism_0.05": int(np.ceil(n2)), "n_criterion3_intercept": int(np.ceil(n3)),
                "n_required": int(np.ceil(max(n1, n2, n3))), "events_required": int(np.ceil(max(n1, n2, n3) * phi))}
json.dump(res, open(HERE / "results" / f"sample_size{TAG}_{OUTCOME}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
