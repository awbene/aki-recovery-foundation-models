"""
Step 4 (exploratory): how good are the t0-alpha zero-shot forecasts themselves?
For every patient, observed creatinine values and hourly urine output in (L, E] are compared with the t0-alpha median
forecast and with a naive persistence forecast (last creatinine before L; mean urine of the last 6 h before L).
Metrics: mean absolute error (MAE) and empirical coverage of the 80% forecast interval (q0.1-q0.9). Aggregate output only.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
LM = int(os.environ.get("LANDMARK_H", 48))
SUFFIX = ("" if LM == 48 else f"_L{LM}") + os.environ.get("DATA_TAG", "")   # e.g. "_eicu"
P = Path(os.environ.get("REPRODICU_DIR", Path.home() / "reprodICU_output" / "reprodICU_mimic4"))
QL = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
S = 3600.0
ID, T = "Global ICU Stay ID", "Time Relative to Admission (seconds)"

c = pd.read_parquet(HERE / "data" / f"cohort{SUFFIX}.parquet")
Q = np.load(HERE / "data" / f"t0_quantiles{SUFFIX}.npy").astype(np.float32)       # (N, 2, H, Q)
X = np.load(HERE / "data" / f"series{SUFFIX}.npz")["X"][c.series_idx.to_numpy().astype(int)]
H = Q.shape[2]
src = (HERE / "01_build_cohort.py").read_text()
ns = {"np": np, "pl": pl, "S": S}
exec(src[src.index("def hourly_urine"):src.index("def uo_stage")], ns)
hourly_urine = ns["hourly_urine"]

ids = pl.Series(c.sid.tolist()).implode()
labs = (pl.scan_parquet(P / "timeseries_labs.parquet").filter(pl.col(ID).is_in(ids))
        .select(ID, pl.col(T).alias("t"), pl.col("Creatinine").struct.field("value").alias("cr"))
        .filter(pl.col("cr").is_not_null() & (pl.col("cr") > 0.1) & (pl.col("cr") < 25)).collect())
io = (pl.scan_parquet(P / "timeseries_intakeoutput_balanced.parquet").filter(pl.col(ID).is_in(ids))
      .select(ID, pl.col(T).alias("t"), pl.col("Urine output").alias("uo")).collect())
labs_d = {k[0]: g for k, g in labs.partition_by(ID, as_dict=True).items()}
io_d = {k[0]: g for k, g in io.partition_by(ID, as_dict=True).items()}

cr_err, cr_naive, cr_cov, uo_err, uo_naive, uo_cov = [], [], [], [], [], []
for i, r in enumerate(c.itertuples()):
    L = int(r.t0) + LM
    E = int(np.floor(r.E))
    last_cr = X[i, 1][~np.isnan(X[i, 1])]
    last_cr = last_cr[-1] if len(last_cr) else np.nan
    g = labs_d.get(r.sid)
    if g is not None:
        for t, v in g.filter((pl.col("t") > L * S) & (pl.col("t") <= E * S)).select("t", "cr").iter_rows():
            h = min(int(np.ceil(t / S)) - 1 - L, H - 1)
            q = Q[i, 1, h]
            cr_err.append(abs(q[3] - v)); cr_naive.append(abs(last_cr - v)); cr_cov.append(q[1] <= v <= q[5])
    gi = io_d.get(r.sid)
    if gi is not None and E > L:
        u = hourly_urine(gi, L, E, r.weight)
        u_last = X[i, 0, -6:]
        naive = np.nanmean(u_last) if (~np.isnan(u_last)).any() else np.nan
        ok = ~np.isnan(u)
        q = Q[i, 0, :E - L][ok]
        uo_err += list(np.abs(q[:, 3] - u[ok])); uo_naive += list(np.abs(naive - u[ok]))
        uo_cov += list((q[:, 1] <= u[ok]) & (u[ok] <= q[:, 5]))

res = pd.DataFrame([
    dict(target="creatinine (mg/dl)", n_obs=len(cr_err), mae_t0=np.nanmean(cr_err), mae_persistence=np.nanmean(cr_naive),
         coverage_80=np.mean(cr_cov)),
    dict(target="urine output (ml/kg/h)", n_obs=len(uo_err), mae_t0=np.nanmean(uo_err),
         mae_persistence=np.nanmean(uo_naive), coverage_80=np.mean(uo_cov))])
res.to_csv(HERE / "results" / f"forecast_accuracy{SUFFIX}.csv", index=False)
print(res.round(3).to_string(index=False))
