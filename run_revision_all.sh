#!/bin/bash
# Revision analyses for the all-ICU AKI manuscript (reviewer comments): new primary endpoint (creatinine-based recovery at
# a fixed day 7 with ward creatinine and in-hospital death), composite endpoint as secondary, sensitivity analyses
# (missing outcome counted as recovered, ideal body weight, urine coverage, back-calculated baseline), eICU external
# validation with a hospital-level random-effects summary. Logs in logs/rev_*.log.
set -e
cd "$(dirname "$0")"
PY=python
F='warn|INFO|DEBUG'
export POPULATION=all
# MIMIC-IV cohort, forecasts, accuracy
DATA_TAG=_all $PY 01_build_cohort.py > logs/rev_cohort_all.log 2>&1
DATA_TAG=_all $PY 02_t0_forecast.py 2>&1 | grep -v -i warn > logs/rev_t0_all.log
DATA_TAG=_all $PY 04_forecast_accuracy.py > logs/rev_forecast_all.log 2>&1
# eICU cohort and forecasts
REPRODICU_DATASETS=eICU REPRODICU_DIR=~/reprodICU_output/reprodICU_eicu DATA_TAG=_all_eicu PREADM_BASELINE=0 \
  SPLIT_YEAR=9999 $PY 01_build_cohort.py > logs/rev_cohort_all_eicu.log 2>&1
DATA_TAG=_all_eicu $PY 02_t0_forecast.py 2>&1 | grep -v -i warn > logs/rev_t0_all_eicu.log
REPRODICU_DIR=~/reprodICU_output/reprodICU_eicu DATA_TAG=_all_eicu $PY 04_forecast_accuracy.py > logs/rev_forecast_all_eicu.log 2>&1
# back-calculated baseline cohort
DATA_TAG=_all_bc BASELINE_MODE=backcalc $PY 01_build_cohort.py > logs/rev_cohort_all_bc.log 2>&1
DATA_TAG=_all_bc $PY 02_t0_forecast.py 2>&1 | grep -v -i warn > logs/rev_t0_all_bc.log
# primary and secondary endpoints (full internal validation)
for O in cr7 recovery; do
  DATA_TAG=_all OUTCOME=$O N_BOOT=200 N_CV_REP=10 $PY 03_models.py 2>&1 | grep -v -i -E "$F" > logs/rev_models_all_$O.log
done
# external validation (models refitted on all MIMIC-IV patients)
for O in cr7 recovery; do
  DATA_TAG=_all EXTERNAL_TAG=_eicu OUTCOME=$O N_BOOT=0 N_CV_REP=0 $PY 03_models.py 2>&1 | grep -v -i -E "$F" \
    > logs/rev_models_all_eicu_$O.log
done
# sensitivity analyses (test-set performance only)
for O in cr7_imp recovery_imp recovery_ibw recovery_cov80; do
  DATA_TAG=_all OUTCOME=$O N_BOOT=0 N_CV_REP=0 $PY 03_models.py 2>&1 | grep -v -i -E "$F" > logs/rev_models_all_$O.log
done
DATA_TAG=_all_bc OUTCOME=cr7 N_BOOT=0 N_CV_REP=0 $PY 03_models.py 2>&1 | grep -v -i -E "$F" > logs/rev_models_all_bc.log
echo REVISION DONE
