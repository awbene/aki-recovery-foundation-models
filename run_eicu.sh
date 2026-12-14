#!/bin/bash
# External validation in eICU-CRD 2.0: reprodICU build -> cohort (48-h landmark) -> t0-alpha forecasts ->
# models trained on all MIMIC-IV patients, tested on eICU (both endpoints). Logs in logs/.
set -e
cd "$(dirname "$0")"
PY=python
export REPRODICU_DATASETS=eICU REPRODICU_DIR=~/reprodICU_output/reprodICU_eicu
FREE=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9); [ "$FREE" -ge 4 ] || { echo "only ${FREE} GB free - eICU build not started"; exit 1; }
STEPS="timeseries"                                 # intermediates cached; chunked joins patched in reprodICU
[ -f "$REPRODICU_DIR/patient_information.parquet" ] || STEPS="patient_information diagnoses procedures medications $STEPS"
[ -f "$REPRODICU_DIR/timeseries_intakeoutput.parquet" ] || $PY 00_build_reprodicu.py $STEPS >> logs/build_eicu.log 2>&1
export DATA_TAG=_eicu PREADM_BASELINE=0 SPLIT_YEAR=9999
$PY 01_build_cohort.py > logs/cohort_eicu.log 2>&1
while systemctl --user is-active --quiet allaki; do sleep 60; done      # GPU shared with the all-AKI run
$PY 02_t0_forecast.py 2>&1 | grep -v -i warn > logs/t0_eicu.log
$PY 04_forecast_accuracy.py > logs/forecast_eicu.log 2>&1
unset DATA_TAG PREADM_BASELINE SPLIT_YEAR REPRODICU_DIR
export EXTERNAL_TAG=_eicu N_BOOT=0 N_CV_REP=0
F='warn|INFO|DEBUG'
$PY 03_models.py 2>&1 | grep -v -i -E "$F" > logs/models_eicu.log
OUTCOME=cr $PY 03_models.py 2>&1 | grep -v -i -E "$F" > logs/models_eicu_cr.log
unset EXTERNAL_TAG N_BOOT N_CV_REP
$PY 06_sensitivity_summary.py > logs/sensitivity_summary.log 2>&1
$PY 07_figure2.py > /dev/null 2>&1
$PY build_manuscript.py > logs/build_docs.log 2>&1
$PY build_supplement.py >> logs/build_docs.log 2>&1
echo EICU DONE
