# Predicting kidney recovery after persistent AKI in the ICU (MIMIC-IV, eICU)

Analysis code for the manuscript "Urine Output and Foundation Models for Predicting Recovery from Acute Kidney Injury: A Cohort Study".

**No data are included.** MIMIC-IV 3.1 and eICU-CRD 2.0 are available to credentialed users from PhysioNet
(https://physionet.org) under their data use agreements. Patient-level derived data must not be shared.

## Requirements
- Python 3.11, packages in `requirements.txt` (a CUDA GPU is recommended for t0-alpha, TabPFN and Mitra)
- reprodICU (https://github.com/CUB-CORR/reprodICU), commit 1dfb0c2, with the local patches in
  `patches/reprodICU_local.patch` (chunked eICU joins; empty extracorporeal table for eICU)
- Model weights: t0-alpha (Apache 2.0), Mitra (Apache 2.0), TabPFN 2.5 (non-commercial licence
  tabpfn-2.5-license-v1.1; research use only)

## Run order
1. `00_build_reprodicu.py` (MIMIC-IV) and `run_eicu.sh` (eICU) build the harmonised reprodICU files.
2. `run_revision_all.sh`: cohorts (01), t0-alpha forecasts (02), forecast accuracy (04), models (03) for the primary
   (day-7 creatinine) and secondary (composite) endpoints, eICU external validation and sensitivity analyses.
3. `05_descriptives.py` (`DATA_TAG=_all OUTCOME=cr7`), `08_sample_size.py`,
   `07_figure2.py` (`SUFFIX_RUN=_all_cr7 DCA=nonrecovery`).
4. `build_manuscript_all.py`, `build_supplement_all.py` and `build_submission_k360.py` write the Word files
   (Kidney360 format) and the submission package.

Scripts print aggregate results only.

## Licence and citation
The code is released under the MIT License (see `LICENSE`). This licence covers the code in this repository only, not the data or the model weights: MIMIC-IV and eICU-CRD remain under their PhysioNet data use agreements, and the model weights under their own licences (TabPFN 2.5: non-commercial licence). Archived on Zenodo: [doi:10.5281/zenodo.25836187](https://doi.org/10.5281/zenodo.25836187).
