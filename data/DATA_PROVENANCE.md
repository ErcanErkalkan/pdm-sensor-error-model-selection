# Source and transformation record

## Railway compressor

Davari, N., Veloso, B., Ribeiro, R., and Gama, J. (2021). MetroPT-3 Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R

Download https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip

Extracted CSV SHA-256 db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24

The primary evaluation uses the entire time-ordered release as a source. All 1,516,948 timestamped rows are unique. Inclusive source-clock interval endpoints are in code/prepare.py. Their union yields 29,954 positive labels. The model omits time, source index and LPS. Fitting retains every tenth record before its cutoff. The four roles and intervening gaps are defined in code/experiment.py. Test and validation windows are neither balanced nor filtered.

The previous project supplied metropt_clean.csv, associated with the public cleaned derivative at https://github.com/harveyphm/MetroPT-3-Anomaly-Detection . The earlier workflow sampled normal records and filtered outliers before splitting. V4 uses this file only to identify and validate a secondary comparison cohort. Its 59,445 rows include 29,607 positives. Each of the fourteen input values per record and each label were checked against the original UCI series by timestamp.

data/derivative_rows.txt gives the exact ordered zero-based row indices into the original CSV excluding the header. To reconstruct the model input, select those indices from the original labelled time series and retain the columns in METRO. This recovers the actual cohort without assuming the prior notebook's sampling or filtering environment. No third-party notebook code is bundled.

## Synthetic manufacturing

AI4I 2020 Predictive Maintenance Dataset (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C

Source https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The unchanged ai4i2020.csv has 10,000 rows, 339 positive Machine failure outcomes, five numeric predictors and a fixed product type encoding. IDs and downstream cause flags are excluded. Perturbations leave the type indicators intact. Both supplied CSV checksums are pinned in code/prepare.py.

## Hydraulic test rig

Helwig, N., Pignanelli, E., and Schütze, A. (2015). Condition monitoring of hydraulic systems. UCI Machine Learning Repository. https://doi.org/10.24432/C5CW21

Download https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip

Archive SHA-256 24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2

code/hydraulic.py computes a mean over each 60-second cycle of PS1–PS6, EPS1, FS1–FS2, TS1–TS4 and VS1. The third profile field is positive for weak or severe internal pump leakage. All 2,205 cycles are included. The joint setting of the first four profile fields is a grouping key only. This creates 144 groups. The generated rig.csv contains fourteen measured features, the group identifier and the binary target. No virtual sensors enter a model.
