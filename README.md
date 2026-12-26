
# FleetGuard

## Overview

Cost-sensitive machine learning for Air Pressure System
(APS) failure detection in Scania trucks.

## Contributors

- Abdeljalil ELgadi
- Hicham Abadour

## Academic supervision

- Douae El Hila
- ENSA Oujda - GI4
- Machine Learning

## Dataset

APS Failure at Scania Trucks - UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks

Download and extract the original CSV files into data/.

## Notebooks

1. 01_EDA.ipynb - Exploratory Data Analysis
2. 02_Preprocessing.ipynb - Data preprocessing
3. 03_Modelisation.ipynb - Model training and evaluation
4. 03_Modelisation_P2.ipynb - Complete P2 comparison, optimization and threshold selection

## Execution

Copy the project to MyDrive/FleetGuard in Google Drive.
Place the dataset in the data directory.
Open each notebook in Google Colab and run in order.

## Project status

P1: Data preparation, EDA, preprocessing and baseline completed.
P2: the reproducible workflow is implemented in `src/p2_modeling.py`.

## P2 execution

From the project root, run:

```powershell
.\.venv\Scripts\python.exe -m src.p2_modeling
```

The workflow uses `random_state=42`, a stratified 80/20 split, five-fold
stratified cross-validation, leakage-safe imputation/scaling pipelines,
Average Precision for model selection, and the cost `10*FP + 500*FN` for
threshold selection. Outputs are written to `results/`.

The repository currently contains the labeled training file (16,000 rows).
The official Scania test file is not present: `data/aps_failure_test_set.csv`
currently contains the dataset description rather than 16,000 unlabeled rows.
Therefore no official test confusion matrix or test cost can be reported until
the real test CSV is supplied. The script detects this condition and records it
in `results/final_results.json`.
