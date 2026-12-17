# Gyro-Based Unknown Terrain Detection

Code for a tracked UGV that recognizes terrain from its gyroscope alone. The detector first rejects terrain that was not in the training data; an RBF-SVM then classifies the accepted windows.

1. 27 spectral and time-domain features from 2 s gyroscope windows (0.25 s step), log-compressed and z-scored
2. One autoencoder ensemble (K = 5) per known terrain
3. Reconstruction error and latent Mahalanobis distance, standardized on held-out drives and summed
4. Average over 8 windows; one significance level (0.05) sets the threshold without any unknown-terrain data
5. RBF-SVM for the accepted windows

Every result uses leave-one-run-out evaluation: no drive contributes windows to both training and test.

## Results

Average over four settings, each with a different terrain held out as unknown [%]:

| Detector | AUROC | Unknown detected (TPR) | Known rejected (FPR) |
|---|---|---|---|
| Proposed | 89.8 | 58.2 | 6.4 |
| kNN | 93.7 | 40.9 | 4.8 |

At its operating threshold the proposed detector finds more unknown terrain than kNN, while kNN has a higher AUROC. All detectors, ablations and classifiers are in [results/tables.md](results/tables.md).

## Data

27 drives of an AgileX Bunker Mini with a VectorNav VN-100 (100 Hz, about 60 s each; 21-40 s is used). The recordings are not included; see [data/README.md](data/README.md) for the file format.

| code | terrain | drives | role |
|---|---|---|---|
| asp | Road | 6 (drive 6 unused) | known / unknown in turn |
| bipo | Ground | 5 | known / unknown in turn |
| humji | Pathway | 5 | known / unknown in turn |
| grass | Field | 5 | known / unknown in turn |
| bodo | Block paving | 5 | extra unknown |
| jandi | Lawn | 1 | extra unknown |

## Run

**Tables and figures from the saved results (no recordings needed)**

    pip install -r requirements.txt
    python python/matched_fpr.py     # results/07_matched_fpr.csv
    python python/make_tables.py     # results/tables.md
    python python/make_figures.py    # figures/ (Fig. 4 and Fig. 5 need the recordings)

**Full experiments (need `data/imu_runs.mat`)**

MATLAB R2025b with the Statistics and Machine Learning, Signal Processing, Deep Learning and Parallel Computing Toolboxes. From `matlab/`:

| script | experiment | output in `results/` |
|---|---|---|
| `s02_select` | configuration search scored on known terrains only | `02_selection.csv` |
| `s03_openset` | 11 detectors, four unknown terrains in turn | `03_openset*.csv` |
| `s04_closedset` | closed-set classifiers | `04_closedset*.csv` |
| `s05_ablation` | ablations and sensitivity | `05_ablation.csv` |
| `s06_extra` | Block and Lawn as unknowns, run time, Wilcoxon tests (after `s03_openset`) | `06_*.csv` |

`s00_extract(srcDir)` builds the data file from ROS 2 bags (ROS Toolbox). `check_trainer` compares the autoencoder trainer with MATLAB's `trainnet`.
