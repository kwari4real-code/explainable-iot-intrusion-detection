# Explainable Deep Learning for Detecting Cyberattacks in IoT Networks Using Short Sequences of Network Traffic

Code, per-run results and statistical outputs for the manuscript

> M. I. Kwari, N. Rajkumar, C. Selvarathi, R. A. Abdulkadir and M. S. Mansur, "Explainable Deep Learning for Detecting Cyberattacks in IoT Networks Using Short Sequences of Network Traffic", submitted to *Discover Internet of Things*.

Archived version: Zenodo, https://doi.org/10.5281/zenodo.25210551
## What is in this repository

| Folder | Contents |
|---|---|
| `notebooks/` | The three Google Colab notebooks that produced every run (training, windowing, folds, McNemar, SHAP, LIME, deployment profiling) |
| `src/` | Windowing, fold construction, fold preparation with training-only fitting and model definitions, imported by the notebooks |
| `analysis/` | `compute_statistics.py`: recomputes the configuration summaries, confidence intervals and all 62 paired comparisons from `results/FINAL_RESULTS.csv` |
| `results/` | Per-run metrics (624 runs), McNemar tests, confusion matrices, SHAP and LIME outputs, deployment profile, software and hardware records |
| `tables/` | Table data as CSV, generated from `results/` |
| `figures/` | Manuscript figures (PNG at 600 dpi, PDF, SVG) |
| `predictions/` | `preds.zip`: per-flow predictions of the 288 final runs (`preds/*.npz` with `rows`, `y_true`, `y_pred`), used for the confusion matrices and McNemar tests |

The trained models of seed 0, fold 0 (`final_models.zip`: Keras `.keras` and joblib `.joblib` files, used for the
deployment profile and explanations) are attached to the GitHub release because of their size (185 MB).

The NF-BoT-IoT dataset is **not** redistributed here. Download it from The University of Queensland:
https://doi.org/10.48610/62e6d80.

## Protocol in brief

* **Features.** Ten NetFlow fields: source and destination ports, transport protocol, layer-7 protocol, incoming and outgoing bytes and packets, cumulative TCP flags, flow duration. IPv4 addresses are used only as grouping keys, never as features. Missing or infinite values are set to 0.
* **Windows.** Flows are grouped by the key `IPV4_SRC_ADDR | IPV4_DST_ADDR | PROTOCOL`, kept in file order within each group and cut into non-overlapping windows of *W* flows (*W* ∈ {1, 4, 8, 16, 32}); groups shorter than *W* are dropped. No label is used to form windows. At *W* = 4 the windows cover 599,752 of 600,100 flows.
* **Folds.** `StratifiedGroupKFold` over connection groups, 4 folds × seeds 0, 7, 42 and 123 = 16 splits. Held-out groups are fixed before windowing, so every window length is tested on the same connections. Four folds are used because Theft is carried by only 12 connection groups.
* **Training-only fitting.** The scaler, class weights, SMOTE / Borderline-SMOTE and the model are fitted on training connections only. Test data are never resampled. No validation split or early stopping (12 epochs, fixed).
* **Targets and scoring.** Sequence models predict one class per flow (time-distributed softmax, no pooling). All metrics and McNemar tests are computed on individual flows.
* **Models.** CNN, LSTM, BiLSTM, CNN–LSTM, CNN–BiLSTM; logistic regression, XGBoost and a soft-voting ensemble (logistic regression, 200-tree random forest, XGBoost) as single-flow references.
* **Balancing.** None, class weighting, focal loss (γ = 2, class-balanced α; sequence models only), SMOTE and Borderline-SMOTE (single-flow models only).
* **Statistics.** Wilcoxon signed-rank and the Nadeau–Bengio corrected resampled *t*-test (variance factor 1/16 + 1/3) over the 16 paired splits, Holm correction within five pre-specified families, Cohen's *d* for paired differences. McNemar tests per seed on all windowed flows, never pooled across seeds, Holm-corrected within seed.

## Reproducing the results

**Statistics and tables (minutes, any machine):**

```bash
pip install -r requirements.txt
python analysis/compute_statistics.py --check
```

`--check` compares the recomputed tables with the shipped ones and prints `matches shipped table` for each.

**Experiments (Google Colab; the 624 reported runs recorded about 47 hours of training time, 12 on a T4 GPU and 36 on CPU):**

1. Put the NF-BoT-IoT CSV and the two modules in `src/` (`pilot_windowing.py`, `pilot_stageb.py`) together in `MyDrive/Reserach_Project_Dataset_NF_BoT_IoT` (or edit `DATA_DIR` and `PILOT` in the first two cells). The notebooks import the modules from that folder.
2. Run `notebooks/01_main_experiment_grid.ipynb` (Run all; re-run after any disconnect, finished runs are skipped).
3. Run `notebooks/02_final_runs_predictions_statistics_xai.ipynb`.
4. Run `notebooks/03_deployment_profile.ipynb`.

Seeds are fixed in Python, NumPy and TensorFlow, but recurrent GPU kernels are not bit-reproducible: repeating one configuration on identical folds changed macro-F1 by up to 0.021 in our runs.

## Where each manuscript item comes from

| Manuscript | Source |
|---|---|
| Table 1 | `tables/T_class_distribution.csv` |
| Table 2, Fig. 2 | `tables/T_window_length.csv` |
| Table 3 | `tables/T_labelling.csv` |
| Table 4, Fig. 3 | `tables/T_all_configs_W4.csv`, `tables/T_grid_macroF1_W4.csv` |
| Table 5, Supplementary Table S1 | `tables/T_paired_statistics.csv` |
| Table 6 | `results/mcnemar_per_seed.csv`, `results/mcnemar_summary.csv` |
| Fig. 4 | `tables/T_per_class_F1_selected.csv`, `results/FINAL_RESULTS.csv` |
| Fig. 5 | `results/confusion__*.csv` (summed over 16 splits) |
| Table 7, Fig. 6 | `results/shap_xgboost.csv`, `results/shap_cnn_bilstm.csv`, `tables/T_shap_share.csv` |
| Supplementary Table S2 | `results/lime_explanations.csv`, `tables/T_lime_top3.csv` |
| Table 8 | `results/deployment_profile.csv`, `results/deployment_environment.json` |
| Fig. 1 | schematic, no data |

## Key files

`results/FINAL_RESULTS.csv`: one row per run. `n` test flows; `accuracy`, `macro_f1`, `macro_precision`, `macro_recall`, `mcc`; `per_class_f1` as a JSON list in the order Benign, DDoS, DoS, Reconnaissance, Theft; `model`, `W`, `seed`, `fold`, `balancing`, `labelling` (`per_flow` or `majority`), `family` (`deep` or `classical`), `device`, `seconds` (training time), `source` (`main_run` or the final run with saved predictions, which replaces the matching main-run row).

`results/mcnemar_per_seed.csv`: one row per pair and seed with discordant counts, accuracies, odds ratio of discordant flows with its interval, raw and Holm-corrected *p*.

`results/xai_params.json`: SHAP and LIME settings (seed 0, fold 0; 300 TreeSHAP flows; 267 KernelSHAP windows, 50 background windows, 400 samples; LIME 10 features, 2,000 samples).

`results/environment.json`, `results/deployment_environment.json`: Python, library versions and hardware for training (Tesla T4) and profiling (2-core Intel Xeon, 12.7 GB RAM).

## Software

Python 3.13, TensorFlow 2.21.0, XGBoost 3.4.1, scikit-learn 1.6.1, imbalanced-learn, NumPy 2.4.6, pandas 2.2.3, SHAP 0.54.1, LIME 0.2.0.1. Trained models are stored as Keras (`.keras`) and joblib (`.joblib`) files.

## Licence

Code: MIT (see `LICENSE`). Results, tables and figures: CC BY 4.0. Please cite the paper and the dataset (M. Sarhan, S. Layeghy and M. Portmann, NF-BoT-IoT, The University of Queensland, doi:10.48610/62e6d80).
