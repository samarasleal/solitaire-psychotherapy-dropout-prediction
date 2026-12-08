# SOLITAIRE psychotherapy dropout prediction

Research code for the CBMS 2026 study on GRU-based temporal modeling of longitudinal acoustic and engagement features. The package starts from precomputed features and includes the four conference experiment presets. The original source and notebooks are archived under `legacy/`.

## Install

Use Python 3.11–3.13. The validation environment used Python 3.13 on macOS with CPU PyTorch.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
solitaire --help
```

To use the validation package versions, install with `python -m pip install -e . -c constraints-validation.txt` on a compatible platform. For a CUDA system, install a PyTorch build suitable for that system before installing the package. Run commands with `--device cpu` or `--device cuda` to select explicitly. The default uses available CUDA for neural runs and CPU otherwise.

## Inputs

Use the original `df_all_Horizon2.xlsx` or a CSV with one row per patient and session. The clinical tables and embedding tensors are available from the study authors by reasonable request. The archive contains source code.

| Column | Used by |
| --- | --- |
| `Patient_ID`, `Session` (1–8) | All experiments and predictions |
| `y_h2` (0 or 1) | Training and evaluation |
| `Embedding_npy` (path to a nonempty `[steps, 768]` NumPy array) | Neural experiments and predictions |
| `MFCC1_mean` through `MFCC13_mean`, `F0_mean`, `F0_std` | Acoustic fusion and MLP |
| `elapsed_time_so_far`, `mean_gap_so_far`, `std_gap_so_far` | Engagement fusion |

Relative embedding paths resolve against the input table's directory or an explicit `--embedding-root`. Absolute paths are used as supplied. If the workbook still references a former server, update the paths to the files on your machine. Experiment 3 joins `df_eng.xlsx` on patient and session using the source inner join. It reports unmatched sessions. Evaluation and training exclude patient 2 by default, as in the notebooks. Pass `--exclude` with no IDs to include all patients.

## Evaluate the existing experiments

Run from the project directory. Each command writes fold predictions, summary metrics and run metadata to a new directory. Experiments 2 and 3 also save risk plots and the selected configuration.

```bash
solitaire evaluate exp1-gru --table data/df_all_Horizon2.xlsx --output outputs/exp1-gru
solitaire evaluate exp1-mlp --table data/df_all_Horizon2.xlsx --output outputs/exp1-mlp
solitaire evaluate exp2-gru --table data/df_all_Horizon2.xlsx --output outputs/exp2-gru
solitaire evaluate exp3-eng --table data/df_all_Horizon2.xlsx --engagement data/df_eng.xlsx --output outputs/exp3-eng
```

| Preset | Configuration |
| --- | --- |
| `exp1-gru` | Embeddings alone and acoustic fusion. Fixed threshold 0.6 with top-20% session aggregation. Batch 32, 8 epochs. |
| `exp1-mlp` | MFCC and F0 classification with patient-held-out outer folds and grouped inner grid search. |
| `exp2-gru` | Acoustic fusion with F2 and 85th-percentile calibration crossed with two-session, consecutive-observation and 30% rules. Batch 40, 10 epochs. |
| `exp3-eng` | Acoustic and engagement fusion with F2 calibration and the 30% rule. Batch 40, 10 epochs. |

Use `--seed` (default 42), `--epochs` and `--batch-size` for neural runs. Keep input order and use the same device, dependencies and arguments when comparing runs. The metadata records the effective settings and package versions. The archived training was unseeded. Cross-device and cross-version numerical parity has not been established.

## Fit a reusable model and score new sessions

```bash
solitaire train --table data/df_all_Horizon2.xlsx --features acoustic --output outputs/gru.pt
solitaire predict --checkpoint outputs/gru.pt --table data/new_sessions.xlsx --output outputs/predictions.csv
```

Training writes model weights, feature order, alert rule and training threshold. Prediction accepts unlabeled sessions and writes the session probabilities, threshold, and patient aggregation for the visits supplied. To score prospectively, supply only data available through the visit being assessed. Scores from the class-balanced model are research scores; threshold fitting uses the training cohort. The Python functions `load_model`, `make_loader`, `score` and `patient_decision` can be reused by a dashboard.

## Prepare labels and engagement features

```bash
solitaire prepare horizon2 --table data/combined_sessions.xlsx --output data/df_all_Horizon2.xlsx
solitaire prepare hazard --table data/combined_sessions.xlsx --output data/df_all_Hazard.xlsx
solitaire prepare engagement --table data/recording_dates_and_gaps.xlsx --output data/df_eng.xlsx
```

Use the complete observed session history for outcome generation. The original H=2 rule marks sessions one or two visits before the final observed visit for patients ending before visit 8. Engagement consumes a wide table with `Patient_ID`, `Recording1_Date` through `Recording8_Date`, and prepared `Days_Between_Sessions_1and2` through `Days_Between_Sessions_7and8` gap columns. The archive references external `coding.*` modules for upstream feature extraction, patient normalization, and gap calculation. Those modules and their input data are required to rerun that part of the original notebook.

## Changes that can affect reported values

- GRU training retains balanced sampling, plain BCE, AdamW, feature handling, and training-fold threshold selection. Mixed-length sequences are batched by length within each batch and restored to the original prediction order. Evaluation sorts held-out sessions before applying alert rules. CUDA AMP uses one scaler per fit.
- Missing embeddings and engagement rows can remove eligible predictions. Event timing uses the original session-table history before those filters. The GRU's patient outcome still follows the experiment's maximum label across eligible sessions.
- MLP uses an explicit MFCC/F0 feature list. Scaling, class weighting and grouped validation are fitted within the respective training split. The estimator retains its original internal row-based early-stopping split and training-fold threshold selection.
- GRU balanced accuracy and positive-class F1 are computed across held-out patients. Early-warning lead rates include patients without an alert in the denominator. The original warning analysis uses the first threshold crossing and measures lead relative to the session before the recorded event. Experiment 2 chooses its displayed configuration from the same evaluation results. Treat that selection as descriptive.
- Verify that supplied MFCCs were generated using only information available at scoring time. The archived notebook calls an external intra-patient normalizer whose implementation is absent, so its use of future sessions cannot be checked here.

## Validation and provenance

```bash
python -m unittest discover -s tests -v
```

The test suite generates its own session tables and embeddings. The archive contains the original source snapshot with commit identifier `eb75cf65fbfed2af1ca5f715c8e885e591c00c5f` and ZIP SHA-256 `4f46564315bd6f8f640ea0ef28916135e23086dea936cd90185f7ec401008d74`. Real-cohort and GPU results require separate validation.

Leal, S. S., Ntalampiras, S., Trabacca, A., Bellani, M., & Sassi, R. (2026). GRU-based temporal modeling of longitudinal multimodal signals for early dropout in psychotherapy. Proceedings of the 39th IEEE International Symposium on Computer-Based Medical Systems. Related clinical project repository DOI `10.5281/zenodo.20526320`. MIT license.
