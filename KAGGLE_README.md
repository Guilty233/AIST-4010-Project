# Kaggle run guide

Use `kaggle_oos_experiments.ipynb` for the project experiment. It follows the proposal's published splits and trains only on supported requests.

## Run

1. In Kaggle, choose **Create > New Notebook > File > Import Notebook** and upload `kaggle_oos_experiments.ipynb`.
2. In **Notebook options**, enable a GPU (a T4 is sufficient) and turn **Internet** on. Internet is needed to download the pinned public datasets and `sentence-transformers/all-MiniLM-L6-v2`.
3. Leave `QUICK_RUN = False` for final results and choose **Run all**.
4. Download `/kaggle/working/oos_results` from the notebook's Output panel after the run.

For a short end-to-end check, first set `QUICK_RUN = True`. Those subsampled numbers are only a smoke test and should not be included in the report.

## What it runs

- Datasets: CLINC150 and BANKING77-OOS.
- Models: frozen MiniLM, fine-tuned MiniLM, and fine-tuned MiniLM with autoencoder reconstruction loss.
- Rejection rules: maximum softmax confidence and nearest-intent centroid cosine similarity.
- Calibration: the threshold for each model/rule is selected from supported validation requests only, targeting approximately 95% acceptance.
- Evaluation: supported classification accuracy and acceptance, accepted-only accuracy, OOS false-acceptance rate, AUROC, OOS average precision, and selected false-acceptance examples. BANKING77-OOS reports related ID-OOS and unrelated OOD-OOS separately.

The full run trains six models. Runtime depends on the assigned Kaggle GPU; allow roughly one to two hours. Set `SAVE_CHECKPOINTS = True` only if model files are required, because all six checkpoints add about 0.5 GB.

## Outputs

- `comparison_table.csv`: the main report table.
- `selected_error_examples.csv`: highly scored OOS requests that were incorrectly accepted.
- `selected_thresholds.json`: validation-calibrated thresholds.
- `training_history.csv`: per-epoch loss and supported validation accuracy.
- `experiment_config.json`: settings and pinned dataset commits.
- `false_acceptance_rates.png`: report-ready FAR comparison plot.

The `.py` file contains the same code in percent-cell format and is included for easier review and version control. The `.ipynb` file is the Kaggle artifact to run.
