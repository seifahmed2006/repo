# CSE382 - City Hotel Booking Demand

## Milestone 2 - Final Project

This project uses machine learning to predict hotel Average Daily Rate (ADR),
predict booking cancellations, and discover natural booking segments.

## Team Members

| Member | GitHub Account |
|---|---|
| Cherif | @chichochago2109-lgtm |
| Seif Ahmed | @seifahmed2006 |
| Peter Hany | @peter199h |
| Hamza Kashmiry | @HamzaKashmiryy |

## Repository

GitHub: https://github.com/seifahmed2006/repo

Milestone 2 branch: milestone-2-hamza

## Environment Setup

Clone the repository:

```bash
git clone --branch milestone-2-hamza https://github.com/seifahmed2006/repo.git
cd repo
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements-tested.txt
```

The tested Python and package versions are recorded in
requirements-tested.txt. Small numerical differences may occur
across software versions and computing platforms.

## Dataset

City Hotel (H2) from the Hotel Booking Demand dataset.

- Original bookings: 79,330
- Original variables: 31
- Cleaned bookings: 53,273
- Training: 37,291
- Validation: 7,991
- Test: 7,991
- Random seed: 42

The dataset is downloaded automatically when required.

## Reproduce the Experiments

Run from the repository root.

### Milestone 1

```bash
python main.py milestone1
```

This reproduces the historical Milestone 1 experiments, including
the original clustering feature configuration.

### Regression

```bash
python -m src.regression.compare
python -m src.regression.tune
python -m src.regression.pca_compare
```

### Classification

```bash
python -m src.classification.compare
python -m src.classification.tune
python -m src.classification.pca_lda_compare
```

### Clustering

```bash
python -m src.clustering.compare
python -m src.clustering.profile
```

### Generate Saved Artifacts

```bash
python -m src.inference.save_transforms
python -m src.inference.train_final
```

The fitted preprocessing, dimensionality reduction and model
artifacts are generated in artifacts/.

These files are excluded from the submitted ZIP and can be
regenerated using the commands above.

### Automated Tests

```bash
python -m pytest -q
```

All 11 automated tests passed during final verification.

## Launch the Web Application

After generating the saved artifacts:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

The application provides:

- Real-time ADR prediction.
- Real-time cancellation probability and predicted outcome.
- Dataset analysis.
- Untuned and tuned model comparisons.
- PCA and LDA comparisons.
- Final model evaluation.
- Clustering metrics, profiles and visualizations.

The application loads saved pipelines and performs inference
without retraining models when a booking is submitted.

## Final Selected Models

| Task | Model | Configuration |
|---|---|---|
| Regression | Random Forest | Original preprocessed features |
| Classification | Random Forest | max_depth=16, min_samples_leaf=1 |
| Clustering | K-Means | k=2 |

The supervised models were selected using validation performance.
PCA and LDA were evaluated, and the original feature representation
was selected for deployment based on the comparison results.

## Final Results

### Regression - Held-out Test Set

| Metric | Value |
|---|---:|
| MAE | 8.0376 |
| MSE | 214.5725 |
| RMSE | 14.6483 |
| R2 | 0.8648 |

### Classification - Held-out Test Set

| Metric | Value |
|---|---:|
| Accuracy | 0.7664 |
| Precision | 0.7295 |
| Recall | 0.3555 |
| F1 | 0.4781 |
| ROC-AUC | 0.8433 |
| PR-AUC | 0.6987 |

### Clustering - Validation

| Metric | Value |
|---|---:|
| Silhouette Score | 0.6388 |
| Davies-Bouldin Index | 0.8631 |

## Leakage Prevention

Predictions are made using information available at booking creation.

Outcome and post-booking variables are excluded from the relevant
model inputs. ADR is excluded from cancellation classification
and final Milestone 2 clustering.

Preprocessing, PCA, LDA and model tuning are fitted using training
data during model selection. The selected supervised models are
refitted on training and validation data before final test evaluation.

Configuration and forbidden feature lists are stored in config.yaml.

## Repository Structure

- app.py: Streamlit interface
- main.py: Milestone 1 command-line runner
- config.yaml: Data, features and experiment configuration
- requirements.txt: Python dependencies
- requirements-tested.txt: Tested dependency versions
- src/: Data processing, modeling, evaluation and inference
- outputs/: Experimental results and figures
- Reports/: Project reports
- tests/: Automated integrity and reproducibility tests
- artifacts/: Locally generated fitted objects

## Dataset Reference

Antonio, N., Almeida, A., and Nunes, L. (2019).
Hotel booking demand datasets. Data in Brief, 22, 41-49.

https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
