# Project Rules and Guidelines - rnn_lstm_exp_vai

This document defines the project-specific rules, style guidelines, and development patterns for the `rnn_lstm_exp_vai` repository.

## 1. Development Stack & Environment
- **Runtime**: Python 3.13+ managed via `uv` or standard virtual environments (`.venv`).
- **Machine Learning**: TensorFlow 2.x and Keras.
- **Cloud Platform**: Google Cloud Platform (GCP) - Vertex AI Experiments (`aiplatform.Experiment`) and Custom Jobs.
- **Data Warehousing**: Google BigQuery (for logging experiment results to `bolsa.experiments`) and Google Cloud Storage (for model artifacts and dataset hosting).

## 2. Python Coding Standards
- Follow PEP 8 style guidelines.
- Always include type hints where appropriate for readability and maintenance.
- Use explicit logging via the standard `logging` module rather than raw `print` statements.
- Maintain robust exception handling, especially when interacting with cloud APIs (GCS, BigQuery, Vertex AI).

## 3. Vertex AI Experiments & Backtesting Patterns
- **Experiment Script (`experiment.py`)**:
  - Accepts command-line parameters using `fire` (e.g. `--file1`, `--file2`, `--modelfile`).
  - Downloads input datasets and model artifacts from GCS if specified via `gs://` URIs.
  - Iterates over daily trading dates across IBEX portfolio components.
  - Tracks cash, stock holdings, total return, realized PnL, and win rate using the `Wallet` class (`shared/wallet.py`).
  - Logs parameters and final metrics to **Vertex AI Experiments** (`aiplatform.log_params`, `aiplatform.log_metrics`).
  - Appends experiment execution records to the `bolsa.experiments` table in BigQuery.
- **Orchestrator Script (`job.py`)**:
  - Configures and submits the experiment run as a `CustomJob` to Vertex AI.
  - Uses the specified `IMAGE_URI` image and service account to execute in GCP.

## 4. Model Metadata & Wallet Management
- Portfolio interactions are tracked via `shared/wallet.py` (`Wallet`, `Order`, `Stock`).
- Model metadata provenance is inspected or updated using `model_metadata.py`.

## 5. BigQuery Experiment Logging
- Every successful experiment run logs to the `bolsa.experiments` table in BigQuery.
- The table schema includes:
  - `experiment_name` (STRING, REQUIRED)
  - `run_name` (STRING, REQUIRED)
  - `execution_date` (TIMESTAMP, REQUIRED)
  - `model_file` (STRING, NULLABLE)
  - `parameters` (JSON, NULLABLE)
  - `metrics` (JSON, NULLABLE)

## 6. Git Workflow
- Keep `.gitignore` updated to prevent committing local virtual environments (`.venv`), local configuration secrets (`.env`), temporary model files (`*.h5`, `model/`), and log output directories (`experiment_*/`).
- Clear, descriptive commit messages following Conventional Commits.
