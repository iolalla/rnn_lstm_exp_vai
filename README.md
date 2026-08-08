# RNN LSTM Vertex AI Experiments & Backtesting on Google Cloud

This repository contains a dedicated pipeline for running Recurrent Neural Network (RNN) Long Short-Term Memory (LSTM) trading strategy experiments and backtests on Google Cloud Vertex AI and local environments.

---

## 🚀 Key Features

- **Trading Strategy Backtesting**: Runs full trading strategy backtest experiments matching the pattern and data usage at `gostocks/experiments/agent02-local`:
  - Iterates over daily trading dates across IBEX portfolio components (`SAN`, `BBVA`, `ITX`, `TEF`, `IAG`, etc.)
  - Evaluates buy/sell decisions using an automated portfolio `Wallet`
  - Tracks total return, win rate, realized PnL, cash, and market value
- **Vertex AI Experiments Integration**: Logs parameters, evaluation metrics, and run telemetry directly into **Google Cloud Vertex AI Experiments** (`aiplatform.Experiment`).
- **BigQuery Audit Logging**: Automatically appends experiment execution results to the `bolsa.experiments` table in Google BigQuery.
- **Flexible Execution**: Execute backtests locally using `uv` or submit custom jobs to scale on GCP Vertex AI compute resources.

---

## 🛠️ Repository Structure

- [experiment.py](experiment.py): Main experiment runner script (executes backtest, tracks wallet state, logs to Vertex AI Experiments & BigQuery).
- [job.py](job.py): Orchestrates and submits the Vertex AI Custom Job to Google Cloud.
- [shared/wallet.py](shared/wallet.py): Portfolio `Wallet`, `Order`, and `Stock` tracking module.
- [model_metadata.py](model_metadata.py): Utility library for inspecting model metadata provenance.
- [Makefile](Makefile): Simplifies building containers, running local backtests, and submitting Vertex AI jobs.
- [Dockerfile](Dockerfile): Container image specification for experiment execution on GCP.

---

## 📦 Local Setup & Installation

### 1. Prerequisites
- Python 3.10+ (Python 3.13 recommended)
- [uv](https://github.com/astral-sh/uv) (fast Python package manager) or standard virtual environment tool.
- Docker (optional, for local container runs)

### 2. Install Dependencies
Initialize a virtual environment and install the required packages:
```bash
# Using uv (Recommended)
uv venv
uv pip install -r requirements.txt

# Or using standard pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create or verify `.env` in the root directory:
```env
PROJECT_ID=banca-march-379915
LOCATION=europe-west1
STAGING_BUCKET=gs://banca-march-models-hp
MODEL_BUCKET_NAME=banca-march-models
IMAGE_URI=europe-docker.pkg.dev/banca-march-379915/vertexai/rnn_lstm_exp_vai:latest
BIGQUERY_DATASET=bolsa
EXPERIMENT_NAME=rnn-lstm-trading-experiment
```

---

## 🏃 Running Experiments Locally

### Run Local Backtest Experiment
```bash
make experiment
```
This executes `experiment.py` over `data/IBEX-COMP-2021.csv` and `data/IBEX-COMP-2022.csv`, evaluating daily model predictions against actual market prices, trading via `Wallet`, and logging metrics.

---

## ☁️ Running on Google Cloud Vertex AI

### 1. Build and Push Container Image
```bash
make cloud-build
```

### 2. Submit Vertex AI Experiment Job
```bash
make job
```
This script launches a Custom Job on Vertex AI running `experiment.py`, recording parameters and metrics in the **Vertex AI Experiment** `rnn-lstm-trading-experiment`.

---

## 📊 Model Provenance & Results Auditing

- **Vertex AI Experiments**: Compare runs, parameters (`min_date`, `max_date`, `initial_cash`), and performance metrics (`total_return`, `win_rate`, `realized_pnl`, `market_value`) in Google Cloud Console.
- **BigQuery Logging**: Experiment execution logs are stored in `bolsa.experiments`.
