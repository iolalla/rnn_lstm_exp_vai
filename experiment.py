#!/usr/bin/env python3
"""
Vertex AI Experiment & Backtest Runner for RNN LSTM Model.
Executes trading strategy backtest over historical stock market data.
"""

import os
import sys
import time
import warnings
import datetime
import json
import logging
import subprocess
import fire
import numpy as np
import pandas as pd
from datetime import datetime as dt, timedelta
from sklearn.preprocessing import MinMaxScaler

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

# Add local path to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared.wallet import Wallet

# Google Cloud imports
from google.cloud import aiplatform
from google.cloud import storage
from google.cloud import bigquery
from google.api_core.client_options import ClientOptions
from google.cloud.exceptions import NotFound
from google.auth.credentials import Credentials as BaseCredentials

warnings.filterwarnings('ignore')

BUY_AMOUNT = 100
INITIAL_CASH = 100000.0
WINDOW_SIZE = 10  # RNN LSTM sequence length

# Load .env file manually if it exists
loaded_env = {}
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            if line.strip() and not line.strip().startswith("#"):
                parts = line.strip().split("=", 1)
                if len(parts) == 2:
                    key, val = parts
                    loaded_env[key.strip()] = val.strip().strip('"').strip("'")

for k, v in loaded_env.items():
    os.environ[k] = v

PROJECT_ID = os.getenv("PROJECT_ID", os.getenv("GCLOUD_PROJECT", "banca-march-379915"))
LOCATION = os.getenv("LOCATION", "europe-west1")
STAGING_BUCKET = os.getenv("STAGING_BUCKET", "gs://banca-march-models-hp")
MODEL_BUCKET_NAME = os.getenv("MODEL_BUCKET_NAME", "banca-march-models").replace("gs://", "")
BIGQUERY_DATASET = os.getenv("BIGQUERY_DATASET", "bolsa")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "rnn-lstm-trading-experiment")
VAL_FILEDATA = os.getenv("VAL_FILEDATA", "data/IBEX-COMP-2021.csv")
EXPERIMENT_RUN_NAME = os.getenv("EXPERIMENT_RUN_NAME")
TENSORBOARD_RESOURCE_NAME = os.getenv("TENSORBOARD_RESOURCE_NAME")


class GcloudCredentials(BaseCredentials):
    def __init__(self):
        super().__init__()
        self.token = None
        
    def refresh(self, request=None):
        try:
            self.token = subprocess.check_output(["gcloud", "auth", "print-access-token"], stderr=subprocess.DEVNULL).decode("utf-8").strip()
            self.expiry = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None) + datetime.timedelta(minutes=55)
        except Exception as e:
            raise e


def get_gcp_credentials():
    try:
        creds = GcloudCredentials()
        creds.refresh()
        return creds
    except Exception:
        try:
            import google.auth
            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            return creds
        except Exception:
            return None


def download_if_gcs(path: str, local_path: str) -> str:
    if str(path).startswith("gs://"):
        logging.info(f"Downloading dataset/model from GCS: {path} -> {local_path}")
        creds = get_gcp_credentials()
        storage_client = storage.Client(project=PROJECT_ID, credentials=creds)
        parts = path[5:].split("/", 1)
        bucket = storage_client.bucket(parts[0])
        blob = bucket.blob(parts[1])
        blob.download_to_filename(local_path)
        return local_path
    elif str(path).startswith("file://"):
        return path.replace("file://", "")
    return path


def get_price(dataoriginal: pd.DataFrame, ticker: str, fecha: str, factor: int) -> float:
    counter = 0
    if "-" in str(fecha):
        fechas = str(fecha).split("-")
        fecha = fechas[0] + fechas[1] + fechas[2]
    if factor != 0:
        date = dt.strptime(str(fecha), "%Y%m%d")
        newdate = date + timedelta(days=int(factor))
        fecha = dt.strftime(newdate, "%Y%m%d")
    
    datos = dataoriginal.loc[(dataoriginal['Ticker'] == ticker) & (dataoriginal['Date'] == int(fecha))]
    precio = 0.0
    if len(datos['Close']):
        precio = datos['Close'].values[0]
    elif precio == 0:
        counter += 1
        if counter < 10:
            return get_price(dataoriginal, ticker, fecha, -1)
    return precio


def predict(model, dataoriginal: pd.DataFrame, tickerb: str = "SAN", fecha: str = None):
    datos = dataoriginal.loc[(dataoriginal['Ticker'] == tickerb) & (dataoriginal['Date'] <= int(fecha))]
    datos = datos[['Close']]
    if len(datos) < WINDOW_SIZE:
        return "NOBUY", 0.0, 0.0

    mms = MinMaxScaler()
    scaled_values = mms.fit_transform(datos)
    
    last_sequence = scaled_values[-WINDOW_SIZE:]
    last_sequence = last_sequence.reshape((1, WINDOW_SIZE, 1))

    try:
        predicted_normalized = model.predict(last_sequence, verbose=0)
        if len(predicted_normalized.shape) > 1 and predicted_normalized.shape[1] > 1:
            pred_val = predicted_normalized[0, 0]
        else:
            pred_val = predicted_normalized.flatten()[0]
            
        predicted_close = mms.inverse_transform([[pred_val]])[0][0]
        last_close = mms.inverse_transform([scaled_values[-1]])[0][0]

        if last_close >= predicted_close:
            recommendation = "SELL"
        elif last_close < predicted_close:
            recommendation = "BUY"
        else:
            recommendation = "NOBUY"
        return recommendation, float(last_close), float(predicted_close)
    except Exception as e:
        logging.warning(f"Prediction failed for ticker {tickerb} at date {fecha}: {e}")
        return "NOBUY", 0.0, 0.0


def decide(model, wallet: Wallet, dataoriginal: pd.DataFrame, tickerb: str = "SAN", fecha: str = None):
    for stock in wallet.stocks:
        if stock.ticker == tickerb:
            current_price = get_price(dataoriginal, tickerb, fecha, 0)
            if stock.average_price > 0 and current_price > stock.average_price * 1.1:
                return "SELL", current_price, 0.0
    return predict(model, dataoriginal, tickerb, fecha)


def predictall(cuando, model, wallet: Wallet, dataoriginal: pd.DataFrame, components: list):
    results = pd.DataFrame()
    for ticker in components:
        recommendation, last_close, predicted_close = decide(model, wallet, dataoriginal, tickerb=ticker, fecha=cuando)
        results = pd.concat([results, pd.DataFrame([{
            'ticker': ticker,
            'recommendation': recommendation,
            'last_close': last_close,
            'predicted_close': predicted_close
        }])], ignore_index=True)

    buys = results[results['recommendation'] == 'BUY'].copy()
    if not buys.empty:
        buys['profit_pct'] = (buys['predicted_close'] - buys['last_close']) / buys['last_close']
        first_three_buys = buys.sort_values(by='profit_pct', ascending=False).head(3)
        for idx, row in first_three_buys.iterrows():
            status = wallet.buy_stock(row['ticker'], BUY_AMOUNT, row['last_close'])
            if not status.startswith("Error") and status != "":
                logging.info(f"BUY: {row['ticker']} PROFIT_PCT: {row['profit_pct']:.4f} PAYLOAD: {status}")

    sells = results[results['recommendation'] == 'SELL'].copy()
    stocks_in_wallet = wallet.get_stocks()
    sells = sells[sells['ticker'].isin(stocks_in_wallet)]
    if not sells.empty:
        sells['loss_pct'] = (sells['last_close'] - sells['predicted_close']) / sells['last_close']
        first_three_sells = sells.sort_values(by='loss_pct', ascending=False).head(3)
        for idx, row in first_three_sells.iterrows():
            status = wallet.sell_stock(row['ticker'], get_price(dataoriginal, row['ticker'], cuando, 1))
            if not status.startswith("Error") and status != "":
                logging.info(f"SELL: {row['ticker']} LOSS_PCT: {row['loss_pct']:.4f} PAYLOAD: {status}")


def ensure_bq_experiments_table(client: bigquery.Client, dataset_id: str = "bolsa"):
    dataset_ref = client.dataset(dataset_id)
    try:
        client.get_dataset(dataset_ref)
    except NotFound:
        dataset = bigquery.Dataset(dataset_ref)
        dataset.location = "EU"
        client.create_dataset(dataset)

    table_ref = dataset_ref.table("experiments")
    try:
        client.get_table(table_ref)
    except NotFound:
        schema = [
            bigquery.SchemaField("experiment_name", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("run_name", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("execution_date", "TIMESTAMP", mode="REQUIRED"),
            bigquery.SchemaField("model_file", "STRING", mode="NULLABLE"),
            bigquery.SchemaField("parameters", "JSON", mode="NULLABLE"),
            bigquery.SchemaField("metrics", "JSON", mode="NULLABLE"),
        ]
        table = bigquery.Table(table_ref, schema=schema)
        client.create_table(table)


def log_experiment_to_bigquery(run_name: str, modelfile: str, params: dict, metrics: dict):
    try:
        creds = get_gcp_credentials()
        client = bigquery.Client(project=PROJECT_ID, credentials=creds)
        ensure_bq_experiments_table(client, dataset_id=BIGQUERY_DATASET)
        
        row_data = {
            "experiment_name": EXPERIMENT_NAME,
            "run_name": run_name,
            "execution_date": datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S'),
            "model_file": str(modelfile),
            "parameters": json.dumps(params),
            "metrics": json.dumps(metrics),
        }
        table_ref = client.dataset(BIGQUERY_DATASET).table("experiments")
        errors = client.insert_rows_json(table_ref, [row_data])
        if errors:
            logging.warning(f"BigQuery insert warning: {errors}")
        else:
            logging.info("Logged experiment results to BigQuery successfully.")
    except Exception as e:
        logging.warning(f"Could not log experiment to BigQuery: {e}")


def experiment(
    filedata: str = VAL_FILEDATA,
    modelfile: str = "model.h5"
):
    """Executes a Vertex AI Experiment & backtest matching the agent02-local pattern."""
    log_dir = f"experiment_{dt.now():%Y-%m-%d_%H%M%S}"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"experiment_{dt.now():%Y-%m-%d_%H%M%S}.log")
    
    logging.basicConfig(
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        encoding='utf-8',
        format='%(asctime)s: %(message)s',
        level=logging.INFO
    )

    logging.info("=" * 60)
    logging.info("STARTING VERTEX AI EXPERIMENT (RNN LSTM BACKTEST)")
    logging.info("=" * 60)

    local_file = download_if_gcs(filedata, "/tmp/ibex_data.csv")
    local_modelfile = download_if_gcs(modelfile, "/tmp/model.h5")

    if not os.path.exists(local_modelfile):
        logging.warning(f"Model file '{local_modelfile}' not found! Creating/compiling baseline RNN LSTM model...")
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(WINDOW_SIZE, 1)),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32, activation='relu')),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(1, activation='linear')
        ])
        model.compile(loss=tf.losses.MeanSquaredError(), optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))
        model.save(local_modelfile)
    else:
        logging.info(f"Loading Keras model from {local_modelfile}...")
        try:
            model = tf.keras.models.load_model(local_modelfile)
        except Exception as e:
            logging.warning(f"Standard tf.keras.models.load_model failed ({e}). Attempting fallback by rebuilding model architecture and loading weights...")
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(WINDOW_SIZE, 1)),
                tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32, activation='relu')),
                tf.keras.layers.Dropout(0.1),
                tf.keras.layers.Dense(1, activation='linear')
            ])
            model.compile(loss=tf.losses.MeanSquaredError(), optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))
            try:
                model.load_weights(local_modelfile, by_name=True, skip_mismatch=True)
                logging.info("Successfully loaded weights into fallback model architecture!")
            except Exception as e2:
                logging.warning(f"Failed to load weights: {e2}. Continuing with baseline model.")

    data = pd.read_csv(local_file)
    data['Date'] = data['Date'].astype(str).str.replace('-', '', regex=False).astype(int)
    data = data.sort_values(by=['Date'], ascending=True)
    fechasz = pd.unique(data['Date'].to_numpy())

    dataoriginal = data.copy()

    components = [
        'FDR', 'COL', 'MRL', 'ELE', 'MAP', 'FER', 'MTS', 'TEF',
        'ACS', 'MEL', 'ITX', 'IBE', 'ENG', 'PHM', 'SAN', 'ACX',
        'CABK', 'AMS', 'REP', 'CLNX', 'ANA', 'BKT', 'GRF', 'AENA',
        'IAG', 'BBVA', 'SAB'
    ]

    wallet = Wallet(INITIAL_CASH, [], [])
    tensorboard_metrics = []

    for step, fechaz in enumerate(fechasz):
        logging.info(f"PROCESSING DATE: {fechaz}")
        predictall(cuando=fechaz, model=model, wallet=wallet, dataoriginal=dataoriginal, components=components)
        step_data = dataoriginal[dataoriginal['Date'] == fechaz]
        step_prices = dict(zip(step_data['Ticker'], step_data['Close']))
        step_value = wallet.get_total_value(step_prices)
        tensorboard_metrics.append({
            "step": step,
            "total_portfolio_value": float(step_value),
            "return_pct": float((step_value / INITIAL_CASH - 1) * 100),
        })

    last_date = int(np.max(fechasz))
    last_day = dataoriginal[dataoriginal['Date'] == last_date]
    current_prices = dict(zip(last_day['Ticker'], last_day['Close']))

    metrics = wallet.status(current_prices=current_prices, initial_cash=INITIAL_CASH)

    min_date = int(np.min(fechasz))
    max_date = int(np.max(fechasz))

    params = {
        "model_file": modelfile,
        "filedata": filedata,
        "initial_cash": INITIAL_CASH,
        "window_size": WINDOW_SIZE,
        "min_date": min_date,
        "max_date": max_date,
        "num_components": len(components),
    }

    logging.info(f"Parameters: {params}")

    # Google Cloud Vertex AI Experiment Logging
    run_name = EXPERIMENT_RUN_NAME or f"rnn-lstm-run-{dt.now():%Y%m%d-%H%M%S}"
    try:
        creds = get_gcp_credentials()
        aiplatform.init(
            project=PROJECT_ID,
            location=LOCATION,
            staging_bucket=STAGING_BUCKET,
            experiment=EXPERIMENT_NAME,
            credentials=creds
        )
        
        logging.info(f"Logging to Vertex AI Experiment '{EXPERIMENT_NAME}' (Run: '{run_name}')...")
        with aiplatform.start_run(
            run_name,
            tensorboard=TENSORBOARD_RESOURCE_NAME,
        ) as run:
            aiplatform.log_params(params)
            aiplatform.log_metrics(metrics)
            for series_metric in tensorboard_metrics:
                step = series_metric.pop("step")
                aiplatform.log_time_series_metrics(series_metric, step=step)
            
        logging.info(f"Successfully logged experiment metrics to Vertex AI Experiment '{EXPERIMENT_NAME}'!")
    except Exception as e:
        logging.warning(f"Failed to log to Vertex AI Experiments: {e}")

    # Log to BigQuery
    log_experiment_to_bigquery(run_name, modelfile, params, metrics)

    return metrics


if __name__ == "__main__":
    fire.Fire(experiment)
