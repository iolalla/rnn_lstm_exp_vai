#!/usr/bin/env python3
"""
Orchestrator script to submit or execute a Vertex AI Experiment run for RNN LSTM.
Runs the trading backtest experiment on Google Cloud Vertex AI Custom Job.
"""

import os
import sys
import time
import datetime
import json
import logging
import subprocess
from google.cloud import aiplatform
from google.auth.credentials import Credentials as BaseCredentials

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s: %(message)s')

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

PROJECT_ID = os.getenv("PROJECT_ID", "banca-march-379915")
LOCATION = os.getenv("LOCATION", "europe-west1")
STAGING_BUCKET = os.getenv("STAGING_BUCKET", "gs://banca-march-models-hp")
MODEL_BUCKET_NAME = os.getenv("MODEL_BUCKET_NAME", "banca-march-models").replace("gs://", "")
IMAGE_URI = os.getenv("IMAGE_URI", "europe-docker.pkg.dev/banca-march-379915/vertexai/rnn_lstm_exp_vai:latest")
SERVICE_ACCOUNT = os.getenv("SERVICE_ACCOUNT")
BIGQUERY_DATASET = os.getenv("BIGQUERY_DATASET", "bolsa")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "rnn-lstm-trading-experiment")
TENSORBOARD_NAME = os.getenv("TENSORBOARD_NAME", f"{EXPERIMENT_NAME}-tensorboard")

VAL_FILEDATA = os.getenv("VAL_FILEDATA", f"{STAGING_BUCKET}/data/reall-complete-IBEX-2021.csv")
MODEL_FILE = os.getenv("MODEL_FILE", os.getenv("EXP_MODELFILE", f"{STAGING_BUCKET}/best_model.h5"))

RUN_JOB_NAME = f"rnn-lstm-experiment-{int(time.time())}"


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


def main():
    creds = None
    try:
        creds = GcloudCredentials()
        creds.refresh()
        logging.info("Using self-refreshing gcloud credentials.")
    except Exception as e:
        try:
            import google.auth
            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            logging.info("Loaded default GCP credentials.")
        except Exception as e2:
            logging.error(f"Credentials fallback failed: {e2}")

    aiplatform.init(project=PROJECT_ID, location=LOCATION, staging_bucket=STAGING_BUCKET, credentials=creds)

    tensorboards = aiplatform.Tensorboard.list(
        filter=f'display_name="{TENSORBOARD_NAME}"',
        project=PROJECT_ID,
        location=LOCATION,
        credentials=creds,
    )
    tensorboard = tensorboards[0] if tensorboards else aiplatform.Tensorboard.create(
        display_name=TENSORBOARD_NAME,
        project=PROJECT_ID,
        location=LOCATION,
        credentials=creds,
    )

    worker_pool_specs = [
        {
            "machine_spec": {
                "machine_type": "n1-standard-4",
            },
            "replica_count": 1,
            "container_spec": {
                "image_uri": IMAGE_URI,
                "env": [
                    {"name": "PROJECT_ID", "value": PROJECT_ID},
                    {"name": "LOCATION", "value": LOCATION},
                    {"name": "STAGING_BUCKET", "value": STAGING_BUCKET},
                    {"name": "MODEL_BUCKET_NAME", "value": MODEL_BUCKET_NAME},
                    {"name": "BIGQUERY_DATASET", "value": BIGQUERY_DATASET},
                    {"name": "EXPERIMENT_NAME", "value": EXPERIMENT_NAME},
                    {"name": "EXPERIMENT_RUN_NAME", "value": RUN_JOB_NAME},
                    {"name": "TENSORBOARD_RESOURCE_NAME", "value": tensorboard.resource_name},
                ],
                "command": ["python3", "experiment.py"],
                "args": [
                    f"--filedata={VAL_FILEDATA}",
                    f"--modelfile={MODEL_FILE}"
                ]
            },
        }
    ]

    logging.info(f"Submitting Custom Job '{RUN_JOB_NAME}' to Vertex AI for Experiment '{EXPERIMENT_NAME}'...")
    custom_job = aiplatform.CustomJob(
        display_name=RUN_JOB_NAME,
        worker_pool_specs=worker_pool_specs,
        base_output_dir=f"{STAGING_BUCKET}/experiments/{RUN_JOB_NAME}"
    )

    custom_job.run(
        service_account=SERVICE_ACCOUNT,
        tensorboard=tensorboard.resource_name,
        scheduling_strategy=aiplatform.compat.types.custom_job.Scheduling.Strategy.SPOT,
        sync=True,
    )
    logging.info("Vertex AI Experiment CustomJob finished successfully!")


if __name__ == "__main__":
    main()
