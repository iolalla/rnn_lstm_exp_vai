FROM gcr.io/deeplearning-platform-release/tf-cpu.2-15.py310
WORKDIR /app

# Install dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy shared utilities and modules
COPY model_metadata.py /app/model_metadata.py
COPY shared /app/shared

# Copy experiment script
COPY experiment.py /app/experiment.py
# Copy Environment variables
COPY .env /app/.env
# Default entry point
ENTRYPOINT ["python", "experiment.py"]
