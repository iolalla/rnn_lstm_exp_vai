# Load environment variables from .env file if it exists
ifneq (,$(wildcard ./.env))
    include .env
    export
endif

IMAGE_URI ?= europe-docker.pkg.dev/banca-march-379915/vertexai/rnn_lstm_exp_vai:latest

help: ## show help message
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m\033[0m\n"} /^[$$()% a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

build: ## Build the Docker image (must be run from repository root)
	docker build -f Dockerfile -t $(IMAGE_URI) .

push: ## Push the Docker image to Container/Artifact Registry
	docker push $(IMAGE_URI)

cloud-build: ## Build the Docker image using Google Cloud Build (no local Docker required)
	gcloud builds submit --tag $(IMAGE_URI) .

experiment: ## Run local trading strategy backtest experiment
	uv run python3 experiment.py \
		--file1=data/IBEX-COMP-2021.csv \
		--file2=data/IBEX-COMP-2022.csv \
		--modelfile=model.h5

job: ## Submit the experiment job to Google Cloud Vertex AI
	uv run python3 job.py

all: cloud-build push ## Build and push the image
