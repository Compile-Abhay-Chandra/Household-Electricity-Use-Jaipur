# MP163 — Household Electricity Use (Jaipur)

- **Group ID:** G123
- **Problem ID:** MP163
- **Course:** SCSE3040 MLOps (Batch 60, Faculty: Pulkit Dwivedi)

## Team Members
- S24CSEU1904 — Raunit Singh
- S24CSEU2593 — Abhijeet Singh
- S24CSEU1931 — Abhay Chandra
- S24CSEU1906 — Krish Kumar
- S24CSEU2667 — Bhoomi Chaudhary

## Project Overview

This project focuses on analyzing and predicting household electricity
consumption in Jaipur using machine learning techniques.

The objective is to build a reproducible ML pipeline that includes
data preprocessing, model training, evaluation, experiment tracking,
and deployment using MLOps practices.

## MLOps Tools and Technologies

- Python for data processing and model development
- Pandas and NumPy for data manipulation
- Scikit-learn for machine learning
- MLflow for experiment tracking and model management
- DVC for data and pipeline versioning
- FastAPI for model serving
- Docker for containerization
- Kubernetes for deployment and orchestration
- GitHub Actions for automated testing

## Project Workflow

1. Data ingestion and validation
2. Data preprocessing and cleaning
3. Model training and evaluation
4. Experiment tracking using MLflow
5. Model serving through FastAPI
6. Containerization using Docker
7. Deployment using Kubernetes
8. Automated testing using GitHub Actions

## Setup and Running Locally

```bash
pip install -r requirements.txt

# Run tests
python -m pytest -v

# Train the model (writes models/model.joblib and logs to MLflow)
python -m src.mp163.train

# Serve predictions via FastAPI
uvicorn app.main:app --reload
# then POST to http://localhost:8000/predict, GET http://localhost:8000/health

# View MLflow experiment tracking UI
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Build and run with Docker instead:

```bash
docker build -t mp163-electricity .
docker run -p 8000:8000 mp163-electricity
```

### Note on data

`data/raw/train.csv` and `data/raw/later.csv` are tracked via DVC
(`.dvc` pointer files only — no remote storage is configured yet), so a
fresh clone will not have the raw training data available via `dvc pull`.
`data/raw/holdout_features.csv` and the trained `models/model.joblib` are
committed directly, so inference and the test suite work out of the box
without needing to pull the raw data.
