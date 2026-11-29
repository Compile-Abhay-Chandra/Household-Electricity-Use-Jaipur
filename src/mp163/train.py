import hashlib
import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.mp163.clean import clean_train

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

NUM_FEATURES = [
    "rooms", "members", "ac_hours_per_day",
    "avg_temp_c", "house_area_sqft", "solar_kw",
]
CAT_FEATURES = ["connection", "feeder"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def file_sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_pipeline(regressor) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    return Pipeline([("prep", preprocessor), ("model", regressor)])


def train_v1() -> None:
    params = load_params()
    train_path = params["data"]["train_path"]
    later_path = params["data"]["later_path"]
    seed = params["model"]["random_state"]

    sha = file_sha256(train_path)
    train_clean = clean_train(pd.read_csv(train_path))
    later = pd.read_csv(later_path)

    X_train = train_clean[ALL_FEATURES]
    y_train = train_clean["units_kwh"]
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=seed
    )

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    candidates = {
        "ridge_alpha_1": Ridge(alpha=1.0),
        "ridge_alpha_10": Ridge(alpha=10.0),
        "rf_100": RandomForestRegressor(n_estimators=100, random_state=seed),
        "gbr_100": GradientBoostingRegressor(n_estimators=100, random_state=seed),
    }

    best_name, best_val_mae = None, float("inf")

    for name, reg in candidates.items():
        with mlflow.start_run(run_name=name):
            pipe = build_pipeline(reg)
            pipe.fit(X_tr, y_tr)

            val_mae = mean_absolute_error(y_val, pipe.predict(X_val))
            later_mae = mean_absolute_error(later["units_kwh"], pipe.predict(later[ALL_FEATURES]))

            mlflow.log_param("data_sha256", sha)
            mlflow.log_param("model_name", name)
            mlflow.log_params({f"hp_{k}": v for k, v in reg.get_params().items()})
            mlflow.log_metric("val_mae", val_mae)
            mlflow.log_metric("mae_later", later_mae)

            logger.info("%s: val_mae=%.2f, mae_later=%.2f", name, val_mae, later_mae)

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_name = name

    # Refit best v1 on full cleaned train.csv and register as version 1
    reg_name = params["mlflow"]["registered_model_name"]
    with mlflow.start_run(run_name=f"v1_best_{best_name}") as run:
        v1_pipe = build_pipeline(candidates[best_name])
        v1_pipe.fit(X_train, y_train)

        later_mae = mean_absolute_error(later["units_kwh"], v1_pipe.predict(later[ALL_FEATURES]))
        mlflow.log_param("data_sha256", sha)
        mlflow.log_param("model_name", best_name)
        mlflow.log_param("stage", "v1_full_train")
        mlflow.log_params({f"hp_{k}": v for k, v in candidates[best_name].get_params().items()})
        mlflow.log_metric("best_val_mae", best_val_mae)
        mlflow.log_metric("mae_later", later_mae)

        mlflow.sklearn.log_model(
            v1_pipe,
            name="model",
            registered_model_name=reg_name,
            serialization_format="cloudpickle",
        )

        client = MlflowClient()
        versions = client.search_model_versions(f"name='{reg_name}'")
        v1_ver = max(int(v.version) for v in versions)
        client.set_registered_model_alias(reg_name, "champion", str(v1_ver))

        Path(params["model"]["output_path"]).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v1_pipe, params["model"]["output_path"])

        logger.info("Registered v1 (%s) as version %s (@champion)", best_name, v1_ver)
        logger.info("best_run_id: %s", run.info.run_id)


if __name__ == "__main__":
    train_v1()