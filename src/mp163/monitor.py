import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from src.mp163.clean import clean_train
from src.mp163.train import ALL_FEATURES, NUM_FEATURES, build_pipeline, file_sha256, load_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(np.quantile(expected, quantiles))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)

    exp_pct = np.where(exp_counts == 0, 1e-6, exp_counts / len(expected))
    act_pct = np.where(act_counts == 0, 1e-6, act_counts / len(actual))
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def should_promote(mae_v1: float, mae_v2: float, threshold: float) -> bool:
    """Check whether the retrained model meets the promotion threshold."""

    if mae_v1 <= 0:
        raise ValueError("Baseline MAE must be greater than zero")

    if mae_v2 < 0:
        raise ValueError("New model MAE cannot be negative")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")

    improvement = (mae_v1 - mae_v2) / mae_v1

    return improvement >= threshold



def run_monitoring_and_retrain() -> None:
    params = load_params()
    train_path = params["data"]["train_path"]
    later_path = params["data"]["later_path"]
    holdout_path = params["data"]["holdout_path"]
    pred_path = params["data"]["predictions_path"]
    reg_name = params["mlflow"]["registered_model_name"]
    threshold = params["model"]["promotion_threshold"]

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    train_clean = clean_train(pd.read_csv(train_path))
    later = pd.read_csv(later_path)
    holdout = pd.read_csv(holdout_path)
    sha = file_sha256(train_path)

    # 1. PSI per numeric feature
    psi_scores = {col: round(compute_psi(train_clean[col], later[col], 10), 4) for col in NUM_FEATURES}
    most_drifted = max(psi_scores, key=psi_scores.get)
    logger.info("PSI: %s", psi_scores)
    logger.info("most_drifted_feature: %s", most_drifted)

    # 2. Load v1 and compute MAE per feeder on later.csv
    v1_model = mlflow.sklearn.load_model(f"models:/{reg_name}/1")
    later_eval = later.copy()
    later_eval["pred_v1"] = v1_model.predict(later[ALL_FEATURES])

    mae_by_group = {
        feeder: round(mean_absolute_error(grp["units_kwh"], grp["pred_v1"]), 2)
        for feeder, grp in later_eval.groupby("feeder")
    }
    worst_group = max(mae_by_group, key=mae_by_group.get)
    logger.info("mae_by_group: %s", mae_by_group)
    logger.info("worst_served_group: %s", worst_group)

    # 3. Sort later.csv by date, split 70/30, retrain v2
    later_sorted = later.sort_values(["date", "record_id"]).reset_index(drop=True)
    split_idx = int(len(later_sorted) * 0.7)
    later_70 = later_sorted.iloc[:split_idx]
    later_30 = later_sorted.iloc[split_idx:]

    retrain_df = pd.concat([train_clean, later_70], ignore_index=True)

    with mlflow.start_run(run_name="v2_retrained"):
        v2_model = build_pipeline(Ridge(alpha=1.0))
        v2_model.fit(retrain_df[ALL_FEATURES], retrain_df["units_kwh"])

        mae_v1_check = mean_absolute_error(later_30["units_kwh"], v1_model.predict(later_30[ALL_FEATURES]))
        mae_v2_check = mean_absolute_error(later_30["units_kwh"], v2_model.predict(later_30[ALL_FEATURES]))
        rel_improvement = (mae_v1_check - mae_v2_check) / mae_v1_check
        decision = "promote" if should_promote(mae_v1_check, mae_v2_check, threshold) else "keep"

        mlflow.log_param("data_sha256", sha)
        mlflow.log_param("stage", "v2_retrain")
        mlflow.log_param("decision", decision)
        mlflow.log_param("most_drifted_feature", most_drifted)
        mlflow.log_param("worst_served_feeder", worst_group)
        mlflow.log_param("promotion_threshold", threshold)
        mlflow.log_metric("mae_v1_on_check", mae_v1_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_check)
        mlflow.log_metric("rel_improvement", rel_improvement)
        mlflow.log_metrics({f"psi_{col}": val for col, val in psi_scores.items()})
        mlflow.log_metrics({f"mae_feeder_{feeder}": val for feeder, val in mae_by_group.items()})

        mlflow.sklearn.log_model(
            v2_model,
            name="model",
            registered_model_name=reg_name,
            serialization_format="cloudpickle",
        )

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{reg_name}'")
    v2_ver = max(int(v.version) for v in versions)

    if decision == "promote":
        client.set_registered_model_alias(reg_name, "champion", str(v2_ver))
        champion_version = v2_ver
        champion_model = v2_model
    else:
        champion_version = 1
        champion_model = v1_model

    joblib.dump(champion_model, params["model"]["output_path"])

    # 4. Predict holdout_features.csv with @champion
    preds = champion_model.predict(holdout[ALL_FEATURES])
    out = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": np.round(preds, 2),
    })
    Path(pred_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(pred_path, index=False)

    logger.info("mae_v1_on_check: %.2f", mae_v1_check)
    logger.info("mae_v2_on_check: %.2f", mae_v2_check)
    logger.info("decision: %s (champion_version=%s)", decision, champion_version)
    logger.info("Saved %d predictions to %s", len(out), pred_path)


if __name__ == "__main__":
    run_monitoring_and_retrain()