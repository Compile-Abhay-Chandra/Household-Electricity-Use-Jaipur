import logging

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_audit() -> None:
    params = load_params()
    train = pd.read_csv(params["data"]["train_path"])
    later = pd.read_csv(params["data"]["later_path"])
    holdout = pd.read_csv(params["data"]["holdout_path"])

    num_cols = [
        "rooms", "members", "ac_hours_per_day",
        "avg_temp_c", "house_area_sqft", "solar_kw",
    ]

    # 1. Leaking column
    extra_cols = set(train.columns) - set(holdout.columns) - {"units_kwh"}
    logger.info("1. Leaking columns: %s", extra_cols if extra_cols else "None")

    # 2. Unit mixup by feeder
    logger.info("2. Unit mixup check (median by feeder):\n%s", train.groupby("feeder")[num_cols].median().round(2))

    # 3. Sentinel values
    logger.info("3. Sentinel value check (min/max per numeric column):\n%s", train[num_cols].agg(["min", "max"]))

    # 4. Duplicate rows
    dup_count = int(train.duplicated().sum())
    logger.info("4. Duplicate rows: %d", dup_count)

    # 5. Stuck sensor (longest consecutive run sorted by date)
    dedup = train.drop_duplicates().sort_values(["date", "record_id"]).reset_index(drop=True)
    logger.info("5. Longest consecutive identical runs:")
    for col in num_cols:
        s = dedup[col]
        run_id = (s != s.shift()).cumsum()
        max_run = int(dedup.groupby(run_id).size().max())
        logger.info("   %s: %d rows", col, max_run)

    # 6. Target typos (10x too big)
    typo_count = int((train["units_kwh"] > 2000).sum())
    logger.info("6. Target typos (units_kwh > 2000): %d", typo_count)

    # 7. Spelling variants
    logger.info("7. Spelling variants in 'connection':")
    logger.info("   Raw unique values in train: %d", train["connection"].nunique())
    logger.info(
        "   Clean levels in later.csv:  %d -> %s",
        later["connection"].nunique(), sorted(later["connection"].unique()),
    )


if __name__ == "__main__":
    run_audit()