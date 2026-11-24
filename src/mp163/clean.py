import pandas as pd


def clean_train(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Drop exact duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Fix 10x target typos (values > 2000 kWh)
    typo_mask = df["units_kwh"] > 2000
    df.loc[typo_mask, "units_kwh"] = df.loc[typo_mask, "units_kwh"] / 10.0

    # 3. Standardize spelling variants in connection
    conn = (
        df["connection"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .replace({"sho.": "shop_cum_home", "dom.": "domestic"})
    )
    df["connection"] = conn
    return df