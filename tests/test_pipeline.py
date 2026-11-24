import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.mp163.clean import clean_train

client = TestClient(app)


def test_clean_train_fixes_duplicates_typos_and_spelling():
    sample = pd.DataFrame([
        {
            "record_id": "R1", "date": "2026-01-01", "rooms": 3, "members": 4,
            "ac_hours_per_day": 5.0, "avg_temp_c": 25.0, "house_area_sqft": 1200,
            "solar_kw": 1.0, "connection": " sho. ", "feeder": "Feeder-1", "units_kwh": 5000,
        },
        {
            "record_id": "R1", "date": "2026-01-01", "rooms": 3, "members": 4,
            "ac_hours_per_day": 5.0, "avg_temp_c": 25.0, "house_area_sqft": 1200,
            "solar_kw": 1.0, "connection": " sho. ", "feeder": "Feeder-1", "units_kwh": 5000,
        },
        {
            "record_id": "R2", "date": "2026-01-02", "rooms": 2, "members": 3,
            "ac_hours_per_day": 2.0, "avg_temp_c": 20.0, "house_area_sqft": 900,
            "solar_kw": 0.5, "connection": "DOM.", "feeder": "Feeder-2", "units_kwh": 320,
        },
    ])
    cleaned = clean_train(sample)
    assert len(cleaned) == 2
    assert cleaned.loc[0, "units_kwh"] == 500.0
    assert list(cleaned["connection"]) == ["shop_cum_home", "domestic"]


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_predict_rejects_invalid_temp_and_area():
    valid_payload = {
        "rooms": 3,
        "members": 4,
        "ac_hours_per_day": 6.0,
        "avg_temp_c": 35.0,
        "house_area_sqft": 1500,
        "solar_kw": 1.5,
        "connection": "domestic",
        "feeder": "Feeder-1",
    }

    bad_temp = {**valid_payload, "avg_temp_c": 66.0}
    assert client.post("/predict", json=bad_temp).status_code == 422

    bad_area = {**valid_payload, "house_area_sqft": 149}
    assert client.post("/predict", json=bad_area).status_code == 422


def test_predict_valid_request():
    payload = {
        "rooms": 3,
        "members": 4,
        "ac_hours_per_day": 6.0,
        "avg_temp_c": 35.0,
        "house_area_sqft": 1500,
        "solar_kw": 1.5,
        "connection": "domestic",
        "feeder": "Feeder-1",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    assert "prediction" in res.json()
    assert isinstance(res.json()["prediction"], float)