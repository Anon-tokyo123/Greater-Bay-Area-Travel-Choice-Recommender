"""API tests covering synthetic demo mode, input validation, caching, and error handling."""

import os

os.environ["GBA_DEMO_MODE"] = "1"
os.environ["GBA_SURVEY_PATH"] = "demo-mode-must-not-read-a-survey.xlsx"

import pytest
from fastapi.testclient import TestClient

import api
from api import app, get_long_data, models_cache

client = TestClient(app)

VALID_PARAMS = {
    "purpose": "Work",
    "distance": "Short (50km)",
    "mode": "HSR",
}

VALID_PAYLOAD = {
    "fare": 120,
    "in_vehicle_time": 45,
    "waiting_time": 15,
    "access_egress_time": 18,
    "transfer_time": 4,
    "crowding_level": 0.3,
    "customs_clearance_time": 15,
}


def setup_function():
    get_long_data.cache_clear()
    models_cache.clear()


def test_root_identifies_synthetic_demo_mode():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["data_source"] == "synthetic_demo"
    assert "Synthetic demo only" in response.json()["notice"]


@pytest.mark.parametrize("purpose", ["Work", "Non-Work"])
def test_vtts_endpoint_runs_for_all_purposes(purpose):
    response = client.get("/vtts", params={"purpose": purpose})

    assert response.status_code == 200
    body = response.json()
    assert body["trip_purpose"] == purpose
    assert body["data_source"] == "synthetic_demo"
    assert set(body["vtts_hkd_per_hour"]) == {
        "Short (50km)",
        "Medium (100km)",
        "Long (150km)",
    }
    for distance_values in body["vtts_hkd_per_hour"].values():
        assert set(distance_values) == {
            "in-vehicle time",
            "access & egress time",
            "customs clearance time",
        }


def test_vtts_rejects_invalid_purpose():
    response = client.get("/vtts", params={"purpose": "Leisure"})

    assert response.status_code == 422


def test_predict_choice_returns_binary_score_in_demo_mode():
    response = client.post("/predict_choice", params=VALID_PARAMS, json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["data_source"] == "synthetic_demo"
    assert body["tested_mode"] == "HSR"
    assert 0 <= body["estimated_binary_choice_probability"] <= 1
    assert "not normalized" in body["interpretation"]


@pytest.mark.parametrize("mode", ["Bus/MTR", "HSR", "Taxi", "Private Car", "eVTOL"])
def test_predict_choice_accepts_all_supported_modes(mode):
    params = {**VALID_PARAMS, "mode": mode}
    response = client.post("/predict_choice", params=params, json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["tested_mode"] == mode
    assert 0 <= body["estimated_binary_choice_probability"] <= 1


@pytest.mark.parametrize("crowding_level", [0.0, 1.0])
def test_predict_choice_accepts_crowding_boundaries(crowding_level):
    payload = {**VALID_PAYLOAD, "crowding_level": crowding_level}
    response = client.post("/predict_choice", params=VALID_PARAMS, json=payload)

    assert response.status_code == 200


@pytest.mark.parametrize("crowding_level", [-0.01, 1.01])
def test_predict_choice_rejects_out_of_range_crowding(crowding_level):
    payload = {**VALID_PAYLOAD, "crowding_level": crowding_level}
    response = client.post("/predict_choice", params=VALID_PARAMS, json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "field",
    [
        "fare",
        "in_vehicle_time",
        "waiting_time",
        "access_egress_time",
        "transfer_time",
        "customs_clearance_time",
    ],
)
def test_predict_choice_rejects_negative_numeric_fields(field):
    payload = {**VALID_PAYLOAD, field: -1}
    response = client.post("/predict_choice", params=VALID_PARAMS, json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "param_key,bad_value",
    [
        ("purpose", "Invalid"),
        ("distance", "Ultra (500km)"),
        ("mode", "Ferry"),
    ],
)
def test_predict_choice_rejects_invalid_query_enums(param_key, bad_value):
    params = {**VALID_PARAMS, param_key: bad_value}
    response = client.post("/predict_choice", params=params, json=VALID_PAYLOAD)

    assert response.status_code == 422


def test_predict_choice_rejects_missing_required_field():
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "fare"}
    response = client.post("/predict_choice", params=VALID_PARAMS, json=payload)

    assert response.status_code == 422


def test_predict_choice_is_deterministic_and_caches_scenario_model():
    first = client.post("/predict_choice", params=VALID_PARAMS, json=VALID_PAYLOAD)
    second = client.post("/predict_choice", params=VALID_PARAMS, json=VALID_PAYLOAD)

    assert first.status_code == 200
    assert second.status_code == 200
    assert (
        first.json()["estimated_binary_choice_probability"]
        == second.json()["estimated_binary_choice_probability"]
    )
    assert ("Work", "Short (50km)") in models_cache


def test_higher_fare_reduces_choice_probability():
    low_fare = client.post(
        "/predict_choice", params=VALID_PARAMS, json={**VALID_PAYLOAD, "fare": 20}
    )
    high_fare = client.post(
        "/predict_choice", params=VALID_PARAMS, json={**VALID_PAYLOAD, "fare": 1500}
    )

    assert low_fare.status_code == 200
    assert high_fare.status_code == 200
    assert (
        low_fare.json()["estimated_binary_choice_probability"]
        > high_fare.json()["estimated_binary_choice_probability"]
    )


def test_missing_private_workbook_returns_503_while_root_stays_healthy(monkeypatch):
    monkeypatch.setattr(api, "DEMO_MODE", False)
    get_long_data.cache_clear()
    models_cache.clear()

    root_response = client.get("/")
    vtts_response = client.get("/vtts", params={"purpose": "Work"})
    predict_response = client.post(
        "/predict_choice", params=VALID_PARAMS, json=VALID_PAYLOAD
    )

    assert root_response.status_code == 200
    assert root_response.json()["data_source"] == "restricted_survey"
    assert vtts_response.status_code == 503
    assert predict_response.status_code == 503
