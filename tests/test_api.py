from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def valid_payload():
    return {"trip_hours": 8, "distance_from_shore_km": 30, "crew": 6,
            "wave_height_m": 1.2, "water_temp_c": 28, "net_length_m": 400,
            "boat": "motorised", "harbour": "North Jetty"}

def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_distance_limit_is_enforced():
    payload = valid_payload(); payload["distance_from_shore_km"] = 101
    assert client.post("/predict", json=payload).status_code == 422

def test_negative_wave_is_rejected():
    payload = valid_payload(); payload["wave_height_m"] = -0.1
    assert client.post("/predict", json=payload).status_code == 422

def test_extra_field_is_rejected():
    payload = valid_payload(); payload["surprise"] = 1
    assert client.post("/predict", json=payload).status_code == 422
