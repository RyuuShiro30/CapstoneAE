from fastapi.testclient import TestClient
from app.core.config import Settings
from app.main import create_app

client = TestClient(create_app(Settings()))


def test_valid_input():
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "test-01", "message": "Ada ikan gurame?"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_empty_and_whitespace_message():
    for invalid_msg in ["", "     ", "\n\t  "]:
        response = client.post(
            "/api/v1/chat",
            json={"session_id": "test-01", "message": invalid_msg},
        )
        data = response.json()
        assert response.status_code == 400
        assert data["status"] == "error"
        assert data["error_code"] == "INVALID_INPUT"


def test_symbols_only_message():
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "test-01", "message": "!@#$%^&*() ???"},
    )
    data = response.json()
    assert response.status_code == 400
    assert data["status"] == "error"
    assert data["error_code"] == "INVALID_INPUT"


def test_empty_session_id():
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "   ", "message": "Halo min"},
    )
    data = response.json()
    assert response.status_code == 400
    assert data["status"] == "error"
    assert data["error_code"] == "INVALID_INPUT"


def test_message_exceeds_max_length():
    long_message = "a" * 501
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "test-01", "message": long_message},
    )
    data = response.json()
    assert response.status_code == 400
    assert data["status"] == "error"
    assert data["error_code"] == "INVALID_INPUT"