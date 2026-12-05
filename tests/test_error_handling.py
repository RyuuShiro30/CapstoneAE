from fastapi.testclient import TestClient
from app.core.config import Settings
from app.main import create_app


def test_malformed_json_payload_returns_400():
    client = TestClient(create_app(Settings()))
    response = client.post(
        "/api/v1/chat",
        content="{bukan-json-valid",
        headers={"Content-Type": "application/json"},
    )
    data = response.json()
    assert response.status_code == 400
    assert data["status"] == "error"
    assert data["error_code"] == "INVALID_INPUT"


def test_chat_service_crash_returns_503_without_leaking_trace():
    class FailingChatService:
        async def respond(self, _message: str):
            raise RuntimeError("SECRET_DB_OR_API_KEY_ERROR")

    client = TestClient(create_app(Settings(), chat_service=FailingChatService()))
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "err-01", "message": "Halo min"},
    )
    body = response.json()
    assert response.status_code == 503
    assert body["detail"]["error_code"] == "AI_SERVICE_UNAVAILABLE"
    assert "SECRET_DB_OR_API_KEY_ERROR" not in response.text


def test_unhandled_app_exception_returns_safe_json():
    app_instance = create_app(Settings())

    @app_instance.get("/trigger-crash")
    async def trigger_crash():
        raise ZeroDivisionError("internal division failure")

    client = TestClient(app_instance, raise_server_exceptions=False)
    response = client.get("/trigger-crash")
    body = response.json()
    assert response.status_code == 503
    assert body["status"] == "error"
    assert body["error_code"] == "AI_SERVICE_UNAVAILABLE"
    assert "internal division failure" not in response.text