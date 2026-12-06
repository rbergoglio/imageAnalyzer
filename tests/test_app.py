"""Tests for the Flask routes. The model is never called: providers are replaced by fakes."""
import io

import pytest

import analyzer
from app import app as flask_app
from schemas import ProviderResult

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"0" * 16
GOOD_ANSWER = '{"description": "leopard", "color": "yellow"}'


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


@pytest.fixture
def fake_gemini(monkeypatch):
    """Replace the Gemini strategy with a fake that returns a fixed good answer."""

    def fake(image_b64, mime_type, message, history=None):
        return ProviderResult(text=GOOD_ANSWER, model="fake-model", input_tokens=100, output_tokens=5)

    monkeypatch.setitem(analyzer.STRATEGIES, "gemini", fake)


def post(client, data=None):
    # Files go inside `data` as (file_object, filename) tuples; the test client
    # sends them as multipart form data.
    return client.post("/analyze", data=data or {}, content_type="multipart/form-data")


def test_index_page_loads_and_lists_both_models(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Gemini" in response.data
    assert b"Claude" in response.data


def test_unknown_provider_is_rejected(client):
    response = post(client, data={"provider": "openai", "image": (upload(PNG_BYTES), "a.png")})
    assert response.status_code == 400
    assert b"Unknown provider" in response.data


def test_missing_file_is_rejected(client):
    response = post(client, data={"provider": "gemini"})
    assert response.status_code == 400
    assert b"Missing file" in response.data


def test_empty_file_is_rejected(client):
    response = post(client, data={"provider": "gemini", "image": (upload(b""), "a.png")})
    assert response.status_code == 400
    assert b"File is empty" in response.data


def test_unsupported_file_type_is_rejected_even_if_named_png(client):
    # The filename says PNG, but the bytes are a GIF: the bytes win.
    response = post(client, data={"provider": "gemini", "image": (upload(b"GIF89a...."), "fake.png")})
    assert response.status_code == 400
    assert b"Only PNG or JPEG" in response.data


def test_successful_analysis_shows_result_and_usage(client, fake_gemini):
    response = post(client, data={"provider": "gemini", "image": (upload(PNG_BYTES), "a.png")})
    assert response.status_code == 200
    assert b"leopard" in response.data
    assert b"yellow" in response.data
    assert b"fake-model" in response.data
    assert b"100 input" in response.data


def test_analysis_failure_shows_error_on_form(client, monkeypatch):
    def failing(image_b64, mime_type, message, history=None):
        return ProviderResult(text="not json", model="fake-model")

    monkeypatch.setitem(analyzer.STRATEGIES, "gemini", failing)

    response = post(client, data={"provider": "gemini", "image": (upload(PNG_BYTES), "a.png")})
    assert response.status_code == 502
    assert b"did not give a valid answer" in response.data


def upload(data: bytes) -> io.BytesIO:
    """Wrap raw bytes as a file-like object for the multipart upload."""
    return io.BytesIO(data)
