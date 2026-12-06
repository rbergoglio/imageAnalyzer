"""Tests for the shared schemas: image checks, output validation, and cost."""
import base64

import pytest
from pydantic import ValidationError

from analyzer import estimate_cost
from schemas import Color, Input, Output, detect_mime

PNG_HEADER = b"\x89PNG\r\n\x1a\n"
JPEG_HEADER = b"\xff\xd8\xff"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# --- detect_mime -----------------------------------------------------------

def test_detect_mime_recognises_png_and_jpeg():
    assert detect_mime(PNG_HEADER + b"rest") == "image/png"
    assert detect_mime(JPEG_HEADER + b"rest") == "image/jpeg"


def test_detect_mime_rejects_other_data():
    assert detect_mime(b"GIF89a....") is None
    assert detect_mime(b"") is None


def test_detect_mime_reads_real_fixtures(fixtures_dir):
    assert detect_mime((fixtures_dir / "transparent.png").read_bytes()) == "image/png"
    assert detect_mime((fixtures_dir / "EUR_cat_transparent.png").read_bytes()) == "image/png"


# --- Input -----------------------------------------------------------------

def test_input_accepts_matching_png():
    request = Input(message="hi", image=b64(PNG_HEADER + b"0" * 8), mime_type="image/png")
    assert request.mime_type == "image/png"


def test_input_rejects_mime_that_does_not_match_bytes():
    # A PNG declared as JPEG must fail, even though both types are allowed.
    with pytest.raises(ValidationError):
        Input(message="hi", image=b64(PNG_HEADER + b"0" * 8), mime_type="image/jpeg")


def test_input_rejects_bad_base64():
    with pytest.raises(ValidationError):
        Input(message="hi", image="not base64!!", mime_type="image/png")


def test_input_rejects_unsupported_bytes():
    with pytest.raises(ValidationError):
        Input(message="hi", image=b64(b"GIF89a...."), mime_type="image/png")


def test_input_rejects_images_over_10_mb():
    too_big = PNG_HEADER + b"0" * (10 * 1024 * 1024)
    with pytest.raises(ValidationError):
        Input(message="hi", image=b64(too_big), mime_type="image/png")


def test_input_rejects_empty_message():
    with pytest.raises(ValidationError):
        Input(message="", image=b64(PNG_HEADER), mime_type="image/png")


# --- Output ----------------------------------------------------------------

def test_output_accepts_valid_json():
    output = Output.model_validate_json('{"description": "leopard", "color": "yellow"}')
    assert output.color == Color.YELLOW


def test_output_rejects_description_longer_than_20_chars():
    with pytest.raises(ValidationError):
        Output.model_validate_json('{"description": "' + "x" * 21 + '", "color": "red"}')


def test_output_rejects_color_outside_enum():
    with pytest.raises(ValidationError):
        Output.model_validate_json('{"description": "leopard", "color": "beige"}')


def test_output_rejects_extra_fields():
    # extra="forbid" is what makes the schema acceptable to Claude.
    with pytest.raises(ValidationError):
        Output.model_validate_json('{"description": "leopard", "color": "red", "reasoning": "x"}')


def test_output_schema_forbids_additional_properties():
    assert Output.model_json_schema()["additionalProperties"] is False


# --- estimate_cost ---------------------------------------------------------

def test_estimate_cost_uses_price_per_million_tokens():
    # claude-haiku-5-5 is priced at $0.10 input and $0.50 output per million tokens.
    cost = estimate_cost("claude-haiku-5-5", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == pytest.approx(0.60)


def test_estimate_cost_is_none_for_unknown_model():
    assert estimate_cost("some-unknown-model", 100, 100) is None


def test_estimate_cost_is_none_when_usage_missing():
    assert estimate_cost("claude-haiku-5-5", None, 100) is None
