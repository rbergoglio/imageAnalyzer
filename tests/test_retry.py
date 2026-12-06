"""Tests for the retry loop in analyzer.describe_image.

A fake provider returns scripted answers, so no real API calls are made.
"""
import base64

import pytest

import analyzer
from schemas import AnalysisFailed, ProviderResult

BAD_ANSWER = '{"description": "this description is far too long to be accepted", "color": "red"}'
GOOD_ANSWER = '{"description": "leopard", "color": "yellow"}'

# A tiny PNG-looking payload: Input only checks the signature and size.
FAKE_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 16).decode("ascii")


@pytest.fixture
def fake_provider(monkeypatch):
    """Register a scripted provider under the name 'fake'.

    Set fake.script to the answers to return, in order. fake.calls records the
    history each call received.
    """

    class Fake:
        def __init__(self):
            self.script: list[str] = []
            self.calls: list[list[tuple[str, str]]] = []

        def __call__(self, image_b64, mime_type, message, history=None):
            self.calls.append(list(history or []))
            text = self.script.pop(0)
            return ProviderResult(text=text, model="fake-model", input_tokens=10, output_tokens=5)

    fake = Fake()
    monkeypatch.setitem(analyzer.STRATEGIES, "fake", fake)
    return fake


@pytest.mark.skipif(analyzer.MAX_ATTEMPTS < 2, reason="needs MAX_ATTEMPTS >= 2 to test a retry")
def test_bad_then_good_answer_succeeds_on_second_call(fake_provider):
    fake_provider.script.extend([BAD_ANSWER, GOOD_ANSWER])

    result = analyzer.describe_image("fake", FAKE_PNG_B64, "image/png")

    assert result.output.description == "leopard"
    assert len(fake_provider.calls) == 2
    # The second call must carry the bad answer and a feedback note about it.
    assert len(fake_provider.calls[1]) == 1
    bad_text, feedback = fake_provider.calls[1][0]
    assert bad_text == BAD_ANSWER
    assert "description" in feedback


def test_every_attempt_bad_raises_after_max_attempts(fake_provider):
    fake_provider.script.extend([BAD_ANSWER] * analyzer.MAX_ATTEMPTS)

    with pytest.raises(AnalysisFailed):
        analyzer.describe_image("fake", FAKE_PNG_B64, "image/png")

    assert len(fake_provider.calls) == analyzer.MAX_ATTEMPTS


def test_good_first_answer_makes_one_call_with_no_history(fake_provider):
    fake_provider.script.append(GOOD_ANSWER)

    result = analyzer.describe_image("fake", FAKE_PNG_B64, "image/png")

    assert result.output.color.value == "yellow"
    assert len(fake_provider.calls) == 1
    assert fake_provider.calls[0] == []


def test_unknown_provider_is_rejected_without_calling_anything(fake_provider):
    with pytest.raises(AnalysisFailed):
        analyzer.describe_image("nope", FAKE_PNG_B64, "image/png")

    assert fake_provider.calls == []
