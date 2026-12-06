from pydantic import ValidationError

from schemas import AnalysisFailed, AnalysisResult, Input, Output, ProviderResult, detect_mime
from gemini_provider import ask_gemini
from claude_provider import ask_claude


# provider name -> function that sends (image_b64, mime_type, message, history) and returns a ProviderResult.
# history is a list of (bad_answer, feedback) pairs from earlier attempts.
# A provider that isn't in this dict is simply "not available".
STRATEGIES = {
    "gemini": ask_gemini,
    "claude": ask_claude,
}

# Prices in US dollars per million tokens: model id -> (input, output).
# Check the provider's pricing page and update these when prices change.
# Models missing from this dict still work; the UI just shows the cost as unknown.
PRICES_PER_MILLION = {
    "claude-haiku-5-5": (0.10, 0.50),  # from the Claude model table; verify on the pricing page
    "gemini-3.5-flash-lite": (0, 0),  # from the Gemini pricing page; verify on the pricing page
}


def estimate_cost(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    price = PRICES_PER_MILLION.get(model)
    if price is None or input_tokens is None or output_tokens is None:
        return None
    input_price, output_price = price
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


# Re-exported so app.py and main.py can keep importing everything from here.
__all__ = ["AnalysisFailed", "AnalysisResult", "Output", "STRATEGIES", "describe_image", "detect_mime"]


MAX_ATTEMPTS = 3


def _feedback_from(exc: ValidationError) -> str:
    """Turn a Pydantic error into a short note the model can act on."""
    problems = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or "answer"
        problems.append(f"{field}: {err['msg']}")
    return (
        "Your previous answer was not valid for the required format. Problems: "
        + "; ".join(problems)
        + ". Answer again, following the format exactly."
    )


def describe_image(provider: str, image_b64: str, mime_type: str) -> AnalysisResult:
    ask = STRATEGIES.get(provider)
    if ask is None:
        raise AnalysisFailed(f"Provider '{provider}' is not available.")

    try:
        request = Input(
            message="Describe the subject of the image in one word, and then the subject's color in one word, ignoring the background.",
            image=image_b64,
            mime_type=mime_type,
        )
    except ValidationError as exc:
        raise AnalysisFailed("The image was rejected before analysis.") from exc

    history: list[tuple[str, str]] = []

    for _ in range(MAX_ATTEMPTS):
        provider_result: ProviderResult = ask(request.image, request.mime_type, request.message, history)

        try:
            output = Output.model_validate_json(provider_result.text)
        except ValidationError as exc:
            # Remember what the model said and why it was wrong, then ask again.
            history.append((provider_result.text, _feedback_from(exc)))
            continue

        return AnalysisResult(
            output=output,
            model=provider_result.model,
            input_tokens=provider_result.input_tokens,
            output_tokens=provider_result.output_tokens,
            cost_usd=estimate_cost(provider_result.model, provider_result.input_tokens, provider_result.output_tokens),
        )

    raise AnalysisFailed(f"The model did not give a valid answer after {MAX_ATTEMPTS} attempts.")
