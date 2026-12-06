import os

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

from schemas import AnalysisFailed, Output, ProviderResult

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=api_key)

my_model = "gemini-3.5-flash-lite"


def ask_gemini(
    image_b64: str,
    mime_type: str,
    message: str,
    history: list[tuple[str, str]] | None = None,
) -> ProviderResult:
    """Send the image + prompt to Gemini and return the RAW JSON text.

    `history` holds earlier failed attempts as (bad_answer, feedback) pairs. Gemini
    takes these as alternating user_input and model_output steps.
    No Pydantic validation here: that (and the retry loop) is the shared code's job.
    """
    steps = [
        {
            "type": "user_input",
            "content": [
                {"type": "image", "data": image_b64, "mime_type": mime_type},
                {"type": "text", "text": message},
            ],
        }
    ]
    for bad_answer, feedback in history or []:
        steps.append({"type": "model_output", "content": [{"type": "text", "text": bad_answer}]})
        steps.append({"type": "user_input", "content": [{"type": "text", "text": feedback}]})

    try:
        interaction = client.interactions.create(
            model=my_model,
            input=steps,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": Output.model_json_schema()
            }
        )
    except genai_errors.APIError as exc:
        raise AnalysisFailed("The Gemini API request failed. Try again later.") from exc

    output_text = getattr(interaction, "output_text", None)
    if output_text is None:
        raise AnalysisFailed("The model returned no output.")

    # Usage is optional in Gemini's response, so read it defensively.
    usage = getattr(interaction, "usage", None)

    return ProviderResult(
        text=output_text,
        model=my_model,
        input_tokens=getattr(usage, "total_input_tokens", None),
        output_tokens=getattr(usage, "total_output_tokens", None),
    )
