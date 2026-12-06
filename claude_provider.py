import os
from typing import Literal

import anthropic
from dotenv import load_dotenv
from anthropic.types import MessageParam

from schemas import AnalysisFailed, Output, ProviderResult

# Setup: `pip install anthropic`, and add ANTHROPIC_API_KEY=... to your .env

load_dotenv()
if not os.getenv("ANTHROPIC_API_KEY"):
    raise RuntimeError("ANTHROPIC_API_KEY is missing from .env")

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

MY_MODEL = "claude-haiku-5-5"


def ask_claude(
    image_b64: str,
    mime_type: Literal["image/png", "image/jpeg"],
    message: str,
    history: list[tuple[str, str]] | None = None,
) -> ProviderResult:
    """Send the image + prompt to Claude and return the RAW JSON text.

    `history` holds earlier failed attempts as (bad_answer, feedback) pairs. They are
    replayed as assistant/user turns so the model can see what it said and what was wrong.
    No Pydantic validation here: that (and the retry loop) is the shared code's job.
    """
    request_messages: list[MessageParam] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime_type,
                        "data": image_b64,
                    },
                },
                {"type": "text", "text": message},
            ],
        }
    ]
    for bad_answer, feedback in history or []:
        request_messages.append({"role": "assistant", "content": bad_answer})
        request_messages.append({"role": "user", "content": feedback})

    try:
        response = client.messages.create(
            model=MY_MODEL,
            messages=request_messages,
            max_tokens=300,
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": Output.model_json_schema(),
                }
            },
        )
    except anthropic.RateLimitError as exc:
        raise AnalysisFailed("Claude rate limit reached. Wait a moment and try again.") from exc
    except anthropic.APIStatusError as exc:
        raise AnalysisFailed(f"Claude API returned an error (HTTP {exc.status_code}).") from exc
    except anthropic.APIConnectionError as exc:
        raise AnalysisFailed("Could not reach Claude. Check your connection and try again.") from exc
    except anthropic.APIError as exc:
        raise AnalysisFailed("The Claude API request failed.") from exc
    
    if response.stop_reason != "end_turn":
        raise AnalysisFailed(f"Claude stopped with reason: {response.stop_reason}")

    for block in response.content:
        if block.type == "text":
            return ProviderResult(
                text=block.text,
                model=MY_MODEL,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )
    raise AnalysisFailed("Claude's response contained no text block.")
