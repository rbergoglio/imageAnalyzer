"""Provider-independent pieces: the errors, the input/output schemas, image sniffing.

Everything that both analyzer.py and the provider modules need lives here, so
the providers never have to import analyzer.py (that would be a circular import).
"""
import base64
import binascii
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"


class AnalysisFailed(Exception):
    """Raised when we can't produce a valid description, for any reason."""


class Color(str, Enum):
    BLACK = "black"
    WHITE = "white"
    RED = "red"
    GREEN = "green"
    BLUE = "blue"
    YELLOW = "yellow"
    ORANGE = "orange"
    PURPLE = "purple"
    PINK = "pink"
    BROWN = "brown"
    GRAY = "gray"
    CYAN = "cyan"
    MAGENTA = "magenta"
    LIME = "lime"
    NAVY = "navy"
    TEAL = "teal"


class Input(BaseModel):
    message: str = Field(min_length=1)
    image: str = Field(description="Base64-encoded image data", min_length=1)
    mime_type: Literal["image/png", "image/jpeg"]

    @field_validator("image")
    @classmethod
    def validate_image(cls, value: str) -> str:
        try:
            data = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Image must contain valid Base64 data") from exc

        if len(data) > 10 * 1024 * 1024:
            raise ValueError("Image exceeds the 10 MB size limit")

        is_png = data.startswith(PNG_SIGNATURE)
        is_jpeg = data.startswith(JPEG_SIGNATURE)

        if not (is_png or is_jpeg):
            raise ValueError("Image must be PNG or JPEG/JPG")

        return value

    @model_validator(mode="after")
    def mime_type_matches_bytes(self) -> "Input":
        data = base64.b64decode(self.image)
        actual = "image/png" if data.startswith(PNG_SIGNATURE) else "image/jpeg"
        if self.mime_type != actual:
            raise ValueError(f"mime_type is {self.mime_type} but the data is {actual}")
        return self


class Output(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(description="A one-word description of the subject in the image", min_length=1, max_length=20)
    color: Color = Field(description="The color of the subject in the image, ignoring the background")


@dataclass
class ProviderResult:
    """What a provider's ask_* function returns: the raw text plus usage, if reported."""
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class AnalysisResult:
    """What describe_image returns: the validated answer plus usage and estimated cost."""
    output: Output
    model: str
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


def detect_mime(data: bytes) -> str | None:
    """Work out the image type from the bytes themselves. Returns None if unsupported."""
    if data.startswith(PNG_SIGNATURE):
        return "image/png"
    if data.startswith(JPEG_SIGNATURE):
        return "image/jpeg"
    return None
