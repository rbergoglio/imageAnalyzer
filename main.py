import base64

from analyzer import AnalysisFailed, describe_image, detect_mime


# Test harness: run with `python main.py`. Not imported by app.py.
images = [
    # "tests/fixtures/EUR_cat_transparent.png",
    "tests/fixtures/transparent.png",
]


def load_image_as_base64(image_path: str) -> tuple[str, str]:
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime_type = detect_mime(image_bytes)
    if mime_type is None:
        raise ValueError(f"'{image_path}' is not a PNG or JPEG file")

    return base64.b64encode(image_bytes).decode("utf-8"), mime_type


if __name__ == "__main__":
    for image_path in images:
        image_b64, mime_type = load_image_as_base64(image_path)
        try:
            response = describe_image("gemini", image_b64, mime_type)
        except AnalysisFailed as exc:
            print(f"{image_path}: failed - {exc}")
            continue
        output = response.output
        print(f"description='{output.description}' color='{output.color.value}' "
              f"tokens={response.input_tokens}+{response.output_tokens} cost={response.cost_usd}")
