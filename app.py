import base64

from flask import Flask, render_template, request

from analyzer import STRATEGIES, AnalysisFailed, describe_image, detect_mime
from claude_provider import MY_MODEL as CLAUDE_MODEL
from gemini_provider import my_model as GEMINI_MODEL

app = Flask(__name__)

# Flask rejects bigger request bodies with a 413 before your route runs.
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

# Dropdown labels. The model names come from the provider modules, so they stay in sync.
PROVIDERS = {
    "gemini": f"Gemini ({GEMINI_MODEL})",
    "claude": f"Claude ({CLAUDE_MODEL})",
}


def render_index(error: str | None = None, status: int = 200):
    return render_template("index.html", providers=PROVIDERS, error=error), status


@app.get("/")
def index():
    return render_index()


@app.post("/analyze")
def analyze():
    # 1. The provider comes from the form, so check it against our list.
    provider = request.form.get("provider", "")
    if provider not in PROVIDERS:
        return render_index("Unknown provider.", 400)

    # 2. Reject a missing file.
    file = request.files.get("image")
    if not file:
        return render_index("Missing file.", 400)

    # 3. Read the bytes and decide the type from them.
    #    The filename and the browser's content type are user-supplied, so ignore them.
    file_bytes = file.read()
    if len(file_bytes) == 0:
        return render_index("File is empty.", 400)

    mime_type = detect_mime(file_bytes)
    if mime_type is None:
        return render_index("Only PNG or JPEG images are supported.", 400)

    # 4. Encode for the API and call the model.
    if provider not in STRATEGIES:
        return render_index(f"{PROVIDERS[provider]} is not available yet.", 501)

    image_b64 = base64.b64encode(file_bytes).decode("utf-8")

    # 5. Turn our own failure into a readable message instead of a 500.
    try:
        result = describe_image(provider, image_b64, mime_type)
    except AnalysisFailed as exc:
        return render_index(str(exc), 502)

    return render_template("result.html", result=result, provider=PROVIDERS[provider])


@app.errorhandler(413)
def too_large(_):
    return render_index("File is too large (max 10 MB).", 413)


if __name__ == "__main__":
    app.run(debug=True)
