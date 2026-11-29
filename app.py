"""Serve the TreeOrMe webcam page and classify individual frames."""

from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from waitress import serve

from image_features import extract_features, thumbnail

URL_PREFIX = "/treeorme"
DEFAULT_PORT = 5050


def create_app():
    model_path = Path(__file__).with_name("treeorme.joblib")
    if not model_path.is_file():
        raise FileNotFoundError("Run train.ipynb to generate treeorme.joblib.")
    model = joblib.load(model_path)

    app = Flask(__name__, static_url_path=f"{URL_PREFIX}/static")
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

    @app.get(f"{URL_PREFIX}/")
    def index():
        return render_template("index.html")

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="The image exceeds the 2 MB limit."), 413

    @app.post(f"{URL_PREFIX}/predict")
    def predict():
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="Send an image to classify."), 400

        try:
            with Image.open(upload.stream, formats=["JPEG", "PNG", "WEBP"]) as image:
                if image.width * image.height > 4_000_000:
                    return jsonify(error="The image exceeds 4 megapixels."), 413
                features = extract_features(thumbnail(image))
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return jsonify(error="The image could not be read."), 400

        probabilities = model.predict_proba([features])[0]
        best = int(probabilities.argmax())
        return jsonify(
            label=str(model.classes_[best]),
            confidence=round(float(probabilities[best]) * 100, 1),
        )

    return app


if __name__ == "__main__":
    app = create_app()
    print(f"TreeOrMe is available at http://localhost:{DEFAULT_PORT}{URL_PREFIX}/", flush=True)
    serve(app, host="127.0.0.1", port=DEFAULT_PORT)

