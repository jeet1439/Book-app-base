from threading import Lock
from time import perf_counter

from flask import Flask, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from shelf import ShelfReader


# Build the Flask app and register its routes. Each app keeps one reader and a lock so uploads
# can share the models safely.
def create_app(reader_factory=ShelfReader):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    lock = Lock()
    reader = None

    # Send the upload page to the browser when someone opens the home address.
    @app.get("/")
    def index():
        return render_template("index.html")

    # Turn an HTTP error into a JSON message and keep its status code so the upload page can
    # explain the failure.
    @app.errorhandler(HTTPException)
    def http_error(error):
        return {"error": error.description}, error.code

    # Report whether the server is responding and whether the first upload has loaded the
    # reader.
    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": reader is not None}

    # Open the uploaded image, check its size and correct its orientation. Load the reader on
    # first use, then return the titles, image dimensions and time taken.
    @app.post("/books")
    def books():
        nonlocal reader
        started = perf_counter()
        upload = request.files.get("image")
        if upload is None:
            return {"error": "Send a multipart file in the image field."}, 400
        with lock:
            try:
                with Image.open(upload.stream, formats=("JPEG", "PNG", "WEBP")) as original:
                    if original.width * original.height > 32_000_000:
                        return {"error": "Image exceeds 32 megapixels."}, 413
                    original.thumbnail((2400, 2400))
                    image = ImageOps.exif_transpose(original).convert("RGB")
            except Image.DecompressionBombError:
                return {"error": "Image exceeds the pixel limit."}, 413
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
                return {"error": "Upload a readable JPEG, PNG or WebP image."}, 422
            try:
                if reader is None:
                    reader = reader_factory()
                result = reader.read(image)
            except Exception:
                app.logger.exception("Book recognition failed")
                return {"error": "Book recognition failed."}, 500
        return {"books": result, "image_size": list(image.size),
                "elapsed_ms": round(1000 * (perf_counter() - started))}

    return app


app = create_app()
