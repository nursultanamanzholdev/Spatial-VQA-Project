import argparse
import io
import json
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

from .predict import add_model_options, answer, load_predictor

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/apollo.jpg": ("apollo.jpg", "image/jpeg"),
}


def handler(predictor, label):
    class DemoHandler(BaseHTTPRequestHandler):
        def send_bytes(self, status, payload, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, status, value):
            self.send_bytes(status, json.dumps(value).encode(), "application/json")

        def local_request(self):
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

        def do_GET(self):
            if not self.local_request():
                return self.send_json(403, {"error": "Open the local demo address"})
            path = urlsplit(self.path).path
            if path == "/model":
                return self.send_json(200, {"model": label})
            if path not in ASSETS:
                return self.send_json(404, {"error": "Unknown route"})
            filename, mime = ASSETS[path]
            content = files("spatial_vqa").joinpath("static", filename).read_bytes()
            self.send_bytes(200, content, mime)

        def do_POST(self):
            if not self.local_request():
                return self.send_json(403, {"error": "Open the local demo address"})
            if self.path != "/answer":
                return self.send_json(404, {"error": "Unknown route"})
            from urllib.parse import unquote
            from PIL import Image, UnidentifiedImageError
            try:
                question = unquote(self.headers.get("X-Question", "")).strip()
                length = int(self.headers.get("Content-Length", "0"))
                if not question or len(question) > 2000 or not 0 < length <= 32 * 1024 * 1024:
                    raise ValueError("Supply a question and a JPEG or PNG under 32 MB")
                data = self.rfile.read(length)
                with Image.open(io.BytesIO(data)) as photo:
                    if photo.format not in ("JPEG", "PNG") or photo.width * photo.height > 25_000_000:
                        raise ValueError("Choose a JPEG or PNG up to 25 megapixels")
                    suffix = ".jpg" if photo.format == "JPEG" else ".png"
                    photo.verify()
                with tempfile.TemporaryDirectory() as directory:
                    image = Path(directory) / ("image" + suffix)
                    image.write_bytes(data)
                    text, valid = answer(predictor, image, question)
                self.send_json(200, {"answer": text, "completed": valid})
            except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as e:
                self.send_json(400, {"error": str(e)})
            except RuntimeError as e:
                self.send_json(500, {"error": str(e)})
    return DemoHandler


def main():
    parser = argparse.ArgumentParser(description="Run the Spatial VQA browser demo on this computer.")
    add_model_options(parser, allow_ollama=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    name = args.ollama or args.model_dir.name
    with HTTPServer(("127.0.0.1", args.port), handler(load_predictor(args), name)) as server:
        print(f"Spatial VQA at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
