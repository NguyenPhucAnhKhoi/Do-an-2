"""Local HTTP server for SIGNTYPE VSL Web App (MediaPipe + ONNX Runtime Web).

Usage:
    python serve.py
    python serve.py --port 8080 --no-browser
"""

from __future__ import annotations

import argparse
import mimetypes
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

BASE_DIR = Path(__file__).resolve().parent
SPA_PREFIXES = ("/study", "/roadmap", "/speller", "/live", "/certificate")


class SignTypeHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
        ".task": "application/octet-stream",
        ".svg": "image/svg+xml",
        ".webp": "image/webp",
    }

    def do_GET(self) -> None:
        req_path = urlsplit(self.path).path

        if req_path in ("/", "", "/web", "/web/"):
            self.send_response(302)
            self.send_header("Location", "/study")
            self.end_headers()
            return

        # Clean root-level SPA sub-sites: /study, /roadmap, /speller, /live
        if any(req_path == p or req_path.startswith(p + "/") for p in SPA_PREFIXES):
            self.path = "/web/index.html"

        super().do_GET()

    def end_headers(self) -> None:
        ext = Path(urlsplit(self.path).path).suffix.lower()
        if ext in (".webp", ".png", ".jpg", ".jpeg", ".svg", ".task", ".wasm"):
            self.send_header("Cache-Control", "public, max-age=86400")
        else:
            self.send_header("Cache-Control", "no-cache, must-revalidate")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SIGNTYPE VSL web app locally.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    mimetypes.add_type("application/javascript", ".mjs")
    mimetypes.add_type("application/wasm", ".wasm")

    handler = partial(SignTypeHandler, directory=str(BASE_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/study"

    print(f"=== SIGNTYPE VSL 22 Web Server ===")
    print(f"Serving: {BASE_DIR}")
    print(f"URL    : {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
