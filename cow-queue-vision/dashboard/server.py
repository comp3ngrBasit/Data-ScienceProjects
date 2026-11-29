"""Tiny static server for the Queue Monitor dashboard (standard library only).

Serves this folder at / and the detector's LOG_DIR (occupancy.csv, latest.jpg) at /data/.

Usage:  python dashboard/server.py [--port 8080] [--logs ../deployment/logs]
"""
import argparse
import functools
import http.server
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    logs: Path = HERE.parent / "deployment" / "logs"

    def translate_path(self, path):
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/data/"):
            name = Path(clean[len("/data/"):]).name  # no sub-paths, no traversal
            return str(self.logs / name)
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)))
    ap.add_argument("--logs", default=os.environ.get("LOG_DIR", str(Handler.logs)))
    a = ap.parse_args()
    Handler.logs = Path(a.logs).resolve()
    handler = functools.partial(Handler, directory=str(HERE))
    print(f"Queue Monitor on http://localhost:{a.port}  (logs: {Handler.logs})")
    http.server.ThreadingHTTPServer(("", a.port), handler).serve_forever()


if __name__ == "__main__":
    main()
