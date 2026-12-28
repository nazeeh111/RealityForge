"""Serve just the lab and the one selected session on loopback."""

import json
from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .lab import read, replay, study

WEB = Path(__file__).resolve().parents[1] / "web"


def assets():
    allowed = {"/": WEB / "index.html"}
    for pattern in (
        "*.js",
        "*.css",
        "*.wasm",
        "fonts/*.woff2",
        "example.json",
        "fixture.json",
        "monitor.json",
        "shape.json",
        "scan.json",
        "index.html",
    ):
        for path in WEB.glob(pattern):
            if (
                path.is_file()
                and not path.is_symlink()
                and path.resolve().is_relative_to(WEB)
            ):
                allowed["/" + path.relative_to(WEB).as_posix()] = path
    return allowed


def serve(session, port):
    allowed = assets()
    types = {
        ".html": "text/html; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".wasm": "application/wasm",
        ".json": "application/json",
        ".woff2": "font/woff2",
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = urlsplit(self.path).path
            if self.headers.get("Host") not in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            ):
                self.send_error(403)
                return
            if name == "/session.json":
                data = session or (WEB / "example.json").read_bytes()
                mime = types[".json"]
            elif name in allowed:
                data = allowed[name].read_bytes()
                mime = types[allowed[name].suffix]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

    host = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"RealityForge at http://127.0.0.1:{host.server_port}", flush=True)
    try:
        host.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        host.server_close()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=4317)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--study", type=Path)
    g.add_argument("--world", type=Path)
    p.add_argument("--object", default="DLO2")
    p.add_argument("--clip", default="000")
    args = p.parse_args()
    doc = None
    if args.study:
        doc = study(args.study, args.object, args.clip)
    elif args.world:
        doc = read(args.world)
        replay(doc)
    serve(json.dumps(doc, allow_nan=False).encode() if doc else None, args.port)


if __name__ == "__main__":
    main()
