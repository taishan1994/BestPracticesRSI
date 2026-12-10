from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from .model import record_file, snapshot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def render(data, live=False):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    template = (HERE / "template.html").read_text(encoding="utf-8")
    return (template
            .replace("/* DASHBOARD_CSS */", (HERE / "style.css").read_text(encoding="utf-8"))
            .replace("/* MARKDOWN_JS */", (HERE / "vendor/markdown-it.min.js").read_text(encoding="utf-8"))
            .replace("/* DASHBOARD_JS */", (HERE / "app.js").read_text(encoding="utf-8"))
            .replace("__DASHBOARD_MODE__", "live" if live else "offline")
            .replace("__DASHBOARD_DATA__", payload))


def server(root: Path, port: int, host: str = "127.0.0.1"):
    snapshot_lock = Lock()
    cached_snapshot = None
    expires_at = 0.0

    def live_snapshot():
        nonlocal cached_snapshot, expires_at
        with snapshot_lock:
            if cached_snapshot is None or monotonic() >= expires_at:
                cached_snapshot = snapshot(root)
                expires_at = monotonic() + 3
            return cached_snapshot

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route not in {"/", "/api/snapshot"}:
                self.send_error(404); return
            try:
                data = live_snapshot()
                body = (render(data, True) if route == "/" else json.dumps(data, ensure_ascii=False, allow_nan=False)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8" if route == "/" else "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none'; frame-ancestors 'none'")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
            except (OSError, ValueError) as exc:
                self.send_error(503, "Snapshot unavailable")

        def log_message(self, fmt, *args): pass
    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description="BestPracticesRSI dashboard：只读视图与显式记录")
    parser.add_argument("--root", type=Path, default=ROOT, help="仓库根目录")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="启动本地只读实时视图")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--host", default="0.0.0.0", help="监听地址，默认0.0.0.0允许局域网访问；仅本机使用127.0.0.1")
    export = sub.add_parser("export", help="导出无外部依赖的离线 HTML")
    export.add_argument("--output", type=Path, default=ROOT / "dashboard/artifacts/dashboard.html")
    record = sub.add_parser("record", help="校验并创建一条不可覆盖的记录")
    record.add_argument("kind", choices=("iteration", "change"))
    record.add_argument("--input", type=Path, required=True)
    sub.add_parser("check", help="检查数据契约与引用")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "record":
        try: print(record_file(root, args.kind, args.input))
        except (OSError, ValueError) as exc: parser.exit(1, f"记录失败: {exc}\n")
    elif args.command == "serve":
        with server(root, args.port, args.host) as httpd:
            print(f"Dashboard listening: {args.host}:{httpd.server_port}  (Ctrl-C 停止)", flush=True)
            if args.host == "0.0.0.0":
                print(f"本机: http://127.0.0.1:{httpd.server_port}；局域网: http://<本机局域网IPv4>:{httpd.server_port}", flush=True)
            try: httpd.serve_forever()
            except KeyboardInterrupt: pass
    else:
        data = snapshot(root)
        if args.command == "check":
            print(json.dumps({"projects": len(data["projects"]), "iterations": len(data["iterations"]), "knowledge": len(data["knowledge"]), "changes": len(data["changes"]), "warnings": data["warnings"]}, ensure_ascii=False, indent=2))
            return 1 if data["warnings"] else 0
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render(data), encoding="utf-8")
        print(args.output.resolve())
    return 0


if __name__ == "__main__": raise SystemExit(main())
