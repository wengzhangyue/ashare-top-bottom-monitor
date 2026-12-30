"""
Local Live Web Server for the A-share 7-Index Top/Bottom Monitoring Dashboard (V3).

Usage:
  python app.py              # Serves on http://127.0.0.1:8508
  python app.py --port 8508
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from backtest import OUT_DIR, run_full_backtest  # noqa: E402
from collect import collect_all  # noqa: E402
from monitor_data import enrich_monitor_payload  # noqa: E402

WEB_HTML = ROOT / "web" / "monitor.html"
PAYLOAD_FILE = OUT_DIR / "monitor_payload.json"
OFFLINE_HTML = OUT_DIR / "live_monitor_v3.html"

_LOCK = threading.Lock()
_REFRESH_STATUS = {"running": False, "last_updated": None, "error": None}


def ensure_payload(force_refresh: bool = False) -> Dict:
    with _LOCK:
        if PAYLOAD_FILE.exists() and not force_refresh:
            return json.loads(PAYLOAD_FILE.read_text(encoding="utf-8"))
        if force_refresh:
            collect_all(force=True)
        bt_res = run_full_backtest()
        payload = enrich_monitor_payload(bt_res)
        # Also write standalone offline HTML with embedded payload
        if WEB_HTML.exists():
            tpl = WEB_HTML.read_text(encoding="utf-8")
            embedded = tpl.replace("/*__EMBEDDED_PAYLOAD__*/null", json.dumps(payload, ensure_ascii=False))
            OFFLINE_HTML.write_text(embedded, encoding="utf-8")
        _REFRESH_STATUS["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _REFRESH_STATUS["error"] = None
        return payload


class MonitorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stdout.write(f"[HTTP] {self.address_string()} - {fmt % args}\n")
        sys.stdout.flush()

    def _send_json(self, obj, status=HTTPStatus.OK):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html_text: str):
        raw = html_text.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send_html(WEB_HTML.read_text(encoding="utf-8"))
        elif path == "/output/monitor_data.js":
            js_file = OUT_DIR / "monitor_data.js"
            if js_file.exists():
                raw = js_file.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
        elif path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        elif path == "/api/data":
            try:
                payload = ensure_payload(force_refresh=False)
                self._send_json(payload)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
        elif path == "/api/status":
            self._send_json(_REFRESH_STATUS)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/refresh":
            if _REFRESH_STATUS["running"]:
                self._send_json({"status": "already_running"}, status=HTTPStatus.CONFLICT)
                return

            def _job():
                _REFRESH_STATUS["running"] = True
                _REFRESH_STATUS["error"] = None
                try:
                    ensure_payload(force_refresh=True)
                except Exception as exc:
                    _REFRESH_STATUS["error"] = str(exc)
                finally:
                    _REFRESH_STATUS["running"] = False

            threading.Thread(target=_job, daemon=True).start()
            self._send_json({"status": "started"})
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")


def main():
    parser = argparse.ArgumentParser(description="Run A-share 7-Index Live Monitoring Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8508)
    args = parser.parse_args()

    # Pre-warm payload & standalone HTML on startup
    payload = ensure_payload(force_refresh=False)
    print(f"[Server] Payload ready: date={payload['market']['date']} | regime={payload['market']['regime']}")
    server = ThreadingHTTPServer((args.host, args.port), MonitorHandler)
    print(f"[Server] Live Monitor Dashboard running at http://{args.host}:{args.port}/")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
