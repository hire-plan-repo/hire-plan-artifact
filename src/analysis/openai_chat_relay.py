from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import subprocess
import urllib.error


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class RelayHandler(http.server.BaseHTTPRequestHandler):
    server_version = "OpenAIChatRelay/0.1"

    def _write_json(self, status: int, payload: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def do_HEAD(self) -> None:
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404, "unsupported path")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404, "unsupported path")
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        print(
            json.dumps(
                {
                    "event": "request_received",
                    "path": self.path,
                    "content_length": content_length,
                    "client": self.client_address[0],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

        try:
            response = subprocess.run(
                [
                    "/usr/bin/curl",
                    "-sS",
                    "--http1.1",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    str(int(self.server.upstream_timeout_s)),  # type: ignore[attr-defined]
                    "-X",
                    "POST",
                    self.server.upstream_url,  # type: ignore[attr-defined]
                    "-H",
                    f"Content-Type: {self.headers.get('Content-Type', 'application/json; charset=utf-8')}",
                    "-H",
                    "Accept: application/json",
                    "-H",
                    f"Authorization: Bearer {self.server.api_key}",  # type: ignore[attr-defined]
                    "-w",
                    "\n__CURL_STATUS__:%{http_code}\n__CURL_CONTENT_TYPE__:%{content_type}\n",
                    "--data-binary",
                    "@-",
                ],
                input=body,
                capture_output=True,
                check=False,
            )
            if response.returncode != 0:
                raise RuntimeError(
                    f"curl upstream failed: returncode={response.returncode} stderr={response.stderr.decode('utf-8', errors='replace')}"
                )
            stdout = response.stdout
            marker = b"\n__CURL_STATUS__:"
            idx = stdout.rfind(marker)
            if idx < 0:
                raise RuntimeError(
                    f"curl upstream missing status marker: stdout={stdout[-400:].decode('utf-8', errors='replace')}"
                )
            payload = stdout[:idx]
            trailer = stdout[idx:].decode("utf-8", errors="replace")
            status = 502
            content_type = "application/json; charset=utf-8"
            for line in trailer.splitlines():
                if line.startswith("__CURL_STATUS__:"):
                    try:
                        status = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        status = 502
                elif line.startswith("__CURL_CONTENT_TYPE__:"):
                    maybe_type = line.split(":", 1)[1].strip()
                    if maybe_type:
                        content_type = maybe_type
            print(
                json.dumps(
                    {
                        "event": "upstream_response",
                        "status": status,
                        "payload_bytes": len(payload),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            self._write_json(status, payload, content_type)
        except Exception as exc:  # noqa: BLE001
            payload = json.dumps({"error": {"message": str(exc)}}).encode("utf-8")
            print(
                json.dumps(
                    {
                        "event": "relay_exception",
                        "error": str(exc),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            self._write_json(502, payload)

    def log_message(self, format: str, *args) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local relay from LAN to OpenAI-compatible /v1/chat/completions.")
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=18080)
    parser.add_argument("--upstream-url", default="https://your-api-base.example/v1/chat/completions")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--upstream-timeout-s", type=int, default=180)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.listen_host, args.listen_port), RelayHandler)
    server.upstream_url = args.upstream_url  # type: ignore[attr-defined]
    server.api_key = args.api_key  # type: ignore[attr-defined]
    server.upstream_timeout_s = args.upstream_timeout_s  # type: ignore[attr-defined]

    print(
        json.dumps(
            {
                "status": "listening",
                "listen_host": args.listen_host,
                "listen_port": args.listen_port,
                "upstream_url": args.upstream_url,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
