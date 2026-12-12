"""The workbench's HTTP layer: loopback only, standard library only.

    from assay.web.server import create_server
    server = create_server(port=0)          # 127.0.0.1, any free port
    server.serve_forever()

Every request must carry a ``Host`` header naming this loopback port, which defeats DNS rebinding. API and ``POST``
requests must not come from another origin, and every ``POST`` needs the per-process token in ``X-Assay-Token``. No
CORS header is ever sent. Every response carries the strict content security policy below. Errors are strict JSON
``{"ok": false, "error": "..."}`` without tracebacks. Static files are served only from the package's ``static``
folder. Nothing is written to disk and nothing is sent anywhere.

The loopback interface is not a user boundary: another account or process on the same machine can reach the port.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import socket
import socketserver
import stat
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from assay import __version__, cli
from assay.core.prereg import _no_duplicate_object_pairs
from assay.core.stats import json_safe
from assay.web.runner import VERBS, JobFinished, JobRunner, QueueFull, sanitize_message

__all__ = ["LOOPBACK_HOSTS", "DEFAULT_PORT", "MAX_RUN_BODY", "MAX_INSPECT_BODY", "SECURITY_HEADERS",
           "WorkbenchServer", "create_server", "load_preload", "serve"]

LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
DEFAULT_PORT = 7860
MAX_RUN_BODY = 2 * 1024 * 1024
MAX_INSPECT_BODY = 16 * 1024 * 1024
MAX_PRELOAD_BYTES = MAX_INSPECT_BODY
_DRAIN_CAP = 64 * 1024 * 1024  # unread bodies up to this size are discarded so the client can read the error

CSP = ("default-src 'self'; base-uri 'self'; form-action 'none'; frame-ancestors 'none'; "
       "img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self';")
SECURITY_HEADERS = (
    ("Content-Security-Policy", CSP),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
)

STATIC_DIR = (Path(__file__).parent / "static").resolve()
# An explicit table: the Windows registry can map .js to text/plain, which nosniff would then block.
_CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                  ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}
_STATIC_FILES = frozenset({"index.html", "app.css", "app.js", "charts.js"})
_JOB_PATH = re.compile(r"/api/jobs/([0-9a-f]{16})")
_CANCEL_PATH = re.compile(r"/api/jobs/([0-9a-f]{16})/cancel")
_JOB_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-standard JSON constant {name}")


def _parse_finite_float(text: str) -> float:
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON number {text}")
    return val


def load_preload(path: str | os.PathLike) -> tuple[str, Any]:
    """``(file name, strict data)`` of one saved ``assay --json`` file; ``ValueError`` / ``OSError`` otherwise."""
    p = Path(path)
    st = p.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("not a regular file")
    if st.st_size > MAX_PRELOAD_BYTES:
        raise ValueError(f"{st.st_size} bytes is over the {MAX_PRELOAD_BYTES}-byte limit")
    with open(p, "rb") as f:
        raw = f.read(MAX_PRELOAD_BYTES + 1)
    if len(raw) > MAX_PRELOAD_BYTES:
        raise ValueError(f"over the {MAX_PRELOAD_BYTES}-byte limit")
    try:
        data = json_safe(
            json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_no_duplicate_object_pairs)
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as e:
        if isinstance(e, ValueError) and "duplicate JSON key" in str(e):
            raise ValueError(f"invalid JSON file ({e})") from None
        raise ValueError(f"not a JSON file ({type(e).__name__})") from None
    if not isinstance(data, (dict, list)):
        raise ValueError("the JSON must be an object or a list")
    return p.name, data


class _Handler(BaseHTTPRequestHandler):
    server: WorkbenchServer
    protocol_version = "HTTP/1.0"  # one request per connection: no body can bleed into a next request
    default_request_version = "HTTP/1.0"  # never answer HTTP/0.9, which would drop the security headers
    timeout = 60
    _unread = 0

    # ---------------------------------------------------------------- plumbing
    def version_string(self) -> str:
        return "assay"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - quiet: no request lines on the console
        pass

    def _path(self) -> str:
        return getattr(self, "path", "").split("?", 1)[0].split("#", 1)[0]

    def end_headers(self) -> None:
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        self.send_header("Cache-Control", "no-store" if self._path().startswith("/api/") else "no-cache")
        super().end_headers()

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _drain(self) -> None:
        remaining, self._unread = self._unread, 0
        if remaining > _DRAIN_CAP:
            return
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass

    def _error(self, status: int, message: str) -> None:
        self._drain()
        self.close_connection = True
        self._json(status, {"ok": False, "error": sanitize_message(message)})

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """The base class calls this for malformed requests and unsupported methods: same JSON, same headers."""
        self.close_connection = True
        try:
            phrase = HTTPStatus(code).phrase
        except ValueError:
            phrase = "request failed"
        self._json(int(code), {"ok": False, "error": phrase})

    # ---------------------------------------------------------------- checks
    def _host_ok(self) -> bool:
        hosts = self.headers.get_all("Host") or []
        if len(hosts) == 1 and hosts[0].strip().lower() in self.server.allowed_hosts:
            return True
        self._error(403, "bad Host header: the workbench answers only to its own loopback address")
        return False

    def _same_origin(self) -> bool:
        origins = self.headers.get_all("Origin") or []
        own = "http://" + self.headers.get("Host", "").strip().lower()
        site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if (origins and (len(origins) != 1 or origins[0].strip().lower() != own)) or site not in ("", "same-origin",
                                                                                                 "none"):
            self._error(403, "cross-origin requests are refused")
            return False
        return True

    def _token_ok(self) -> bool:
        given = (self.headers.get("X-Assay-Token") or "").encode("latin-1", "replace")
        if secrets.compare_digest(given, self.server.token.encode("ascii")):
            return True
        self._error(403, "missing or wrong X-Assay-Token")
        return False

    def _content_length(self) -> int | None:
        values = [v.strip() for v in self.headers.get_all("Content-Length") or []]
        if self.headers.get("Transfer-Encoding") is not None or len(values) != 1:
            return None
        v = values[0]
        return int(v) if v.isascii() and v.isdigit() and len(v) <= 15 else None

    # ---------------------------------------------------------------- GET
    def do_GET(self) -> None:  # noqa: N802 - http.server's naming
        self._guard(self._get)

    def do_POST(self) -> None:  # noqa: N802
        self._guard(self._post)

    def _guard(self, handler) -> None:
        try:
            handler()
        except (BrokenPipeError, ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001 - never a traceback over HTTP
            print(f"assay serve: internal error: {type(e).__name__}: {sanitize_message(e)}", file=sys.stderr)
            try:
                self._error(500, "internal error (see the server console)")
            except OSError:
                pass

    def _get(self) -> None:
        if not self._host_ok():
            return
        path = self._path()
        if path.startswith("/api/"):
            if not self._same_origin():
                return
            if path == "/api/session":
                self._json(200, self.server.session())
            elif path == "/api/health":
                self._json(200, self.server.health())
            elif path == "/api/jobs":
                self._json(200, {"ok": True, "jobs": self.server.runner.jobs()})
            elif m := _JOB_PATH.fullmatch(path):
                try:
                    job = self.server.runner.job(m.group(1))
                except KeyError:
                    self._error(404, "no such job")
                    return
                self._json(200, {"ok": True, "job": job})
            else:
                self._error(404, "no such endpoint")
        elif path == "/":
            self._static("index.html")
        elif path.startswith("/static/"):
            self._static(urllib.parse.unquote(path[len("/static/"):]))
        else:
            self._error(404, "not found")

    def _static(self, rel: str) -> None:
        if rel not in _STATIC_FILES:
            self._error(404, "not found")
            return
        try:
            target = (STATIC_DIR / rel).resolve()
            ctype = _CONTENT_TYPES.get(target.suffix)
            if not target.is_relative_to(STATIC_DIR) or ctype is None or not target.is_file():
                raise FileNotFoundError(rel)
            body = target.read_bytes()
        except (OSError, ValueError):
            self._error(404, "not found")
            return
        self._send(200, body, ctype)

    # ---------------------------------------------------------------- POST
    def _post(self) -> None:
        length = self._content_length()
        self._unread = length or 0
        if not (self._host_ok() and self._same_origin() and self._token_ok()):
            return
        path = self._path()
        cancel = _CANCEL_PATH.fullmatch(path)
        limits = {"/api/run": MAX_RUN_BODY, "/api/inspect-json": MAX_INSPECT_BODY,
                  "/api/compare": MAX_INSPECT_BODY, "/api/report": MAX_INSPECT_BODY}
        limit = 1024 if cancel else limits.get(path)
        if limit is None:
            self._error(404, "no such endpoint")
            return
        if length is None:
            self._error(400, "one Content-Length header is required")
            return
        if length > limit:
            self._error(413, f"the request body is over the {limit}-byte limit")
            return
        if cancel:
            self._drain()
            self._cancel(cancel.group(1))
            return
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            self._error(400, "Content-Type must be application/json")
            return
        raw = self.rfile.read(length)
        self._unread = 0
        if len(raw) != length:
            self._error(400, "the request body ended early")
            return
        strict_json = path != "/api/inspect-json"
        try:
            body = json.loads(raw.decode("utf-8"),
                              parse_constant=_reject_constant if strict_json else None,
                              parse_float=_parse_finite_float if strict_json else None,
                              object_pairs_hook=_no_duplicate_object_pairs)
        except (UnicodeDecodeError, ValueError, RecursionError):
            self._error(400, "the request body is not valid JSON")
            return
        if path == "/api/run":
            self._run(body)
        elif path == "/api/compare":
            self._compare(body)
        elif path == "/api/report":
            self._report(body)
        else:
            self._inspect(body)

    def _run(self, body: Any) -> None:
        if not isinstance(body, dict) or set(body) - {"verb", "params"} or not isinstance(body.get("verb"), str):
            self._error(400, 'send {"verb": "...", "params": {...}}')
            return
        try:
            job = self.server.runner.submit(body["verb"], body.get("params", {}))
        except QueueFull as e:
            self._error(409, str(e))
        except (cli.CLIError, ValueError, TypeError, IndexError, KeyError, OSError, RecursionError) as e:
            self._error(400, str(e))
        else:
            self._json(202, {"ok": True, "job": job})

    def _cancel(self, job_id: str) -> None:
        try:
            job = self.server.runner.cancel(job_id)
        except KeyError:
            self._error(404, "no such job")
        except JobFinished as e:
            self._error(409, str(e))
        else:
            self._json(200, {"ok": True, "job": job})

    def _parse_raw_json_field(self, raw_text: Any, what: str, *, strict_constants: bool) -> Any | None:
        """Parse a raw JSON string field server-side with duplicate-key rejection and arbitrary-precision ints."""
        if not isinstance(raw_text, str):
            self._error(400, f"{what} must be a JSON string")
            return None
        if len(raw_text.encode("utf-8", "replace")) > MAX_INSPECT_BODY:
            self._error(413, f"{what} is over the {MAX_INSPECT_BODY}-byte limit")
            return None
        clean_text = raw_text[1:] if raw_text.startswith("\ufeff") else raw_text
        try:
            return json.loads(
                clean_text,
                parse_constant=_reject_constant if strict_constants else None,
                parse_float=_parse_finite_float if strict_constants else None,
                object_pairs_hook=_no_duplicate_object_pairs,
            )
        except (ValueError, RecursionError):
            self._error(400, f"{what} is not valid JSON")
            return None

    def _inspect(self, body: Any) -> None:
        """Validate a saved result file (or ``{"raw_json": "..."}``) and return strict RFC-8259 JSON."""
        target = body
        if isinstance(body, dict) and set(body.keys()) == {"raw_json"}:
            parsed = self._parse_raw_json_field(body["raw_json"], "raw_json", strict_constants=False)
            if parsed is None:
                return
            target = parsed
        if not isinstance(target, (dict, list)):
            self._error(400, "the JSON must be an object or a list")
            return
        try:
            self._json(200, {"ok": True, "data": json_safe(target)})
        except RecursionError:
            self._error(400, "the JSON is nested too deeply")

    def _resolve_result(self, value: Any, what: str) -> tuple[dict[str, Any], str] | None:
        """Resolve a 16-hex job id or inline JSON object; file paths are never accepted."""
        if isinstance(value, str):
            if not _JOB_ID_RE.fullmatch(value):
                self._error(400, f"{what} must be a 16-hex job id or a JSON object; file paths are not read over HTTP")
                return None
            try:
                job = self.server.runner.job(value)
            except KeyError:
                self._error(404, f"no such job for {what}")
                return None
            res = job.get("result")
            if not isinstance(res, dict):
                self._error(400, f"job for {what} has no JSON object result yet")
                return None
            return res, str(job.get("name") or value)
        if isinstance(value, dict):
            return value, what
        self._error(400, f"{what} must be a 16-hex job id or a JSON object")
        return None

    def _compare(self, body: Any) -> None:
        from assay.analysis.compare import compare_runs

        allowed = {"a", "b", "raw_a", "raw_b", "label_a", "label_b", "rtol", "atol"}
        if not isinstance(body, dict) or set(body) - allowed:
            self._error(400, 'send {"a"|"raw_a": <job_id|object|json_str>, "b"|"raw_b": <job_id|object|json_str>}')
            return
        has_a, has_raw_a = body.get("a") is not None, body.get("raw_a") is not None
        has_b, has_raw_b = body.get("b") is not None, body.get("raw_b") is not None
        if has_a == has_raw_a or has_b == has_raw_b:
            self._error(400, 'provide exactly one of a or raw_a, and exactly one of b or raw_b')
            return
        if has_raw_a:
            parsed_a = self._parse_raw_json_field(body["raw_a"], "raw_a", strict_constants=True)
            if parsed_a is None:
                return
            if not isinstance(parsed_a, dict):
                self._error(400, "raw_a must decode to a JSON object")
                return
            ra: tuple[dict[str, Any], str] | None = (parsed_a, "a")
        else:
            ra = self._resolve_result(body["a"], "a")
            if ra is None:
                return
        if has_raw_b:
            parsed_b = self._parse_raw_json_field(body["raw_b"], "raw_b", strict_constants=True)
            if parsed_b is None:
                return
            if not isinstance(parsed_b, dict):
                self._error(400, "raw_b must decode to a JSON object")
                return
            rb: tuple[dict[str, Any], str] | None = (parsed_b, "b")
        else:
            rb = self._resolve_result(body["b"], "b")
            if rb is None:
                return
        data_a, default_la = ra
        data_b, default_lb = rb
        labels: list[str] = []
        for key, default in (("label_a", default_la), ("label_b", default_lb)):
            v = body.get(key)
            if v is None:
                labels.append(default)
            elif isinstance(v, str) and len(v) <= 200 and "\x00" not in v:
                labels.append(sanitize_message(v) or default)
            else:
                self._error(400, f"{key} must be a short string")
                return
        rtol = body.get("rtol", 1e-9)
        atol = body.get("atol", 1e-12)
        try:
            comp = compare_runs(data_a, data_b, label_a=labels[0], label_b=labels[1], rtol=rtol, atol=atol)
        except (ValueError, TypeError, OverflowError, RecursionError) as e:
            self._error(400, str(e))
            return
        self._json(200, {"ok": True, "comparison": comp.to_dict()})

    def _report(self, body: Any) -> None:
        from assay.analysis.report import render_html_report, render_markdown_report

        allowed = {"format", "job_id", "data", "raw_json", "title"}
        if not isinstance(body, dict) or set(body) - allowed:
            self._error(400, 'send {"format": "md"|"html", "job_id": "..." | "data": {...} | "raw_json": "..."}')
            return
        fmt = body.get("format", "md")
        if fmt not in ("md", "html"):
            self._error(400, 'format must be "md" or "html"')
            return
        has_job = body.get("job_id") is not None
        has_data = body.get("data") is not None
        has_raw = body.get("raw_json") is not None
        if int(has_job) + int(has_data) + int(has_raw) != 1:
            self._error(400, "provide exactly one of job_id, data, or raw_json")
            return
        if has_job:
            if not isinstance(body["job_id"], str):
                self._error(400, "job_id must be a 16-hex job id string")
                return
            resolved = self._resolve_result(body["job_id"], "job_id")
            if resolved is None:
                return
            payload, default_name = resolved
        elif has_raw:
            parsed_raw = self._parse_raw_json_field(body["raw_json"], "raw_json", strict_constants=True)
            if parsed_raw is None:
                return
            if not isinstance(parsed_raw, dict):
                self._error(400, "raw_json must decode to a JSON object; file paths are not read over HTTP")
                return
            payload, default_name = parsed_raw, "assay-report"
        else:
            if not isinstance(body["data"], dict):
                self._error(400, "data must be a JSON object; file paths are not read over HTTP")
                return
            payload, default_name = body["data"], "assay-report"
        raw_title = body.get("title")
        if raw_title is None:
            title = default_name if has_job else None
        elif isinstance(raw_title, str) and len(raw_title) <= 300 and "\x00" not in raw_title:
            title = sanitize_message(raw_title) or None
        else:
            self._error(400, "title must be a short string")
            return
        try:
            rendered = (
                render_html_report(payload, title=title)
                if fmt == "html"
                else render_markdown_report(payload, title=title)
            )
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, RecursionError) as e:
            self._error(400, str(e))
            return
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", (title or default_name).strip()).strip("-")[:80] or "assay-report"
        ext = "html" if fmt == "html" else "md"
        ctype = "text/html; charset=utf-8" if fmt == "html" else "text/markdown; charset=utf-8"
        self._json(200, {"ok": True, "format": fmt, "content_type": ctype, "filename": f"{stem}.{ext}",
                         "content": rendered})


class WorkbenchServer(ThreadingHTTPServer):
    """A loopback ``ThreadingHTTPServer`` with its job runner and per-process token. Build it with
    :func:`create_server`; ``shutdown()`` then ``close()`` stops it."""

    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows SO_REUSEADDR would let another process take the port over

    def __init__(self, host: str, port: int, *, trust_remote_code: bool = False, allow_pickle: bool = False):
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"refusing to bind {host!r}: the workbench is local only ({', '.join(LOOPBACK_HOSTS)})")
        if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
            raise ValueError(f"port must be in 0..65535, got {port!r}")
        bind = "127.0.0.1" if host == "localhost" else host  # never trust a hosts file to keep localhost local
        self.address_family = socket.AF_INET6 if bind == "::1" else socket.AF_INET
        super().__init__((bind, port), _Handler)
        self.port = int(self.server_address[1])
        self.url = f"http://[::1]:{self.port}/" if bind == "::1" else f"http://127.0.0.1:{self.port}/"
        self.allowed_hosts = frozenset({f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}"})
        self.token = secrets.token_urlsafe(32)
        self.allow_remote_code = bool(trust_remote_code)
        self.allow_pickle = bool(allow_pickle)
        self.preloaded: list[dict[str, str]] = []
        self.started_monotonic = time.monotonic()
        self.runner = JobRunner(trust_remote_code=trust_remote_code, allow_pickle=allow_pickle)

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)  # not HTTPServer's: it would reverse-resolve the address (DNS)
        self.server_name, self.server_port = self.server_address[:2]

    def session(self) -> dict[str, Any]:
        from assay.core.registry import FAMILIES

        return {"ok": True, "token": self.token, "version": __version__, "families": sorted(FAMILIES),
                "verbs": sorted(VERBS), "default_model": cli.DEFAULT_MODEL,
                "default_transplant_base": cli.DEFAULT_TRANSPLANT_BASE,
                "preloaded_runs": list(self.preloaded), "allow_remote_code": self.allow_remote_code,
                "allow_pickle": self.allow_pickle}

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "uptime_seconds": round(max(0.0, time.monotonic() - self.started_monotonic), 3),
            **self.runner.counts(),
        }

    def add_preloaded(self, name: str, data: Any) -> None:
        self.preloaded.append({"id": self.runner.add_imported(name, data), "name": name})

    def handle_error(self, request, client_address) -> None:
        e = sys.exc_info()[1]
        if not isinstance(e, (ConnectionError, TimeoutError)):
            print(f"assay serve: connection error: {type(e).__name__}", file=sys.stderr)

    def close(self) -> None:
        self.runner.close()
        self.server_close()


def create_server(host: str = "127.0.0.1", port: int = DEFAULT_PORT, *, preload: Sequence[tuple[str, Any]] = (),
                  trust_remote_code: bool = False, allow_pickle: bool = False) -> WorkbenchServer:
    """Bind a workbench server (``port=0``: any free port). ``preload``: ``(name, data)`` pairs from
    :func:`load_preload`. Raises ``ValueError`` for any host that is not loopback."""
    server = WorkbenchServer(host, port, trust_remote_code=trust_remote_code, allow_pickle=allow_pickle)
    for name, data in preload:
        server.add_preloaded(name, data)
    return server


def serve(host: str = "127.0.0.1", port: int = DEFAULT_PORT, *, preload: Sequence[tuple[str, Any]] = (),
          open_browser: bool = True, trust_remote_code: bool = False, allow_pickle: bool = False) -> int:
    """Run the workbench until Ctrl+C."""
    server = create_server(host, port, preload=preload, trust_remote_code=trust_remote_code,
                           allow_pickle=allow_pickle)
    print(f"assay workbench: {server.url} (this machine only; Ctrl+C stops it)", flush=True)
    for flag, on in (("--trust-remote-code: jobs may run checkpoint code", trust_remote_code),
                     ("--allow-pickle: jobs may unpickle .bin/.pt weights", allow_pickle)):
        if on:
            print(f"assay serve: warning: {flag}", file=sys.stderr, flush=True)
    if open_browser:
        threading.Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("assay serve: stopping", file=sys.stderr)
    finally:
        server.close()
    return 0
