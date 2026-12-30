"""The local workbench (`assay serve`): binding, request defences, jobs, and the static page. Offline, tiny models."""

from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import threading
import time
from html.parser import HTMLParser
from pathlib import Path

import pytest
import torch

from assay import cli
from assay.web import runner as runner_mod
from assay.web import server as server_mod
from assay.web.runner import JobRunner, build_namespace
from assay.web.server import CSP, MAX_INSPECT_BODY, MAX_RUN_BODY, create_server, load_preload

STATIC = Path(server_mod.__file__).parent / "static"
TERMINAL = {"done", "error", "cancelled"}


# ---------------------------------------------------------------- helpers
def _start(**kwargs):
    server = create_server(port=0, **kwargs)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return server, thread


def _stop(server, thread):
    server.shutdown()
    server.close()
    thread.join(10)


@pytest.fixture
def server():
    s, t = _start()
    yield s
    _stop(s, t)


@pytest.fixture(scope="module")
def shared():
    """One server for the end-to-end jobs, so tiny models are loaded once per kind."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ASSAY_RAM_GB", "32")
        s, t = _start()
        yield s
        _stop(s, t)


def request(server, method, path, body=None, headers=None, *, hosts=None, token=None):
    """One raw HTTP exchange: the path is sent exactly as given and every header is under the test's control."""
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=60)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for host in [f"127.0.0.1:{server.port}"] if hosts is None else hosts:
            conn.putheader("Host", host)
        headers = dict(headers or {})
        if token is not None:
            headers["X-Assay-Token"] = token
        if body is not None:
            headers.setdefault("Content-Type", "application/json")
            headers.setdefault("Content-Length", str(len(body)))
        for name, value in headers.items():
            conn.putheader(name, value)
        conn.endheaders()
        if body is not None:
            conn.send(body)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def strict(blob):
    return json.loads(blob, parse_constant=lambda c: pytest.fail(f"non-RFC 8259 constant {c!r} over HTTP"))


def get(server, path, **kw):
    status, _, body = request(server, "GET", path, **kw)
    return status, strict(body)


def post(server, path, payload, **kw):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    kw.setdefault("token", server.token)
    status, _, raw = request(server, "POST", path, body, **kw)
    assert b"Traceback" not in raw and b'File "' not in raw
    return status, strict(raw)


def run(server, verb, params):
    return post(server, "/api/run", {"verb": verb, "params": params})


def wait(server, job_id, timeout=180.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status, payload = get(server, f"/api/jobs/{job_id}")
        assert status == 200
        if payload["job"]["status"] in TERMINAL:
            return payload["job"]
        time.sleep(0.05)
    pytest.fail("the job did not finish")


def finished(server, verb, params):
    status, payload = run(server, verb, params)
    assert status == 202, payload
    return wait(server, payload["job"]["id"])


# ---------------------------------------------------------------- binding and CLI
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20", "example.com", "127.0.0.2", ""])
def test_non_loopback_hosts_are_refused(host, capsys):
    with pytest.raises(ValueError, match="local only"):
        create_server(host, 0)
    assert cli.main(["serve", "--host", host, "--port", "0", "--no-browser"]) == 2
    err = capsys.readouterr().err
    assert "local only" in err and "Traceback" not in err


def test_localhost_binds_the_ipv4_loopback_address():
    s = create_server("localhost", 0)
    try:
        assert s.server_address[0] == "127.0.0.1" and s.url == f"http://127.0.0.1:{s.port}/"
    finally:
        s.close()


@pytest.mark.parametrize("command", ["serve", "ui"])
def test_cli_passes_its_flags_to_the_server(command, monkeypatch, tmp_path):
    seen = {}

    def fake(host, port, **kwargs):
        seen.update(host=host, port=port, **kwargs)
        return 0

    monkeypatch.setattr(server_mod, "serve", fake)
    assert cli.main([command]) == 0
    assert seen == {"host": "127.0.0.1", "port": 7860, "preload": [], "open_browser": True,
                    "trust_remote_code": False, "allow_pickle": False}
    saved = tmp_path / "run.json"
    saved.write_text('{"a": NaN}', encoding="utf-8")
    assert cli.main([command, "--port", "0", "--no-browser", "--preload", str(saved), "--trust-remote-code",
                     "--allow-pickle"]) == 0
    assert seen["preload"] == [("run.json", {"a": "nan"})]
    assert not seen["open_browser"] and seen["trust_remote_code"] and seen["allow_pickle"]


@pytest.mark.parametrize("content", [None, "not json", "3", "\x00\x01"])
def test_cli_bad_preload_exits_2(content, tmp_path, capsys):
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert cli.main(["serve", "--port", "0", "--no-browser", "--preload", str(path)]) == 2
    err = capsys.readouterr().err
    assert "--preload" in err and "Traceback" not in err


def test_preload_size_limit(tmp_path, monkeypatch):
    path = tmp_path / "big.json"
    path.write_text('{"x": "' + "y" * 100 + '"}', encoding="utf-8")
    monkeypatch.setattr(server_mod, "MAX_PRELOAD_BYTES", 50)
    with pytest.raises(ValueError, match="limit"):
        load_preload(path)


def test_preloaded_runs_are_listed_and_served(tmp_path):
    path = tmp_path / "study.json"
    path.write_text('{"study": "x", "value": Infinity}', encoding="utf-8")
    s, t = _start(preload=[load_preload(path)])
    try:
        _, session = get(s, "/api/session")
        (entry,) = session["preloaded_runs"]
        assert entry["name"] == "study.json"
        _, payload = get(s, f"/api/jobs/{entry['id']}")
        assert payload["job"]["imported"] and payload["job"]["result"] == {"study": "x", "value": "inf"}
    finally:
        _stop(s, t)


# ---------------------------------------------------------------- headers, Host, Origin, token
def _assert_security_headers(headers):
    assert headers["content-security-policy"] == CSP == (
        "default-src 'self'; base-uri 'self'; form-action 'none'; frame-ancestors 'none'; "
        "img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self';")
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["referrer-policy"] == "no-referrer"
    assert not any(name.startswith("access-control-") for name in headers)


def test_security_headers_on_every_response(server):
    for method, path in [("GET", "/"), ("GET", "/api/session"), ("GET", "/api/health"), ("GET", "/static/app.js"),
                         ("GET", "/nope"), ("GET", "/api/nope"), ("POST", "/api/run"), ("PUT", "/api/run"),
                         ("OPTIONS", "/api/run")]:
        status, headers, _ = request(server, method, path)
        _assert_security_headers(headers)
        assert headers["cache-control"] == ("no-store" if path.startswith("/api/") else "no-cache"), (path, status)
        assert headers["server"] == "assay"


def test_static_page_and_session(server):
    status, headers, body = request(server, "GET", "/")
    assert status == 200 and headers["content-type"] == "text/html; charset=utf-8" and b"Assay" in body
    for name, kind in [("app.js", "text/javascript"), ("charts.js", "text/javascript"), ("app.css", "text/css")]:
        status, headers, body = request(server, "GET", f"/static/{name}")
        assert status == 200 and headers["content-type"].startswith(kind) and body == (STATIC / name).read_bytes()
    status, session = get(server, "/api/session")
    assert status == 200 and session["token"] == server.token and len(server.token) >= 43
    assert session["allow_remote_code"] is False and session["allow_pickle"] is False
    assert "qwen3" in session["families"] and session["default_model"] == cli.DEFAULT_MODEL


def test_health_endpoint_reports_status_and_queue_counts(server, monkeypatch):
    from assay import __version__

    status, headers, raw = request(server, "GET", "/api/health")
    assert status == 200
    _assert_security_headers(headers)
    assert headers["cache-control"] == "no-store"
    data = strict(raw)
    assert data["ok"] is True and data["version"] == __version__
    assert isinstance(data["uptime_seconds"], (int, float)) and data["uptime_seconds"] >= 0
    assert data["queued"] == 0 and data["running"] == 0
    assert "token" not in data
    # Host and Origin protections apply identically to /api/health
    assert request(server, "GET", "/api/health", hosts=["evil.example"])[0] == 403
    assert request(server, "GET", "/api/health", headers={"Origin": "http://evil.example"})[0] == 403

    release, running, peak = threading.Event(), [], []
    monkeypatch.setattr(cli, "_cmd_oscilloscope", _blocking_command(release, running, peak))
    params = {"tiny": True, "ref": "L1 N5 +"}
    try:
        j1 = run(server, "oscilloscope", params)[1]["job"]["id"]
        deadline = time.monotonic() + 10
        while not running and time.monotonic() < deadline:
            time.sleep(0.01)
        j2 = run(server, "oscilloscope", params)[1]["job"]["id"]
        _, live = get(server, "/api/health")
        assert live["running"] == 1 and live["queued"] == 1
    finally:
        release.set()
    assert wait(server, j1)["status"] == "done" and wait(server, j2)["status"] == "done"
    _, after = get(server, "/api/health")
    assert after["running"] == 0 and after["queued"] == 0


def test_each_server_gets_its_own_token(server):
    other = create_server(port=0)
    try:
        assert other.token != server.token
    finally:
        other.close()


@pytest.mark.parametrize("hosts", [["evil.example"], ["evil.example:{port}"], ["127.0.0.1"], ["127.0.0.1:1"],
                                   ["127.0.0.1.evil.example:{port}"], [], ["127.0.0.1:{port}", "evil.example"]])
def test_bad_host_header_is_403(server, hosts):
    hosts = [h.format(port=server.port) for h in hosts]
    for method, path in [("GET", "/"), ("GET", "/api/session"), ("GET", "/static/app.js"), ("POST", "/api/run")]:
        status, headers, body = request(server, method, path, hosts=hosts, token=server.token)
        assert status == 403, (method, path)
        assert server.token.encode() not in body
        _assert_security_headers(headers)


@pytest.mark.parametrize("name", ["127.0.0.1", "localhost", "LOCALHOST", "[::1]"])
def test_loopback_host_names_are_accepted(server, name):
    assert get(server, "/api/session", hosts=[f"{name}:{server.port}"])[0] == 200


@pytest.mark.parametrize("headers", [{"Origin": "http://evil.example"}, {"Origin": "null"},
                                     {"Origin": "http://127.0.0.1:1"}, {"Sec-Fetch-Site": "cross-site"},
                                     {"Sec-Fetch-Site": "same-site"}])
def test_cross_origin_requests_are_403(server, headers):
    status, _, body = request(server, "GET", "/api/session", headers=headers)
    assert status == 403 and server.token.encode() not in body
    status, _ = post(server, "/api/run", {"verb": "oscilloscope", "params": {"tiny": True, "ref": "L1 N5 +"}},
                     headers=headers)
    assert status == 403 and not server.runner.jobs()


def test_own_origin_is_accepted(server):
    own = {"Origin": f"http://127.0.0.1:{server.port}", "Sec-Fetch-Site": "same-origin"}
    assert get(server, "/api/session", headers=own)[0] == 200
    status, _ = post(server, "/api/inspect-json", {"a": 1}, headers=own)
    assert status == 200


@pytest.mark.parametrize("token", [None, "", "wrong", "é"])
def test_post_without_the_token_is_403(server, token):
    payload = {"verb": "oscilloscope", "params": {"tiny": True, "ref": "L1 N5 +"}}
    for path in ["/api/run", "/api/inspect-json", "/api/compare", "/api/report",
                 "/api/jobs/0123456789abcdef/cancel", "/api/anything"]:
        status, body = post(server, path, payload, token=token)
        assert status == 403 and "Token" in body["error"]
    assert not server.runner.jobs()


def test_token_prefix_is_not_enough(server):
    assert post(server, "/api/inspect-json", {}, token=server.token[:-1])[0] == 403


# ---------------------------------------------------------------- bodies, paths, sources
@pytest.mark.parametrize("path,limit", [("/api/run", MAX_RUN_BODY), ("/api/inspect-json", MAX_INSPECT_BODY),
                                        ("/api/compare", MAX_INSPECT_BODY), ("/api/report", MAX_INSPECT_BODY),
                                        ("/api/jobs/0123456789abcdef/cancel", 1024)])
def test_oversized_bodies_are_413(server, path, limit):
    status, body = post(server, path, b"x" * (limit + 1))
    assert status == 413 and "limit" in body["error"]


def test_malformed_requests_are_400(server):
    assert post(server, "/api/run", b"{not json")[0] == 400
    assert post(server, "/api/run", b'{"verb": "steer", "params": {"tiny": true, "ref": "L1 N5", "dose": NaN}}')[0] == 400
    assert post(server, "/api/run", b"[1]")[0] == 400
    assert post(server, "/api/run", {"verb": "steer", "params": {}, "extra": 1})[0] == 400
    assert post(server, "/api/run", b"[" * 100_000 + b"]" * 100_000)[0] == 400
    assert post(server, "/api/run", {"verb": "audit"}, headers={"Content-Type": "text/plain"})[0] == 400
    status, _, _ = request(server, "POST", "/api/run", headers={"X-Assay-Token": server.token})
    assert status == 400  # no Content-Length
    status, _, _ = request(server, "POST", "/api/run",
                           headers={"X-Assay-Token": server.token, "Content-Length": "-1"})
    assert status == 400
    assert not server.runner.jobs()


def test_duplicate_json_keys_are_rejected_with_400_on_all_post_endpoints(server):
    dup_run_top = b'{"verb": "info", "verb": "steer", "params": {"tiny": true}}'
    dup_run_nested = b'{"verb": "info", "params": {"tiny": true, "tiny": false}}'
    dup_compare_nested = (
        b'{"a": {"equality": {"equal": true, "restored": true}, "verified": false, "verified": true}, '
        b'"b": {"equality": {"equal": true, "restored": true}, "verified": true}}'
    )
    dup_compare_top = b'{"a": {"kind": "info"}, "a": {"kind": "info"}, "b": {"kind": "info"}}'
    dup_report = b'{"format": "md", "format": "html", "data": {"kind": "info"}}'
    dup_inspect = b'{"x": 1, "x": 2}'

    for path, raw_body in (
        ("/api/run", dup_run_top),
        ("/api/run", dup_run_nested),
        ("/api/compare", dup_compare_nested),
        ("/api/compare", dup_compare_top),
        ("/api/report", dup_report),
        ("/api/inspect-json", dup_inspect),
    ):
        st, resp = post(server, path, raw_body)
        assert st == 400, (path, raw_body, st, resp)
        assert resp["ok"] is False and "valid JSON" in resp["error"]
    assert not server.runner.jobs()


def test_inspect_json_returns_strict_json(server):
    status, payload = post(server, "/api/inspect-json", b'{"a": NaN, "b": [-Infinity, 1.5]}')
    assert status == 200 and payload["data"] == {"a": "nan", "b": ["-inf", 1.5]}
    assert post(server, "/api/inspect-json", b"7")[0] == 400
    assert not server.runner.jobs()


@pytest.mark.parametrize("path", [
    "/static/../server.py", "/static/..%2fserver.py", "/static/%2e%2e/server.py", "/static/..%5cserver.py",
    "/static/%252e%252e/server.py", "/static//etc/passwd", "/static/C:/Windows/win.ini", "/static/%00",
    "/static/app.js%00.png", "/static/", "/static/.", "/../pyproject.toml", "/server.py", "/static/server.py",
    "/static/app.js::$DATA", "/static/app.js/..", "/api/../server.py"])
def test_static_path_traversal_is_refused(server, path):
    status, _, body = request(server, "GET", path)
    assert status in (403, 404), path
    assert b"def " not in body and b"[project]" not in body


def test_get_on_post_endpoints_is_404(server):
    for path in ["/api/run", "/api/inspect-json", "/api/compare", "/api/report", "/api/jobs/0123456789abcdef"]:
        assert get(server, path)[0] == 404


@pytest.mark.parametrize("verb,params,match", [
    ("bogus", {}, "unknown verb"),
    ("audit", {}, "needs recipe"),
    ("audit", {"tiny": True, "recipe": "nonsense"}, "recipe|parse|term"),
    ("audit", {"tiny": True, "recipe": "C:/secrets/recipe.json"}, "file paths are not read"),
    ("audit", {"tiny": True, "recipe": "../../recipe.json"}, "file paths are not read"),
    ("audit", {"tiny": True, "recipe": "L1 N5 +1", "out": "x.json"}, "unknown parameter"),
    ("audit", {"tiny": True, "recipe": "L1 N5 +1", "device": "cuda"}, "unknown parameter"),
    ("audit", {"tiny": True, "recipe": "L1 N5 +1", "trust_remote_code": True}, "unknown parameter"),
    ("audit", {"tiny": True, "recipe": "L1 N5 +1", "allow_pickle": True}, "unknown parameter"),
    ("audit", {"tiny": True, "recipe": "L1 N5 +1", "n_controls": "many"}, "n_controls"),
    ("audit", {"tiny": True, "recipe": "L1 N5 +1", "n_controls": -3}, "n_controls"),
    ("audit", {"tiny": "yes", "recipe": "L1 N5 +1"}, "true or false"),
    ("oscilloscope", {"tiny": True, "ref": "not a neuron"}, "cannot parse"),
    ("verify", {"tiny": True, "ref": "L1 N5", "mode": "delete"}, "mode"),
    ("phase_curve", {"tiny": True, "recipe": "L1 N5 +1", "fluency_wall": 0.5}, "fluency_wall"),
    ("decompose", {"tiny": True, "layer": 1}, "exactly one"),
    ("transplant", {"tiny": True, "target_model": "Qwen/Qwen3-0.6B"}, "synthetic target"),
    ("transplant", {"base_model": "Qwen/Qwen3-0.6B-Base"}, "exactly one"),
    ("transplant", {"tiny": True, "k_fracs": "0,2"}, "k_fracs"),
])
def test_invalid_arguments_are_400_without_traceback(server, verb, params, match):
    status, payload = run(server, verb, params)
    assert status == 400, payload
    assert payload["ok"] is False and re.search(match, payload["error"]), payload["error"]
    assert not server.runner.jobs()


HOSTILE_SOURCES = ["https://evil.example/owner/model", "file:///etc/passwd", "ftp://host/model",
                   "https://huggingface.co.evil.example/a/b", "http://169.254.169.254/latest/meta-data",
                   "https://user:pw@huggingface.co/a/b"]


@pytest.mark.parametrize("source", HOSTILE_SOURCES)
def test_hostile_model_urls_are_400(server, source):
    for verb, params in [("oscilloscope", {"model": source, "ref": "L1 N5 +"}),
                         ("transplant", {"base_model": "Qwen/Qwen3-0.6B-Base", "target_model": source}),
                         ("transplant", {"base_model": source, "target_model": "Qwen/Qwen3-0.6B"}),
                         ("transplant", {"base_model": "Qwen/Qwen3-0.6B-Base", "adapter": source}),
                         ("patch", {"model": source, "mode": "dla"}),
                         ("features", {"model": source, "mode": "lrh", "layer": 1}),
                         ("geometry", {"model": "Qwen/Qwen3-0.6B-Base", "mode": "align", "target_model": source}),
                         ("geometry", {"model": source, "mode": "spectrum"})]:
        status, payload = run(server, verb, params)
        assert status == 400, (verb, payload)
    assert not server.runner.jobs()


def test_pickled_checkpoints_and_adapters_are_400(server, tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (model / "pytorch_model.bin").write_bytes(b"\x80\x04.")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.bin").write_bytes(b"\x80\x04.")
    assert run(server, "oscilloscope", {"model": str(model), "ref": "L1 N5 +"})[0] == 400
    assert run(server, "transplant", {"base_model": "Qwen/Qwen3-0.6B-Base", "adapter": str(adapter)})[0] == 400
    assert not server.runner.jobs()


def test_a_recipe_never_reads_a_file(tmp_path, monkeypatch):
    """A recipe file in the working directory is not read, whatever the request calls it."""
    monkeypatch.chdir(tmp_path)
    for name in ("recipe.json", "recipe.txt"):
        (tmp_path / name).write_text('{"recipe": "L1 N5 +1"}', encoding="utf-8")
        for text in (name, str(tmp_path / name)):
            with pytest.raises(cli.CLIError, match="recipe:"):
                build_namespace("audit", {"tiny": True, "recipe": text})
    spec = build_namespace("audit", {"tiny": True, "recipe": '{"recipe": "L1 N5 +1"}'}).recipe
    assert [(t.layer, t.neuron) for t in spec.terms] == [(1, 5)]


def test_requests_cannot_raise_security_settings():
    ns = build_namespace("audit", {"tiny": True, "recipe": "L1 N5 +1"})
    assert (ns.trust_remote_code, ns.allow_pickle, ns.device, ns.out, ns.json) == (False, False, "cpu", None, True)
    ns = build_namespace("audit", {"tiny": True, "recipe": "L1 N5 +1"}, trust_remote_code=True, allow_pickle=True)
    assert ns.trust_remote_code and ns.allow_pickle


# ---------------------------------------------------------------- end-to-end jobs
JOBS = {
    "transplant": ({"tiny": True, "n_controls": 4}, {"components", "weight_diff", "integrity"}),
    "audit": ({"tiny": True, "recipe": "L1 N5 +1.0", "n_controls": 4, "n_mixtures": 4, "gen_tokens": 4},
              {"dose_audit", "random_neuron_controls", "rotated_mixture_controls"}),
    "oscilloscope": ({"tiny": True, "ref": "L1 N5 +", "max_tokens": 24}, {"tokens", "activation"}),
    "steer": ({"tiny": True, "ref": "L1 N5 +1.3", "max_new_tokens": 4, "top_k": 4}, {"rows", "dose", "ref"}),
    "phase_curve": ({"tiny": True, "recipe": "L1 N5 +1.0", "n_mixtures": 4, "scales": [-1, 0, 1]},
                    {"points", "p_sweep"}),
    "phase_landscape": ({"tiny": True, "neuron_a": "L0 N5 +1", "neuron_b": "L1 N7 -1", "n_controls": 4,
                         "doses_a": "-1,0,1", "doses_b": "-1,0,1"}, {"cells", "p_grid"}),
    "verify": ({"tiny": True, "ref": "L1 N5,9", "value": -0.5, "n_controls": 4}, {"equality", "controls"}),
    "ablate": ({"tiny": True, "ref": "L1 N5 +", "n_controls": 4}, {"control_deltas", "p"}),
    "interactions_coupled": ({"tiny": True, "src_layer": 0, "k": 4}, {"pairs", "src_layer"}),
    "interactions_synergy": ({"tiny": True, "neuron_a": "L0 N5 +1", "neuron_b": "L1 N7 -1", "n_controls": 4},
                             {"kl_interaction", "control_kl_interactions"}),
    "decompose": ({"tiny": True, "layer": 1, "preset": "injection", "k": 4, "n_rotations": 2, "n_random": 2,
                   "gen_tokens": 2}, {"conditions", "top_neurons"}),
    "scan": ({"tiny": True, "mode": "weight", "layers": [0, 1], "k": 5, "emit_recipe": True},
             {"kind", "scan_mode", "entropy_null_candidates", "emitted_recipe"}),
    "erase": ({"tiny": True, "layer": 1, "preset": "factual_vs_math", "n_controls": 2, "compile_check": True},
              {"kind", "projection_drop_fraction", "target_kl", "compile_check"}),
    "trajectory": ({"tiny": True, "recipe": "L2 N5 +1.0", "texts": ["The river rose over its banks today."]},
                   {"kind", "trajectory_mode", "causality_barrier_ok", "layer_stats"}),
    "patch": ({"tiny": True, "mode": "circuit", "preset": "ioi", "k_heads": 2, "n_controls": 2, "compile_check": True},
              {"kind", "patch_mode", "circuit_heads", "eval_sufficiency_recovery", "compile_check"}),
    "features": ({"tiny": True, "mode": "lrh", "layer": 1, "preset": "factual_vs_math", "n_controls": 2, "n_perm": 3},
                 {"kind", "features_mode", "verdict_matrix", "read_auroc", "lrh_dissociation"}),
    "geometry": ({"tiny": True, "mode": "spectrum",
                  "texts": ["The river rose over its banks today.", "A small creek feeds the lake below."]},
                 {"kind", "geometry_mode", "layers", "n_tokens"}),
    "hybrid": ({"tiny": True, "mode": "state-transfer", "n_controls": 2},
               {"kind", "hybrid_mode", "donor_logit_gap_recovery", "restored"}),
    "loop": ({"tiny": True, "mode": "persistence", "pass_idx": 1, "layer": 0, "n_controls": 2},
             {"kind", "loop_mode", "causality_barrier_ok", "pass_metrics", "restored"}),
    "moe": ({"tiny": True, "mode": "routing"},
            {"kind", "moe_mode", "layer_entries", "mean_normalized_entropy"}),
    "info": ({"tiny": True, "family": "gpt2"}, {"kind", "family", "n_layers", "conv1d"}),
}


def test_every_api_verb_has_an_end_to_end_job():
    assert set(JOBS) == set(runner_mod.VERBS)


@pytest.mark.parametrize("verb", list(JOBS))
def test_job_runs_end_to_end(shared, verb):
    params, keys = JOBS[verb]
    job = finished(shared, verb, params)
    assert job["status"] == "done" and job["exit_code"] == 0, job["error"]
    assert keys <= set(job["result"])
    assert job["name"].startswith(verb.replace("_", " ")) and job["name"].endswith("tiny")
    assert job["forwards"] > 0 or verb in ("interactions_coupled", "scan", "info")
    json.dumps(job["result"], allow_nan=False)
    if verb == "transplant":
        integrity = job["result"]["integrity"]
        assert integrity["base_restored_bit_for_bit"] and integrity["target_restored_bit_for_bit"]
        assert integrity["base_sha256_before"] == integrity["base_sha256_after"]
    if verb == "verify":
        assert job["result"]["equality"]["restored"] and job["result"]["equality"]["equal"]


def test_job_result_matches_the_command_line(shared, capsys):
    job = finished(shared, "oscilloscope", {"tiny": True, "ref": "L1 N5 +", "max_tokens": 24})
    assert cli.main(["oscilloscope", "L1 N5 +", "--tiny", "--max-tokens", "24", "--json"]) == 0
    assert strict(capsys.readouterr().out) == job["result"]


def test_decompose_accepts_inline_prompts(shared):
    job = finished(shared, "decompose", {"tiny": True, "layer": 1, "k": 4, "n_rotations": 2, "n_random": 2,
                                         "gen_tokens": 2, "pos_texts": ["red red", "blood"],
                                         "neg_texts": ["blue blue", "sky"]})
    assert job["status"] == "done", job["error"]


def test_transplant_extended_options(shared):
    ns = build_namespace("transplant", {"tiny": True, "layer_profile": True, "procrustes": True, "synergy": True})
    assert ns.layer_profile and ns.procrustes and ns.synergy
    with pytest.raises(cli.CLIError, match="true or false"):
        build_namespace("transplant", {"tiny": True, "layer_profile": "yes"})
    job = finished(shared, "transplant", {
        "tiny": True, "n_controls": 2, "run_neurons": False, "run_quartiles": False,
        "run_recruitment": False, "layer_profile": True, "procrustes": True, "synergy": True,
    })
    assert job["status"] == "done" and job["exit_code"] == 0, job["error"]
    res = job["result"]
    assert len(res["layer_profile"]) == res["n_layers"]
    assert res["component_synergy"]["joint_components"] == ["attn_all", "mlp_all"]
    assert len(res["procrustes"]["layers"]) == res["n_layers"]
    assert res["integrity"]["base_restored_bit_for_bit"] and res["integrity"]["target_restored_bit_for_bit"]


def test_scan_modes_inline_contrast_and_security(shared):
    # File path parameters are never accepted over HTTP
    for bad in ("pos_file", "neg_file"):
        status, payload = run(shared, "scan", {"tiny": True, "mode": "contrastive", bad: "C:/secret.txt"})
        assert status == 400 and "unknown parameter" in payload["error"]
    # Missing or conflicting contrastive inputs
    assert run(shared, "scan", {"tiny": True, "mode": "contrastive"})[0] == 400
    assert run(shared, "scan", {"tiny": True, "mode": "contrastive", "preset": "injection",
                                "pos_texts": ["a", "b"], "neg_texts": ["c", "d"]})[0] == 400
    assert run(shared, "scan", {"tiny": True, "mode": "contrastive", "pos_texts": ["only one"],
                                "neg_texts": ["c", "d"]})[0] == 400
    assert run(shared, "scan", {"tiny": True, "mode": "weight", "preset": "injection"})[0] == 400
    assert run(shared, "scan", {"tiny": True, "mode": "weight", "layers": list(range(257))})[0] == 400

    # Inline pos_texts/neg_texts contrastive scan runs end-to-end
    job = finished(shared, "scan", {
        "tiny": True, "mode": "contrastive", "layers": "0, 1", "k": 4, "n_perm": 3, "emit_recipe": True,
        "recipe_k": 2, "pos_texts": ["alpha one", "alpha two", "alpha three", "alpha four"],
        "neg_texts": ["beta one", "beta two", "beta three", "beta four"],
    })
    assert job["status"] == "done" and job["exit_code"] == 0, job["error"]
    assert job["result"]["scan_mode"] == "contrastive" and job["result"]["preset"] == "custom"
    assert job["result"]["layers"] == [0, 1] and len(job["result"]["candidates"]) == 4
    assert len(job["result"]["emitted_recipe"]["terms"]) == 2

    # Outliers mode
    out_job = finished(shared, "scan", {"tiny": True, "mode": "outliers", "layers": [0], "k": 3,
                                        "texts": ["The river rose over its banks today."]})
    assert out_job["status"] == "done" and out_job["result"]["scan_mode"] == "outliers"


def test_erase_inline_contrast_compile_check_and_security(shared):
    for bad in ("pos_file", "neg_file"):
        status, payload = run(shared, "erase", {"tiny": True, "layer": 1, bad: "C:/secret.txt"})
        assert status == 400 and "unknown parameter" in payload["error"]
    assert run(shared, "erase", {"tiny": True, "layer": 1})[0] == 400
    assert run(shared, "erase", {"tiny": True, "layer": 1, "preset": "injection",
                                 "pos_texts": ["a", "b"], "neg_texts": ["c", "d"]})[0] == 400
    assert run(shared, "erase", {"tiny": True, "layer": 1, "preset": "injection", "train_frac": 1.2})[0] == 400

    job = finished(shared, "erase", {
        "tiny": True, "layer": 1, "n_controls": 2, "compile_check": True,
        "pos_texts": ["alpha one", "alpha two", "alpha three", "alpha four"],
        "neg_texts": ["beta one", "beta two", "beta three", "beta four"],
    })
    assert job["status"] == "done" and job["exit_code"] == 0, job["error"]
    res = job["result"]
    assert res["kind"] == "erasure" and res["preset"] == "custom"
    assert res["compile_check"]["equal"] is True and res["compile_check"]["restored"] is True


def test_trajectory_modes_and_recipe_path_security(shared):
    status, payload = run(shared, "trajectory", {"tiny": True, "recipe": "C:/secrets/recipe.json"})
    assert status == 400 and "file paths are not read" in payload["error"]

    clean = finished(shared, "trajectory", {"tiny": True, "texts": ["The river rose over its banks today."]})
    assert clean["status"] == "done" and clean["result"]["trajectory_mode"] == "clean"
    assert clean["result"]["layer_stats"][-1]["kl_to_final"] == 0.0

    steered = finished(shared, "trajectory", {"tiny": True, "recipe": "L2 N5 +1.0",
                                              "texts": ["The river rose over its banks today."]})
    assert steered["status"] == "done" and steered["result"]["trajectory_mode"] == "steered"
    assert steered["result"]["causality_barrier_ok"] is True and steered["result"]["min_edited_layer"] == 2

    grid = finished(shared, "trajectory", {"tiny": True, "token_grid": True, "max_tokens": 10,
                                           "texts": ["The quick brown fox jumps over the lazy dog."]})
    assert grid["status"] == "done" and grid["result"]["trajectory_mode"] == "token_grid"
    assert grid["result"]["n_tokens"] == 10 and len(grid["result"]["grid"]) == 4


def test_info_verb_families_and_validation(shared):
    assert run(shared, "info", {"tiny": True, "family": "nonexistent_arch"})[0] == 400
    lf = finished(shared, "info", {"list_families": True})
    assert lf["status"] == "done" and lf["result"]["kind"] == "info"
    names = {f["name"] for f in lf["result"]["families"]}
    assert {"qwen3", "llama", "gpt2", "gemma2", "olmo"} <= names
    gpt2 = finished(shared, "info", {"tiny": True, "family": "gpt2"})
    assert gpt2["status"] == "done" and gpt2["result"]["conv1d"] is True and gpt2["result"]["gated"] is False


def test_compare_endpoint_jobs_raw_and_security(shared, tmp_path):
    j1 = finished(shared, "trajectory", {"tiny": True, "texts": ["The river rose over its banks today."]})
    j2 = finished(shared, "trajectory", {"tiny": True, "texts": ["The river rose over its banks today."]})
    j_scan = finished(shared, "scan", {"tiny": True, "mode": "weight", "layers": [0], "k": 3})

    # Identical job IDs -> exact match
    st, payload = post(shared, "/api/compare", {"a": j1["id"], "b": j2["id"]})
    assert st == 200 and payload["ok"] is True
    cmp = payload["comparison"]
    assert cmp["kind"] == "compare" and cmp["exact_match"] is True and cmp["max_abs_delta"] == 0.0

    # Mixed job id + modified raw JSON payload -> detects exact numeric delta
    mod = json.loads(json.dumps(j1["result"]))
    mod["layer_stats"][0]["nll"] = mod["layer_stats"][0]["nll"] + 0.25
    st, payload = post(shared, "/api/compare", {"a": j1["id"], "b": mod, "label_a": "orig", "label_b": "shifted"})
    assert st == 200 and payload["comparison"]["exact_match"] is False
    assert payload["comparison"]["label_a"] == "orig" and payload["comparison"]["label_b"] == "shifted"
    assert abs(payload["comparison"]["max_abs_delta"] - 0.25) < 1e-9

    # File path strings are never read from disk
    f = tmp_path / "run.json"
    f.write_text(json.dumps(j1["result"]), encoding="utf-8")
    st, err = post(shared, "/api/compare", {"a": str(f), "b": j2["id"]})
    assert st == 400 and "file paths are not read" in err["error"]

    # Kind mismatch, unknown job id, non-finite JSON, invalid options
    assert post(shared, "/api/compare", {"a": j1["id"], "b": j_scan["id"]})[0] == 400
    assert post(shared, "/api/compare", {"a": "0123456789abcdef", "b": j1["id"]})[0] == 404
    assert post(shared, "/api/compare", b'{"a": {"x": NaN}, "b": {"x": 1}}')[0] == 400
    assert post(shared, "/api/compare", {"a": j1["id"]})[0] == 400
    assert post(shared, "/api/compare", {"a": j1["id"], "b": j2["id"], "rtol": -1})[0] == 400


def test_report_endpoint_markdown_html_and_security(shared, tmp_path):
    job = finished(shared, "trajectory", {"tiny": True, "texts": ["The river rose over its banks today."]})

    # Markdown from job_id with security headers verified
    raw_req = json.dumps({"format": "md", "job_id": job["id"]}).encode()
    st, hdrs, raw = request(shared, "POST", "/api/report", raw_req, token=shared.token)
    assert st == 200
    _assert_security_headers(hdrs)
    assert hdrs["cache-control"] == "no-store"
    md_resp = strict(raw)
    assert md_resp["ok"] is True and md_resp["format"] == "md" and md_resp["filename"].endswith(".md")
    assert "| Layer" in md_resp["content"]

    # Standalone HTML from raw data with hostile script tag in title -> strictly escaped
    st, html_resp = post(shared, "/api/report", {"format": "html", "data": job["result"],
                                                 "title": "Report <script>alert(1)</script>"})
    assert st == 200 and html_resp["format"] == "html" and html_resp["filename"].endswith(".html")
    assert html_resp["content"].startswith("<!DOCTYPE html>")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_resp["content"]
    assert "<script" not in html_resp["content"].lower()

    # File paths and malformed requests are refused
    f = tmp_path / "traj.json"
    f.write_text(json.dumps(job["result"]), encoding="utf-8")
    assert post(shared, "/api/report", {"format": "md", "data": str(f)})[0] == 400
    assert post(shared, "/api/report", {"format": "md", "job_id": str(f)})[0] == 400
    assert post(shared, "/api/report", {"format": "pdf", "job_id": job["id"]})[0] == 400
    assert post(shared, "/api/report", {"format": "md"})[0] == 400
    assert post(shared, "/api/report", {"format": "md", "job_id": job["id"], "data": job["result"]})[0] == 400
    assert post(shared, "/api/report", {"format": "md", "job_id": "0123456789abcdef"})[0] == 404
    assert post(shared, "/api/report", b'{"format": "md", "data": {"x": NaN}}')[0] == 400

    # Malformed / wrong-type report JSON payloads return HTTP 400 JSON error (never HTTP 500)
    for bad_data in (
        {"kind": "patch", "patch_mode": "dla", "heads": "not-a-list"},
        {"kind": "patch", "patch_mode": "dla"},
        {"kind": "audit"},
        {"kind": "transplant", "weight_diff": "not-an-object"},
        {"kind": "features", "features_mode": "compare", "bases": [], "pairwise_cosines": {"a": "bad"}},
    ):
        for fmt in ("md", "html"):
            st_bad, err_bad = post(shared, "/api/report", {"format": fmt, "data": bad_data})
            assert st_bad == 400, (fmt, bad_data, st_bad, err_bad)
            assert err_bad["ok"] is False and isinstance(err_bad["error"], str) and err_bad["error"]


def test_the_model_is_loaded_once_and_reused(shared):
    params = {"tiny": True, "ref": "L1 N5 +", "max_tokens": 8}
    finished(shared, "oscilloscope", params)
    second = finished(shared, "oscilloscope", params)
    assert "using the cached model" in [line["message"] for line in second["log"]]


def test_out_of_range_neuron_is_a_job_error_without_traceback(shared):
    job = finished(shared, "oscilloscope", {"tiny": True, "ref": "L99 N0 +"})
    assert job["status"] == "error" and job["result"] is None and job["exit_code"] == 2
    assert job["error"] and "Traceback" not in job["error"] and "\n" not in job["error"]
    assert finished(shared, "oscilloscope", {"tiny": True, "ref": "L1 N5 +"})["status"] == "done"


def test_unexpected_errors_are_redacted(server, monkeypatch, capsys):
    monkeypatch.delenv("ASSAY_DEBUG", raising=False)
    secret = "hf_" + "a1" * 17

    def boom(args):
        raise RuntimeError(f"failed with {secret}\nsecond line")

    monkeypatch.setattr(cli, "_cmd_oscilloscope", boom)
    job = finished(server, "oscilloscope", {"tiny": True, "ref": "L1 N5 +"})
    assert job["status"] == "error" and job["exit_code"] == 1
    assert secret not in json.dumps(job) and "\n" not in job["error"] and "Traceback" not in capsys.readouterr().err


# ---------------------------------------------------------------- queue and cancellation
def _blocking_command(release, running, peak):
    lock = threading.Lock()

    def command(args):
        with lock:
            running.append(1)
            peak.append(len(running))
        try:
            assert release.wait(30)
        finally:
            with lock:
                running.pop()
        args.result_sink({"ok": True})
        return 0

    return command


def test_one_job_at_a_time_queue_limit_and_cancel(server, monkeypatch):
    release, running, peak = threading.Event(), [], []
    monkeypatch.setattr(cli, "_cmd_oscilloscope", _blocking_command(release, running, peak))
    params = {"tiny": True, "ref": "L1 N5 +"}
    try:
        first = run(server, "oscilloscope", params)[1]["job"]["id"]
        end = time.monotonic() + 10
        while not running and time.monotonic() < end:
            time.sleep(0.01)
        waiting = [run(server, "oscilloscope", params)[1]["job"]["id"] for _ in range(JobRunner.MAX_PENDING)]
        status, payload = run(server, "oscilloscope", params)
        assert status == 409 and "waiting" in payload["error"]
        status, payload = post(server, f"/api/jobs/{waiting[0]}/cancel", {})
        assert status == 200 and payload["job"]["status"] == "cancelled"
        assert post(server, f"/api/jobs/{waiting[0]}/cancel", {})[0] == 409
        assert post(server, "/api/jobs/0123456789abcdef/cancel", {})[0] == 404
    finally:
        release.set()
    assert wait(server, first)["status"] == "done"
    assert [wait(server, j)["status"] for j in waiting] == ["cancelled"] + ["done"] * (JobRunner.MAX_PENDING - 1)
    assert max(peak) == 1
    assert len(get(server, "/api/jobs")[1]["jobs"]) == 1 + JobRunner.MAX_PENDING


def test_a_running_job_is_cancelled_at_the_next_layer(server, monkeypatch):
    started = threading.Event()
    handles = []

    def endless(args):
        h = cli._load(args)
        handles.append(h)
        ids = torch.tensor([[1, 2, 3]])
        end = time.monotonic() + 60
        while time.monotonic() < end:
            with torch.no_grad():
                h.model(input_ids=ids)
            started.set()
            time.sleep(0.01)
        raise AssertionError("never cancelled")

    monkeypatch.setattr(cli, "_cmd_oscilloscope", endless)
    job_id = run(server, "oscilloscope", {"tiny": True, "ref": "L1 N5 +"})[1]["job"]["id"]
    assert started.wait(60)
    assert post(server, f"/api/jobs/{job_id}/cancel", {})[0] == 200
    job = wait(server, job_id, timeout=30)
    assert job["status"] == "cancelled" and job["result"] is None and job["forwards"] > 0
    modules = [handles[0].model, *(handles[0].adapter.layer(i) for i in range(handles[0].n_layers))]
    left = [f.__qualname__ for m in modules for f in m._forward_pre_hooks.values()]
    assert not [name for name in left if name.startswith("JobRunner.")], left  # ModelHandle keeps its own
    assert server.runner.cache.key is None  # an interrupted model is not reused


# ---------------------------------------------------------------- the page
class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.script_text = ""
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        self._in_script = tag == "script"

    def handle_endtag(self, tag):
        self._in_script = False

    def handle_data(self, data):
        if self._in_script:
            self.script_text += data


def test_index_html_has_no_inline_code_or_external_resources():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    parser = _Tags()
    parser.feed(page)
    assert not parser.script_text.strip()
    for tag, attrs in parser.tags:
        assert tag != "style", "inline style element"
        assert "style" not in attrs, (tag, attrs)
        assert not [a for a in attrs if a.startswith("on")], (tag, attrs)
        if tag == "script":
            assert attrs["src"].startswith("/static/")
        for name in ("src", "href", "action"):
            value = attrs.get(name) or ""
            assert not re.match(r"(?i)\s*(https?:|//|javascript:)", value), (tag, value)
    ids = [attrs["id"] for _, attrs in parser.tags if "id" in attrs]
    assert len(ids) == len(set(ids))


def test_page_scripts_never_write_markup_or_reach_outside():
    for name in ("app.js", "charts.js"):
        source = (STATIC / name).read_text(encoding="utf-8")
        assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function|"
                             r"\.style\b|[\"']style[\"']|XMLHttpRequest|sendBeacon|WebSocket|importScripts", source)
        assert set(re.findall(r"https?://[^\s\"'`)]+", source)) <= {"http://www.w3.org/2000/svg"}
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert "@import" not in css and "url(" not in css and "http" not in css


def test_every_form_field_is_one_the_api_accepts():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    shared_fields = {"tiny", "model", "dtype"}  # the model row cloned into each form
    for verb, block in re.findall(r'<form [^>]*data-verb="(\w+)".*?>(.*?)</form>', page, re.S):
        names = set(re.findall(r'data-param="(\w+)"', block))
        accepted = set(runner_mod.VERBS[verb][2]) | (
            {"pos_texts", "neg_texts", "use_tiny_sae"} if verb == "features"
            else ({"pos_texts", "neg_texts"} if verb in ("decompose", "scan", "erase") else set())
        )
        assert names <= accepted, (verb, names - accepted)
        assert set(runner_mod.VERBS[verb][3]) <= names, verb
        if 'class="model-row"' in block:
            assert shared_fields <= accepted, verb
    assert set(re.findall(r'<form [^>]*data-verb="(\w+)"', page)) == set(runner_mod.VERBS)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("name", ["app.js", "charts.js"])
def test_javascript_parses(name):
    done = subprocess.run([shutil.which("node"), "--check", str(STATIC / name)], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr


def test_nonzero_exit_code_evicts_cached_model(monkeypatch):
    from assay.core.testing import tiny_model

    def fake_verify(args):
        args.model_provider(args, "single", lambda a: tiny_model("qwen3", n_layers=2, d_model=16, d_mlp=32))
        args.result_sink({"weights_restored": False})
        return 1

    runner = JobRunner()
    try:
        monkeypatch.setattr(cli, "_cmd_verify", fake_verify)
        job = runner.submit("verify", {"tiny": True, "ref": "L0 N0", "mode": "add", "value": 1.0})
        deadline = time.time() + 15.0
        while time.time() < deadline:
            done = runner.job(job["id"])
            if done["status"] in TERMINAL:
                break
            time.sleep(0.02)
        assert done["status"] == "done" and done["exit_code"] == 1
        assert runner.cache.key is None
    finally:
        runner.close()


def test_overflow_float_in_run_body_rejected_and_echo_is_json_safe(server):
    raw = (b'{"verb":"decompose","params":{"tiny":true,"layer":0,'
           b'"roles":{"a":{"pos":["red"],"neg":["blue"],"x":1e999},"b":{"pos":["cat"],"neg":["dog"]}}}}')
    status, data = post(server, "/api/run", raw)
    assert status == 400 and data["ok"] is False
    echoed = runner_mod._echo({"x": float("inf"), "nested": {"y": float("nan")}})
    json.dumps(echoed, allow_nan=False)


def test_compare_rejects_huge_int_tolerances_as_400(server):
    payload = {"target_kl": 0.405, "control_target_kls": [0.1], "n_controls": 1}
    huge = "1" + "0" * 400
    for field in ("rtol", "atol"):
        raw = (
            f'{{"a": {json.dumps(payload)}, "b": {json.dumps(payload)}, "{field}": {huge}}}'
        ).encode()
        status, data = post(server, "/api/compare", raw)
        assert status == 400, (field, status, data)
        assert data["ok"] is False and "overflows" in data["error"].lower()
    # Huge integer inside a compared metric must also return HTTP 400, never silent exact_match=True
    raw_metric = (
        f'{{"a": {json.dumps(payload)}, '
        f'"b": {{"target_kl": {huge}, "control_target_kls": [0.1], "n_controls": 1}}}}'
    ).encode()
    status, data = post(server, "/api/compare", raw_metric)
    assert status == 400 and data["ok"] is False and "overflows" in data["error"].lower()


@pytest.mark.parametrize("verb,field,val", [
    ("transplant", "k_fracs", ",".join(["0.1"] * 257)),
    ("phase_curve", "scales", ",".join(["0.5"] * 257)),
    ("phase_landscape", "doses_a", ",".join(["0.5"] * 257)),
    ("phase_landscape", "doses_b", ",".join(["0.5"] * 257)),
])
def test_string_number_lists_enforced_to_256_entries(verb, field, val):
    base: dict[str, object] = {"tiny": True, field: val}
    if verb == "phase_curve":
        base["recipe"] = "L0 N0 +1.0"
    elif verb == "phase_landscape":
        base.update({"neuron_a": "L0 N0 +1.0", "neuron_b": "L1 N0 +1.0"})
    with pytest.raises(cli.CLIError, match="256"):
        build_namespace(verb, base)


@pytest.mark.parametrize("alias", ["/static/APP.JS", "/static/app.js.", "/static/app.js%20", "/static/INDEX~1.HTM"])
def test_static_allowlist_rejects_windows_aliases_and_sets_frame_ancestors(server, alias):
    status, headers, _ = request(server, "GET", alias)
    assert status == 404
    assert "frame-ancestors 'none'" in headers.get("content-security-policy", "")


def test_v05_end_to_end_pipeline_reports_compare_and_csp(shared):
    """Run every new v0.5 verb end-to-end, export MD/HTML reports, compare runs, and check CSP headers."""
    from assay.core.prereg import PreregSpec

    payloads: dict[str, dict] = {}
    for label, verb, params in [
        ("scan_weight", "scan", {"tiny": True, "mode": "weight", "layers": [0], "k": 4, "emit_recipe": True}),
        ("scan_contrastive", "scan", {"tiny": True, "mode": "contrastive", "layers": [0], "preset": "factual_vs_math",
                                      "k": 4, "n_perm": 3}),
        ("scan_outliers", "scan", {"tiny": True, "mode": "outliers", "layers": [0], "k": 3,
                                   "texts": ["The river rose over its banks today."]}),
        ("erasure", "erase", {"tiny": True, "layer": 1, "preset": "factual_vs_math", "n_controls": 2,
                              "compile_check": True}),
        ("trajectory_clean", "trajectory", {"tiny": True, "texts": ["The river rose over its banks today."]}),
        ("trajectory_steered", "trajectory", {"tiny": True, "recipe": "L2 N5 +1.0",
                                              "texts": ["The river rose over its banks today."]}),
        ("trajectory_grid", "trajectory", {"tiny": True, "token_grid": True, "max_tokens": 8,
                                           "texts": ["The river rose over its banks today."]}),
        ("transplant_ext", "transplant", {"tiny": True, "n_controls": 2, "run_neurons": False, "run_quartiles": False,
                                          "run_recruitment": False, "layer_profile": True, "procrustes": True,
                                          "synergy": True}),
        ("info_model", "info", {"tiny": True, "family": "qwen3"}),
        ("info_families", "info", {"list_families": True}),
    ]:
        job = finished(shared, verb, params)
        assert job["status"] == "done" and job["exit_code"] == 0, (label, job["error"])
        json.dumps(job["result"], allow_nan=False)
        payloads[label] = job["result"]

        # Both Markdown and standalone HTML report exports succeed under strict CSP
        for fmt in ("md", "html"):
            req_bytes = json.dumps({"format": fmt, "job_id": job["id"]}).encode()
            st, hdrs, raw = request(shared, "POST", "/api/report", req_bytes, token=shared.token)
            assert st == 200, (label, fmt, raw)
            _assert_security_headers(hdrs)
            assert hdrs["cache-control"] == "no-store"
            body = strict(raw)
            assert body["ok"] is True and body["content"].strip()
            if fmt == "html":
                assert body["content"].startswith("<!DOCTYPE html>") and "<script" not in body["content"].lower()

    # Side-by-side self-comparison over HTTP returns exact_match == True and strict JSON
    st, cmp_resp = post(shared, "/api/compare", {"a": payloads["erasure"], "b": payloads["erasure"]})
    assert st == 200 and cmp_resp["comparison"]["exact_match"] is True
    payloads["compare"] = cmp_resp["comparison"]

    # Prereg spec payload
    spec = PreregSpec(verb="audit", model="tiny-qwen3", recipe="L1 N5 +1", prompts=("Who are you?",), n_controls=3)
    payloads["prereg"] = spec.to_dict()

    # Verify charts.js detectKind recognizes every real v0.5 payload
    node = shutil.which("node")
    if node is not None:
        expected = {
            "scan_weight": "scan",
            "scan_contrastive": "scan",
            "scan_outliers": "scan",
            "erasure": "erasure",
            "trajectory_clean": "trajectory",
            "trajectory_steered": "trajectory",
            "trajectory_grid": "trajectory",
            "transplant_ext": "transplant",
            "info_model": "info",
            "info_families": "info",
            "compare": "compare",
            "prereg": "prereg",
        }
        script = (
            "const fs = require('fs');\n"
            "global.window = {};\n"
            "global.document = { documentElement: { clientWidth: 1000 } };\n"
            f"eval(fs.readFileSync({json.dumps(str(STATIC / 'charts.js'))}, 'utf8'));\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = {};\n"
            "for (const [k, v] of Object.entries(payloads)) out[k] = window.AssayViews.detectKind(v);\n"
            "process.stdout.write(JSON.stringify(out));\n"
        )
        done = subprocess.run([node, "-e", script], input=json.dumps(payloads), capture_output=True, text=True,
                              timeout=60)
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == expected


def test_ui_demo_presets_and_compare_ids_are_wired():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    app_js = (STATIC / "app.js").read_text(encoding="utf-8")
    for elem_id in ("compare-panel", "compare-a", "compare-b", "compare-go", "compare-hint", "compare-output"):
        assert f'id="{elem_id}"' in page
    presets_in_html = set(re.findall(r'data-preset-fill="(\w+)"', page))
    assert {"patch_circuit_demo", "features_lrh_demo", "geometry_align_demo"} <= presets_in_html
    for key in presets_in_html:
        assert f"{key}:" in app_js, key


def test_v06_verbs_security_modes_reports_compare_and_charts_js(shared):
    """Test patch, features, and geometry over HTTP: security rejections, all modes, report/compare, and charts.js."""
    # File paths and invalid cross-parameter combinations must be refused with HTTP 400
    for verb, bad_params, match in [
        ("patch", {"tiny": True, "prompts_json": "C:/secrets/prompts.json"}, "unknown parameter"),
        ("patch", {"tiny": True, "mode": "dla", "compile_check": True}, "compile_check"),
        ("patch", {"tiny": True, "mode": "circuit", "train_frac": 1.2}, "train_frac"),
        ("patch", {"tiny": True, "family": "not_a_real_family"}, "unknown family"),
        ("features", {"tiny": True, "mode": "sae", "sae": "C:/secrets/sae.safetensors"}, "unknown parameter"),
        ("features", {"tiny": True, "mode": "lrh", "pos_file": "C:/secrets/p.txt"}, "unknown parameter"),
        ("features", {"tiny": True, "mode": "lrh", "neg_file": "C:/secrets/n.txt"}, "unknown parameter"),
        ("features", {"model": "Qwen/Qwen3-0.6B", "mode": "sae"}, "disk paths"),
        ("features", {"tiny": True, "mode": "sae", "use_tiny_sae": False}, "disk paths"),
        ("features", {"tiny": True, "mode": "sae", "preset": "factual_vs_math"}, "only valid in lrh or compare"),
        ("features", {"tiny": True, "mode": "lrh", "preset": "injection"}, "mode lrh supports presets"),
        ("features", {"tiny": True, "mode": "lrh", "preset": "factual_vs_math",
                      "pos_texts": ["a", "b"], "neg_texts": ["c", "d"]}, "not both"),
        ("geometry", {"tiny": True, "mode": "align", "target_model": "Qwen/Qwen3-0.6B"}, "synthetic target"),
        ("geometry", {"model": "Qwen/Qwen3-0.6B-Base", "mode": "align"}, "requires target_model"),
        ("geometry", {"tiny": True, "mode": "spectrum", "target_model": "Qwen/Qwen3-0.6B"}, "only valid with mode align"),
        ("geometry", {"tiny": True, "mode": "tuned_lens", "ridge_alpha": -1.0}, "ridge_alpha"),
    ]:
        st, err = run(shared, verb, bad_params)
        assert st == 400 and re.search(match, err["error"]), (verb, bad_params, st, err)

    txts = ["The river rose over its banks today.", "A small creek feeds the lake below."]
    cases = [
        ("patch_dla", "patch", {"tiny": True, "mode": "dla", "preset": "ioi", "k_heads": 3}),
        ("patch_denoise", "patch", {"tiny": True, "mode": "denoise", "preset": "ioi",
                                    "granularity": "head", "k_heads": 2, "n_controls": 2}),
        ("patch_noise", "patch", {"tiny": True, "mode": "noise", "preset": "factual",
                                  "granularity": "mlp", "k_heads": 2, "n_controls": 2}),
        ("patch_atp", "patch", {"tiny": True, "mode": "atp", "preset": "ioi", "verify_top_k": 2, "n_controls": 2}),
        ("patch_circuit", "patch", {"tiny": True, "mode": "circuit", "preset": "ioi",
                                    "k_heads": 2, "n_controls": 2, "compile_check": True}),
        ("patch_mediators", "patch", {"tiny": True, "mode": "mediators", "preset": "ioi",
                                      "k_heads": 2, "n_controls": 2}),
        ("features_lrh", "features", {"tiny": True, "mode": "lrh", "layer": 1, "preset": "factual_vs_math",
                                      "n_controls": 2, "n_perm": 3}),
        ("features_lrh_inline", "features", {"tiny": True, "mode": "lrh", "layer": 1, "n_controls": 2, "n_perm": 3,
                                             "pos_texts": ["alpha one", "alpha two", "alpha three", "alpha four"],
                                             "neg_texts": ["beta one", "beta two", "beta three", "beta four"]}),
        ("features_sae", "features", {"tiny": True, "mode": "sae", "layer": 1, "feature_idx": 0,
                                      "n_controls": 2, "n_mixtures": 2, "texts": txts}),
        ("features_compare", "features", {"tiny": True, "mode": "compare", "layer": 1, "preset": "factual_vs_math",
                                          "n_controls": 2, "n_ica": 3}),
        ("geometry_spectrum", "geometry", {"tiny": True, "mode": "spectrum", "texts": txts}),
        ("geometry_align", "geometry", {"tiny": True, "mode": "align", "n_perm": 2, "texts": txts}),
        ("geometry_tuned_lens", "geometry", {"tiny": True, "mode": "tuned_lens", "ridge_alpha": 1.0, "n_perm": 2}),
    ]
    payloads: dict[str, dict] = {}
    for label, verb, params in cases:
        job = finished(shared, verb, params)
        assert job["status"] == "done" and job["exit_code"] == 0, (label, job["error"])
        json.dumps(job["result"], allow_nan=False)
        payloads[label] = job["result"]
        if label == "patch_circuit":
            assert job["result"]["compile_check"]["equal"] is True
            assert job["result"]["compile_check"]["restored"] is True
        if label == "features_lrh_inline":
            assert job["result"]["preset"] == "custom"
        if label == "features_compare":
            assert len(job["result"]["bases"]) == 4

        # Report (MD + HTML) with strict CSP headers
        for fmt in ("md", "html"):
            req_bytes = json.dumps({"format": fmt, "job_id": job["id"]}).encode()
            st, hdrs, raw = request(shared, "POST", "/api/report", req_bytes, token=shared.token)
            assert st == 200, (label, fmt, raw)
            _assert_security_headers(hdrs)
            body = strict(raw)
            assert body["ok"] is True and body["content"].strip()
            if fmt == "html":
                assert body["content"].startswith("<!DOCTYPE html>") and "<script" not in body["content"].lower()

        # Self-compare over HTTP
        st, cmp_resp = post(shared, "/api/compare", {"a": job["id"], "b": job["id"]})
        assert st == 200 and cmp_resp["comparison"]["exact_match"] is True, (label, cmp_resp)

    # Verify charts.js detectKind AND DOM/SVG renderResult succeed with zero errors on every v0.6 payload
    node = shutil.which("node")
    if node is not None:
        expected_kinds = {
            "patch_dla": "patch",
            "patch_denoise": "patch",
            "patch_noise": "patch",
            "patch_atp": "patch",
            "patch_circuit": "patch",
            "patch_mediators": "patch",
            "features_lrh": "features",
            "features_lrh_inline": "features",
            "features_sae": "features",
            "features_compare": "features",
            "geometry_spectrum": "geometry",
            "geometry_align": "geometry",
            "geometry_tuned_lens": "geometry",
        }
        script = (
            "const fs = require('fs');\n"
            "class FakeNode {\n"
            "  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; this.textContent = ''; }\n"
            "  setAttribute(k, v) { this.attrs[k] = String(v); }\n"
            "  appendChild(c) { this.children.push(c); return c; }\n"
            "  replaceChildren(...cs) { this.children = cs; }\n"
            "  addEventListener() {}\n"
            "  hasSvg() {\n"
            "    if (this.tag === 'svg' && this.attrs.role === 'img') return true;\n"
            "    return this.children.some((c) => c instanceof FakeNode && c.hasSvg());\n"
            "  }\n"
            "  hasNotice() {\n"
            "    if (this.attrs.class === 'notice') return true;\n"
            "    return this.children.some((c) => c instanceof FakeNode && c.hasNotice());\n"
            "  }\n"
            "}\n"
            "global.Node = FakeNode;\n"
            "global.window = {};\n"
            "global.document = {\n"
            "  documentElement: { clientWidth: 1000 },\n"
            "  createElement: (t) => new FakeNode(t),\n"
            "  createElementNS: (_ns, t) => new FakeNode(t),\n"
            "  createTextNode: (t) => new FakeNode('#text'),\n"
            "};\n"
            f"eval(fs.readFileSync({json.dumps(str(STATIC / 'charts.js'))}, 'utf8'));\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const kinds = {}, rendered = {};\n"
            "for (const [k, v] of Object.entries(payloads)) {\n"
            "  kinds[k] = window.AssayViews.detectKind(v);\n"
            "  const root = window.AssayViews.renderResult(v);\n"
            "  rendered[k] = { ok: !root.hasNotice(), svg: root.hasSvg() };\n"
            "}\n"
            "process.stdout.write(JSON.stringify({ kinds, rendered }));\n"
        )
        done = subprocess.run([node, "-e", script], input=json.dumps(payloads), capture_output=True, text=True,
                              timeout=60)
        assert done.returncode == 0, done.stderr
        parsed = json.loads(done.stdout)
        assert parsed["kinds"] == expected_kinds
        for k, info in parsed["rendered"].items():
            assert info["ok"] is True and info["svg"] is True, (k, info)


def test_load_preload_and_raw_json_workbench_ingestion_preserve_large_ints_and_reject_duplicate_keys(
    server, tmp_path: Path
):
    # 1. load_preload rejects duplicate keys fail-closed (both directly and via CLI --preload)
    dup_file = tmp_path / "dup_preload.json"
    dup_file.write_text('{"passed": false, "passed": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_preload(dup_file)
    assert cli.main(["serve", "--port", "0", "--no-browser", "--preload", str(dup_file)]) == 2

    dup_nested_file = tmp_path / "dup_nested_preload.json"
    dup_nested_file.write_text('{"settings": {"a": 1, "a": 2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_preload(dup_nested_file)

    # 2. /api/inspect-json with {"raw_json": ...} rejects duplicate keys with HTTP 400 and preserves 9007199254740993
    st_dup_ins, resp_dup_ins = post(server, "/api/inspect-json", {"raw_json": '{"passed":false,"passed":true}'})
    assert st_dup_ins == 400 and resp_dup_ins["ok"] is False

    raw_big_b = (
        '{"kind":"erasure","model":"tiny-qwen3-s0","layer":1,"target_kl":0.4,'
        '"control_target_kls":[0.1,0.2],"n_controls":2,"big_id":9007199254740993}'
    )
    raw_big_a = (
        '{"kind":"erasure","model":"tiny-qwen3-s0","layer":1,"target_kl":0.4,'
        '"control_target_kls":[0.1,0.2],"n_controls":2,"big_id":9007199254740992}'
    )
    st_ins, _, raw_ins_bytes = request(
        server,
        "POST",
        "/api/inspect-json",
        json.dumps({"raw_json": raw_big_b}).encode("utf-8"),
        token=server.token,
    )
    assert st_ins == 200
    assert b"9007199254740993" in raw_ins_bytes
    assert strict(raw_ins_bytes)["data"]["big_id"] == 9007199254740993

    # 3. /api/report with raw_json rejects duplicate keys with HTTP 400 and preserves exact 9007199254740993 in report
    st_dup_rep, resp_dup_rep = post(
        server, "/api/report", {"format": "md", "raw_json": '{"passed":false,"passed":true}'}
    )
    assert st_dup_rep == 400 and resp_dup_rep["ok"] is False

    raw_unknown_big = '{"exact_nonce": 9007199254740993}'
    st_rep, resp_rep = post(server, "/api/report", {"format": "md", "raw_json": raw_unknown_big})
    assert st_rep == 200 and resp_rep["ok"] is True
    assert "9007199254740993" in resp_rep["content"]

    # 4. /api/compare with raw_a / raw_b rejects duplicate keys with HTTP 400 and distinguishes 2**53 vs 2**53 + 1
    st_dup_cmp, resp_dup_cmp = post(
        server,
        "/api/compare",
        {"raw_a": '{"passed":false,"passed":true}', "raw_b": raw_big_b},
    )
    assert st_dup_cmp == 400 and resp_dup_cmp["ok"] is False

    st_cmp, _, raw_cmp_bytes = request(
        server,
        "POST",
        "/api/compare",
        json.dumps({"raw_a": raw_big_a, "raw_b": raw_big_b}).encode("utf-8"),
        token=server.token,
    )
    assert st_cmp == 200
    assert b"9007199254740993" in raw_cmp_bytes
    cmp_obj = strict(raw_cmp_bytes)["comparison"]
    assert cmp_obj["exact_match"] is False and cmp_obj["numeric_match"] is False
    md_big = next(m for m in cmp_obj["metric_diffs"] if m["name"] == "big_id")
    assert md_big["a"] == 9007199254740992 and md_big["b"] == 9007199254740993 and md_big["delta"] == 1.0

    # Verify app.js routes saved-file ingestion, report export, and compare through raw_json / raw_a / raw_b
    app_src = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "JSON.parse(raw)" not in app_src
    assert "raw_json" in app_src and "raw_a" in app_src and "raw_b" in app_src


def test_v07_hybrid_loop_and_moe_workbench_end_to_end(shared):
    """Test hybrid, loop, and moe over HTTP: validation, execution, report/compare, and charts.js SVG rendering."""
    # Invalid cross-mode params rejected with HTTP 400 before running
    for verb, bad_params, msg in (
        ("hybrid", {"tiny": True, "mode": "state-transfer", "lanes": "0"}, "only valid with mode lanes"),
        ("hybrid", {"tiny": True, "mode": "lanes", "placebo_scales": "1.0"}, "only valid with mode state-transfer"),
        ("loop", {"tiny": True, "mode": "persistence", "doses": "0.5,1.0"}, "only valid with mode geometry"),
        ("loop", {"tiny": True, "mode": "geometry", "doses": "-0.5,1.0"}, "must be > 0"),
        ("moe", {"tiny": True, "mode": "routing", "experts": "0"}, "only valid with mode knockout"),
        ("moe", {"tiny": True, "mode": "routing", "compile_check": True}, "only valid with mode knockout"),
    ):
        st, body = run(shared, verb, bad_params)
        assert st == 400 and msg in body["error"], (verb, bad_params, st, body)

    payloads: dict[str, dict] = {}
    for tag, verb, params in (
        ("hybrid_transfer", "hybrid", {"tiny": True, "mode": "state-transfer", "n_controls": 2, "seed": 0}),
        ("hybrid_lanes", "hybrid", {"tiny": True, "mode": "lanes", "lanes": "0", "n_controls": 2, "seed": 0}),
        ("loop_persistence", "loop", {"tiny": True, "mode": "persistence", "pass_idx": 1, "layer": 0, "n_controls": 2}),
        ("loop_geometry", "loop", {"tiny": True, "mode": "geometry", "doses": "0.5,1.0", "n_controls": 2}),
        ("moe_routing", "moe", {"tiny": True, "mode": "routing"}),
        ("moe_knockout", "moe", {"tiny": True, "mode": "knockout", "layers": [0], "experts": "0,1",
                                 "n_controls": 3, "compile_check": True}),
    ):
        job = finished(shared, verb, params)
        assert job["status"] == "done" and job["exit_code"] == 0, (tag, job.get("error"))
        assert job["forwards"] > 0, tag
        payloads[tag] = job["result"]

        # Report (Markdown & HTML) + Compare self-match over HTTP
        for fmt in ("md", "html"):
            st_r, rep = post(shared, "/api/report", {"format": fmt, "job_id": job["id"]})
            assert st_r == 200 and rep["ok"] is True and rep["content"], (tag, fmt, rep)
        st_c, cmp_resp = post(shared, "/api/compare", {"a": job["id"], "b": job["id"]})
        assert st_c == 200 and cmp_resp["comparison"]["exact_match"] is True, tag

    if shutil.which("node"):
        node_code = (
            "const fs = require('fs');\n"
            "class FakeNode {\n"
            "  constructor(tag) { this.tagName = tag; this.attrs = {}; this.children = []; this.textContent = ''; }\n"
            "  setAttribute(k, v) { this.attrs[k] = String(v); }\n"
            "  appendChild(c) { this.children.push(c); return c; }\n"
            "  replaceChildren(...cs) { this.children = cs; }\n"
            "  addEventListener() {}\n"
            "}\n"
            "global.Node = FakeNode;\n"
            "global.window = {};\n"
            "global.document = {\n"
            "  documentElement: { clientWidth: 1024 },\n"
            "  createElement: (t) => new FakeNode(t),\n"
            "  createElementNS: (_ns, t) => new FakeNode(t),\n"
            "  createTextNode: (s) => new FakeNode('#text'),\n"
            "};\n"
            f"eval(fs.readFileSync({json.dumps(str(STATIC / 'charts.js'))}, 'utf8'));\n"
            f"const payloads = {json.dumps(payloads)};\n"
            "const out = {};\n"
            "for (const [k, v] of Object.entries(payloads)) {\n"
            "  const kind = window.AssayViews.detectKind(v);\n"
            "  const node = window.AssayViews.renderResult(v);\n"
            "  const flat = [];\n"
            "  const walk = (n) => { flat.push(n.tagName); for (const c of n.children || []) walk(c); };\n"
            "  walk(node);\n"
            "  out[k] = { kind, hasSvg: flat.includes('svg'), hasError: flat.some((t, i) => false) };\n"
            "}\n"
            "console.log(JSON.stringify(out));\n"
        )
        done = subprocess.run([shutil.which("node"), "-e", node_code], capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        parsed = json.loads(done.stdout)
        assert parsed["hybrid_transfer"]["kind"] == "hybrid" and parsed["hybrid_transfer"]["hasSvg"]
        assert parsed["hybrid_lanes"]["kind"] == "hybrid" and parsed["hybrid_lanes"]["hasSvg"]
        assert parsed["loop_persistence"]["kind"] == "loop" and parsed["loop_persistence"]["hasSvg"]
        assert parsed["loop_geometry"]["kind"] == "loop" and parsed["loop_geometry"]["hasSvg"]
        assert parsed["moe_routing"]["kind"] == "moe" and parsed["moe_routing"]["hasSvg"]
        assert parsed["moe_knockout"]["kind"] == "moe" and parsed["moe_knockout"]["hasSvg"]


def test_tiny_workbench_cache_key_respects_seed_for_moe_hybrid_and_loop(shared, capsys):
    """B4: Tiny workbench fixtures whose weights depend on seed reload on seed changes and match CLI output."""
    # 1. MoE routing seed=0 vs seed=1
    m0 = finished(shared, "moe", {"tiny": True, "mode": "routing", "seed": 0})
    m1 = finished(shared, "moe", {"tiny": True, "mode": "routing", "seed": 1})
    assert m0["status"] == "done" and m1["status"] == "done"
    assert m0["result"]["model"] == "tiny-moe-s0" and m1["result"]["model"] == "tiny-moe-s1"
    assert m0["result"]["mean_normalized_entropy"] != m1["result"]["mean_normalized_entropy"]
    assert cli.main(["moe", "--mode", "routing", "--tiny", "--seed", "1", "--json"]) == 0
    assert strict(capsys.readouterr().out) == m1["result"]

    # 2. Hybrid state-transfer seed=0 vs seed=1
    h0 = finished(shared, "hybrid", {"tiny": True, "mode": "state-transfer", "n_controls": 2, "seed": 0})
    h1 = finished(shared, "hybrid", {"tiny": True, "mode": "state-transfer", "n_controls": 2, "seed": 1})
    assert h0["status"] == "done" and h1["status"] == "done"
    assert h0["result"]["model"] == "tiny-hybrid-s0" and h1["result"]["model"] == "tiny-hybrid-s1"
    assert h0["result"]["donor_logit_gap_recovery"] != h1["result"]["donor_logit_gap_recovery"]
    assert cli.main(["hybrid", "--mode", "state-transfer", "--tiny", "--n-controls", "2", "--seed", "1", "--json"]) == 0
    assert strict(capsys.readouterr().out) == h1["result"]

    # 3. Looped persistence seed=0 vs seed=1
    l0 = finished(shared, "loop", {"tiny": True, "mode": "persistence", "pass_idx": 1, "layer": 0, "n_controls": 2, "seed": 0})
    l1 = finished(shared, "loop", {"tiny": True, "mode": "persistence", "pass_idx": 1, "layer": 0, "n_controls": 2, "seed": 1})
    assert l0["status"] == "done" and l1["status"] == "done"
    assert l0["result"]["model"] == "tiny-ouro-s0" and l1["result"]["model"] == "tiny-ouro-s1"
    assert l0["result"]["final_kl"] != l1["result"]["final_kl"]
    assert cli.main([
        "loop", "--mode", "persistence", "--tiny", "--pass-idx", "1", "--layer", "0", "--n-controls", "2", "--seed", "1", "--json"
    ]) == 0
    assert strict(capsys.readouterr().out) == l1["result"]
