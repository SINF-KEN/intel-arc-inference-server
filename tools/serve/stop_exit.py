#!/usr/bin/env python3
"""A served stop: b70-serve answers one request, takes SIGTERM (or SIGINT) and exits 0 (stdlib only).

    python3 tools/serve/stop_exit.py <b70-serve> <snapshot or repo id> [--signal TERM|INT] [--wait 900]
        [-- b70-serve flags...]

Starts b70-serve on a free port, waits for GET /v1/models, sends one short chat request (32 ids), then the signal,
and waits for the exit. Exit 0 when the server exits with code 0 and no signal, 1 when it exits otherwise (a crash at
shutdown: the tower's device memory freed after its card context, a thread left joinable), 77 without the model (an
unset or missing snapshot that is not a repo id in the Hugging Face cache), 2 when the server did not come up or
answer. The server's log goes to stderr when it fails.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def have_model(model):
    if not model:
        return False
    if os.path.isdir(model):
        return True
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    return "/" in model and os.path.isdir(os.path.join(hub, "models--" + model.replace("/", "--")))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("serve")
    p.add_argument("model")
    p.add_argument("--signal", choices=("TERM", "INT"), default="TERM")
    p.add_argument("--wait", type=int, default=900)
    p.add_argument("flags", nargs="*")
    a = p.parse_args()
    if not have_model(a.model):
        print(f"stop_exit: SKIP: no model at '{a.model}'")
        return 77
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [a.serve, a.model, "--port", str(port)] + a.flags
    print("stop_exit: " + " ".join(cmd), flush=True)
    with tempfile.TemporaryFile("w+") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)

        def fail(code, why):
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.seek(0)
            sys.stderr.write(log.read())
            print("stop_exit: FAIL: " + why)
            return code

        for _ in range(a.wait):
            if proc.poll() is not None:
                return fail(2, f"b70-serve exited ({proc.returncode}) before it listened")
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=5):
                    break
            except (urllib.error.URLError, OSError):
                time.sleep(1)
        else:
            return fail(2, f"b70-serve did not answer GET /v1/models within {a.wait} s")
        body = {"messages": [{"role": "user", "content": "Write a haiku about rain."}], "max_tokens": 32}
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                answer = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError) as e:
            return fail(2, f"the request failed: {e}")
        print(f"stop_exit: answered {answer['usage']['completion_tokens']} ids", flush=True)
        t0 = time.monotonic()
        proc.send_signal(getattr(signal, "SIG" + a.signal))
        try:
            code = proc.wait(120)
        except subprocess.TimeoutExpired:
            return fail(1, f"b70-serve still running 120 s after SIG{a.signal}")
        s = time.monotonic() - t0
        if code != 0:
            why = f"signal {signal.Signals(-code).name}" if code < 0 else f"exit code {code}"
            return fail(1, f"b70-serve ended with {why} {s:.1f} s after SIG{a.signal}")
        print(f"stop_exit: exit 0 {s:.1f} s after SIG{a.signal}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
