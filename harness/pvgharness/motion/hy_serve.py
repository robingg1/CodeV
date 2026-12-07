"""HY-Motion resident service: ONE model load, then jobs over a unix socket, strictly serial.

    <hy python> -u hy_serve.py <socket path>

Runs inside the HY venv (like hy_child.py, it imports nothing from pvgharness). The first job also
bootstraps the runtime (its repo / model / device / threads / torch_site decide how it loads); every
later job only carries ``items`` (and optionally ``cfg``) plus ``out_dir``.

Protocol (line-delimited JSON over a unix stream socket):
    client -> {"repo": .., "model": .., "device": "cuda"|"cpu", "threads": N, "torch_site": ..,
               "cfg": 5.0, "items": [{"text", "duration", "seeds", "name"}], "out_dir": "/abs/dir"}
    server -> {"ok": true, "result": {..}}  |  {"ok": false, "error": ".."}

Serial by construction: a single accept loop, one job at a time - which is exactly what one GPU wants.
Several concurrent productions therefore queue instead of each loading the model (and its VRAM) again.

Kept deliberately dumb: no threads, no authn (the socket lives under the run/cache dir), no partial
results. The harness falls back to the one-shot child process whenever this is unavailable.
"""
import json
import os
import socket
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:                 # hy_child.py scrubs this dir at import time (its
    sys.path.insert(0, _SCRIPT_DIR)             # select.py must not shadow stdlib select)
from hy_child import load_runtime, prepare, run_items  # noqa: E402  (same directory, HY venv)

MAX_JOB_BYTES = 8_000_000
NL = b"\n"


def _recv(conn):
    buf = b""
    while not buf.endswith(NL):
        chunk = conn.recv(65536)
        if not chunk:
            break
        buf += chunk
        if len(buf) > MAX_JOB_BYTES:
            raise ValueError("job too large")
    return json.loads(buf.decode())


def main():
    path = os.path.abspath(sys.argv[1])
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.exists(path):                    # a live server owns it: let the caller use that one
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(2.0)
            probe.connect(path)             # someone is listening: one server is enough
            probe.close()
            print("HY_SERVE already bound, exiting", flush=True)
            return 0
        except OSError:
            probe.close()
            # Stale socket file: a previous server was killed instead of exiting, so nothing is
            # listening. Exiting here too would leave the client waiting out its whole 900 s
            # connect-deadline and then fall back to one model load per job.
            print("HY_SERVE stale socket, rebinding", path, flush=True)
            try:
                os.unlink(path)
            except OSError:
                pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(64)
    rt, boot = None, None
    print("HY_SERVE listening", path, flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            try:
                job = _recv(conn)
                if rt is None:
                    prepare(job)
                    rt, load_s = load_runtime(job)
                    boot = {"load_s": load_s}
                    print("HY_SERVE model loaded", load_s, "s", flush=True)
                result = run_items(rt, job, os.path.abspath(job["out_dir"]), dict(boot or {}))
                conn.sendall(json.dumps({"ok": True, "result": result}).encode() + NL)
            except BaseException as exc:        # noqa: BLE001 - one broken job must not kill the model
                print("HY_SERVE job failed:", type(exc).__name__, exc, flush=True)
                try:
                    conn.sendall(json.dumps({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}).encode() + NL)
                except OSError:
                    pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
    except KeyboardInterrupt:
        return 0
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
        print("HY_SERVE stopped", flush=True)


if __name__ == "__main__":
    sys.exit(main())
