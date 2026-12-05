#!/usr/bin/env python3
"""Fake aigw for angela's gateway integration tests (tests/gateway.rs).

Speaks the slice of aigw's surface that angela's client uses:
  GET  /v1/models                     catalog (local:fake1 is the default)
  GET  /state                         presets (fake1/fake2 share port 1240,
                                      fake3 on 1241) + queue.keep_warm_secs
  POST /admin/presets/{alias}/start   200 running | 202 pending_swap | 400
  POST /admin/presets/{alias}/stop    200
  POST /admin/turns                   start|end tracking (gate input)
  POST /v1/chat/completions           echoes the wire model + x-aigw-* headers

Swap semantics mirror aigw: starting a preset whose port is held by a
running preset is pending_swap (202) while the blocker still has an active
turn or in-flight work; once the gate opens the blocker is stopped and the
target started. Pending ops are re-evaluated on every /state and
/admin/turns call (which is how a polling client observes the swap).

Usage: fake_aigw.py --port 0 --record events.jsonl
Prints "PORT=<n>" once listening; appends JSONL records to --record.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=0)
ap.add_argument("--record", required=True)
ARGS = ap.parse_args()

PRESETS = {
    "fake1": {"port": 1240, "phase": "stopped"},
    "fake2": {"port": 1240, "phase": "stopped"},
    "fake3": {"port": 1241, "phase": "stopped"},
}
LOCK = threading.Lock()
REC_LOCK = threading.Lock()
TURNS = {}    # turn -> {"session": str, "models": [str]}
INFLIGHT = {} # ref -> count
PENDING = []  # [{"target": alias, "blocker": alias}]
REC = open(ARGS.record, "a")


def rec(kind, **fields):
    """Append one JSONL event (uses its own lock — callers may hold LOCK)."""
    with REC_LOCK:
        REC.write(json.dumps({"kind": kind, "ts": time.time(), **fields}) + "\n")
        REC.flush()


def gate_open(ref):
    """True when nothing active protects `ref` (aigw gate layers 2-3)."""
    if INFLIGHT.get(ref, 0) > 0:
        return False
    return not any(ref in t["models"] for t in TURNS.values())


def drain_pending():
    """Execute pending swaps whose blocker gate has opened. Caller holds LOCK."""
    done = []
    for i, op in enumerate(PENDING):
        if gate_open("local:" + op["blocker"]):
            PRESETS[op["blocker"]]["phase"] = "stopped"
            PRESETS[op["target"]]["phase"] = "running"
            rec("swap", target=op["target"], blocker=op["blocker"])
            done.append(i)
    for i in reversed(done):
        PENDING.pop(i)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        out = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": "default", "object": "model", "created": 0,
                 "owned_by": "aigw", "root": "local:fake1"},
                {"id": "local:fake1", "object": "model", "created": 0,
                 "owned_by": "aigw", "kind": "local", "enabled": True,
                 "default": True},
                {"id": "local:fake2", "object": "model", "created": 0,
                 "owned_by": "aigw", "kind": "local", "enabled": True},
                {"id": "local:fake3", "object": "model", "created": 0,
                 "owned_by": "aigw", "kind": "local", "enabled": True},
            ]})
        elif path == "/state":
            with LOCK:
                drain_pending()
                presets = [
                    {"alias": a, "phase": p["phase"], "port": p["port"],
                     "enabled": True, "concurrency": 1, "context_window": 4096,
                     "in_flight": 0, "server_process": "fake", "uptime_secs": 1,
                     "last_error": None, "restarts": 0, "log": "/dev/null"}
                    for a, p in sorted(PRESETS.items())
                ]
                turns = [
                    {"session": t["session"], "turn": k, "models": t["models"],
                     "started_secs_ago": 1, "updated_secs_ago": 0}
                    for k, t in TURNS.items()
                ]
            self._json(200, {
                "presets": presets, "turns": turns, "models": {},
                "queue": {"keep_warm_secs": 1, "quiet_timeout_secs": 60,
                          "max_wait_secs": 900, "untagged_priority": "low"},
                "gates": [], "pending": [],
            })
        else:
            self._json(404, {"error": {"message": "not found", "type": "nf"}})

    def do_POST(self):
        path = self.path.split("?")[0]
        body = self._body()

        if path.startswith("/admin/presets/") and path.endswith("/start"):
            alias = path[len("/admin/presets/"):-len("/start")]
            with LOCK:
                drain_pending()
                if alias not in PRESETS:
                    self._json(400, {"error": {
                        "message": "unknown preset `%s`" % alias,
                        "type": "unknown_preset"}})
                    return
                blocker = next(
                    (a for a, p in PRESETS.items()
                     if a != alias
                     and p["port"] == PRESETS[alias]["port"]
                     and p["phase"] in ("running", "starting")),
                    None,
                )
                if blocker and not gate_open("local:" + blocker):
                    PENDING.append({"target": alias, "blocker": blocker})
                    rec("pending_swap", target=alias, blocker=blocker)
                    self._json(202, {"status": "pending_swap", "id": len(PENDING),
                                     "blocker": blocker, "preset": alias})
                    return
                if blocker:
                    PRESETS[blocker]["phase"] = "stopped"
                    PRESETS[alias]["phase"] = "running"
                    rec("swap", target=alias, blocker=blocker)
                    self._json(200, {"status": "running", "preset": alias})
                    return
                PRESETS[alias]["phase"] = "running"
                rec("start", alias=alias)
                self._json(200, {"status": "running", "preset": alias})
            return

        if path.startswith("/admin/presets/") and path.endswith("/stop"):
            alias = path[len("/admin/presets/"):-len("/stop")]
            with LOCK:
                PRESETS.setdefault(alias, {"port": 0, "phase": "stopped"})
                PRESETS[alias]["phase"] = "stopped"
                rec("stop", alias=alias)
                self._json(200, {"status": "stopped", "preset": alias})
            return

        if path == "/admin/turns":
            session = body.get("session") or ""
            turn = body.get("turn") or ""
            phase = body.get("phase") or ""
            models = body.get("models") or []
            if not session or not turn:
                self._json(400, {"error": {
                    "message": "session and turn are required",
                    "type": "missing_fields"}})
                return
            with LOCK:
                if phase == "start":
                    TURNS[turn] = {"session": session, "models": models}
                    rec("turn_start", session=session, turn=turn, models=models)
                elif phase == "end":
                    TURNS.pop(turn, None)
                    rec("turn_end", session=session, turn=turn)
                else:
                    self._json(400, {"error": {
                        "message": "unknown turn phase `%s`" % phase,
                        "type": "bad_phase"}})
                    return
                drain_pending()
                self._json(200, {"ok": True})
            return

        if path == "/v1/chat/completions":
            model = body.get("model") or "fake"
            hdrs = {k.lower(): v for k, v in self.headers.items()
                    if k.lower().startswith("x-aigw-")}
            with LOCK:
                INFLIGHT[model] = INFLIGHT.get(model, 0) + 1
            rec("completion", model=model, headers=hdrs)
            content = "served-by:%s" % model + "".join(
                "|hdr:%s=%s" % (k[len("x-aigw-"):], v)
                for k, v in sorted(hdrs.items()))
            time.sleep(0.05)
            with LOCK:
                INFLIGHT[model] = max(0, INFLIGHT.get(model, 1) - 1)
            if body.get("stream"):
                # agl requests SSE (run_message stream=true); mirror the
                # chunk format of aigw's own smoke fake_preset.py.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                for delta, fin in (({"content": content}, None), ({}, "stop")):
                    obj = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": delta,
                                     "finish_reason": fin}],
                    }
                    self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
                return
            self._json(200, {
                "id": "chatcmpl-fake", "object": "chat.completion", "created": 0,
                "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2,
                          "total_tokens": 3},
            })
            return

        self._json(404, {"error": {"message": "not found", "type": "nf"}})


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    print("PORT=%d" % srv.server_address[1], flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()