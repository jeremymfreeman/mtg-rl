"""Serve Scry's moves to phase-rs's browser client, so a person can play against it (scripts/play_scry.sh).

    python scripts/play_server.py                          # latest multi-deck checkpoint, port 8765
    python scripts/play_server.py --checkpoint runs/multi5/rl_vectors/iter_0520.pt

The browser client (started by ui/serve.mjs) posts its game state to /act at each decision of the AI seat and
plays the move this returns; the panel it shows is filled from the "thinking" part of the reply. Every
decision with more than one option is printed and appended to runs/play/<start time>.jsonl.

    POST /act     {"state": "<the client's exported state>", "player": 1, "rejected": [...], "think": 0}
    GET  /status  {"iteration": 979, "checkpoint": "...", "decisions": 12}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtgrl.engine import load_db  # noqa: E402
from mtgrl.live import LiveAgent  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/multi5/rl_vectors/latest.pt")
    ap.add_argument("--before", default="runs/multi5/rl_vectors/iter_0000.pt",
                    help="an earlier checkpoint asked the same decisions, for the panel's \"before training\" "
                         "line (the imitation model by default; 'none' to leave it out)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--gate", type=float, default=0.6,
                    help="with search on, a decision the network is at least this sure of isn't searched")
    ap.add_argument("--max-think", type=float, default=20.0, help="most seconds of search a decision may ask for")
    args = ap.parse_args()

    print("loading the card database and Scry...", flush=True)
    load_db()
    before = None if args.before.lower() == "none" or not (ROOT / args.before).exists() else ROOT / args.before
    agent = LiveAgent(ROOT / args.checkpoint, gate=args.gate, before=before)
    log_path = ROOT / "runs" / "play" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    served = {"decisions": 0}

    def act(body: dict) -> dict:
        think = max(0.0, min(args.max_think, float(body.get("think") or 0)))
        reply = agent.decide(body["state"], int(body["player"]), body.get("rejected") or (), think)
        t = reply.get("thinking")
        if t and not t["forced"]:
            served["decisions"] += 1
            top = next(o for o in t["options"] if o["chosen"])
            search = f" | {t['search']['sims']} sims" if "search" in t else ""
            print(f"T{t['turn']:<2} {t['kind']:<18} {t['final']} ({top['p']:.0%} of {t['count']}) | "
                  f"win {t['value']:.0%}{search} | {t['ms']} ms", flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "player": body["player"], "action": reply["action"], **t})
                        + "\n")
        return reply

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.rstrip("/").endswith("/status"):
                self._send(200, {"iteration": agent.iteration, "checkpoint": args.checkpoint, **served})
            else:
                self._send(404, {"status": "error", "error": "unknown path"})

        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/act"):
                self._send(404, {"status": "error", "error": "unknown path"})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                self._send(200, act(body))
            except Exception as e:  # a bad state or an engine panic: the client falls back to the built-in AI
                traceback.print_exc()
                self._send(200, {"status": "error", "error": f"{type(e).__name__}: {e}"})

        def log_message(self, *_) -> None:  # one line per decision is printed above; skip the access log
            pass

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Scry (iteration {agent.iteration}) is serving moves on http://127.0.0.1:{args.port}; "
          f"decisions go to {log_path.relative_to(ROOT)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
