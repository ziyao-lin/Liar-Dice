"""Loopback-only local demo. No account, external API, or GPU required."""
import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import secrets
from urllib.parse import urlparse
from playground.game import Game

WEB = Path(__file__).parent / "web"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, help="Trusted PPO checkpoint")
    p.add_argument("--evidence", type=Path, help="Evaluation JSON from playground.train")
    p.add_argument("--rule-fit", type=Path, help="Optional tuned-rule evaluation JSON")
    p.add_argument("--heldout", type=Path, help="Optional independent PPO and rule report")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    policy = None
    if args.checkpoint:
        import torch
        from playground.policy import LearnedPolicy
        torch.set_num_threads(1)
        policy = LearnedPolicy(args.checkpoint)
    evidence = json.loads(args.evidence.read_text()) if args.evidence else None
    rule_fit = json.loads(args.rule_fit.read_text()) if args.rule_fit else None
    heldout = json.loads(args.heldout.read_text()) if args.heldout else None
    sessions = {}

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/config":
                self.send_json({"learned": policy is not None, "evidence": evidence,
                                "checkpoint": args.checkpoint.name if args.checkpoint else None,
                                "rule_fit": rule_fit, "heldout": heldout})
                return
            file = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}.get(path)
            if not file:
                self.send_error(404)
                return
            body = (WEB / file).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(file)[0] + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length))
                if self.path == "/api/new":
                    token = secrets.token_urlsafe(18)
                    game = Game(data["opponent"], policy, human_seat=secrets.randbelow(2),
                                rule_params=rule_fit["selected"] if rule_fit else None)
                    # Bound local memory; old sessions need not be persistent.
                    if len(sessions) >= 64:
                        sessions.pop(next(iter(sessions)))
                    sessions[token] = game
                    self.send_json({"session": token, **game.state()})
                elif self.path == "/api/move":
                    game = sessions.get(data["session"])
                    if game is None:
                        raise ValueError("Start a new round")
                    self.send_json({"session": data["session"], **game.move(data["action"])})
                else:
                    self.send_error(404)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json({"error": str(exc)}, 400)

    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
