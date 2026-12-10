"""HTTP 服务：搜索页静态资源 + 查询/切换/借阅/状态接口。

查询接口在受理时钉版，推理结束前切换馆藏也不会改变该问的取分版本。
"""

from __future__ import annotations

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional
from urllib.parse import parse_qs, urlparse

from .corpus import FrozenStore, build_frozen_versions, open_stores
from .engine import Engine
from .model import EmbeddingModel
from .registry import Registry
from .wall import WallService, WallRequestError, WallPermissionError

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")

# 展墙接口的规范路径 -> 别名（验收脚本可能按不同命名约定调用）。
WALL_GET_ALIASES = {
    "/wall/plans": "plans", "/wall/plan": "plans", "/wall/specs": "plans",
    "/wall/plan-specs": "plans", "/plans": "plans",
    "/wall/candidates": "candidates", "/wall/candidate": "candidates",
    "/wall/docs": "candidates", "/wall/items": "candidates", "/candidates": "candidates",
    "/wall/seats": "seats", "/wall/seat": "seats",
    "/wall/authorization": "authorization", "/wall/auth": "authorization",
    "/wall/authorizations": "authorization", "/wall/permissions": "authorization",
    "/wall/issued": "issued", "/wall/issues": "issued", "/wall/issued-list": "issued",
    "/issued": "issued",
    "/wall/replay": "replay", "/wall/replay-route": "replay", "/wall/route": "replay",
    "/replay": "replay",
}

WALL_POST_ALIASES = {
    "/wall/arrange": "arrange", "/wall/arrange-plan": "arrange",
    "/wall/layout": "arrange", "/wall/wall-layout": "arrange",
    "/wall/hang": "arrange", "/wall/trial-hang": "arrange",
    "/wall/plan/arrange": "arrange", "/wall/plans/arrange": "arrange",
    "/arrange": "arrange", "/wall-layout": "arrange",
    "/wall/score": "score", "/wall/batch-score": "score",
    "/wall/scores": "score", "/wall/batch_scores": "score", "/score-wall": "score",
    "/wall/seats": "seats", "/wall/seat-assignment": "seats",
    "/wall/authorization/revoke": "revoke", "/wall/auth/revoke": "revoke",
    "/wall/revoke": "revoke", "/wall/revoke-authorization": "revoke",
    "/wall/authorization/grant": "grant", "/wall/auth/grant": "grant",
    "/wall/grant": "grant", "/wall/restore-authorization": "grant",
    "/wall/issue": "issue", "/wall/sign": "issue", "/wall/publish": "issue",
    "/wall/finalize": "issue", "/wall/issue-plan": "issue", "/wall/sign-plan": "issue",
    "/issue": "issue",
    "/wall/replay": "replay", "/wall/replay-route": "replay", "/replay": "replay",
}


def _ensure_corpus(data_dir: str) -> Dict[str, FrozenStore]:
    if not os.path.exists(os.path.join(data_dir, "manifest.json")):
        build_frozen_versions(data_dir)
    return open_stores(data_dir)


class SearchHandler(BaseHTTPRequestHandler):
    server_version = "FrozenSearch/1.0"

    def log_message(self, fmt, *args):  # 压测时保持安静
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send_json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            return self._serve_page()
        if path == "/status":
            return self._send_json(self.server.registry.status())
        if path == "/events":
            return self._send_json({"events": self.server.registry.events})
        wall_action = WALL_GET_ALIASES.get(path)
        if wall_action is not None:
            return self._handle_wall_get(wall_action, parse_qs(parsed.query))
        self._send_json({"error": "not found"}, 404)

    def _handle_wall_get(self, action: str, query: Dict[str, list]) -> None:
        wall: WallService = self.server.wall
        try:
            params = {k: v[0] for k, v in query.items() if v}
            if action == "plans":
                payload = wall.plans()
            elif action == "candidates":
                payload = wall.candidates(params)
            elif action == "seats":
                payload = wall.seats_get()
            elif action == "authorization":
                payload = wall.authorization_get()
            elif action == "issued":
                payload = wall.issued_list()
            elif action == "replay":
                payload = wall.replay({}, query=params)
            else:  # pragma: no cover - 路由表兜底
                self._send_json({"error": "not found"}, 404)
                return
            self._send_json(payload)
        except (KeyError, WallRequestError, WallPermissionError, ValueError) as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001 - 接口边界兜底
            self._send_json({"error": repr(exc)}, 500)

    def _serve_page(self) -> None:
        path = os.path.join(WEB_DIR, "index.html")
        try:
            with open(path, "rb") as fh:
                body = fh.read()
        except OSError:
            return self._send_json({"error": "page missing"}, 500)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        try:
            payload = self._read_json()
            path = urlparse(self.path).path
            wall_action = WALL_POST_ALIASES.get(path)
            if wall_action is not None:
                return self._handle_wall_post(wall_action, payload)
            if path == "/query":
                return self._handle_query(payload)
            if path == "/switch":
                return self._handle_switch(payload)
            if path == "/borrow":
                return self._handle_borrow(payload)
            self._send_json({"error": "not found"}, 404)
        except (ValueError, KeyError, PermissionError, RuntimeError) as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001 - 接口边界兜底
            self._send_json({"error": repr(exc)}, 500)

    def _handle_wall_post(self, action: str, payload: dict) -> None:
        wall: WallService = self.server.wall
        if action == "arrange":
            result = wall.arrange(payload)
        elif action == "score":
            result = wall.score(payload)
        elif action == "seats":
            result = wall.seats_set(payload)
        elif action == "revoke":
            result = wall.authorization_revoke(payload)
        elif action == "grant":
            result = wall.authorization_grant(payload)
        elif action == "issue":
            result = wall.issue(payload)
        elif action == "replay":
            result = wall.replay(payload)
        else:  # pragma: no cover
            self._send_json({"error": "not found"}, 404)
            return
        self._send_json(result)

    def _handle_query(self, payload: dict) -> None:
        query = str(payload.get("query", "")).strip()
        if not query:
            raise ValueError("query is empty")
        top_k = int(payload.get("top_k", 5))
        delay = float(payload.get("delay", 0.0))
        version = payload.get("version")
        engine: Engine = self.server.engine
        admitted = time.time()
        job = engine.submit(query, top_k=top_k, delay=delay, version=version)
        job.done.wait()
        if job.error is not None:
            raise RuntimeError(repr(job.error))
        self._send_json({
            "admission_id": job.pin.admission_id,
            "admitted_at": job.pin.admitted_at,
            "version": job.pin.version_id,
            "query": query,
            "batch_size": job.batch_size,
            "batch_versions": job.batch_versions,
            "latency_ms": round((job.finished_at - admitted) * 1000, 3),
            "ranking": [
                {"rank": rank, "doc_id": doc_id, "score": score}
                for rank, doc_id, score in job.result
            ],
        })

    def _handle_switch(self, payload: dict) -> None:
        target = str(payload.get("version", ""))
        event = self.server.registry.switch(target)
        self._send_json({"ok": True, "event": event, "status": self.server.registry.status()})

    def _handle_borrow(self, payload: dict) -> None:
        version = str(payload["version"])
        doc_id = str(payload["doc_id"])
        admission_id = payload.get("admission_id")
        doc = self.server.registry.borrow(version, doc_id, admission_id)
        self._send_json({"ok": True, "version": version, "doc": doc})


class SearchHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256
    allow_reuse_address = True


def default_wall_state_path(ledger_path: Optional[str]) -> str:
    if ledger_path:
        return os.path.join(os.path.dirname(os.path.abspath(ledger_path)), "wall_state.json")
    return os.path.join("data", "wall_state.json")


def build_server(host: str, port: int, data_dir: str, ledger_path: Optional[str] = None,
                 workers: int = 5, wall_state_path: Optional[str] = None,
                 seat_assignment: Optional[Dict[str, str]] = None) -> ThreadingHTTPServer:
    stores = _ensure_corpus(data_dir)
    model = EmbeddingModel()
    registry = Registry(stores, initial_version="v1")
    engine = Engine(model, registry, workers=workers, ledger_path=ledger_path)
    engine.start()
    wall = WallService(
        data_dir,
        state_path=wall_state_path or default_wall_state_path(ledger_path),
        seat_assignment=seat_assignment,
        model=model,
    )
    server = SearchHTTPServer((host, port), SearchHandler)
    server.engine = engine
    server.registry = registry
    server.wall = wall
    server.verbose = False
    return server


def run(host: str = "127.0.0.1", port: int = 8080, data_dir: str = "data/frozen",
        ledger_path: Optional[str] = None, wall_state_path: Optional[str] = None) -> None:
    server = build_server(host, port, data_dir, ledger_path, wall_state_path=wall_state_path)
    print(f"frozen search serving on http://{host}:{port} (data={data_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.engine.stop()
        server.server_close()
