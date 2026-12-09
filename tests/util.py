"""验收测试公共工具：HTTP 客户端、参考独推、延迟统计、CPU 绑核。"""

from __future__ import annotations

import http.client
import json
import math
import os
import socket
import subprocess
import sys
import time
from typing import List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retrieval.corpus import open_stores  # noqa: E402
from retrieval.model import EmbeddingModel, rank_top_k  # noqa: E402

SCORE_TOL = 0.0002
TOP_K = 5


def http_post(host: str, port: int, path: str, payload: dict, timeout: float = 30.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    conn.close()
    data = json.loads(raw)
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}: {data}")
    return data


def http_get(host: str, port: int, path: str, timeout: float = 10.0) -> dict:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    data = json.loads(resp.read().decode("utf-8"))
    conn.close()
    return data


def wait_ready(host: str, port: int, deadline: float = 20.0) -> None:
    end = time.time() + deadline
    while time.time() < end:
        try:
            http_get(host, port, "/status", timeout=2)
            return
        except (OSError, socket.timeout):
            time.sleep(0.1)
    raise RuntimeError("server did not become ready")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port: int, data_dir: str, ledger: str) -> subprocess.Popen:
    if os.path.exists(ledger):
        os.remove(ledger)
    cmd = [sys.executable, "-I", os.path.join(ROOT, "run_server.py"),
           "--host", "127.0.0.1", "--port", str(port),
           "--data", data_dir, "--ledger", ledger]
    proc = subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        wait_ready("127.0.0.1", port)
    except Exception:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        raise RuntimeError(f"server failed to start:\n{out}")
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


class ReferenceOracle:
    """独立于服务进程的逐问单推参考：重新建模、逐版读冻结矩阵。"""

    def __init__(self, data_dir: str):
        self.model = EmbeddingModel()
        self.stores = open_stores(data_dir)
        for store in self.stores.values():
            store.load_matrix()

    def single_push(self, version: str, query: str, k: int = TOP_K) -> List[Tuple[int, str, float]]:
        store = self.stores[version]
        vec = self.model.embed(query)
        return rank_top_k(vec, store.matrix(), store.doc_ids(), k)


def make_queries(n: int, seed: int) -> List[str]:
    import random
    rng = random.Random(seed)
    subjects = ["grain tribute", "salt quota", "land deed", "harbor manifest",
                "temple donation", "census scroll", "copper coinage", "ferry crossing",
                "granary check", "boundary dispute", "monastery diary", "mint register"]
    locales = ["linzhou", "haicang", "qifeng", "yunhe", "baisha", "dongting",
               "xuanpu", "mogu", "qingyan", "talou"]
    queries = []
    for i in range(n):
        length = rng.randint(2, 7)
        words = [rng.choice(subjects), rng.choice(locales), f"batch {rng.randint(0, 99)}"]
        while len(words) < length:
            words.append(rng.choice(subjects + locales + ["audit", "record", "year", "scroll", "toll"]))
        rng.shuffle(words)
        queries.append(" ".join(words) + f" q{i:04d}")
    return queries


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[idx]


def assert_alignment(actual: List[dict], reference: List[Tuple[int, str, float]], label: str) -> None:
    actual_ids = [h["doc_id"] for h in actual]
    ref_ids = [doc_id for _, doc_id, _ in reference]
    assert actual_ids == ref_ids, f"{label}: 前五原件不一致 {actual_ids} != {ref_ids}"
    actual_ranks = [h["rank"] for h in actual]
    ref_ranks = [rank for rank, _, _ in reference]
    assert actual_ranks == ref_ranks, f"{label}: 名次不一致"
    for hit, (_, doc_id, ref_score) in zip(actual, reference):
        diff = abs(hit["score"] - ref_score)
        assert diff <= SCORE_TOL, f"{label}/{doc_id}: 分值偏差 {diff} 超过 {SCORE_TOL}"


def set_cpu_affinity(cpus: List[int]) -> bool:
    try:
        os.sched_setaffinity(0, cpus)
        return True
    except (AttributeError, OSError):
        return False
