"""压测验收：双进程合用四核，合计每秒 35 问，切库期间照常收问。

通过/失败标准：
  * 实际吞吐 >= 34 QPS；
  * 切库期间没有任何 4xx/5xx 或连接失败（不拒单断流）；
  * 整榜算齐的 P95 端到端延迟 <= 175 ms。
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from util import (  # noqa: E402
    http_post, make_queries, percentile, set_cpu_affinity,
    start_server, stop_server, free_port,
)

DURATION = 18.0
TARGET_QPS = 35.0
P95_LIMIT_MS = 175.0
SWITCH_AT = 8.0
SWITCH_WINDOW = 1.2  # 切换前后各 1.2s 视为“切库窗口”


def _driver(rank: int, host: str, port: int, rate: float, duration: float,
            cpus: list, seed: int, out_path: str) -> None:
    pinned = set_cpu_affinity(cpus)
    queries = make_queries(int(rate * duration) + 20, seed=seed + rank)
    interval = 1.0 / rate
    start = time.time()
    i = 0
    results = []
    errors = []
    while time.time() - start < duration:
        slot = start + i * interval
        wait = slot - time.time()
        if wait > 0:
            time.sleep(wait)
        q = queries[i % len(queries)]
        sent = time.time()
        try:
            data = http_post(host, port, "/query", {"query": q, "top_k": 5}, timeout=10)
            results.append({
                "lat_ms": (time.time() - sent) * 1000.0,
                "version": data["version"],
                "in_window": abs(sent - (start + SWITCH_AT)) <= SWITCH_WINDOW,
            })
        except Exception as exc:  # noqa: BLE001
            errors.append({"at": sent - start, "error": repr(exc)})
        i += 1
    payload = {
        "rank": rank, "pinned": pinned, "cpus": cpus,
        "sent": i, "results": results, "errors": errors,
        "elapsed": time.time() - start,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def test_load():
    tmp = tempfile.mkdtemp(prefix="frozen-load-")
    data_dir = os.path.join(tmp, "frozen")
    ledger = os.path.join(tmp, "ledger.jsonl")
    port = free_port()
    proc = start_server(port, data_dir, ledger)
    ctx = mp.get_context("spawn")
    out_paths = [os.path.join(tmp, f"driver{i}.json") for i in range(2)]
    try:
        # 四核切分：服务占 0,1；两个压测进程各占一个核，第四核留给系统/中断。
        set_cpu_affinity([0, 1])
        os.sched_setaffinity(proc.pid, [0, 1])
        t0 = time.time()
        procs = [
            ctx.Process(target=_driver, args=(0, "127.0.0.1", port, 17.5, DURATION, [2], 101, out_paths[0])),
            ctx.Process(target=_driver, args=(1, "127.0.0.1", port, 17.5, DURATION, [3], 202, out_paths[1])),
        ]
        for p in procs:
            p.start()
        time.sleep(SWITCH_AT)
        switch_ts = time.time()
        switch_resp = http_post("127.0.0.1", port, "/switch", {"version": "v2"})
        assert switch_resp["status"]["active_version"] == "v2"
        for p in procs:
            p.join(timeout=DURATION + 20)
            assert p.exitcode == 0, f"driver {p.pid} exited {p.exitcode}"
        wall = time.time() - t0

        payloads = []
        for path in out_paths:
            with open(path, encoding="utf-8") as fh:
                payloads.append(json.load(fh))
        total_sent = sum(p["sent"] for p in payloads)
        all_results = [r for p in payloads for r in p["results"]]
        all_errors = [e for p in payloads for e in p["errors"]]
        window_results = [r for r in all_results if r["in_window"]]
        lat = sorted(r["lat_ms"] for r in all_results)
        p95 = percentile(lat, 95)
        qps = total_sent / wall
        versions = {r["version"] for r in all_results}

        print(f"sent={total_sent} qps={qps:.2f} ok={len(all_results)} errors={len(all_errors)}")
        print(f"p50={percentile(lat, 50):.2f}ms p95={p95:.2f}ms max={lat[-1]:.2f}ms")
        print(f"switch-window responses={len(window_results)} versions={sorted(versions)}")
        print(f"driver pinning={[p['pinned'] for p in payloads]}")

        assert not all_errors, f"切库/压测期间出现错误: {all_errors[:3]}"
        assert len(window_results) >= int(TARGET_QPS * SWITCH_WINDOW), "切库窗口疑似断流"
        assert qps >= 34.0, f"吞吐不足: {qps:.2f} QPS"
        assert versions == {"v1", "v2"}, "切库前后都应有提问被受理"
        assert p95 <= P95_LIMIT_MS, f"P95 {p95:.2f}ms 超过 {P95_LIMIT_MS}ms"
    finally:
        stop_server(proc)


if __name__ == "__main__":
    test_load()
    print("OK load test: 35 qps sustained through switch, P95 within limit")
