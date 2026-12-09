"""正确性验收（可直接 python tests/test_correctness.py 运行，也可 pytest）。

时间线：
  v1 起服 -> S1 v1->v2（同时发旧件补查与卡慢旧问）-> S2 v2->v1 -> S3 v1->v2 -> S4 v2->v1
  S3 回到的 v2、S4 回到的 v1 在当时都已卸载，必须从冻结盘回装；
  一根超长慢问跨越全部四次切换，验证在途钉版不随切换漂移。
共 1500 问，全部按“受理时刻对应版本”的逐问单推参考对齐。
"""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from util import (  # noqa: E402
    TOP_K, assert_alignment, http_get, http_post, make_queries,
    start_server, stop_server, ReferenceOracle,
)

TOTAL_QUERIES = 1500
PHASES = [
    # (阶段名, 切换目标或 None, 问题数, 慢问占比, 慢问延迟区间)
    ("pre_s1", None, 600, 0.0, (0.0, 0.0)),
    ("at_s1", "v2", 41, 1.0, (0.9, 1.6)),   # 切库同时：1 条补查 + 40 条被卡慢的旧问
    ("post_s1", None, 250, 0.0, (0.0, 0.0)),
    ("s2", "v1", 40, 0.25, (0.35, 0.9)),
    ("post_s2", None, 200, 0.03, (0.3, 0.8)),
    ("s3", "v2", 40, 0.25, (0.35, 0.9)),    # 回到已卸载的 v2
    ("post_s3", None, 180, 0.0, (0.0, 0.0)),
    ("s4", "v1", 40, 0.25, (0.35, 0.9)),    # 再次回到已卸载的 v1
    ("post_s4", None, 149, 0.0, (0.0, 0.0)),
]
PHASE_SEEDS = {
    "pre_s1": 11, "at_s1": 22, "post_s1": 33, "post_s1_fast": 44,
    "s2": 55, "post_s2": 66, "s3": 77, "post_s3": 88, "s4": 99, "post_s4": 110,
}


def _submit_phase(pool, host, port, phase_name, queries, slow_fraction, delay_range,
                  pending, pinned_version=None):
    """只提交不等待：保证切换后的新问能在慢旧问之前被工作线程受理。"""
    rng = random.Random(PHASE_SEEDS[phase_name])
    for q in queries:
        if rng.random() < slow_fraction:
            delay = round(rng.uniform(*delay_range), 3)
        else:
            delay = 0.0
        payload = {"query": q, "top_k": TOP_K, "delay": delay}
        if pinned_version:
            payload["version"] = pinned_version
        sent = time.time()
        fut = pool.submit(http_post, host, port, "/query", payload)
        pending.append({"phase": phase_name, "query": q, "sent": sent,
                        "delay": delay, "fut": fut})


def _collect(pending, records, only_phase=None):
    remaining = []
    for item in pending:
        if only_phase is not None and item["phase"] != only_phase:
            remaining.append(item)
            continue
        data = item["fut"].result()  # 任何 4xx/5xx 都会在此抛出 -> 拒单即失败
        records.append({**{k: v for k, v in item.items() if k != "fut"},
                        "got": data, "finished": time.time()})
    return remaining


def test_correctness():
    tmp = tempfile.mkdtemp(prefix="frozen-correct-")
    data_dir = os.path.join(tmp, "frozen")
    ledger = os.path.join(tmp, "ledger.jsonl")
    from util import free_port
    port = free_port()
    proc = start_server(port, data_dir, ledger)
    records = []
    pending = []
    try:
        oracle = ReferenceOracle(data_dir)
        with open(os.path.join(data_dir, "manifest.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        added = manifest["delta"]["added_in_v2"]
        removed = manifest["delta"]["removed_from_v1"][0]

        all_queries = make_queries(TOTAL_QUERIES, seed=424242)
        cursor = 0
        backfill_fut = None
        with ThreadPoolExecutor(max_workers=24) as pool:
            for name, switch_target, count, slow, delay_range in PHASES:
                queries = all_queries[cursor:cursor + count]
                cursor += count
                if name == "at_s1":
                    # 切库同时：40 条卡慢 v1 旧问（显式钉旧版，模拟切换前已受理）
                    # + 1 条针对撤下旧件的显式钉版补查。
                    switch_fut = pool.submit(http_post, "127.0.0.1", port, "/switch",
                                             {"version": switch_target})
                    _submit_phase(pool, "127.0.0.1", port, name, queries,
                                  slow, delay_range, pending, pinned_version="v1")
                    backfill_fut = pool.submit(
                        http_post, "127.0.0.1", port, "/query",
                        {"query": f"backfill trace of removed archive {removed}",
                         "top_k": TOP_K, "delay": 1.3, "version": "v1"},
                    )
                    event = switch_fut.result()
                    assert event["status"]["active_version"] == switch_target
                    # 切换完成后立刻灌新问：它们必须在慢旧问之前算完返回。
                    fast_queries = all_queries[cursor:cursor + 12]
                    _submit_phase(pool, "127.0.0.1", port, "post_s1_fast",
                                  fast_queries, 0.0, (0.0, 0.0), pending)
                    pending = _collect(pending, records, only_phase="post_s1_fast")
                    assert all(r["got"]["version"] == "v2" for r in records[-12:])
                    # 此时慢旧问仍在途。
                    assert any(i["phase"] == "at_s1" for i in pending)
                elif switch_target is not None:
                    switch_fut = pool.submit(http_post, "127.0.0.1", port, "/switch",
                                             {"version": switch_target})
                    _submit_phase(pool, "127.0.0.1", port, name, queries,
                                  slow, delay_range, pending)
                    assert switch_fut.result()["status"]["active_version"] == switch_target
                else:
                    if name == "post_s1":
                        queries = queries[12:]  # 前 12 条已作为 post_s1_fast 发出
                    _submit_phase(pool, "127.0.0.1", port, name, queries,
                                  slow, delay_range, pending)
            pending = _collect(pending, records)

        assert len(records) == TOTAL_QUERIES, len(records)
        backfill_resp = backfill_fut.result()
        assert backfill_resp["version"] == "v1"
        backfill_ref = oracle.single_push("v1", backfill_resp["query"])
        assert_alignment(backfill_resp["ranking"], backfill_ref, "backfill")

        # 1) 每条结果与受理时刻版本上的逐问单推参考对齐。
        admitted_versions = []
        for rec in records:
            got = rec["got"]
            version = got["version"]
            admitted_versions.append(version)
            ref = oracle.single_push(version, rec["query"])
            assert_alignment(got["ranking"], ref, f"{rec['phase']}#{got['admission_id']}")
            assert len(got["ranking"]) == TOP_K
        assert set(admitted_versions) == {"v1", "v2"}

        # 2) 乱序：切库同时受理、被刻意卡慢的 v1 旧问，必须晚于切换后的首批新问回来。
        pre_slow = [r for r in records if r["phase"] == "at_s1" and r["delay"] > 0]
        post_fast = [r for r in records if r["phase"] == "post_s1_fast"]
        assert len(pre_slow) >= 40 and len(post_fast) == 12
        slowest_fast = max(r["finished"] for r in post_fast)
        fastest_slow = min(r["finished"] for r in pre_slow)
        assert fastest_slow > slowest_fast, (
            f"乱序未形成：旧问最早 {fastest_slow:.3f} <= 首批新问最晚 {slowest_fast:.3f}"
        )
        # 旧问即便晚回来，取分版本仍然是受理时的 v1。
        assert all(r["got"]["version"] == "v1" for r in pre_slow)
        # 新问则全部在 v2 上取分。
        assert all(r["got"]["version"] == "v2" for r in post_fast)

        # 3) 长慢问跨越四次切换，钉版始终不漂移。
        long_q = make_queries(1, seed=987654321)[0]
        long_job = http_post("127.0.0.1", port, "/query",
                             {"query": long_q, "top_k": TOP_K, "delay": 2.0})
        time.sleep(0.15)
        for target in ("v2", "v1", "v2", "v1"):
            http_post("127.0.0.1", port, "/switch", {"version": target})
        long_ref = oracle.single_push("v1", long_q)
        assert long_job["version"] == "v1"
        assert_alignment(long_job["ranking"], long_ref, "long-pinned")

        # 4) 借阅窗口：只能从榜单所依据版本的冻结流水取件。
        some_v1 = next(r for r in records if r["got"]["version"] == "v1")
        hit = some_v1["got"]["ranking"][0]
        doc = http_post("127.0.0.1", port, "/borrow",
                        {"version": "v1", "doc_id": hit["doc_id"]})
        assert doc["doc"]["id"] == hit["doc_id"]
        # v1 撤下件在 v2 借阅不到，在 v1 仍可取。
        doc_v1 = http_post("127.0.0.1", port, "/borrow",
                           {"version": "v1", "doc_id": removed})
        assert doc_v1["doc"]["id"] == removed
        try:
            http_post("127.0.0.1", port, "/borrow",
                      {"version": "v2", "doc_id": removed})
            raise AssertionError("v2 撤下件不应可借阅")
        except RuntimeError:
            pass
        # v2 新增件在 v1 不存在。
        for doc_id in added:
            try:
                http_post("127.0.0.1", port, "/borrow",
                          {"version": "v1", "doc_id": doc_id})
                raise AssertionError(f"{doc_id} 不应存在于 v1")
            except RuntimeError:
                pass

        # 4b) 在途提问期间，按受理号借阅：同版放行、跨版拒绝、释放后失效。
        with ThreadPoolExecutor(max_workers=3) as pool:
            in_flight = pool.submit(
                http_post, "127.0.0.1", port, "/query",
                {"query": "inflight borrow probe", "top_k": TOP_K, "delay": 0.8},
            )
            time.sleep(0.25)
            status = http_get("127.0.0.1", port, "/status")
            assert status["in_flight"] >= 1
            adm_id = status["pins"][0]["admission_id"]
            pin_ver = status["pins"][0]["version"]
            ok = http_post("127.0.0.1", port, "/borrow",
                           {"version": pin_ver, "doc_id": hit["doc_id"],
                            "admission_id": adm_id})
            assert ok["ok"]
            other = "v2" if pin_ver == "v1" else "v1"
            try:
                http_post("127.0.0.1", port, "/borrow",
                          {"version": other, "doc_id": hit["doc_id"],
                           "admission_id": adm_id})
                raise AssertionError("在途跨版借阅应被拒绝")
            except RuntimeError as exc:
                assert "cannot borrow" in str(exc)
            in_flight.result()
        time.sleep(0.2)
        try:
            http_post("127.0.0.1", port, "/borrow",
                      {"version": pin_ver, "doc_id": hit["doc_id"],
                       "admission_id": adm_id})
            raise AssertionError("受理释放后借阅应失效")
        except RuntimeError as exc:
            assert "not active" in str(exc)

        # 5) 底簿：每个受理号一条独推记录，与服务返回逐字段一致。
        with open(ledger, encoding="utf-8") as fh:
            ledger_entries = [json.loads(line) for line in fh if line.strip()]
        assert len(ledger_entries) == TOTAL_QUERIES + 3  # 1500 + 补查 + 长慢问 + 在途探针
        by_adm = {e["admission_id"]: e for e in ledger_entries}
        for rec in records + [{"got": long_job, "query": long_q, "phase": "long"},
                              {"got": backfill_resp, "query": backfill_resp["query"], "phase": "backfill"}]:
            got = rec["got"]
            entry = by_adm[got["admission_id"]]
            assert entry["version"] == got["version"]
            assert entry["query"] == rec["query"]
            for a, b in zip(entry["single_push_reference"], got["ranking"]):
                assert a["doc_id"] == b["doc_id"] and a["rank"] == b["rank"]
                assert abs(a["score"] - b["score"]) <= 0.0002

        # 6) 馆藏差异与驻留峰值。
        status = http_get("127.0.0.1", port, "/status")
        assert status["in_flight"] == 0
        assert status["peak_resident_versions"] == 2, status["peak_detail"]
        # 四次切换中，回装已卸载版本至少发生两次（S3/S4；S2 也常因钉引用释放而卸载）。
        assert status["disk_loads"]["v1"] >= 2, status["disk_loads"]
        assert status["disk_loads"]["v2"] >= 2, status["disk_loads"]
        event_types = [e["type"] for e in http_get("127.0.0.1", port, "/events")["events"]]
        assert event_types.count("switch") == 8  # 阶段切换 4 次 + 长慢问期间 4 次
        assert "disk_reload" in event_types
        assert "unload_on_switch" in event_types
        assert "retain_pinned" in event_types

        # 7) 批次长短不等且出现过混版批次。
        batches = [r["got"]["batch_size"] for r in records]
        assert min(batches) < max(batches), "批次长度没有变化"
        mixed = [r for r in records if len(r["got"]["batch_versions"]) > 1]
        assert mixed, "没有出现横跨两版的混编批次"

    finally:
        stop_server(proc)


if __name__ == "__main__":
    t0 = time.time()
    test_correctness()
    print(f"OK correctness: {TOTAL_QUERIES} queries aligned, elapsed {time.time() - t0:.1f}s")
