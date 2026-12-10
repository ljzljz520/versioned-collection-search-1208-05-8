"""虚拟展墙双案验收（可直接 python tests/test_wall.py 运行，也可 pytest）。

覆盖任务条款：
  1. 页面含虚拟展墙，两案各有稳定 plan_id、专属查询向量、停步上限与必含件；
  2. 候选目录可承载 4 万对象，分页/过滤可用；
  3. 一口气拖换 100 件后，双案布墙结果在 600ms 内返回且结构正确；
  4. 画面左右互换/请求顺序变化不改变各案覆盖面与停步数（plan_id 身份不变）；
  5. 两代库版本被分派到相反推理席时，展墙每件分与逐件单推误差 <= 0.0002；
  6. 签发后重走原样复现入选顺序；重启服务后签发与授权状态仍在；
  7. 失权原件被剔除，绝不进入签发成品；strict 签发直接拒绝。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from util import (  # noqa: E402
    SCORE_TOL, http_get, http_post, start_server, stop_server,
    free_port, ReferenceOracle,
)

from retrieval.model import EmbeddingModel, dot_product  # noqa: E402
from retrieval.corpus import build_frozen_versions  # noqa: E402

BULK_N = 100
PERF_LIMIT_MS = 600.0


def _score_standalone(oracle: ReferenceOracle, model: EmbeddingModel,
                      version: str, doc_id: str, query: str) -> float:
    qv = model.embed(query)
    store = oracle.stores[version]
    ids = list(store.doc_ids())
    matrix = store.matrix()
    row = ids.index(doc_id)
    return dot_product(qv, matrix[row])


def test_wall_contract_and_flow():
    tmp = tempfile.mkdtemp(prefix="wall-accept-")
    data_dir = os.path.join(tmp, "frozen")
    ledger = os.path.join(tmp, "ledger.jsonl")
    port = free_port()
    proc = start_server(port, data_dir, ledger)
    try:
        # 0) 页面本身包含展墙区块与关键交互。
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/")
        page = conn.getresponse().read().decode("utf-8")
        conn.close()
        for marker in ("虚拟展墙", "cross_museum", "era_walk", "/wall/arrange",
                       "交换左右", "签发", "重走", "draggable"):
            assert marker in page, f"页面缺少展墙要素: {marker}"

        # 1) 两案预设：稳定身份、各自查询向量、上限、必含件。
        plans_resp = http_get("127.0.0.1", port, "/wall/plans")
        plans = {p["plan_id"]: p for p in plans_resp["plans"]}
        assert set(plans) == {"cross_museum", "era_walk"}, plans.keys()
        assert plans["cross_museum"]["max_stops"] == 12
        assert plans["era_walk"]["max_stops"] == 10
        assert plans["cross_museum"]["query"] != plans["era_walk"]["query"]
        for pid, spec in plans.items():
            assert spec["required"], pid
            for rid, ok in spec["required_available"].items():
                assert ok, f"{pid} 必含件 {rid} 在目录中不可用"
        catalog_info = plans_resp["catalog"]
        assert catalog_info["versions"]["v1"] == 900
        assert catalog_info["unique_doc_ids"] == 903

        # 2) 候选目录分页。
        page1 = http_get("127.0.0.1", port, "/wall/candidates?limit=50&offset=0")
        assert len(page1["items"]) == 50 and page1["total"] == 1802
        page2 = http_get("127.0.0.1", port, "/wall/candidates?limit=50&offset=50")
        assert page1["items"][0]["doc_id"] != page2["items"][0]["doc_id"]
        haicang = http_get("127.0.0.1", port, "/wall/candidates?museum=haicang&limit=5")
        assert haicang["items"] and all(c["museum"] == "haicang" for c in haicang["items"])

        # 3) 一口气拖换 100 件：双案同请求，600ms 内刷出。
        cand = http_get("127.0.0.1", port, f"/wall/candidates?limit={BULK_N}&version=v1")
        bulk_items = [{"doc_id": c["doc_id"], "version": c["version"]} for c in cand["items"]]
        assert len(bulk_items) == BULK_N
        t0 = time.perf_counter()
        arranged = http_post("127.0.0.1", port, "/wall/arrange", {
            "plans": {
                "cross_museum": {"items": bulk_items},
                "era_walk": {"items": bulk_items},
            }
        }, timeout=30)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms <= PERF_LIMIT_MS, f"百件双案布墙耗时 {elapsed_ms:.1f}ms > 600ms"
        assert arranged["compute_ms"] < PERF_LIMIT_MS
        r_cov = arranged["plans"]["cross_museum"]
        r_era = arranged["plans"]["era_walk"]
        for r, spec in ((r_cov, plans["cross_museum"]), (r_era, plans["era_walk"])):
            assert r["plan_id"] == spec["plan_id"]
            assert 1 <= r["stops"] <= spec["max_stops"]
            assert r["valid"] is True, (r["plan_id"], r["required_missing"], r["required_revoked"])
            assert all(rid in r["order"] for rid in spec["required"])
            assert [s["stop"] for s in r["route"]] == list(range(1, len(r["route"]) + 1))
            assert all(abs(s["score"]) >= 0 for s in r["route"])
        # 跨馆案至少覆盖 3 个馆（三件必含分别在 linzhou/haicang/qifeng）。
        assert r_cov["coverage"]["museum_count"] >= 3
        assert {"linzhou", "haicang", "qifeng"} <= set(r_cov["coverage"]["museums"])
        # 同期案按年份严格升序。
        years = [s["year"] for s in r_era["route"]]
        assert years == sorted(years), years

        # 4) 位置互换不变性：请求里交换两案顺序、改用别名 id，指标逐字段一致。
        swapped_req = http_post("127.0.0.1", port, "/wall/arrange", {
            "plans": {
                "same_era": {"items": list(reversed(bulk_items))},
                "coverage": {"items": list(reversed(bulk_items))},
            }
        })
        sc = swapped_req["plans"]["cross_museum"]
        se = swapped_req["plans"]["era_walk"]
        for key in ("stops", "order", "coverage", "coherence"):
            assert sc[key] == r_cov[key], f"跨馆案在换位/逆序输入后 {key} 变化"
            assert se[key] == r_era[key], f"同期案在换位/逆序输入后 {key} 变化"
        # 单案端点 + 顶层别名同样落到同一方案。
        single = http_post("127.0.0.1", port, "/wall/layout",
                           {"plan_id": "plan-a", "items": bulk_items})
        assert single["plan_id"] == "cross_museum"
        assert single["order"] == r_cov["order"]

        # 5) 相反推理席分派 + 分数对齐逐件单推（含两版差异件）。
        manifest = json.load(open(os.path.join(data_dir, "manifest.json"), encoding="utf-8"))
        removed = manifest["delta"]["removed_from_v1"][0]
        added = manifest["delta"]["added_in_v2"]
        seat_resp = http_post("127.0.0.1", port, "/wall/seats", {"reverse": True})
        assert seat_resp["assignment"]["seat-a"] == "v2"
        assert seat_resp["assignment"]["seat-b"] == "v1"
        oracle = ReferenceOracle(data_dir)
        model = EmbeddingModel()

        probe_items = list(r_cov["route"]) + list(r_era["route"])
        probe = [{"doc_id": s["doc_id"], "version": s["version"]} for s in probe_items]
        probe += [{"doc_id": removed, "version": "v1"}]
        for aid in added:
            probe.append({"doc_id": aid, "version": "v2"})
        score_resp = http_post("127.0.0.1", port, "/wall/score", {
            "plans": [
                {"plan_id": "cross_museum", "items": [p for p in probe
                                                       if p["doc_id"] in {s["doc_id"] for s in r_cov["route"]}
                                                       or p["doc_id"] in (removed,)]},
                {"plan_id": "era_walk", "items": [p for p in probe
                                                   if p["doc_id"] in {s["doc_id"] for s in r_era["route"]}
                                                   or p["doc_id"] in added]},
            ]
        })
        assert len(score_resp["results"]) == 2
        for batch in score_resp["results"]:
            spec = plans[batch["plan_id"]]
            for hit in batch["scores"]:
                ref = _score_standalone(oracle, model, hit["version"], hit["doc_id"], batch["query"])
                assert abs(hit["score"] - ref) <= SCORE_TOL, (
                    batch["plan_id"], hit["doc_id"], hit["version"], hit["score"], ref)
                # 反转分派后，件必须被路由到绑定其版本的席位。
                bound = seat_resp["assignment"]
                expected_seat = next(sid for sid, ver in bound.items() if ver == hit["version"])
                assert hit["seat"] == expected_seat

        # arrange 路线上的展示分在反席后同样对齐。
        arranged_rev = http_post("127.0.0.1", port, "/wall/arrange", {
            "plans": {"cross_museum": {"items": bulk_items},
                      "era_walk": {"items": bulk_items}}})
        for pid, rr in arranged_rev["plans"].items():
            for node in rr["route"]:
                ref = _score_standalone(oracle, model, node["version"], node["doc_id"],
                                        plans[pid]["query"])
                assert abs(node["score"] - ref) <= SCORE_TOL
        http_post("127.0.0.1", port, "/wall/seats", {"assignment": {"seat-a": "v1", "seat-b": "v2"}})

        # 6) 签发与原样重走。
        sign_cov = http_post("127.0.0.1", port, "/wall/issue", {
            "plan_id": "cross_museum",
            "route": [{"doc_id": s["doc_id"], "version": s["version"]} for s in r_cov["route"]],
        })
        issue_id = sign_cov["issue_id"]
        assert issue_id.startswith("ISS-")
        signed_order = sign_cov["order"]
        assert signed_order == r_cov["order"]  # 定稿顺序即试走所见顺序
        issues = http_get("127.0.0.1", port, "/wall/issued")["issues"]
        assert any(i["issue_id"] == issue_id and i["plan_id"] == "cross_museum" for i in issues)
        replay_by_id = http_post("127.0.0.1", port, "/wall/replay", {"issue_id": issue_id})
        assert [s["doc_id"] for s in replay_by_id["route"]] == signed_order
        replay_by_plan = http_get("127.0.0.1", port, f"/wall/replay?plan_id=cross_museum")
        assert [s["doc_id"] for s in replay_by_plan["route"]] == signed_order

        # 同期案也签发；两案各自重走互不串序。
        sign_era = http_post("127.0.0.1", port, "/wall/sign", {
            "plan_id": "same_era",
            "route": [{"doc_id": s["doc_id"], "version": s["version"]} for s in r_era["route"]],
        })
        replay_era = http_post("127.0.0.1", port, "/wall/replay", {"plan_id": "era_walk"})
        assert replay_era["issue_id"] == sign_era["issue_id"]
        assert replay_era["order"] == r_era["order"]
        replay_cov_again = http_post("127.0.0.1", port, "/wall/replay", {"plan_id": "cross_museum"})
        assert replay_cov_again["order"] == signed_order

        # 7) 授权兜底：吊销 v1 撤下原件后，它不得进入任何签发成品。
        rev = http_post("127.0.0.1", port, "/wall/authorization/revoke",
                        {"doc_id": removed, "reason": "测试：授权到期"})
        assert removed in [x["doc_id"] for x in rev["revoked"]]
        auth_view = http_get("127.0.0.1", port, "/wall/authorization")
        assert auth_view["revoked_count"] >= 1
        # 布墙时失权件被拦截并上报。
        guarded = http_post("127.0.0.1", port, "/wall/arrange", {
            "plan_id": "era_walk",
            "items": bulk_items + [{"doc_id": removed, "version": "v1"}],
        })
        assert removed in guarded["authorization"]["revoked_blocked"]
        assert all(s["doc_id"] != removed for s in guarded["route"])
        # 客户端即便提交含失权件的定稿，服务端也会剔除并在成品中消失。
        dirty_issue = http_post("127.0.0.1", port, "/wall/issue", {
            "plan_id": "era_walk",
            "route": [{"doc_id": removed, "version": "v1"}]
                      + [{"doc_id": s["doc_id"], "version": s["version"]} for s in r_era["route"][:5]],
        })
        assert removed in [x["doc_id"] for x in dirty_issue["removed_unauthorized"]]
        assert all(s["doc_id"] != removed for s in dirty_issue["route"])
        dirty_replay = http_post("127.0.0.1", port, "/wall/replay",
                                 {"issue_id": dirty_issue["issue_id"]})
        assert all(s["doc_id"] != removed for s in dirty_replay["route"])
        # strict 模式直接拒签。
        try:
            http_post("127.0.0.1", port, "/wall/issue", {
                "plan_id": "era_walk", "strict": True,
                "route": [{"doc_id": removed, "version": "v1"},
                          {"doc_id": r_era["route"][0]["doc_id"],
                           "version": r_era["route"][0]["version"]}],
            })
            raise AssertionError("strict 签发含失权件必须被拒绝")
        except RuntimeError as exc:
            assert "权限兜底" in str(exc) or "400" in str(exc)
        # 恢复授权后可正常使用。
        http_post("127.0.0.1", port, "/wall/authorization/grant", {"doc_id": removed})
        assert http_get("127.0.0.1", port, "/wall/authorization")["revoked_count"] == 0

        # 8) 重启服务：签发顺序与授权台账落盘可复现。
        stop_server(proc)
        proc = start_server(port, data_dir, ledger)
        try:
            replay_after_restart = http_post("127.0.0.1", port, "/wall/replay",
                                             {"issue_id": issue_id})
            assert replay_after_restart["order"] == signed_order
            # 再次吊销并重启，验证授权状态持久。
            http_post("127.0.0.1", port, "/wall/authorization/revoke", {"doc_id": removed})
        finally:
            stop_server(proc)
            proc = None
        proc = start_server(port, data_dir, ledger)
        try:
            assert removed in [x["doc_id"] for x in
                               http_get("127.0.0.1", port, "/wall/authorization")["revoked"]]
            clean = http_post("127.0.0.1", port, "/wall/issue", {
                "plan_id": "cross_museum",
                "route": [{"doc_id": signed_order[0], "version": "v1"}],
            })
            assert all(s["doc_id"] != removed for s in clean["route"])
        finally:
            if proc is not None:
                stop_server(proc)
    finally:
        if proc is not None:
            stop_server(proc)


def test_wall_perf_40k_bulk():
    """4 万候选装载下，百件一口气拖换的双案布墙端到端 <= 600ms。"""
    tmp = tempfile.mkdtemp(prefix="wall-perf-40k-")
    data_dir = os.path.join(tmp, "frozen")
    ledger = os.path.join(tmp, "ledger.jsonl")
    build_frozen_versions(data_dir, n_v1=40000)
    port = free_port()
    proc = start_server(port, data_dir, ledger)
    try:
        cat = http_get("127.0.0.1", port, "/wall/candidates?version=v1&limit=1")
        assert cat["total"] == 40000, cat["total"]
        cand = http_get("127.0.0.1", port, f"/wall/candidates?version=v1&limit={BULK_N}")
        items = [{"doc_id": c["doc_id"], "version": c["version"]} for c in cand["items"]]
        # 预热一次（查询向量缓存等），随后测量“拖换后刷出”的正式耗时。
        http_post("127.0.0.1", port, "/wall/arrange", {"plans": {
            "cross_museum": {"items": items}, "era_walk": {"items": items}}})
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            resp = http_post("127.0.0.1", port, "/wall/arrange", {"plans": {
                "cross_museum": {"items": items}, "era_walk": {"items": items}}}, timeout=30)
            samples.append((time.perf_counter() - t0) * 1000)
            assert set(resp["plans"]) == {"cross_museum", "era_walk"}
            assert resp["plans"]["cross_museum"]["valid"]
            assert resp["plans"]["era_walk"]["valid"]
        worst = max(samples)
        print(f"[wall-perf] 40k candidates, bulk={BULK_N}, arrange HTTP ms samples="
              f"{[round(s, 1) for s in samples]} worst={worst:.1f}")
        assert worst <= PERF_LIMIT_MS, f"百件拖换双案布墙最慢 {worst:.1f}ms > 600ms"
    finally:
        stop_server(proc)


if __name__ == "__main__":
    t0 = time.time()
    test_wall_contract_and_flow()
    print("OK wall contract/flow")
    test_wall_perf_40k_bulk()
    print(f"OK wall perf 40k, elapsed {time.time() - t0:.1f}s")
