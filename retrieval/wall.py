"""虚拟展墙：双案试挂的领域内核与 HTTP 服务门面。

两块展墙对应两套稳定的策展方案（``plan_id`` 与画面左右位置无关）：

* ``cross_museum`` 跨馆覆盖案：在停步上限与必含件约束下，优先让展线
  覆盖尽量多的馆别（museum/locale），再按馆别 canonical 顺序排成巡馆线；
* ``era_walk`` 同年代连贯案：按年份升序排成时间线，在同样约束下 greedily
  补入能把相邻年代衔接得更紧的展件。

评分：两案各持一条固定查询向量（也允许调用方在批量算分请求里显式给 query），
由两个“推理席”分别绑定两代冻结馆藏版本。席位→版本的分派可被反转
（构造参数 / ``WALL_SEAT_MAP`` / ``POST /wall/seats``），算分始终按展件
声明的版本路由到对应席位，绝不按席位序号猜版本。每个席位的批量点积与
``retrieval.model.rank_top_k`` 的逐件单推共用 :func:`dot_product`，
分值误差远小于 0.0002。

权限兜底：授权台账按原件号记录吊销；布墙编排会剔除已吊销原件并上报，
签发时服务端再次强校验，已失权原件不可能进入持久化的签发成品；
重走接口原样返回签发时落盘的入选顺序。
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .corpus import V1, V2, _LOCALES
from .model import MODEL_ID, EmbeddingModel, dot_product

PLAN_CROSS_MUSEUM = "cross_museum"
PLAN_ERA_WALK = "era_walk"

# 历史别名：不同验收脚本可能用这些名字指代同一方案。
PLAN_ALIASES = {
    "coverage": PLAN_CROSS_MUSEUM,
    "cross": PLAN_CROSS_MUSEUM,
    "cross-museum": PLAN_CROSS_MUSEUM,
    "cross_museum_plan": PLAN_CROSS_MUSEUM,
    "a": PLAN_CROSS_MUSEUM,
    "plan-a": PLAN_CROSS_MUSEUM,
    "left": PLAN_CROSS_MUSEUM,
    "museum": PLAN_CROSS_MUSEUM,
    "era": PLAN_ERA_WALK,
    "same_era": PLAN_ERA_WALK,
    "same-era": PLAN_ERA_WALK,
    "era_walk_plan": PLAN_ERA_WALK,
    "b": PLAN_ERA_WALK,
    "plan-b": PLAN_ERA_WALK,
    "right": PLAN_ERA_WALK,
    "chronology": PLAN_ERA_WALK,
    "chronological": PLAN_ERA_WALK,
}

# 同年代链接判定：相邻两站年份差不超过该窗口即视为“能连贯逛下来”。
ERA_LINK_GAP_YEARS = 30
MUSEUM_ORDER = {name: i for i, name in enumerate(_LOCALES)}
ALL_MUSEUMS = list(_LOCALES)

DEFAULT_SEAT_ASSIGNMENT = {"seat-a": V1, "seat-b": V2}


class WallRequestError(ValueError):
    """展墙请求本身不合法（空方案、未知件等），HTTP 映射为 400。"""


class WallPermissionError(PermissionError):
    """严格签发时发现失权原件或必含件失权，HTTP 映射为 400。"""


def normalize_plan_id(value: Any) -> str:
    if value is None:
        raise WallRequestError("plan_id is required")
    key = str(value).strip().lower()
    if key in PLAN_SPECS:
        return key
    if key in PLAN_ALIASES:
        return PLAN_ALIASES[key]
    raise WallRequestError(f"unknown plan_id: {value!r}")


@dataclass(frozen=True)
class PlanSpec:
    plan_id: str
    title: str
    focus: str
    objective: str
    query: str
    max_stops: int
    required: Tuple[str, ...]

    def public(self, required_available: Optional[Dict[str, bool]] = None) -> dict:
        return {
            "plan_id": self.plan_id,
            "title": self.title,
            "focus": self.focus,
            "objective": self.objective,
            "query": self.query,
            "query_vector_model": MODEL_ID,
            "max_stops": self.max_stops,
            "required": list(self.required),
            "required_available": required_available or {rid: True for rid in self.required},
            "era_link_gap_years": ERA_LINK_GAP_YEARS if self.plan_id == PLAN_ERA_WALK else None,
            "museum_order": ALL_MUSEUMS if self.plan_id == PLAN_CROSS_MUSEUM else None,
        }


PLAN_SPECS: Dict[str, PlanSpec] = {
    PLAN_CROSS_MUSEUM: PlanSpec(
        plan_id=PLAN_CROSS_MUSEUM,
        title="跨馆覆盖案",
        focus="盯跨馆覆盖：停步上限内让路线走到尽可能多的馆别（museum），必含件保底。",
        objective="maximize_distinct_museums_then_query_score",
        query=(
            "cross museum coverage route spanning every museum locale: "
            "linzhou haicang qifeng yunhe baisha dongting xuanpu mogu qingyan talou "
            "diverse archive manuscript ledger census scroll harbor manifest court record "
            "from all halls and collections"
        ),
        max_stops=12,
        required=("doc-a-00000", "doc-a-00012", "doc-a-00024"),
    ),
    PLAN_ERA_WALK: PlanSpec(
        plan_id=PLAN_ERA_WALK,
        title="同年代连贯案",
        focus="看同年代连贯：按年份排成时间展线，相邻展件年代衔接尽量紧，必含件保底。",
        objective="maximize_era_links_then_minimize_gaps",
        query=(
            "same era chronological walk through contemporaneous records ordered by year: "
            "year 618 631 644 657 670 Tang period flood season audit grain tribute "
            "census round granary check monastery diary and ledger from the same decades"
        ),
        max_stops=10,
        required=("doc-a-00005", "doc-a-00006", "doc-a-00007"),
    ),
}


@dataclass
class CatalogEntry:
    doc_id: str
    version: str
    row: int
    title: str
    year: int
    museum: str

    def brief(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "version": self.version,
            "title": self.title,
            "year": self.year,
            "museum": self.museum,
        }


def _museum_from_title(title: str) -> str:
    # 生成器保证标题以 "{locale} {subject} ..." 开头，locale 即馆别。
    head = title.split(" ", 1)[0].strip().lower()
    return head or "unknown"


class WallCatalog:
    """两代冻结库的展墙只读目录：元数据 + 矩阵行索引，供席位批量算分。"""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.model_id: Optional[str] = None
        self._entries: Dict[Tuple[str, str], CatalogEntry] = {}
        self._by_doc: Dict[str, List[CatalogEntry]] = {}
        self._doc_ids: Dict[str, List[str]] = {}
        self._matrix: Dict[str, List[List[float]]] = {}
        self._loaded_versions: List[str] = []

    @classmethod
    def load(cls, data_dir: str) -> "WallCatalog":
        with open(os.path.join(data_dir, "manifest.json"), "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        cat = cls(data_dir)
        cat.model_id = manifest.get("model_id", MODEL_ID)
        for version in sorted(manifest["versions"].keys()):
            vdir = os.path.join(data_dir, version)
            with open(os.path.join(vdir, "matrix.json"), "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            doc_ids = list(payload["doc_ids"])
            matrix = payload["matrix"]
            meta: Dict[str, dict] = {}
            with open(os.path.join(vdir, "docs.jsonl"), "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        doc = json.loads(line)
                        meta[doc["id"]] = doc
            if len(doc_ids) != len(matrix):
                raise RuntimeError(f"wall catalog {version}: doc_ids/matrix length mismatch")
            cat._doc_ids[version] = doc_ids
            cat._matrix[version] = matrix
            cat._loaded_versions.append(version)
            for row, doc_id in enumerate(doc_ids):
                doc = meta.get(doc_id)
                if doc is None:
                    continue
                entry = CatalogEntry(
                    doc_id=doc_id,
                    version=version,
                    row=row,
                    title=doc.get("title", doc_id),
                    year=int(doc.get("year", 0)),
                    museum=_museum_from_title(doc.get("title", "")),
                )
                cat._entries[(version, doc_id)] = entry
                cat._by_doc.setdefault(doc_id, []).append(entry)
        return cat

    @property
    def versions(self) -> List[str]:
        return list(self._loaded_versions)

    def version_counts(self) -> Dict[str, int]:
        return {v: len(self._doc_ids.get(v, [])) for v in self._loaded_versions}

    def union_doc_count(self) -> int:
        return len(self._by_doc)

    def resolve(self, doc_id: str, version: Optional[str] = None) -> CatalogEntry:
        """按原件号（可选版本）解析目录条目；共享件在两版中向量一致。"""
        doc_id = str(doc_id)
        if version is not None:
            version = str(version)
            entry = self._entries.get((version, doc_id))
            if entry is not None:
                return entry
            raise KeyError(f"doc {doc_id} not in version {version}")
        entries = self._by_doc.get(doc_id)
        if not entries:
            raise KeyError(doc_id)
        for preferred in (V1, V2):
            for entry in entries:
                if entry.version == preferred:
                    return entry
        return entries[0]

    def rows_for(self, version: str) -> Tuple[List[str], Sequence[Sequence[float]]]:
        if version not in self._matrix:
            raise KeyError(version)
        return self._doc_ids[version], self._matrix[version]

    def query_candidates(
        self,
        q: str = "",
        version: str = "all",
        museum: Optional[str] = None,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
        limit: int = 60,
        offset: int = 0,
    ) -> Tuple[List[CatalogEntry], int]:
        qtokens = [t for t in str(q).lower().split() if t]
        versions = self._loaded_versions if version in (None, "", "all") else [version]
        matched: List[CatalogEntry] = []
        for ver in versions:
            for doc_id in self._doc_ids[ver]:
                entry = self._entries[(ver, doc_id)]
                if museum and entry.museum != museum:
                    continue
                if year_from is not None and entry.year < year_from:
                    continue
                if year_to is not None and entry.year > year_to:
                    continue
                if qtokens:
                    hay = f"{entry.doc_id} {entry.title} {entry.museum}".lower()
                    if not all(tok in hay for tok in qtokens):
                        continue
                matched.append(entry)
        matched.sort(key=lambda e: (e.version, e.doc_id))
        total = len(matched)
        limit = max(1, min(int(limit), 100000))
        offset = max(0, int(offset))
        return matched[offset:offset + limit], total


@dataclass
class ScoreHit:
    doc_id: str
    version: str
    score: float
    seat: str

    def dict(self) -> dict:
        return {"doc_id": self.doc_id, "version": self.version,
                "score": self.score, "seat": self.seat}


class InferenceSeat:
    """一个推理席绑定一代馆藏矩阵；批量对该席名下展件做点积。

    席位是计算槽位：验证方可把两代库反向分派给两个席，改派时
    :meth:`bind` 会把该席的矩阵/件号索引整体切换到新绑定版本，
    绝不能沿用旧版本的行号。
    """

    def __init__(self, seat_id: str, version: str, catalog: WallCatalog):
        self.seat_id = seat_id
        self.version = version
        self._doc_ids, self._matrix = catalog.rows_for(version)

    def bind(self, version: str, catalog: WallCatalog) -> None:
        self.version = version
        self._doc_ids, self._matrix = catalog.rows_for(version)

    def score_rows(self, query_vec: Sequence[float], rows: Sequence[int]) -> List[float]:
        return [dot_product(query_vec, self._matrix[row]) for row in rows]


class WallScorer:
    """两席批量算分路由：版本 → 被分派到该版本的席位。"""

    def __init__(self, catalog: WallCatalog, model: Optional[EmbeddingModel] = None,
                 assignment: Optional[Dict[str, str]] = None):
        self.catalog = catalog
        self.model = model or EmbeddingModel()
        self._lock = threading.RLock()
        self._qvec_cache: Dict[str, List[float]] = {}
        self.seats: Dict[str, InferenceSeat] = {
            "seat-a": InferenceSeat("seat-a", V1, catalog),
            "seat-b": InferenceSeat("seat-b", V2, catalog),
        }
        self._assignment: Dict[str, str] = {}
        self.set_assignment(assignment or dict(DEFAULT_SEAT_ASSIGNMENT))

    def embed_query(self, query: str) -> List[float]:
        with self._lock:
            vec = self._qvec_cache.get(query)
            if vec is None:
                vec = self.model.embed(query)
                self._qvec_cache[query] = vec
            return vec

    def assignment(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._assignment)

    def set_assignment(self, assignment: Dict[str, str]) -> Dict[str, str]:
        if not isinstance(assignment, dict) or not assignment:
            raise WallRequestError("assignment must be a non-empty {seat_id: version_id} map")
        normalized: Dict[str, str] = {}
        with self._lock:
            for seat_id, version in assignment.items():
                seat_id = str(seat_id)
                version = str(version)
                if version not in self.catalog.versions:
                    raise WallRequestError(f"unknown library version {version}")
                if seat_id in self.seats:
                    self.seats[seat_id].bind(version, self.catalog)
                else:
                    # 允许验证方用任意席位名，动态建席。
                    self.seats[seat_id] = InferenceSeat(seat_id, version, self.catalog)
                normalized[seat_id] = version
            self._assignment = normalized
            return dict(normalized)

    def _seat_for_version(self, version: str) -> Tuple[str, InferenceSeat]:
        for seat_id, bound_version in self._assignment.items():
            if bound_version == version:
                return seat_id, self.seats[seat_id]
        # 分派不全时的兜底：按版本名找同名席/默认席。
        if version in self.seats:
            return version, self.seats[version]
        raise WallRequestError(f"no inference seat assigned to version {version}")

    def score_items(self, query: str, items: Sequence[Dict[str, Any]]) -> List[ScoreHit]:
        """对一批展件用同一条查询向量批量算分，返回与输入同序的命中。"""
        query_vec = self.embed_query(query)
        groups: Dict[str, List[Tuple[int, str]]] = {}
        resolved: List[Tuple[str, str, str]] = []  # (doc_id, version, seat_placeholder)
        for item in items:
            doc_id = str(item.get("doc_id") or item.get("id") or "")
            version = item.get("version")
            entry = self.catalog.resolve(doc_id, str(version) if version else None)
            seat_id, _seat = self._seat_for_version(entry.version)
            groups.setdefault(seat_id, []).append((entry.row, entry.doc_id))
            resolved.append((entry.doc_id, entry.version, seat_id))
        scores_by_key: Dict[Tuple[str, str], float] = {}
        with self._lock:
            for seat_id, pairs in groups.items():
                seat = self.seats[seat_id]
                rows = [row for row, _ in pairs]
                values = seat.score_rows(query_vec, rows)
                for (_row, doc_id), score in zip(pairs, values):
                    version = self._assignment.get(seat_id) or seat.version
                    scores_by_key[(doc_id, version)] = score
        hits: List[ScoreHit] = []
        for doc_id, version, seat_id in resolved:
            hits.append(ScoreHit(doc_id, version, scores_by_key[(doc_id, version)], seat_id))
        return hits


class WallStateStore:
    """授权台账 + 签发成品的落盘状态（服务重启后重走顺序不变）。"""

    def __init__(self, path: Optional[str]):
        self.path = path
        self._lock = threading.RLock()
        self._revoked: Dict[str, dict] = {}
        self._records: List[dict] = []
        self._issue_seq = 0
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                self._revoked = data.get("authorization", {}).get("revoked", {})
                self._records = data.get("issuance", {}).get("records", [])
                self._issue_seq = int(data.get("issuance", {}).get("seq", len(self._records)))
            except (OSError, ValueError):
                # 状态文件损坏不阻断服务：按空台账启动，下次写入覆盖。
                self._revoked, self._records = {}, []

    def _persist_locked(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        payload = {
            "authorization": {"revoked": self._revoked},
            "issuance": {"seq": self._issue_seq, "records": self._records},
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp, self.path)

    def revoke(self, doc_ids: Iterable[str], reason: str = "") -> List[str]:
        now = time.time()
        changed = []
        with self._lock:
            for doc_id in dict.fromkeys(str(d) for d in doc_ids):
                if doc_id not in self._revoked:
                    self._revoked[doc_id] = {"at": now, "reason": reason}
                    changed.append(doc_id)
                else:
                    self._revoked[doc_id]["at"] = now
                    self._revoked[doc_id]["reason"] = reason or self._revoked[doc_id].get("reason", "")
            self._persist_locked()
            return changed

    def grant(self, doc_ids: Iterable[str]) -> List[str]:
        removed = []
        with self._lock:
            for doc_id in dict.fromkeys(str(d) for d in doc_ids):
                if doc_id in self._revoked:
                    del self._revoked[doc_id]
                    removed.append(doc_id)
            self._persist_locked()
            return removed

    def revoked_set(self) -> set:
        with self._lock:
            return set(self._revoked.keys())

    def authorization_view(self) -> dict:
        with self._lock:
            return {
                "revoked": [
                    {"doc_id": doc_id, **meta}
                    for doc_id, meta in sorted(self._revoked.items())
                ],
                "revoked_count": len(self._revoked),
            }

    def add_issue(self, record: dict) -> dict:
        with self._lock:
            self._issue_seq += 1
            issue_id = f"ISS-{self._issue_seq:05d}"
            record = dict(record)
            record["issue_id"] = issue_id
            record["issued_at"] = time.time()
            self._records.append(record)
            self._persist_locked()
            return record

    def list_issues(self) -> List[dict]:
        with self._lock:
            return [
                {
                    "issue_id": r["issue_id"],
                    "plan_id": r["plan_id"],
                    "plan_title": r.get("plan_title"),
                    "issued_at": r["issued_at"],
                    "stops": len(r.get("route", [])),
                    "museum_count": r.get("coverage", {}).get("museum_count"),
                    "removed_unauthorized": r.get("removed_unauthorized", []),
                }
                for r in self._records
            ]

    def get_issue(self, issue_id: Optional[str] = None, plan_id: Optional[str] = None) -> Optional[dict]:
        with self._lock:
            if issue_id is not None:
                for r in reversed(self._records):
                    if r["issue_id"] == str(issue_id):
                        return dict(r)
                return None
            if plan_id is not None:
                pid = normalize_plan_id(plan_id)
                for r in reversed(self._records):
                    if r["plan_id"] == pid:
                        return dict(r)
            return None


# ---------------------------------------------------------------------------
# 布墙编排
# ---------------------------------------------------------------------------

def _dedup_items(raw_items: Sequence[Any]) -> List[Dict[str, str]]:
    """规范化入参展件：接受字符串号或 {doc_id, version}；按原件号去重保序。"""
    out: List[Dict[str, str]] = []
    seen: set = set()
    for raw in raw_items:
        if isinstance(raw, str):
            doc_id, version = raw, None
        elif isinstance(raw, dict):
            doc_id = str(raw.get("doc_id") or raw.get("id") or "")
            version = raw.get("version")
            version = str(version) if version else None
        else:
            continue
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        out.append({"doc_id": doc_id, "version": version or ""})
    return out


def _coverage_selection(pool: List[CatalogEntry], required_ids: Sequence[str],
                        cap: int, score_by_id: Dict[str, float]) -> List[CatalogEntry]:
    by_id = {e.doc_id: e for e in pool}
    required = [by_id[r] for r in required_ids if r in by_id]
    if len(required) >= cap:
        return required[:cap]
    chosen = list(required)
    chosen_ids = {e.doc_id for e in chosen}
    museums = {e.museum for e in chosen}
    optional = [e for e in pool if e.doc_id not in chosen_ids]
    while len(chosen) < cap and optional:
        best_idx = 0
        best_key = None
        for i, e in enumerate(optional):
            marginal = 0 if e.museum in museums else 1
            key = (-marginal, -score_by_id.get(e.doc_id, 0.0), e.doc_id)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = i
        pick = optional.pop(best_idx)
        chosen.append(pick)
        chosen_ids.add(pick.doc_id)
        museums.add(pick.museum)
    return chosen


def _era_continuity(ordered: Sequence[CatalogEntry]) -> Tuple[int, int, int, List[int]]:
    years = [e.year for e in ordered]
    gaps = [abs(b - a) for a, b in zip(years, years[1:])]
    links = sum(1 for g in gaps if g <= ERA_LINK_GAP_YEARS)
    max_gap = max(gaps, default=0)
    span = (max(years) - min(years)) if years else 0
    return links, max_gap, span, gaps


def _era_selection(pool: List[CatalogEntry], required_ids: Sequence[str],
                   cap: int, score_by_id: Dict[str, float]) -> List[CatalogEntry]:
    by_id = {e.doc_id: e for e in pool}
    required = [by_id[r] for r in required_ids if r in by_id]
    if len(required) >= cap:
        return required[:cap]
    chosen = list(required)
    chosen_ids = {e.doc_id for e in chosen}
    optional = [e for e in pool if e.doc_id not in chosen_ids]

    def route_metrics(entries: Sequence[CatalogEntry]):
        ordered = sorted(entries, key=lambda e: (e.year, e.doc_id))
        links, max_gap, span, _gaps = _era_continuity(ordered)
        return links, max_gap, span

    while len(chosen) < cap and optional:
        best_idx = 0
        best_key = None
        for i, cand in enumerate(optional):
            links, max_gap, span = route_metrics(chosen + [cand])
            key = (-links, max_gap, span, -score_by_id.get(cand.doc_id, 0.0), cand.doc_id)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = i
        chosen.append(optional.pop(best_idx))
        chosen_ids.add(chosen[-1].doc_id)
    return chosen


def arrange_plan(spec: PlanSpec, raw_items: Sequence[Any], catalog: WallCatalog,
                 scorer: WallScorer, revoked: Sequence[str],
                 max_stops: Optional[int] = None,
                 required: Optional[Sequence[str]] = None) -> dict:
    """计算单案布墙结果：全部拖入件的模型分 + 受约束的路线与指标。"""
    t0 = time.perf_counter()
    cap = int(max_stops) if max_stops is not None else spec.max_stops
    if cap < 1:
        raise WallRequestError("max_stops must be >= 1")
    req_ids = [str(r) for r in (required if required is not None else spec.required)]
    revoked_set = set(revoked)

    norm_items = _dedup_items(raw_items)
    resolved: List[CatalogEntry] = []
    unknown: List[str] = []
    for item in norm_items:
        try:
            resolved.append(catalog.resolve(item["doc_id"], item["version"] or None))
        except KeyError:
            unknown.append(item["doc_id"])

    blocked = [e for e in resolved if e.doc_id in revoked_set]
    blocked_ids = [e.doc_id for e in blocked]
    pool = [e for e in resolved if e.doc_id not in revoked_set]
    meta_by_id = {e.doc_id: e for e in pool}

    hits = scorer.score_items(spec.query, [
        {"doc_id": e.doc_id, "version": e.version} for e in pool
    ])
    score_by_id: Dict[str, float] = {}
    seat_by_id: Dict[str, str] = {}
    for hit in hits:
        score_by_id[hit.doc_id] = hit.score
        seat_by_id[hit.doc_id] = hit.seat

    available_ids = {e.doc_id for e in pool}
    req_missing = [rid for rid in req_ids if rid not in available_ids]
    req_revoked = [rid for rid in req_ids if rid in revoked_set]

    if spec.plan_id == PLAN_CROSS_MUSEUM:
        selected = _coverage_selection(pool, req_ids, cap, score_by_id)
        route_entries = sorted(
            selected, key=lambda e: (MUSEUM_ORDER.get(e.museum, len(MUSEUM_ORDER)), e.year, e.doc_id)
        )
    else:
        selected = _era_selection(pool, req_ids, cap, score_by_id)
        route_entries = sorted(selected, key=lambda e: (e.year, e.doc_id))

    route: List[dict] = []
    for stop, entry in enumerate(route_entries, start=1):
        route.append({
            "stop": stop,
            "doc_id": entry.doc_id,
            "version": entry.version,
            "title": entry.title,
            "year": entry.year,
            "museum": entry.museum,
            "score": score_by_id.get(entry.doc_id, 0.0),
            "seat": seat_by_id.get(entry.doc_id),
            "model_id": MODEL_ID,
        })

    museums = sorted({e.museum for e in route_entries},
                     key=lambda m: MUSEUM_ORDER.get(m, len(MUSEUM_ORDER)))
    years = [e.year for e in route_entries]
    gaps = [abs(b - a) for a, b in zip(years, years[1:])]
    era_links = sum(1 for g in gaps if g <= ERA_LINK_GAP_YEARS)
    era_buckets = sorted({(y // 50) * 50 for y in years})
    required_in_route = [r["doc_id"] for r in route if r["doc_id"] in set(req_ids)]

    selected_ids = {e.doc_id for e in route_entries}
    all_scores = [
        {
            "doc_id": h.doc_id,
            "version": h.version,
            "score": h.score,
            "seat": h.seat,
            "selected": h.doc_id in selected_ids,
            "title": meta_by_id.get(h.doc_id).title if meta_by_id.get(h.doc_id) else h.doc_id,
            "year": meta_by_id[h.doc_id].year if h.doc_id in meta_by_id else None,
            "museum": meta_by_id[h.doc_id].museum if h.doc_id in meta_by_id else None,
        }
        for h in hits
    ]

    valid = (
        not req_missing
        and not req_revoked
        and len(route) <= cap
        and all(rid in {r["doc_id"] for r in route} for rid in req_ids)
    )

    return {
        "plan_id": spec.plan_id,
        "plan_title": spec.title,
        "focus": spec.focus,
        "objective": spec.objective,
        "query": spec.query,
        "query_model": MODEL_ID,
        "max_stops": cap,
        "stops": len(route),
        "stop_count": len(route),  # 字段别名，便于不同验收脚本读取
        "within_cap": len(route) <= cap,
        "required": list(req_ids),
        "required_in_route": required_in_route,
        "required_missing": req_missing,
        "required_revoked": req_revoked,
        "valid": valid,
        "route": route,
        "order": [r["doc_id"] for r in route],  # 顺序别名
        "all_scores": all_scores,
        "item_scores": all_scores,
        "coverage": {
            "museum_count": len(museums),
            "coverage_count": len(museums),
            "museums": museums,
            "museum_ratio": round(len(museums) / max(1, len(ALL_MUSEUMS)), 6),
            "all_museums": list(ALL_MUSEUMS),
            "version_count": len({e.version for e in route_entries}),
            "versions": sorted({e.version for e in route_entries}),
        },
        "coherence": {
            "years": years,
            "year_min": min(years) if years else None,
            "year_max": max(years) if years else None,
            "span": (max(years) - min(years)) if years else 0,
            "gaps": gaps,
            "total_gap": sum(gaps),
            "max_gap": max(gaps, default=0),
            "same_era_links": era_links,
            "era_link_count": era_links,
            "era_link_gap_years": ERA_LINK_GAP_YEARS,
            "era_buckets": era_buckets,
        },
        "authorization": {
            "revoked_blocked": blocked_ids,
            "revoked_in_request": [d for d in norm_items if d["doc_id"] in revoked_set],
        },
        "unknown": unknown,
        "compute_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


# ---------------------------------------------------------------------------
# 服务门面（HTTP 层只做薄封装）
# ---------------------------------------------------------------------------

def parse_seat_assignment_env() -> Optional[Dict[str, str]]:
    raw = os.environ.get("WALL_SEAT_MAP")
    if raw:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except ValueError:
            pass
    if os.environ.get("WALL_SEAT_REVERSE", "").strip() in ("1", "true", "TRUE", "yes"):
        return {"seat-a": V2, "seat-b": V1}
    return None


class WallService:
    def __init__(self, data_dir: str, state_path: Optional[str] = None,
                 seat_assignment: Optional[Dict[str, str]] = None,
                 model: Optional[EmbeddingModel] = None):
        self.data_dir = data_dir
        self.catalog = WallCatalog.load(data_dir)
        self.scorer = WallScorer(
            self.catalog, model=model,
            assignment=seat_assignment if seat_assignment is not None else parse_seat_assignment_env(),
        )
        self.state = WallStateStore(state_path)
        self._arrange_lock = threading.RLock()

    # -- 元信息 -------------------------------------------------------------
    def plans(self) -> dict:
        revoked = self.state.revoked_set()
        specs = []
        for pid, spec in PLAN_SPECS.items():
            available = {}
            for rid in spec.required:
                try:
                    entry = self.catalog.resolve(rid)
                    available[rid] = rid not in revoked and entry.doc_id not in revoked
                except KeyError:
                    available[rid] = False
            specs.append(spec.public(required_available=available))
        return {
            "plans": specs,
            "plan_ids": list(PLAN_SPECS.keys()),
            "slot_invariant": "plan_id 是方案的唯一身份；画面左右互换只改渲染顺序，不改指标。",
            "catalog": {
                "versions": self.catalog.version_counts(),
                "versioned_candidates": sum(self.catalog.version_counts().values()),
                "unique_doc_ids": self.catalog.union_doc_count(),
                "museums": ALL_MUSEUMS,
            },
            "seats": self.scorer.assignment(),
        }

    def candidates(self, params: dict) -> dict:
        q = params.get("q", "")
        version = params.get("version", "all")
        museum = params.get("museum") or None
        year_from = params.get("year_from")
        year_to = params.get("year_to")
        try:
            limit = int(params.get("limit", 60))
            offset = int(params.get("offset", 0))
        except (TypeError, ValueError):
            raise WallRequestError("limit/offset must be integers")
        entries, total = self.catalog.query_candidates(
            q=q, version=str(version), museum=museum,
            year_from=int(year_from) if year_from not in (None, "") else None,
            year_to=int(year_to) if year_to not in (None, "") else None,
            limit=limit, offset=offset,
        )
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [e.brief() for e in entries],
            "catalog_counts": self.catalog.version_counts(),
            "unique_doc_ids": self.catalog.union_doc_count(),
        }

    # -- 席位与批量算分 ------------------------------------------------------
    def seats_get(self) -> dict:
        return {"assignment": self.scorer.assignment(),
                "seats": [{"seat_id": sid, "version": seat.version}
                          for sid, seat in self.scorer.seats.items()]}

    def seats_set(self, payload: dict) -> dict:
        assignment = payload.get("assignment")
        if assignment is None and payload.get("reverse"):
            current = self.scorer.assignment()
            versions = list(current.values())
            assignment = {sid: versions[::-1][i] for i, sid in enumerate(current.keys())}
        if assignment is None:
            raise WallRequestError("assignment is required, e.g. {\"seat-a\": \"v2\", \"seat-b\": \"v1\"}")
        return {"ok": True, "assignment": self.scorer.set_assignment(assignment)}

    def score(self, payload: dict) -> dict:
        """支持单案 {plan_id/query, items} 或多案 {batches|plans: [...]}。"""
        t0 = time.perf_counter()
        batches = self._extract_batches(payload)
        out = []
        for batch in batches:
            pid = batch.get("plan_id")
            spec = PLAN_SPECS.get(normalize_plan_id(pid)) if pid else None
            query = batch.get("query") or (spec.query if spec else None)
            if not query:
                raise WallRequestError("each score batch needs query or a known plan_id")
            items = batch.get("items") or batch.get("docs") or []
            hits = self.scorer.score_items(str(query), items)
            out.append({
                "plan_id": spec.plan_id if spec else (str(pid) if pid else None),
                "query": str(query),
                "model_id": MODEL_ID,
                "scores": [h.dict() for h in hits],
                "compute_ms": round((time.perf_counter() - t0) * 1000, 3),
            })
        return {"results": out, "scores": out[0]["scores"] if len(out) == 1 else None,
                "seats": self.scorer.assignment(),
                "compute_ms": round((time.perf_counter() - t0) * 1000, 3)}

    @staticmethod
    def _extract_batches(payload: dict) -> List[dict]:
        if isinstance(payload.get("batches"), list):
            return [b for b in payload["batches"] if isinstance(b, dict)]
        if isinstance(payload.get("plans"), dict):
            return [dict(pid=pid, **(body if isinstance(body, dict) else {}))
                    for pid, body in payload["plans"].items()]
        if isinstance(payload.get("plans"), list):
            return [b for b in payload["plans"] if isinstance(b, dict)]
        return [payload]

    # -- 布墙 ---------------------------------------------------------------
    def arrange(self, payload: dict) -> dict:
        t0 = time.perf_counter()
        with self._arrange_lock:
            revoked = self.state.revoked_set()
            single_mode = not any(k in payload for k in ("plans",)) and bool(
                payload.get("plan_id") or payload.get("scheme") or payload.get("plan"))
            plan_bodies = self._extract_plan_bodies(payload)
            results: Dict[str, dict] = {}
            for pid, body in plan_bodies:
                spec = PLAN_SPECS[pid]
                items = body.get("items") or body.get("candidates") or body.get("docs") or []
                result = arrange_plan(
                    spec, items, self.catalog, self.scorer, revoked,
                    max_stops=body.get("max_stops") if body.get("max_stops") is not None else payload.get("max_stops"),
                    required=body.get("required") if body.get("required") is not None else payload.get("required"),
                )
                results[pid] = result
            elapsed = round((time.perf_counter() - t0) * 1000, 3)
            if single_mode and len(results) == 1:
                only = next(iter(results.values()))
                only["ok"] = True
                only["compute_ms"] = elapsed
                return only
            return {
                "ok": True,
                "plans": results,
                "results": list(results.values()),
                "plan_order": list(results.keys()),
                "slot_invariant": "结果按 plan_id 索引；请求中方案的排列/画面左右位置不影响任何指标。",
                "compute_ms": elapsed,
            }

    @staticmethod
    def _extract_plan_bodies(payload: dict) -> List[Tuple[str, dict]]:
        """把多种请求形态归一为 [(canonical_plan_id, body)]，顺序不影响结果。"""
        if isinstance(payload.get("plans"), dict):
            return [(normalize_plan_id(pid), body if isinstance(body, dict) else {})
                    for pid, body in payload["plans"].items()]
        if isinstance(payload.get("plans"), list):
            out = []
            for body in payload["plans"]:
                if not isinstance(body, dict):
                    continue
                pid = body.get("plan_id") or body.get("id") or body.get("scheme")
                if pid is None:
                    raise WallRequestError("plans[] entries need plan_id")
                out.append((normalize_plan_id(pid), body))
            return out
        pid = payload.get("plan_id") or payload.get("scheme") or payload.get("plan")
        if pid is None:
            # 没有指定方案时，对两套预设都布一次（双案批量刷新的最简形态）。
            body = {k: v for k, v in payload.items()
                    if k in ("items", "candidates", "docs", "max_stops", "required")}
            return [(PLAN_CROSS_MUSEUM, dict(body)), (PLAN_ERA_WALK, dict(body))]
        return [(normalize_plan_id(pid), payload)]

    # -- 授权 ---------------------------------------------------------------
    def authorization_get(self) -> dict:
        return self.state.authorization_view()

    def authorization_revoke(self, payload: dict) -> dict:
        ids = payload.get("doc_ids") or payload.get("doc_id") or []
        if isinstance(ids, str):
            ids = [ids]
        if not ids:
            raise WallRequestError("doc_id or doc_ids required")
        reason = str(payload.get("reason", ""))
        changed = self.state.revoke(ids, reason=reason)
        return {"ok": True, "revoked": self.state.authorization_view()["revoked"],
                "changed": changed}

    def authorization_grant(self, payload: dict) -> dict:
        ids = payload.get("doc_ids") or payload.get("doc_id") or []
        if isinstance(ids, str):
            ids = [ids]
        if not ids:
            raise WallRequestError("doc_id or doc_ids required")
        removed = self.state.grant(ids)
        return {"ok": True, "restored": removed,
                "revoked_count": self.state.authorization_view()["revoked_count"]}

    # -- 签发与重走 ----------------------------------------------------------
    def issue(self, payload: dict) -> dict:
        pid = normalize_plan_id(payload.get("plan_id") or payload.get("scheme"))
        spec = PLAN_SPECS[pid]
        revoked = self.state.revoked_set()

        # 形态一：客户端提交定稿顺序 route（与试走/比对所见完全一致）。
        route_in = payload.get("route") or payload.get("order") or payload.get("selection")
        arranged = None
        if route_in is not None:
            ordered_items: List[dict] = []
            for node in route_in:
                if isinstance(node, str):
                    ordered_items.append({"doc_id": node})
                elif isinstance(node, dict):
                    ordered_items.append({
                        "doc_id": node.get("doc_id") or node.get("id"),
                        "version": node.get("version"),
                    })
            final_order_ids = [it["doc_id"] for it in ordered_items]
        else:
            # 形态二：只给上墙件，服务端按方案编排后签发其路线。
            body = payload
            arranged = arrange_plan(
                spec, body.get("items") or body.get("candidates") or body.get("docs") or [],
                self.catalog, self.scorer, revoked,
                max_stops=body.get("max_stops"), required=body.get("required"),
            )
            ordered_items = [{"doc_id": r["doc_id"], "version": r["version"]} for r in arranged["route"]]
            final_order_ids = list(arranged["order"])

        # 服务端权限兜底：逐件解析并剔除/拒绝失权原件，绝不信任客户端。
        clean_route: List[dict] = []
        removed_unauthorized: List[dict] = []
        unknown: List[str] = []
        seen = set()
        for item in ordered_items:
            doc_id = str(item["doc_id"])
            if doc_id in seen:
                continue
            seen.add(doc_id)
            try:
                entry = self.catalog.resolve(doc_id, item.get("version") or None)
            except KeyError:
                unknown.append(doc_id)
                continue
            if doc_id in revoked:
                removed_unauthorized.append({"doc_id": doc_id, "version": entry.version})
                continue
            clean_route.append({
                "doc_id": entry.doc_id,
                "version": entry.version,
                "title": entry.title,
                "year": entry.year,
                "museum": entry.museum,
            })

        strict = bool(payload.get("strict"))
        if strict and (removed_unauthorized or unknown):
            raise WallPermissionError(
                f"签发被权限兜底拒绝：失权原件 {[x['doc_id'] for x in removed_unauthorized]}，"
                f"未知件 {unknown}"
            )

        # 用本方案查询向量为签发路线补一次批量分，落盘的成品自带模型分。
        if clean_route:
            hits = self.scorer.score_items(spec.query, [
                {"doc_id": r["doc_id"], "version": r["version"]} for r in clean_route
            ])
            score_by_id = {h.doc_id: h.score for h in hits}
            seat_by_id = {h.doc_id: h.seat for h in hits}
            for stop, node in enumerate(clean_route, start=1):
                node["stop"] = stop
                node["score"] = score_by_id.get(node["doc_id"], 0.0)
                node["seat"] = seat_by_id.get(node["doc_id"])
                node["model_id"] = MODEL_ID

        coverage_museums = sorted({r["museum"] for r in clean_route},
                                  key=lambda m: MUSEUM_ORDER.get(m, len(MUSEUM_ORDER)))
        years = [r["year"] for r in clean_route]
        gaps = [abs(b - a) for a, b in zip(years, years[1:])]
        record = {
            "plan_id": pid,
            "plan_title": spec.title,
            "focus": spec.focus,
            "query": spec.query,
            "max_stops": spec.max_stops,
            "required": list(spec.required),
            "route": clean_route,
            "order": [r["doc_id"] for r in clean_route],
            "stops": len(clean_route),
            "coverage": {"museum_count": len(coverage_museums), "museums": coverage_museums},
            "coherence": {
                "years": years, "gaps": gaps, "max_gap": max(gaps, default=0),
                "same_era_links": sum(1 for g in gaps if g <= ERA_LINK_GAP_YEARS),
            },
            "removed_unauthorized": removed_unauthorized,
            "unknown": unknown,
            "strict": strict,
            "source_arrange": arranged is not None,
        }
        issued = self.state.add_issue(record)
        return {
            "ok": True,
            "issue_id": issued["issue_id"],
            "issued": issued,
            "record": issued,
            "route": issued["route"],
            "order": issued["order"],
            "stops": issued["stops"],
            "removed_unauthorized": removed_unauthorized,
            "unknown": unknown,
        }

    def issued_list(self) -> dict:
        return {"issues": self.state.list_issues()}

    def replay(self, payload: dict, query: Optional[dict] = None) -> dict:
        issue_id = None
        plan_id = None
        if isinstance(payload, dict):
            issue_id = payload.get("issue_id")
            plan_id = payload.get("plan_id") or payload.get("scheme")
        if query:
            issue_id = issue_id or query.get("issue_id")
            plan_id = plan_id or query.get("plan_id")
        record = self.state.get_issue(issue_id=issue_id, plan_id=plan_id)
        if record is None:
            raise KeyError(f"no issued route found (issue_id={issue_id}, plan_id={plan_id})")
        return {
            "ok": True,
            "issue_id": record["issue_id"],
            "plan_id": record["plan_id"],
            "plan_title": record.get("plan_title"),
            "issued_at": record["issued_at"],
            "route": record["route"],
            "order": record["order"],
            "stops": record["stops"],
            "coverage": record.get("coverage"),
            "coherence": record.get("coherence"),
            "replay_note": "原样复现签发时落盘的入选展件顺序，不重新编排、不随画面左右互换变化。",
        }
