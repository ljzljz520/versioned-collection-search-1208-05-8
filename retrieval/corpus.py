"""两代冻结候选库的构建与落盘读取。

版本差异（由固定种子生成，可复现）：
  v2 = v1 撤下 1 件 + 新增 3 件。
每版各自冻结为原件流水（docs.jsonl）与特征矩阵（matrix.json），
矩阵只在该版被驻留时读入内存，卸载后即释放。
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, Iterator, List, Optional, Sequence

from .model import MODEL_ID, EmbeddingModel

V1 = "v1"
V2 = "v2"

_SUBJECTS = [
    "archive manuscript", "ledger entry", "field survey", "court record",
    "trade ledger", "temple inscription", "harbor manifest", "land deed",
    "census scroll", "customs note", "mint register", "monastery diary",
]
_LOCALES = [
    "linzhou", "haicang", "qifeng", "yunhe", "baisha", "dongting",
    "xuanpu", "mogu", "qingyan", "talou",
]
_EVENTS = [
    "flood season audit", "grain tribute", "salt quota", "ferry crossing",
    "boundary dispute", "silk shipment", "copper coinage", "granary check",
    "toll settlement", "temple donation", "irrigation repair", "census round",
]


def _make_doc(rng, index: int, tag: str) -> Dict[str, str]:
    subject = _SUBJECTS[index % len(_SUBJECTS)]
    locale = _LOCALES[(index // len(_SUBJECTS)) % len(_LOCALES)]
    event = _EVENTS[(index * 7 + 3) % len(_EVENTS)]
    year = 618 + (index * 13) % 290
    doc_id = f"doc-{tag}-{index:05d}"
    title = f"{locale} {subject} on {event}"
    text = (
        f"{title}. year {year} record from {locale}; "
        f"{event} cross-checked against the {subject} batch {index}; "
        f"witness notation {locale}-{index % 97} retained in the frozen stack."
    )
    return {"id": doc_id, "title": title, "text": text, "year": year}


def build_frozen_versions(base_dir: str, n_v1: int = 900, seed: int = 7711) -> Dict[str, Dict[str, object]]:
    rng = random.Random(seed)
    model = EmbeddingModel()
    os.makedirs(base_dir, exist_ok=True)

    v1_docs = [_make_doc(rng, i, "a") for i in range(n_v1)]
    removed = v1_docs[n_v1 // 2]
    v2_kept = [d for d in v1_docs if d["id"] != removed["id"]]
    added = [_make_doc(rng, n_v1 + i, "b") for i in range(3)]
    v2_docs = v2_kept + added

    specs: Dict[str, Dict[str, object]] = {}
    for version, docs in ((V1, v1_docs), (V2, v2_docs)):
        vdir = os.path.join(base_dir, version)
        os.makedirs(vdir, exist_ok=True)
        with open(os.path.join(vdir, "docs.jsonl"), "w", encoding="utf-8") as fh:
            for doc in docs:
                fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
        doc_ids = [d["id"] for d in docs]
        matrix = [model.embed(d["title"] + " " + d["text"]) for d in docs]
        with open(os.path.join(vdir, "matrix.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {"model_id": MODEL_ID, "dim": model.dim, "doc_ids": doc_ids, "matrix": matrix},
                fh, separators=(",", ":"),
            )
        specs[version] = {"n_docs": len(docs), "dir": vdir}

    manifest = {
        "model_id": MODEL_ID,
        "versions": {
            V1: {"n_docs": len(v1_docs)},
            V2: {"n_docs": len(v2_docs)},
        },
        "delta": {
            "added_in_v2": [d["id"] for d in added],
            "removed_from_v1": [removed["id"]],
        },
    }
    with open(os.path.join(base_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


class FrozenStore:
    """一版冻结库的只读视图：矩阵驻留内存、原件按需从流水取。"""

    def __init__(self, version_id: str, version_dir: str):
        self.version_id = version_id
        self.dir = version_dir
        self._matrix: Optional[List[List[float]]] = None
        self._doc_ids: Optional[List[str]] = None
        self._dim: Optional[int] = None
        self.model_id: Optional[str] = None
        self.loads_from_disk = 0

    @property
    def resident(self) -> bool:
        return self._matrix is not None

    def load_matrix(self) -> None:
        if self._matrix is not None:
            return
        with open(os.path.join(self.dir, "matrix.json"), "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.model_id = payload["model_id"]
        self._dim = payload["dim"]
        self._doc_ids = list(payload["doc_ids"])
        self._matrix = payload["matrix"]
        self.loads_from_disk += 1

    def unload_matrix(self) -> None:
        self._matrix = None
        self._doc_ids = None
        self._dim = None

    def matrix(self) -> Sequence[Sequence[float]]:
        if self._matrix is None:
            raise RuntimeError(f"version {self.version_id} is not resident")
        return self._matrix

    def doc_ids(self) -> Sequence[str]:
        if self._doc_ids is None:
            raise RuntimeError(f"version {self.version_id} is not resident")
        return self._doc_ids

    def iter_docs(self) -> Iterator[Dict[str, str]]:
        with open(os.path.join(self.dir, "docs.jsonl"), "r", encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)

    def fetch_doc(self, doc_id: str) -> Dict[str, str]:
        """借阅窗口：只在本版冻结流水里取件，跨版件号直接找不到。"""
        for doc in self.iter_docs():
            if doc["id"] == doc_id:
                return doc
        raise KeyError(doc_id)


def open_stores(base_dir: str) -> Dict[str, FrozenStore]:
    with open(os.path.join(base_dir, "manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    stores = {}
    for version_id in manifest["versions"]:
        stores[version_id] = FrozenStore(version_id, os.path.join(base_dir, version_id))
    return stores
