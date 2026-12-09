"""动态凑批推理引擎与逐问独推底簿。

工作线程从全局队列取提问，按 4ms 窗口或 24 条上限凑批；
一个批次可能横跨两版馆藏，每条提问都在自己被受理时钉住的矩阵上打分。
``delay`` 字段用于刻意卡慢切库前的旧问，制造旧问晚于新问返回的乱序。
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

from .model import EmbeddingModel, rank_top_k
from .registry import PinnedSnapshot, Registry

BATCH_MAX = 24
BATCH_WAIT_SECONDS = 0.004


@dataclass
class QueryJob:
    pin: PinnedSnapshot
    query: str
    top_k: int
    delay: float = 0.0
    submitted_at: float = field(default_factory=time.time)
    result: Optional[List[tuple]] = None
    error: Optional[BaseException] = None
    done: threading.Event = field(default_factory=threading.Event)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    batch_size: Optional[int] = None
    batch_versions: Optional[List[str]] = None


class Engine:
    def __init__(self, model: EmbeddingModel, registry: Registry, workers: int = 3, ledger_path: Optional[str] = None):
        self.model = model
        self.registry = registry
        self._queue: "queue.Queue[QueryJob]" = queue.Queue()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._workers = workers
        self._ledger_lock = threading.Lock()
        self._ledger_path = ledger_path
        self.batch_sizes: List[int] = []
        self.mixed_batches = 0

    def start(self) -> None:
        for i in range(self._workers):
            t = threading.Thread(target=self._worker_loop, name=f"engine-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        if self._ledger_path:
            os.makedirs(os.path.dirname(os.path.abspath(self._ledger_path)), exist_ok=True)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)

    def submit(self, query: str, top_k: int = 5, delay: float = 0.0,
               version: Optional[str] = None) -> QueryJob:
        pin = self.registry.admit(query, version)
        job = QueryJob(pin=pin, query=query, top_k=top_k, delay=delay)
        self._queue.put(job)
        return job

    def _append_ledger(self, job: QueryJob, ranking: List[tuple]) -> None:
        if not self._ledger_path:
            return
        entry = {
            "admission_id": job.pin.admission_id,
            "admitted_at": job.pin.admitted_at,
            "version": job.pin.version_id,
            "query": job.query,
            "single_push_reference": [
                {"rank": rank, "doc_id": doc_id, "score": score}
                for rank, doc_id, score in ranking
            ],
        }
        line = json.dumps(entry, ensure_ascii=False)
        with self._ledger_lock:
            with open(self._ledger_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def _drain_batch(self) -> List[QueryJob]:
        first = self._queue.get()
        batch = [first]
        deadline = time.time() + BATCH_WAIT_SECONDS
        while len(batch) < BATCH_MAX:
            timeout = deadline - time.time()
            if timeout <= 0:
                break
            try:
                batch.append(self._queue.get(timeout=timeout))
            except queue.Empty:
                break
        return batch

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                batch = self._drain_batch()
            except Exception:
                continue
            versions = sorted({job.pin.version_id for job in batch})
            if len(versions) > 1:
                self.mixed_batches += 1
            self.batch_sizes.append(len(batch))
            for job in batch:
                try:
                    job.started_at = time.time()
                    if job.delay:
                        time.sleep(job.delay)
                    query_vec = self.model.embed(job.query)
                    # 每条提问单独在自己钉版的矩阵上调用同一打分函数。
                    ranking = rank_top_k(
                        query_vec, job.pin.store.matrix(),
                        job.pin.store.doc_ids(), job.top_k,
                    )
                    job.result = ranking
                    job.batch_size = len(batch)
                    job.batch_versions = versions
                    job.finished_at = time.time()
                    self._append_ledger(job, ranking)
                except BaseException as exc:  # 单条失败不拖累整批
                    job.error = exc
                    job.finished_at = time.time()
                finally:
                    self.registry.release(job.pin.admission_id)
                    job.done.set()
