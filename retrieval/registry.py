"""版本注册表：受理即钉版、引用计数驻留、切换/卸载/回装、借阅窗口。

约束：
  * 两版特征矩阵不能同时长期驻留，只有被钉住的在途提问能让旧版多留一阵；
  * 每次切换都会更新驻留版本数，并记录活跃库峰值；
  * 借阅只能在榜单所依据版本的冻结流水中取件，跨版取件直接失败。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from .corpus import FrozenStore

STATE_RESIDENT = "resident"
STATE_UNLOADED = "unloaded"


@dataclass
class PinnedSnapshot:
    admission_id: int
    version_id: str
    store: FrozenStore
    admitted_at: float
    query: str


class Registry:
    def __init__(self, stores: Dict[str, FrozenStore], initial_version: str):
        self._lock = threading.RLock()
        self._stores = stores
        self._states: Dict[str, str] = {v: STATE_UNLOADED for v in stores}
        self._refs: Dict[str, int] = {v: 0 for v in stores}
        self._pins: Dict[int, PinnedSnapshot] = {}
        self._active: Optional[str] = None
        self._next_admission = 1
        self.events: List[dict] = []
        self.peak_resident = 0
        self.peak_detail: Optional[dict] = None

        self._activate_initial(initial_version)

    def _now(self) -> float:
        return time.time()

    def _record(self, event_type: str, **fields) -> dict:
        event = {"ts": self._now(), "type": event_type, **fields}
        self.events.append(event)
        return event

    def _resident_versions(self) -> List[str]:
        return [v for v, s in self._states.items() if s == STATE_RESIDENT]

    def _note_peak(self, reason: str) -> None:
        count = len(self._resident_versions())
        if count > self.peak_resident:
            self.peak_resident = count
            self.peak_detail = {"reason": reason, "versions": self._resident_versions()}

    def _activate_initial(self, version: str) -> None:
        store = self._stores[version]
        store.load_matrix()
        self._states[version] = STATE_RESIDENT
        self._active = version
        self._record("initial_load", version=version, disk_loads=store.loads_from_disk)
        self._note_peak("initial_load")

    def admit(self, query: str, version: Optional[str] = None) -> PinnedSnapshot:
        """受理提问：钉住当前活跃版（或指定版），引用计数加一。"""
        with self._lock:
            target = version or self._active
            if target is None:
                raise RuntimeError("no active version")
            store = self._stores[target]
            if self._states[target] != STATE_RESIDENT:
                # 指定了一个已卸载版本：为它单独回装，不改变活跃版。
                store.load_matrix()
                self._states[target] = STATE_RESIDENT
                self._record("reload_for_admission", version=target, disk_loads=store.loads_from_disk)
                self._note_peak("reload_for_admission")
            self._refs[target] += 1
            admission_id = self._next_admission
            self._next_admission += 1
            pin = PinnedSnapshot(admission_id, target, store, self._now(), query)
            self._pins[admission_id] = pin
            self._record(
                "admit", admission_id=admission_id, version=target,
                active_version=self._active, in_flight=len(self._pins),
            )
            return pin

    def release(self, admission_id: int) -> None:
        with self._lock:
            pin = self._pins.pop(admission_id, None)
            if pin is None:
                return
            version = pin.version_id
            self._refs[version] -= 1
            self._record(
                "release", admission_id=admission_id, version=version,
                in_flight=len(self._pins), refs_left=self._refs[version],
            )
            # 非活跃版在最后一根钉拔掉后立即卸载特征。
            if (
                version != self._active
                and self._refs[version] == 0
                and self._states[version] == STATE_RESIDENT
            ):
                pin.store.unload_matrix()
                self._states[version] = STATE_UNLOADED
                self._record("unload_released", version=version)

    def switch(self, target: str) -> dict:
        """切换活跃版；切换期间受理通道不加拒单标记，调用方仍可并发 admit。"""
        with self._lock:
            if target not in self._stores:
                raise KeyError(target)
            if target == self._active:
                return self._record("switch_noop", version=target)
            target_store = self._stores[target]
            reloaded = False
            if self._states[target] != STATE_RESIDENT:
                target_store.load_matrix()
                self._states[target] = STATE_RESIDENT
                reloaded = True
                self._record("disk_reload", version=target, disk_loads=target_store.loads_from_disk)
            self._note_peak("switch")
            old = self._active
            retained = False
            if old is not None and old != target:
                old_store = self._stores[old]
                if self._refs[old] == 0:
                    old_store.unload_matrix()
                    self._states[old] = STATE_UNLOADED
                    self._record("unload_on_switch", version=old)
                else:
                    retained = True
                    self._record("retain_pinned", version=old, refs=self._refs[old])
            self._active = target
            event = self._record(
                "switch", from_version=old, to_version=target,
                reloaded_from_disk=reloaded, retained_old=retained,
                resident=self._resident_versions(),
            )
            return event

    def borrow(self, version_id: str, doc_id: str, admission_id: Optional[int] = None) -> dict:
        """按榜单版本的冻结流水取原件；版本里没有这件（如 v2 已撤件）即失败。"""
        with self._lock:
            if version_id not in self._stores:
                raise KeyError(version_id)
            if admission_id is not None:
                pin = self._pins.get(admission_id)
                if pin is None:
                    raise KeyError(f"admission {admission_id} not active")
                if pin.version_id != version_id:
                    raise PermissionError(
                        f"ranking pinned to {pin.version_id}, cannot borrow from {version_id}"
                    )
            store = self._stores[version_id]
            doc = store.fetch_doc(doc_id)  # 读 docs.jsonl，不要求特征驻留
            self._record(
                "borrow", version=version_id, doc_id=doc_id,
                admission_id=admission_id, matrix_resident=store.resident,
            )
            return doc

    def status(self) -> dict:
        with self._lock:
            return {
                "active_version": self._active,
                "states": dict(self._states),
                "refs": dict(self._refs),
                "in_flight": len(self._pins),
                "pins": [
                    {"admission_id": p.admission_id, "version": p.version_id, "query": p.query}
                    for p in self._pins.values()
                ],
                "peak_resident_versions": self.peak_resident,
                "peak_detail": self.peak_detail,
                "disk_loads": {v: s.loads_from_disk for v, s in self._stores.items()},
                "events_tail": self.events[-12:],
            }
