import numpy as np
from typing import Optional


class _SignalBuffer:
    def __init__(self):
        self._storage = {}

    def store(self, name: str, data: np.ndarray, sample_rate: int) -> None:
        self._storage[name] = {
            "data": data.copy(),
            "sample_rate": sample_rate,
        }

    def get(self, name: str) -> Optional[np.ndarray]:
        entry = self._storage.get(name)
        if entry is None:
            return None
        return entry["data"].copy()

    def get_sample_rate(self, name: str) -> Optional[int]:
        entry = self._storage.get(name)
        return entry["sample_rate"] if entry else None

    def list_signals(self) -> str:
        if not self._storage:
            return "缓冲区为空"
        lines = ["当前缓冲区中的信号："]
        for name, entry in self._storage.items():
            arr = entry["data"]
            lines.append(f"  - {name}: {len(arr)} 点, {entry['sample_rate']} Hz")
        return "\n".join(lines)

    def clear(self) -> None:
        self._storage.clear()

    def remove(self, name: str) -> bool:
        return self._storage.pop(name, None) is not None


# 全局单例
buffer = _SignalBuffer()
