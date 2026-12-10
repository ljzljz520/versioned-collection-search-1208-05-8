"""两代馆藏共用的同一套检索模型。

哈希特征 -> 桶向量叠加 -> L2 归一化；打分是归一化向量点积（余弦）。
单条独推与批内每条提问都调用 :func:`rank_top_k`，运算顺序完全一致，
因此两条路径给出的分值位级相同，名次与原件也必然一致。
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from typing import List, Sequence, Tuple

TOKEN_RE = re.compile(r"[a-z0-9]+")
MODEL_ID = "hashed-embed-v1"


def stable_hash(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


class EmbeddingModel:
    def __init__(self, dim: int = 48, n_buckets: int = 256, seed: int = 20261209):
        self.dim = dim
        self.n_buckets = n_buckets
        rng = random.Random(seed)
        self._bucket_vectors: List[List[float]] = []
        for _ in range(n_buckets):
            vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            norm = math.sqrt(sum(v * v for v in vec))
            self._bucket_vectors.append([v / norm for v in vec])

    def _bucket(self, feature: str) -> int:
        return stable_hash(feature.encode("utf-8")) % self.n_buckets

    def embed(self, text: str) -> List[float]:
        tokens = TOKEN_RE.findall(text.lower())
        acc = [0.0] * self.dim
        features = list(tokens)
        features.extend(a + "|" + b for a, b in zip(tokens, tokens[1:]))
        for feature in features:
            bucket = self._bucket(feature)
            table = self._bucket_vectors[bucket]
            for j in range(self.dim):
                acc[j] += table[j]
        norm = math.sqrt(sum(v * v for v in acc))
        if norm == 0.0:
            return acc
        return [v / norm for v in acc]


def dot_product(query_vec: Sequence[float], doc_vec: Sequence[float]) -> float:
    """归一化向量的点积（余弦）。累加顺序固定为维度升序，

    展墙席位批量算分与 :func:`rank_top_k` 的逐件单推共用本函数，
    因此两条路径的分值在浮点误差范围内一致（验收阈值 0.0002）。
    """
    score = 0.0
    for j in range(len(query_vec)):
        score += query_vec[j] * doc_vec[j]
    return score


def rank_top_k(
    query_vec: Sequence[float],
    matrix: Sequence[Sequence[float]],
    doc_ids: Sequence[str],
    k: int = 5,
) -> List[Tuple[int, str, float]]:
    """对一版冻结库做逐件打分，返回前 k 名 (名次, 原件号, 分值)。

    分值在固定的件号顺序上累加；同分按原件号兜底，保证可复现。
    """
    n = len(matrix)
    dots: List[float] = [0.0] * n
    for i in range(n):
        dots[i] = dot_product(query_vec, matrix[i])
    order = sorted(range(n), key=lambda i: (-dots[i], doc_ids[i]))
    return [(rank, doc_ids[idx], dots[idx]) for rank, idx in enumerate(order[:k], start=1)]
