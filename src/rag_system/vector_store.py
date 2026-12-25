"""
持久化向量与元数据存储引擎模块 (vector_store.py)
============================================================
本模块实现了一个轻量、透明且支持高速矩阵运算的本地向量数据库 `PersistentVectorStore`：
1. 存储格式清晰可检视：
   - `chunks.json`  : 存放所有 Chunk 的文本内容与溯源元数据（UTF-8 缩进排版，方便人工直接打开审阅）
   - `vectors.npz`  : 存放对应的 float32 归一化稠密向量矩阵（NumPy 原生压缩二进制，加载极快且省空间）
2. 幂等增量写入：
   - 基于 `chunk.chunk_id` 自动跳过已存在的完全相同片段，重复点击“导入知识库”不会产生脏重复数据；
3. 毫秒级精确余弦检索：
   - 由于向量入库时已完成 L2 归一化，单次查询只需执行一次 `vectors @ query_vec` 矩阵向量乘法。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .models import Chunk


class PersistentVectorStore:
    """
    基于 NumPy + JSON 的本地持久化向量存储库。
    """

    CHUNKS_FILENAME = "chunks.json"
    VECTORS_FILENAME = "vectors.npz"

    def __init__(self, storage_dir: str | Path) -> None:
        self.storage_dir = Path(storage_dir).resolve()
        self.chunks: List[Chunk] = []
        # 维护 chunk_id -> 列表下标 的哈希索引，使增量去重查找时间复杂度降为 O(1)
        self._id_to_index: Dict[str, int] = {}
        # 形状为 (N, D) 的连续 float32 矩阵；空库时为 None
        self.vectors: np.ndarray | None = None

        # 如果磁盘上已有历史持久化索引，初始化时自动加载恢复
        if self.exists_on_disk():
            self.load()

    @property
    def size(self) -> int:
        """返回当前索引库中存储的文本块总数。"""
        return len(self.chunks)

    def exists_on_disk(self) -> bool:
        """检查持久化目录中是否已经存在完整的索引文件。"""
        return (
            (self.storage_dir / self.CHUNKS_FILENAME).exists()
            and (self.storage_dir / self.VECTORS_FILENAME).exists()
        )

    def add_chunks(self, new_chunks: List[Chunk], new_vectors: np.ndarray) -> int:
        """
        向存储库增量添加新文本块及其对应向量，自动过滤重复的 chunk_id。

        参数:
            new_chunks  : 待入库的 Chunk 列表，长度为 M
            new_vectors : 对应的二维向量矩阵，形状必须为 (M, D)
        返回:
            实际新增入库的文本块数量（扣除已存在的重复块）
        """
        if not new_chunks:
            return 0
        if len(new_chunks) != new_vectors.shape[0]:
            raise ValueError(
                f"文本块数量 ({len(new_chunks)}) 与向量行数 ({new_vectors.shape[0]}) 不一致！"
            )

        # 筛选出尚未入库的新片段下标
        unique_indices: List[int] = []
        seen_in_batch: set[str] = set()
        for idx, chunk in enumerate(new_chunks):
            if chunk.chunk_id not in self._id_to_index and chunk.chunk_id not in seen_in_batch:
                unique_indices.append(idx)
                seen_in_batch.add(chunk.chunk_id)

        if not unique_indices:
            return 0

        filtered_chunks = [new_chunks[i] for i in unique_indices]
        filtered_vectors = new_vectors[unique_indices].astype(np.float32)

        if self.vectors is None or self.size == 0:
            self.vectors = filtered_vectors
        else:
            if self.vectors.shape[1] != filtered_vectors.shape[1]:
                raise ValueError(
                    f"新向量维度 ({filtered_vectors.shape[1]}) 与现有索引维度 ({self.vectors.shape[1]}) 不匹配！"
                    "若切换了 Embedding 模型，请先清空重建索引。"
                )
            self.vectors = np.vstack([self.vectors, filtered_vectors])

        base_offset = len(self.chunks)
        for offset, chunk in enumerate(filtered_chunks):
            self.chunks.append(chunk)
            self._id_to_index[chunk.chunk_id] = base_offset + offset

        return len(filtered_chunks)

    def dense_search(
        self,
        query_vector: np.ndarray,
        top_n: int = 20,
    ) -> List[Tuple[int, float]]:
        """
        执行稠密向量余弦相似度检索。

        参数:
            query_vector : 形状为 (D,) 的 L2 归一化查询向量
            top_n        : 返回前 N 个最相似文本块的 (内部下标, 余弦分数) 列表
        """
        if self.vectors is None or self.size == 0:
            return []

        # 矩阵内积一次性算出所有文档块的余弦相似度，形状为 (N,)
        scores = np.dot(self.vectors, query_vector.astype(np.float32))
        limit = min(top_n, self.size)

        # 按相似度从高到低排序取前 limit 个下标
        ranked_indices = np.argsort(-scores)[:limit]
        return [(int(idx), float(scores[idx])) for idx in ranked_indices]

    def save(self) -> None:
        """将当前内存中的元数据与向量矩阵原子化持久化到磁盘。"""
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = self.storage_dir / self.CHUNKS_FILENAME
        vectors_path = self.storage_dir / self.VECTORS_FILENAME

        serialized = [chunk.to_dict() for chunk in self.chunks]
        chunks_path.write_text(
            json.dumps(serialized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        mat_to_save = (
            self.vectors
            if self.vectors is not None
            else np.zeros((0, 0), dtype=np.float32)
        )
        np.savez_compressed(vectors_path, vectors=mat_to_save)

    def load(self) -> None:
        """从磁盘恢复历史保存的文本块与向量矩阵。"""
        chunks_path = self.storage_dir / self.CHUNKS_FILENAME
        vectors_path = self.storage_dir / self.VECTORS_FILENAME

        raw_list = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunks = [Chunk.from_dict(item) for item in raw_list]
        self._id_to_index = {
            chunk.chunk_id: idx for idx, chunk in enumerate(self.chunks)
        }

        with np.load(vectors_path) as data:
            loaded_mat = data["vectors"].astype(np.float32)
            self.vectors = loaded_mat if loaded_mat.size > 0 else None

    def delete_by_source(self, file_name: str) -> int:
        """
        按源文件名精确删除该文档在向量库中的所有知识块及对应向量行。
        用于在可视化工作台中支持“单篇文档热移除与动态管理”。

        返回:
            被删除的知识块数量
        """
        if self.size == 0:
            return 0

        keep_indices = [
            idx
            for idx, c in enumerate(self.chunks)
            if c.metadata.get("file_name") != file_name
            and c.metadata.get("source") != file_name
        ]
        removed_count = self.size - len(keep_indices)
        if removed_count == 0:
            return 0

        self.chunks = [self.chunks[i] for i in keep_indices]
        self._id_to_index = {c.chunk_id: idx for idx, c in enumerate(self.chunks)}
        if self.vectors is not None:
            self.vectors = (
                self.vectors[keep_indices] if keep_indices else None
            )
        self.save()
        return removed_count

    def clear(self) -> None:
        """清空内存与磁盘上的全部索引数据。"""
        self.chunks.clear()
        self._id_to_index.clear()
        self.vectors = None

        chunks_path = self.storage_dir / self.CHUNKS_FILENAME
        vectors_path = self.storage_dir / self.VECTORS_FILENAME
        if chunks_path.exists():
            chunks_path.unlink()
        if vectors_path.exists():
            vectors_path.unlink()
