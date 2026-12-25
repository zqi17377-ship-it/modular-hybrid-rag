"""
混合检索引擎模块 (retriever.py) —— BM25 + 稠密向量 + RRF 融合 + MMR 多样性重排
================================================================================
本模块是整个 RAG 系统检索质量的核心引擎，完整手写实现了现代工业级 RAG 的四步检索算法：
1. `BM25Index`（稀疏关键词检索）：
   从零实现经典的 Okapi BM25 概率检索模型，对错误码（如 SC-ERR-409）、特定数字条款、专有名词极为敏锐。
2. `Dense Vector Search`（稠密语义检索）：
   基于归一化余弦相似度捕捉跨词汇的近义语义关联。
3. `Reciprocal Rank Fusion (RRF)`（倒数秩融合）：
   将量纲完全不一致的两路检索排名按 `alpha / (k + rank_dense) + (1 - alpha) / (k + rank_bm25)` 稳健融合。
4. `Maximal Marginal Relevance (MMR)`（最大边际相关性重排）：
   在候选池中迭代挑选“既与用户问题相关、又与已选文本块不重复”的多样化片段，最大化上下文信息密度。
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

from .embedder import BaseEmbedder, tokenize_mixed_zh_en
from .models import Chunk, SearchResult
from .vector_store import PersistentVectorStore


class BM25Index:
    """
    轻量纯 Python 实现的 Okapi BM25 倒排检索引擎。
    公式：
        score(Q, D) = sum_{t in Q} IDF(t) * [ tf * (k1 + 1) ] / [ tf + k1 * (1 - b + b * |D| / avgdl) ]
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        # 每篇文档块的分词词频表列表
        self.doc_term_freqs: List[Counter[str]] = []
        # 每篇文档块的总词数 |D|
        self.doc_lengths: List[int] = []
        # 全局平均文档词数 avgdl
        self.avg_doc_len: float = 0.0
        # 词项 -> 包含该词项的文档数 n(t)
        self.doc_freqs: Dict[str, int] = {}
        # 预计算好的词项平滑 IDF 值字典
        self.idf: Dict[str, float] = {}
        self.corpus_size: int = 0

    def build(self, chunks: List[Chunk]) -> None:
        """根据当前知识库全量 Chunk 列表构建内存 BM25 统计索引。"""
        self.doc_term_freqs.clear()
        self.doc_lengths.clear()
        self.doc_freqs.clear()
        self.idf.clear()

        self.corpus_size = len(chunks)
        if self.corpus_size == 0:
            self.avg_doc_len = 0.0
            return

        total_len = 0
        for chunk in chunks:
            tokens = tokenize_mixed_zh_en(chunk.content)
            tf_counter = Counter(tokens)
            doc_len = len(tokens)

            self.doc_term_freqs.append(tf_counter)
            self.doc_lengths.append(doc_len)
            total_len += doc_len

            # 每个词在同一文档块内只计一次文档频率 (DF)
            for unique_term in tf_counter.keys():
                self.doc_freqs[unique_term] = self.doc_freqs.get(unique_term, 0) + 1

        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 1.0

        # 采用 Lucene 改进版非负平滑 IDF 公式：ln(1 + (N - df + 0.5) / (df + 0.5))
        # 确保即使某个词在超过半数文档中出现，IDF 依然严格 > 0，不会产生反直觉的负分惩罚
        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log(
                1.0 + (self.corpus_size - df + 0.5) / (df + 0.5)
            )

    def search(self, query: str, top_n: int = 20) -> List[Tuple[int, float]]:
        """
        对用户查询计算所有文档块的 BM25 相关性得分，并返回得分最高的前 top_n 个 (下标, 分数)。
        """
        if self.corpus_size == 0:
            return []

        query_tokens = tokenize_mixed_zh_en(query)
        if not query_tokens:
            return []

        # 对查询词同样统计权重（若用户在提问中反复强调某个关键词则叠加权重）
        query_term_counts = Counter(query_tokens)
        scores = np.zeros(self.corpus_size, dtype=np.float32)

        for idx in range(self.corpus_size):
            tf_map = self.doc_term_freqs[idx]
            doc_len = self.doc_lengths[idx]
            # 分母中的长度归一化因子
            norm_factor = self.k1 * (
                1.0 - self.b + self.b * (doc_len / max(self.avg_doc_len, 1e-6))
            )

            doc_score = 0.0
            for term, q_weight in query_term_counts.items():
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                term_idf = self.idf.get(term, 0.0)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + norm_factor
                doc_score += q_weight * term_idf * (numerator / denominator)

            scores[idx] = doc_score

        # 仅保留 BM25 得分严格大于 0（至少命中一个词元）的候选结果
        positive_indices = np.where(scores > 0.0)[0]
        if positive_indices.size == 0:
            return []

        sorted_pos = positive_indices[np.argsort(-scores[positive_indices])]
        limit = min(top_n, len(sorted_pos))
        return [(int(i), float(scores[i])) for i in sorted_pos[:limit]]


class HybridRetriever:
    """
    混合检索引擎：协调 PersistentVectorStore 与 BM25Index，执行 RRF 融合与 MMR 重排。
    """

    def __init__(
        self,
        vector_store: PersistentVectorStore,
        embedder: BaseEmbedder,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.bm25 = BM25Index()
        # 初始化时根据 vector_store 中已有的 chunks 同步建立内存 BM25 索引
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        """当向量库新增或清空文档后调用，使内存 BM25 倒排表与持久化向量库保持同步。"""
        self.bm25.build(self.vector_store.chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        alpha: float = 0.6,
        enable_mmr: bool = True,
        mmr_lambda: float = 0.7,
        source_filter: List[str] | None = None,
    ) -> List[SearchResult]:
        """
        执行端到端混合检索流程，支持可选的按源文档元数据范围过滤（Metadata Filtering）。

        参数:
            query         : 用户自然语言提问（或改写扩展后的查询）
            top_k         : 最终返回的参考片段数量
            alpha         : 稠密向量检索权重 (0.0=纯BM25, 1.0=纯向量, 0.6=推荐混合比例)
            enable_mmr    : 是否启用最大边际相关性去重重排
            mmr_lambda    : MMR 相关性与多样性权衡参数
            source_filter : 可选，限定仅在指定文件名列表中检索（为空或 None 时检索全库）
        """
        total_chunks = self.vector_store.size
        if total_chunks == 0 or not query.strip():
            return []

        # 若指定了文档过滤范围，预先构建允许命中的文档下标集合
        allowed_indices: set[int] | None = None
        if source_filter:
            filter_set = set(source_filter)
            allowed_indices = {
                idx
                for idx, ch in enumerate(self.vector_store.chunks)
                if ch.metadata.get("file_name") in filter_set
                or ch.metadata.get("source") in filter_set
            }
            if not allowed_indices:
                return []

        # 扩大初筛召回池（当存在过滤条件时拉取全量以确保过滤后仍有充足候选）
        candidate_pool_size = (
            total_chunks
            if allowed_indices is not None
            else min(total_chunks, max(top_k * 4, 20))
        )

        # 1. 第一路：稠密向量余弦相似度召回
        query_vec = self.embedder.embed_query(query)
        dense_hits = self.vector_store.dense_search(query_vec, top_n=candidate_pool_size)
        if allowed_indices is not None:
            dense_hits = [(idx, sc) for idx, sc in dense_hits if idx in allowed_indices]

        # 2. 第二路：Okapi BM25 稀疏关键词召回
        bm25_hits = self.bm25.search(query, top_n=candidate_pool_size)
        if allowed_indices is not None:
            bm25_hits = [(idx, sc) for idx, sc in bm25_hits if idx in allowed_indices]

        # 记录各文档块在两路中的原始得分与 1-based 排名
        dense_score_map: Dict[int, float] = {}
        dense_rank_map: Dict[int, int] = {}
        for rank_idx, (doc_idx, d_score) in enumerate(dense_hits, start=1):
            dense_score_map[doc_idx] = d_score
            dense_rank_map[doc_idx] = rank_idx

        bm25_score_map: Dict[int, float] = {}
        bm25_rank_map: Dict[int, int] = {}
        for rank_idx, (doc_idx, b_score) in enumerate(bm25_hits, start=1):
            bm25_score_map[doc_idx] = b_score
            bm25_rank_map[doc_idx] = rank_idx

        # 3. RRF 倒数秩融合：合并两路命中的所有候选文档下标并集
        all_candidate_indices = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
        rrf_scores: Dict[int, float] = {}
        for doc_idx in all_candidate_indices:
            score_acc = 0.0
            if doc_idx in dense_rank_map and alpha > 0.0:
                score_acc += alpha * (1.0 / (self.rrf_k + dense_rank_map[doc_idx]))
            if doc_idx in bm25_rank_map and (1.0 - alpha) > 0.0:
                score_acc += (1.0 - alpha) * (1.0 / (self.rrf_k + bm25_rank_map[doc_idx]))
            rrf_scores[doc_idx] = score_acc

        # 按 RRF 综合分降序排列初筛候选集
        sorted_candidates = sorted(
            rrf_scores.keys(),
            key=lambda i: (rrf_scores[i], dense_score_map.get(i, 0.0)),
            reverse=True,
        )

        # 4. 可选：MMR 多样性重排序（抑制相邻重叠块扎堆，提升最终 Top-K 信息覆盖面）
        if enable_mmr and len(sorted_candidates) > top_k and self.vector_store.vectors is not None:
            selected_indices = self._mmr_select(
                candidate_indices=sorted_candidates,
                rrf_scores=rrf_scores,
                top_k=top_k,
                mmr_lambda=mmr_lambda,
            )
        else:
            selected_indices = sorted_candidates[:top_k]

        # 5. 封装为带完整可解释性评分指标的 SearchResult 对象列表
        results: List[SearchResult] = []
        for doc_idx in selected_indices:
            results.append(
                SearchResult(
                    chunk=self.vector_store.chunks[doc_idx],
                    score=round(rrf_scores[doc_idx], 6),
                    dense_score=round(dense_score_map.get(doc_idx, 0.0), 4),
                    bm25_score=round(bm25_score_map.get(doc_idx, 0.0), 4),
                    dense_rank=dense_rank_map.get(doc_idx),
                    bm25_rank=bm25_rank_map.get(doc_idx),
                )
            )
        return results

    def _mmr_select(
        self,
        candidate_indices: List[int],
        rrf_scores: Dict[int, float],
        top_k: int,
        mmr_lambda: float,
    ) -> List[int]:
        """
        最大边际相关性（MMR）贪心迭代选择算法：
        先把 RRF 得分归一化到 [0, 1] 作为与查询的相关度 Rel(d, Q)，
        再用候选文档向量之间的余弦相似度 max_{s in Selected} Sim(d, s) 作为冗余惩罚项。
        """
        assert self.vector_store.vectors is not None
        max_rrf = max(rrf_scores[i] for i in candidate_indices) or 1.0
        norm_rel = {i: rrf_scores[i] / max_rrf for i in candidate_indices}

        selected: List[int] = []
        remaining = list(candidate_indices)

        while remaining and len(selected) < top_k:
            if not selected:
                # 第 1 个位置永远直接选 RRF 相关性排名第一的文档块
                best_idx = remaining[0]
            else:
                selected_vecs = self.vector_store.vectors[selected]  # (|S|, D)
                best_idx = remaining[0]
                best_mmr_val = -float("inf")

                for cand_idx in remaining:
                    cand_vec = self.vector_store.vectors[cand_idx]
                    # 计算候选块与所有已入选块的最大余弦相似度（冗余度）
                    redundancy = float(np.max(np.dot(selected_vecs, cand_vec)))
                    mmr_val = (
                        mmr_lambda * norm_rel[cand_idx]
                        - (1.0 - mmr_lambda) * max(0.0, redundancy)
                    )
                    if mmr_val > best_mmr_val:
                        best_mmr_val = mmr_val
                        best_idx = cand_idx

            selected.append(best_idx)
            remaining.remove(best_idx)

        return selected
