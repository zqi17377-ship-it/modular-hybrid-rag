"""
RAG 门面编排管道模块 (pipeline.py)
============================================================
本模块采用外观模式（Facade Pattern），将前面独立的五大底层组件：
`DocumentLoader` -> `RecursiveTextSplitter` -> `Embedder` -> `PersistentVectorStore` -> `HybridRetriever` -> `Generator`
串联为一个简洁易用的高层入口类 `RAGPipeline`。

无论是在命令行 (`cli.py`)、Web 可视化界面 (`app.py`) 还是第三方业务代码中，
只需几行代码即可完成知识库构建与带溯源的问答：
```python
pipeline = RAGPipeline()
pipeline.ingest_path("data/sample_docs")
resp = pipeline.ask("员工每年有多少天带薪年假？")
print(resp.answer)
```
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .chunker import RecursiveTextSplitter
from .config import RAGConfig
from .embedder import BaseEmbedder, create_embedder
from .generator import BaseGenerator, create_generator
from .loader import DocumentLoader
from .models import Document, RAGResponse, SearchResult
from .query_optimizer import QueryOptimizer, RAGEvaluator
from .retriever import HybridRetriever
from .vector_store import PersistentVectorStore


class RAGPipeline:
    """
    端到端模块化混合 RAG 核心编排引擎。
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        embedder: BaseEmbedder | None = None,
        generator: BaseGenerator | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.config.validate()

        # 1. 初始化文档加载器与递归文本分块器
        self.loader = DocumentLoader()
        self.splitter = RecursiveTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

        # 2. 初始化向量化引擎与本地持久化向量库
        self.embedder = embedder or create_embedder(self.config)
        self.vector_store = PersistentVectorStore(self.config.storage_dir)

        # 3. 初始化混合检索引擎（自动同步已有向量库构建内存 BM25 倒排索引）
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
            rrf_k=self.config.rrf_k,
        )

        # 4. 初始化回答生成器与查询优化/在线评估器
        self.generator = generator or create_generator(self.config)
        self.query_optimizer = QueryOptimizer()
        self.evaluator = RAGEvaluator()

    # -------------------- 知识入库接口 --------------------

    def ingest_path(self, target_path: str | Path) -> Dict[str, Any]:
        """
        从单个文件或整个文件夹加载文档，完成分块、向量化、BM25 建库并持久化保存。

        返回:
            包含加载文档数、切分总块数、新增去重后入库块数、当前总库存量及耗时的统计字典。
        """
        t0 = time.perf_counter()
        documents = self.loader.load_path(target_path)
        return self._ingest_documents(documents, start_time=t0)

    def ingest_texts(
        self,
        texts: Iterable[str],
        source_prefix: str = "inline_doc",
    ) -> Dict[str, Any]:
        """直接将内存中的一段或多段字符串注入知识库（适合测试或网页端直接粘贴知识文本）。"""
        t0 = time.perf_counter()
        documents = self.loader.from_raw_texts(texts, source_prefix=source_prefix)
        return self._ingest_documents(documents, start_time=t0)

    def _ingest_documents(
        self,
        documents: List[Document],
        start_time: float,
    ) -> Dict[str, Any]:
        """内部统一入库流水线：分块 -> 向量计算 -> 增量去重写入 -> 刷新 BM25 -> 落盘保存。"""
        if not documents:
            return {
                "documents_loaded": 0,
                "chunks_split": 0,
                "chunks_added": 0,
                "total_chunks_in_store": self.vector_store.size,
                "elapsed_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }

        # 动态同步可能被用户在 UI 调整过的分块超参数
        self.splitter.chunk_size = self.config.chunk_size
        self.splitter.chunk_overlap = self.config.chunk_overlap

        chunks = self.splitter.split_documents(documents)
        if not chunks:
            return {
                "documents_loaded": len(documents),
                "chunks_split": 0,
                "chunks_added": 0,
                "total_chunks_in_store": self.vector_store.size,
                "elapsed_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }

        vectors = self.embedder.embed_texts([c.content for c in chunks])
        added_count = self.vector_store.add_chunks(chunks, vectors)

        # 只有确实新增了知识块时才重新计算 BM25 并落盘，避免重复入库时的无谓磁盘 IO
        if added_count > 0:
            self.retriever.refresh_bm25()
            self.vector_store.save()

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "documents_loaded": len(documents),
            "chunks_split": len(chunks),
            "chunks_added": added_count,
            "total_chunks_in_store": self.vector_store.size,
            "elapsed_ms": elapsed_ms,
        }

    # -------------------- 在线检索与问答接口 --------------------

    def search(
        self,
        query: str,
        top_k: int | None = None,
        alpha: float | None = None,
        enable_mmr: bool | None = None,
        source_filter: List[str] | None = None,
    ) -> List[SearchResult]:
        """仅执行混合检索并返回带评分明细的 Top-K 文档片段（支持按文档名元数据过滤）。"""
        return self.retriever.retrieve(
            query=query,
            top_k=top_k if top_k is not None else self.config.top_k,
            alpha=alpha if alpha is not None else self.config.hybrid_alpha,
            enable_mmr=enable_mmr if enable_mmr is not None else self.config.enable_mmr,
            mmr_lambda=self.config.mmr_lambda,
            source_filter=source_filter,
        )

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        alpha: float | None = None,
        enable_mmr: bool | None = None,
        enable_query_rewrite: bool = True,
        source_filter: List[str] | None = None,
        chat_history: List[Dict[str, str]] | None = None,
    ) -> RAGResponse:
        """
        执行进阶版完整 RAG 闭环：
        查询理解与同义词扩展 -> (元数据过滤)双路混合检索 -> 构造防幻觉提示词
        -> 生成带引用角标的答案 -> 在线三维质量打分 (RAG Triad) -> 封装溯源结果。
        """
        t_ret_start = time.perf_counter()
        if enable_query_rewrite:
            q_analysis = self.query_optimizer.analyze_and_rewrite(
                query=query,
                chat_history=chat_history,
            )
            effective_search_query = q_analysis.rewritten_query
            expanded_terms = q_analysis.expanded_terms
        else:
            effective_search_query = query
            expanded_terms = []

        references = self.search(
            query=effective_search_query,
            top_k=top_k,
            alpha=alpha,
            enable_mmr=enable_mmr,
            source_filter=source_filter,
        )
        retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)

        t_gen_start = time.perf_counter()
        # 生成阶段依然传入合并了扩展词的查询或原查询（对本地抽取器传入扩展查询有助于覆盖同义词句）
        gen_query = effective_search_query if self.generator.generator_name.startswith("local") else query
        answer, prompt_used = self.generator.generate(
            query=gen_query,
            references=references,
            chat_history=chat_history,
        )
        generation_ms = round((time.perf_counter() - t_gen_start) * 1000, 2)

        metrics = self.evaluator.evaluate(
            query=effective_search_query,
            answer=answer,
            references=references,
        )

        return RAGResponse(
            query=query,
            answer=answer,
            references=references,
            prompt_used=prompt_used,
            generator_name=self.generator.generator_name,
            retrieval_time_ms=retrieval_ms,
            generation_time_ms=generation_ms,
            rewritten_query=effective_search_query,
            expanded_terms=expanded_terms,
            quality_metrics={
                "retrieval_confidence": metrics.retrieval_confidence,
                "groundedness": metrics.groundedness,
                "citation_rate": metrics.citation_rate,
                "overall_score": metrics.overall_score,
            },
        )

    # -------------------- 运维与统计接口 --------------------

    def delete_document(self, file_name: str) -> int:
        """从持久化向量库中单独移除指定文档并同步刷新 BM25 索引。"""
        removed = self.vector_store.delete_by_source(file_name)
        if removed > 0:
            self.retriever.refresh_bm25()
        return removed

    def clear_knowledge_base(self) -> None:
        """一键清空持久化向量索引与内存 BM25 索引。"""
        self.vector_store.clear()
        self.retriever.refresh_bm25()

    def stats(self) -> Dict[str, Any]:
        """获取当前知识库概览信息（总片段数、涵盖源文档列表、当前激活的引擎类型）。"""
        unique_sources = sorted(
            {
                str(c.metadata.get("file_name") or c.metadata.get("source", "未知"))
                for c in self.vector_store.chunks
            }
        )
        return {
            "total_chunks": self.vector_store.size,
            "unique_documents": len(unique_sources),
            "document_names": unique_sources,
            "embedder": self.embedder.provider_name,
            "generator": self.generator.generator_name,
            "storage_dir": str(self.vector_store.storage_dir),
        }
