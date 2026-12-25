"""
核心数据结构定义模块 (models.py)
============================================================
本模块定义了贯穿整个 RAG 生命周期的 4 个核心实体类：
1. Document     : 原始解析出的文档（或 PDF 单页），携带源文件元数据
2. Chunk        : 切分后的最小知识单元，是向量化与 BM25 索引的基本载体
3. SearchResult : 混合检索引擎返回的命中项，详细记录各路检索得分以便调试和可解释性展示
4. RAGResponse  : 最终返回给前端或命令行的完整问答结果（答案正文 + 引用溯源列表 + 耗时统计）
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Document:
    """
    原始文档对象。
    由 DocumentLoader 从本地 .md / .txt / .pdf / .docx 文件中解析生成。
    """

    # 文档纯文本正文内容
    content: str
    # 文档元数据字典（例如 source 路径、file_name 文件名、page 页码、file_type 类型等）
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def source_label(self) -> str:
        """返回适合人类阅读的来源简短标签（例如 'handbook.pdf (第3页)'）。"""
        file_name = self.metadata.get("file_name") or self.metadata.get("source", "未知来源")
        page = self.metadata.get("page")
        if page is not None:
            return f"{file_name} (第{page}页)"
        return str(file_name)


@dataclass
class Chunk:
    """
    切分后的文本块对象（知识库索引的原子单位）。
    """

    # 确定性唯一标识（由来源路径、块序号与文本哈希共同决定，支持幂等去重）
    chunk_id: str
    # 文本块正文内容
    content: str
    # 继承自父 Document 并补充了 chunk_index、start_char 等位置信息的元数据
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        content: str,
        metadata: Dict[str, Any],
        chunk_index: int,
    ) -> "Chunk":
        """
        工厂方法：根据文本内容和来源信息自动生成唯一且稳定的 chunk_id。
        当同一份未修改的文档被重复导入时，生成的 chunk_id 完全一致，便于向量库自动去重。
        """
        source = str(metadata.get("source", "inline"))
        page = str(metadata.get("page", 0))
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        raw_key = f"{source}|p{page}|idx{chunk_index}|{digest}"
        chunk_id = hashlib.md5(raw_key.encode("utf-8")).hexdigest()[:16]

        merged_meta = dict(metadata)
        merged_meta["chunk_index"] = chunk_index
        merged_meta["char_count"] = len(content)
        return cls(chunk_id=chunk_id, content=content, metadata=merged_meta)

    @property
    def citation_label(self) -> str:
        """生成引用角标展示用的来源描述（文件名 + 页码 + 片段序号）。"""
        file_name = self.metadata.get("file_name") or self.metadata.get("source", "未知文档")
        page = self.metadata.get("page")
        chunk_idx = self.metadata.get("chunk_index", 0)
        if page is not None:
            return f"{file_name} · 第{page}页 · 片段#{chunk_idx + 1}"
        return f"{file_name} · 片段#{chunk_idx + 1}"

    def to_dict(self) -> Dict[str, Any]:
        """序列化为普通字典，用于持久化保存到 JSON 文件。"""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        """从 JSON 字典反序列化恢复为 Chunk 实例。"""
        return cls(
            chunk_id=data["chunk_id"],
            content=data["content"],
            metadata=data.get("metadata", {}),
        )


@dataclass
class SearchResult:
    """
    单条检索命中结果。
    同时保留综合融合得分（score）以及稠密向量分（dense_score）和稀疏关键词分（bm25_score），
    让开发者能够直观理解“为什么这段话会被检索出来”。
    """

    chunk: Chunk
    # 最终用于排序的综合得分（RRF 融合分或 MMR 调整分）
    score: float
    # 稠密向量余弦相似度得分 (范围 [-1.0, 1.0])
    dense_score: float = 0.0
    # Okapi BM25 关键词相关性原始得分 (范围 >= 0.0)
    bm25_score: float = 0.0
    # 在稠密检索与 BM25 检索中的各自排名（1-based，未命中时为 None）
    dense_rank: int | None = None
    bm25_rank: int | None = None


@dataclass
class RAGResponse:
    """
    RAG 问答流水线的完整输出结果。
    """

    # 用户的原始提问
    query: str
    # 生成的最终回答（带有 [1][2] 引用角标）
    answer: str
    # 本次回答所参考的 Top-K 检索命中结果（按参考编号 [1]..[K] 顺序排列）
    references: List[SearchResult] = field(default_factory=list)
    # 实际发送给生成模型的完整 Prompt（方便教学观摩与线上 Badcase 调试）
    prompt_used: str = ""
    # 使用的生成器标识（例如 "local-extractive" 或 "openai:gpt-4o-mini"）
    generator_name: str = ""
    # 检索阶段耗时（毫秒）
    retrieval_time_ms: float = 0.0
    # 生成阶段耗时（毫秒）
    generation_time_ms: float = 0.0
    # 经过查询优化器扩展后的实际检索语句
    rewritten_query: str = ""
    # 自动扩展补充的同义词或上下文关键词列表
    expanded_terms: List[str] = field(default_factory=list)
    # 在线三维质量评估指标字典（retrieval_confidence, groundedness, citation_rate, overall_score）
    quality_metrics: Dict[str, float] = field(default_factory=dict)
