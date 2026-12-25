"""
Modular Hybrid-RAG 核心包入口 (__init__.py)
============================================================
对外暴露简洁清晰的顶层 API，方便外部脚本一行导入核心组件。
"""

from .chunker import RecursiveTextSplitter
from .config import RAGConfig
from .embedder import BaseEmbedder, LocalSubwordEmbedder, OpenAICompatibleEmbedder
from .generator import BaseGenerator, LocalExtractiveGenerator, OpenAICompatibleGenerator
from .loader import DocumentLoader
from .models import Chunk, Document, RAGResponse, SearchResult
from .pipeline import RAGPipeline
from .query_optimizer import QualityMetrics, QueryAnalysis, QueryOptimizer, RAGEvaluator
from .retriever import BM25Index, HybridRetriever
from .vector_store import PersistentVectorStore

__all__ = [
    "RAGConfig",
    "Document",
    "Chunk",
    "SearchResult",
    "RAGResponse",
    "DocumentLoader",
    "RecursiveTextSplitter",
    "BaseEmbedder",
    "LocalSubwordEmbedder",
    "OpenAICompatibleEmbedder",
    "PersistentVectorStore",
    "BM25Index",
    "HybridRetriever",
    "BaseGenerator",
    "LocalExtractiveGenerator",
    "OpenAICompatibleGenerator",
    "QueryAnalysis",
    "QualityMetrics",
    "QueryOptimizer",
    "RAGEvaluator",
    "RAGPipeline",
]
