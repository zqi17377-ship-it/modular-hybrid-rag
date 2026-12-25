"""
全局配置管理模块 (config.py)
============================================================
本模块负责集中管理 RAG 系统的所有运行参数，包括：
1. 环境变量自动读取（借助 python-dotenv 支持 .env 文件）
2. 向量化引擎（本地离线模式 vs OpenAI 兼容接口）配置
3. 大模型生成引擎（本地抽取合成模式 vs OpenAI 兼容接口）配置
4. 文本分块与混合检索算法的核心超参数（Chunk Size、Overlap、Top-K、Alpha 等）
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# 自动加载项目根目录下的 .env 文件（若不存在则静默跳过，使用默认值）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class RAGConfig:
    """
    RAG 系统全局配置数据类。
    所有字段均带有合理的默认值，保证用户在没有任何外部配置或 API Key 的情况下
    依然可以开箱即用地运行完整知识库入库与混合检索问答流程。
    """

    # -------------------- 路径配置 --------------------
    # 默认持久化索引目录（存放向量矩阵 vectors.npz 与元数据 chunks.json）
    storage_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("RAG_STORAGE_DIR", str(PROJECT_ROOT / "storage"))
        )
    )
    # 默认内置示例文档目录
    sample_docs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "sample_docs"
    )

    # -------------------- 模型提供方配置 --------------------
    # 向量化模式: "local" (本地字符/词级 N-gram 稠密向量) 或 "openai" (OpenAI 兼容 API)
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    )
    # 生成器模式: "local" (本地智能证据句抽取合成) 或 "openai" (OpenAI 兼容大模型 API)
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "local").strip().lower()
    )

    # -------------------- OpenAI 兼容 API 配置 --------------------
    # 支持 OpenAI / DeepSeek / 通义千问 DashScope / 硅基流动 SiliconFlow / 本地 Ollama
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")
    )
    openai_llm_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini").strip()
    )
    openai_embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        ).strip()
    )

    # 本地向量化固定投影维度（仅在 embedding_provider == "local" 时生效）
    local_embedding_dim: int = 512

    # -------------------- 分块与检索核心超参数 --------------------
    # 单个文本块的最大目标字符数
    chunk_size: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE", "400"))
    )
    # 相邻文本块之间的滑动重叠字符数（防止跨段落语义在切分边界处断裂）
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "80"))
    )
    # 最终送入生成器的文档块数量
    top_k: int = field(
        default_factory=lambda: int(os.getenv("TOP_K", "4"))
    )
    # RRF 倒数秩融合中的稠密向量权重 alpha (范围 0.0 ~ 1.0)
    # alpha = 1.0 表示纯向量语义检索；alpha = 0.0 表示纯 BM25 关键词检索；0.6 为推荐均衡值
    hybrid_alpha: float = field(
        default_factory=lambda: float(os.getenv("HYBRID_ALPHA", "0.6"))
    )
    # RRF 公式 1 / (rrf_k + rank) 中的平滑常数，工业界标准取值为 60
    rrf_k: int = 60
    # 是否启用 MMR (Maximal Marginal Relevance) 最大边际相关性多样性重排
    enable_mmr: bool = True
    # MMR 相关性与多样性权衡系数 lambda (0.7 表示 70% 看重与问题相关性，30% 看重去冗余多样性)
    mmr_lambda: float = 0.7

    def validate(self) -> None:
        """校验核心超参数合法性，提前拦截明显的配置错误。"""
        if self.chunk_size <= 20:
            raise ValueError(f"chunk_size 必须大于 20，当前值为: {self.chunk_size}")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) 必须满足 0 <= chunk_overlap < chunk_size ({self.chunk_size})"
            )
        if not (0.0 <= self.hybrid_alpha <= 1.0):
            raise ValueError(f"hybrid_alpha 必须在 [0.0, 1.0] 之间，当前值为: {self.hybrid_alpha}")
        if self.top_k <= 0:
            raise ValueError(f"top_k 必须为正整数，当前值为: {self.top_k}")
