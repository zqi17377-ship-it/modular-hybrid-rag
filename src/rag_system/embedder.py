"""
双模文本向量化引擎模块 (embedder.py)
============================================================
在 RAG 系统中，Embedding（文本嵌入）负责将自然语言句子映射为高维连续实数向量，
使得“语义相近”的句子在向量空间中的余弦距离更近。

为兼顾“零配置离线即用”与“生产级大模型接入”，本模块提供统一抽象基类 `BaseEmbedder` 及两种实现：
1. `LocalSubwordEmbedder`（默认，零网络依赖）：
   采用中英文混合分词 + 字符级 2~4 N-gram 特征哈希（Feature Hashing），
   配合 L2 单位范数归一化，无需提前在固定语料上 fit 词表，即可将任意增量文档与查询
   稳定映射到固定维度（默认 512 维）的稠密单位向量空间。
2. `OpenAICompatibleEmbedder`：
   通过标准 `/embeddings` HTTP 接口调用云端或本地 Embedding 模型
   （支持 OpenAI、DeepSeek/硅基流动 BGE-M3、阿里云百炼、本地 Ollama 等）。
"""

from __future__ import annotations

import abc
import re
from typing import List

import httpx
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from .config import RAGConfig


def tokenize_mixed_zh_en(text: str) -> List[str]:
    """
    中英混合细粒度分词工具函数（同时供本地向量化器与 BM25 检索引擎复用）：
    1. 提取所有连续英文字母/数字/下划线/连字符组合（如 'sc-err-409', 'bm25', 'rrf'），统一转为小写；
    2. 提取所有中文汉字单字，并额外构造相邻汉字双字组合（Bigram，如 '年假'、'远程'、'办公'），
       既不依赖外部大型分词词典，又能精准捕获中文双字核心词与四字短语的局部语义。
    """
    lowered = text.lower()
    tokens: List[str] = []

    # 1. 提取英文单词、数字编号与带连字符的错误码（例如 sc-err-409）
    en_num_tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", lowered)
    tokens.extend(en_num_tokens)
    # 若包含连字符复合代号（如 sc-err-409），同时拆出子项（sc, err, 409）提高部分查询召回率
    for tok in en_num_tokens:
        if "-" in tok or "_" in tok:
            sub_parts = [p for p in re.split(r"[-_]", tok) if p]
            tokens.extend(sub_parts)

    # 2. 提取连续中文字符片段，生成单字 Unigram + 双字 Bigram + 三字 Trigram
    zh_segments = re.findall(r"[\u4e00-\u9fff]+", lowered)
    for seg in zh_segments:
        # 单字特征（保障基础字面召回）
        tokens.extend(list(seg))
        # 双字词特征（中文最核心的语义粒度，如“年假”、“检索”、“报销”）
        if len(seg) >= 2:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
        # 三字短语特征（增强专有概念区分度，如“带薪年假”、“余弦相似度”）
        if len(seg) >= 3:
            tokens.extend(seg[i : i + 3] for i in range(len(seg) - 2))

    return tokens


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """
    对二维向量矩阵按行执行 L2 单位长度归一化。
    归一化后，任意两个向量的点积 (dot product) 即严格等于它们的余弦相似度 (cosine similarity)。
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # 防止全零向量导致除以 0
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / safe_norms).astype(np.float32)


class BaseEmbedder(abc.ABC):
    """向量化器抽象基类。"""

    @property
    @abc.abstractmethod
    def provider_name(self) -> str:
        """返回当前向量化引擎可读名称。"""

    @abc.abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        将一批文本编码为二维 float32 归一化向量矩阵，形状为 (N, D)。
        """

    def embed_query(self, query: str) -> np.ndarray:
        """
        将单条用户查询编码为一维 float32 归一化向量，形状为 (D,)。
        """
        matrix = self.embed_texts([query])
        return matrix[0]


class LocalSubwordEmbedder(BaseEmbedder):
    """
    本地无状态子词哈希稠密向量化引擎。
    核心优势：
    - 无状态（Stateless）：使用确定性 MurmurHash3 特征哈希映射，后续增量添加新文档时无需重新训练词表；
    - 亚线性词频缩放（sublinear_tf=True）：采用 1 + log(tf) 抑制长段落中高频口水词的过度主导；
    - 严格 L2 归一化输出 float32 稠密矩阵，与云端 Embedding 矩阵格式 100% 兼容。
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self._vectorizer = HashingVectorizer(
            n_features=dim,
            tokenizer=tokenize_mixed_zh_en,
            token_pattern=None,  # 显式传入了自定义 tokenizer，关闭默认正则告警
            alternate_sign=True,  # 正负交替哈希签名，消除哈希碰撞导致的内积偏置（约翰逊-林登施特劳斯引理近似）
            norm=None,            # 由我们统一在转换为稠密矩阵后做亚线性缩放与 float32 L2 归一化
        )

    @property
    def provider_name(self) -> str:
        return f"local-subword-hash(dim={self.dim})"

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        sparse_mat = self._vectorizer.transform(texts)
        dense_mat = sparse_mat.toarray().astype(np.float32)
        # 手动执行带符号亚线性词频缩放 sign(x) * log(1 + |x|)，抑制长段落高频词主导
        dense_mat = np.sign(dense_mat) * np.log1p(np.abs(dense_mat))
        return l2_normalize(dense_mat)


class OpenAICompatibleEmbedder(BaseEmbedder):
    """
    OpenAI 标准协议兼容的远程/本地大模型向量化引擎。
    支持分批请求（Batching），避免单次导入上千文档块时超出服务端 Payload 限制。
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        batch_size: int = 32,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError(
                "启用了 OpenAI Embedding 模式，但未检测到 OPENAI_API_KEY！请在 .env 中配置或切换为 local 模式。"
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout

    @property
    def provider_name(self) -> str:
        return f"openai-compatible({self.model})"

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        all_vectors: List[List[float]] = []
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                response = client.post(
                    url,
                    headers=headers,
                    json={"model": self.model, "input": batch},
                )
                response.raise_for_status()
                payload = response.json()
                # 按照返回结果中的 index 排序，确保与输入文本严格一一对应
                items = sorted(payload["data"], key=lambda item: item["index"])
                all_vectors.extend(item["embedding"] for item in items)

        matrix = np.asarray(all_vectors, dtype=np.float32)
        return l2_normalize(matrix)


def create_embedder(config: RAGConfig) -> BaseEmbedder:
    """工厂函数：根据全局配置自动实例化对应的向量化引擎。"""
    if config.embedding_provider == "openai":
        return OpenAICompatibleEmbedder(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model=config.openai_embedding_model,
        )
    return LocalSubwordEmbedder(dim=config.local_embedding_dim)
