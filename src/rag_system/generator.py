"""
防幻觉提示词构建与双模回答生成器模块 (generator.py)
====================================================================
在 RAG 的最后一步“Generation（生成）”阶段，最关键的工程目标是：
1. **忠实度（Faithfulness）**：严格限制模型仅根据检索出的参考片段回答，杜绝脱离上下文胡编乱造；
2. **可溯源性（Attribution）**：回答中的每个关键结论都必须附带 `[1]`、`[2]` 引用角标，对应具体文档与页码；
3. **离线高可用（Offline Fallback）**：
   - 当配置了 `OPENAI_API_KEY`（支持 OpenAI / DeepSeek / 通义千问 / Ollama 等）时，调用大模型流式或同步生成自然流畅的归纳回答；
   - 当处于无网或未配置 API Key 的 `local` 模式时，启用内置的 `LocalExtractiveGenerator`（基于查询词项 IDF 加权覆盖度与句子信息密度的智能证据抽取合成器），直接生成带标准 `[1][2]` 引用角标的结构化中文解答。
"""

from __future__ import annotations

import abc
import re
from typing import Dict, List, Tuple

import httpx

from .config import RAGConfig
from .embedder import tokenize_mixed_zh_en
from .models import SearchResult


class PromptBuilder:
    """
    负责将用户提问与检索出的 Top-K 参考片段组装为防幻觉的系统提示词与用户消息。
    """

    SYSTEM_PROMPT = (
        "你是一个严谨、专业的企业知识库检索增强问答助手（RAG Assistant）。\n"
        "请严格遵守以下回答准则：\n"
        "1. 【事实依据】：仅依据下方提供的【参考资料】内容回答用户问题，严禁编造参考资料中未提及的事实或数字。\n"
        "2. 【强制引用角标】：在引用某条参考资料的事实、数据或条款时，必须在对应句末标注方括号引用编号，例如 [1] 或 [1][2]。\n"
        "3. 【诚实拒答】：如果所有参考资料均与用户问题无关或无法推导出答案，请直接回答：“根据当前知识库文档，暂未找到与该问题直接相关的信息。”\n"
        "4. 【结构清晰】：优先使用分点列表和加粗关键词组织答案，语言简洁准确。"
    )

    @classmethod
    def build_context_block(cls, references: List[SearchResult]) -> str:
        """将 Top-K 检索命中结果格式化为带编号与出处的参考资料文本块。"""
        if not references:
            return "（当前未检索到任何参考资料）"

        sections: List[str] = []
        for idx, ref in enumerate(references, start=1):
            header = (
                f"[参考资料 {idx}] 来源: {ref.chunk.citation_label} "
                f"(RRF综合分={ref.score:.4f}, 语义分={ref.dense_score:.3f}, BM25分={ref.bm25_score:.2f})"
            )
            sections.append(f"{header}\n{ref.chunk.content}")
        return "\n\n---\n\n".join(sections)

    @classmethod
    def build_user_prompt(cls, query: str, references: List[SearchResult]) -> str:
        """拼装最终发送给大模型的完整 User Prompt（同时保存在 RAGResponse 中供前端透明审阅）。"""
        context_str = cls.build_context_block(references)
        return (
            f"请阅读以下检索自知识库的【参考资料】，并据此回答【用户问题】。\n\n"
            f"【参考资料】\n{context_str}\n\n"
            f"【用户问题】\n{query}\n\n"
            f"请给出准确、条理清晰且带有 [编号] 引用角标的回答："
        )


class BaseGenerator(abc.ABC):
    """回答生成器抽象基类。"""

    @property
    @abc.abstractmethod
    def generator_name(self) -> str:
        """返回当前生成器可读标识。"""

    @abc.abstractmethod
    def generate(
        self,
        query: str,
        references: List[SearchResult],
        chat_history: List[Dict[str, str]] | None = None,
    ) -> Tuple[str, str]:
        """
        根据提问与参考资料生成回答。

        返回:
            (最终回答文本, 本次实际构建的完整提示词)
        """


class LocalExtractiveGenerator(BaseGenerator):
    """
    本地零 API 依赖的智能证据句抽取与结构化合成器。
    算法原理：
    1. 将召回的 Top-K 参考片段按中英文句末标点与换行拆分为独立候选证据句；
    2. 计算每个候选句与用户查询的词元重合度（对长词/专有代号赋予更高权重），并结合原片段的 RRF 排名加权；
    3. 过滤掉纯标题或无实质重叠的噪声句，去重后按逻辑顺序列出最核心的证据要点，并自动附上 `[参考编号]` 与来源说明。
    """

    @property
    def generator_name(self) -> str:
        return "local-extractive-synthesizer"

    def generate(
        self,
        query: str,
        references: List[SearchResult],
        chat_history: List[Dict[str, str]] | None = None,
    ) -> Tuple[str, str]:
        user_prompt = PromptBuilder.build_user_prompt(query, references)

        if not references:
            return (
                "根据当前知识库文档，暂未检索到任何参考片段。请先导入相关文档后再提问。",
                user_prompt,
            )

        query_tokens = set(tokenize_mixed_zh_en(query))
        # 剔除常见疑问虚词，聚焦问题中的核心实体词（避免“怎么”、“什么”、“多少”干扰句子打分）
        stop_tokens = {
            "什么", "怎么", "如何", "多少", "哪些", "请问", "可以", "是否", "为什么",
            "吗", "呢", "的", "了", "是", "在", "有", "和", "与",
        }
        core_query_tokens = {t for t in query_tokens if t not in stop_tokens} or query_tokens

        scored_sentences: List[Tuple[float, int, str]] = []
        seen_normalized: set[str] = set()

        for ref_idx, ref in enumerate(references, start=1):
            # 若整个 Top-1 片段与问题既无关键词命中、语义余弦分也极低，则跳过
            if ref.bm25_score <= 0.0 and ref.dense_score < 0.08:
                continue

            sentences = self._split_into_sentences(ref.chunk.content)
            # 排名越靠前的片段拥有基础先验加分
            chunk_prior = 1.0 / (1.0 + 0.25 * (ref_idx - 1))

            for sent in sentences:
                norm_key = re.sub(r"\s+", "", sent)
                if len(norm_key) < 6 or norm_key in seen_normalized:
                    continue

                sent_tokens = set(tokenize_mixed_zh_en(sent))
                matched = core_query_tokens & sent_tokens
                if not matched and ref_idx > 1:
                    continue

                # 过滤完全没有正文的纯 Markdown 章节标题行（例如 '## 第三章 ...'）
                if sent.lstrip().startswith("#"):
                    continue

                # 词长越长的专有词/双字词/错误码匹配权重越高（例如匹配 'sc-err-409' 或 '带薪年假' 远重于单字 '年'）
                lexical_gain = sum((min(len(tok), 6) ** 1.8) for tok in matched)
                if not matched:
                    continue

                final_sent_score = (lexical_gain + 0.5 * ref.dense_score) * chunk_prior
                if final_sent_score > 0.5:
                    seen_normalized.add(norm_key)
                    scored_sentences.append((final_sent_score, ref_idx, sent))

        if not scored_sentences:
            return (
                "根据当前知识库文档，暂未找到与该问题直接相关的明确条款或信息。",
                user_prompt,
            )

        # 选取得分最高的前 5 条核心证据句
        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        top_evidence = scored_sentences[:5]

        # 构建清晰易读、带精确角标引用的回答（移除原始 Markdown 列表序号前缀如 '1. ' / '2. ' 防止双重符号）
        lines: List[str] = ["根据知识库检索到的相关文档，为您整理核心解答如下：", ""]
        cited_refs: List[int] = []
        for _, ref_idx, sent in top_evidence:
            clean_sent = re.sub(r"^#+\s*", "", sent).strip()
            clean_sent = re.sub(r"^(?:[-*•]|\d+\.)\s*", "", clean_sent).strip()
            lines.append(f"- {clean_sent} **[{ref_idx}]**")
            if ref_idx not in cited_refs:
                cited_refs.append(ref_idx)

        lines.append("")
        cite_summary = "；".join(
            f"[{idx}] {references[idx - 1].chunk.citation_label}"
            for idx in sorted(cited_refs)
        )
        lines.append(f"> **引用出处**：{cite_summary}")

        return "\n".join(lines), user_prompt

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """将文本块按换行与句号/分号拆解为语义完整的独立条款或句子。"""
        results: List[str] = []
        for raw_line in text.split("\n"):
            line = raw_line.strip()
            if not line:
                continue
            # 按中文句号、叹号、问号、分号切分，同时保留标点
            parts = re.split(r"(?<=[。！？；])", line)
            for p in parts:
                cleaned = p.strip()
                if cleaned:
                    results.append(cleaned)
        return results


class OpenAICompatibleGenerator(BaseGenerator):
    """
    OpenAI Chat Completions 协议兼容的大模型生成器。
    无缝支持 OpenAI、DeepSeek (https://api.deepseek.com/v1)、硅基流动、阿里百炼、本地 Ollama 等。
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError(
                "启用了 OpenAI LLM 模式，但未检测到 OPENAI_API_KEY！请在 .env 中配置或切换为 local 模式。"
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    @property
    def generator_name(self) -> str:
        return f"openai-compatible({self.model})"

    def generate(
        self,
        query: str,
        references: List[SearchResult],
        chat_history: List[Dict[str, str]] | None = None,
    ) -> Tuple[str, str]:
        user_prompt = PromptBuilder.build_user_prompt(query, references)

        if not references:
            return (
                "根据当前知识库文档，暂未检索到任何参考片段。请先导入相关文档后再提问。",
                user_prompt,
            )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": PromptBuilder.SYSTEM_PROMPT}
        ]
        # 注入最近 3 轮以内的对话历史，支持代词指代消解（如“那陪产假呢？”）
        if chat_history:
            for turn in chat_history[-6:]:
                if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                    messages.append(
                        {"role": turn["role"], "content": turn["content"]}
                    )
        messages.append({"role": "user", "content": user_prompt})

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            answer = data["choices"][0]["message"]["content"].strip()

        return answer, user_prompt


def create_generator(config: RAGConfig) -> BaseGenerator:
    """工厂函数：根据配置自动创建对应的回答生成器；若选了 openai 但未填 key 则优雅提示或由调用方控制。"""
    if config.llm_provider == "openai":
        return OpenAICompatibleGenerator(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model=config.openai_llm_model,
        )
    return LocalExtractiveGenerator()
