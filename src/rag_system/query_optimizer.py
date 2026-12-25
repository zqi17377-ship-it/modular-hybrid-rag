"""
查询理解与回答质量在线评估模块 (query_optimizer.py)
====================================================================
为让 RAG 系统从“能用”迈向“智能、可度量”，本模块新增两大进阶核心能力：

1. `QueryOptimizer`（多策略查询重写与同义词扩展）：
   - 指代与多轮上下文补全：当用户在多轮对话中追问简短省略句（如“那病假呢？”、“如何排查？”）时，
     自动结合上一轮核心主题实体补全查询语义；
   - 领域同义词与中英术语桥接（Query Expansion）：例如用户搜“居家办公”自动扩展“远程办公 WFH”，
     搜“报错/故障码”自动扩展“错误码 ERR”，大幅消除用户口语表述与正式制度术语之间的词汇鸿沟（Lexical Gap）。

2. `RAGEvaluator`（无参考在线 RAG 三维质量打分器 —— 轻量版 RAG Triad）：
   每次问答结束后实时计算三个核心可解释性指标（0 ~ 100%）：
   - 检索置信度 (Retrieval Confidence) : 衡量 Top-K 召回片段与问题的词项+语义匹配饱满度；
   - 答案忠实度 (Answer Groundedness)  : 衡量生成答案中的实词有多少比例严格来源于召回的参考原文（防幻觉监测）；
   - 引用覆盖率 (Citation Coverage)    : 检查回答的要点句子是否规范携带了 [1][2] 溯源角标。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from .embedder import tokenize_mixed_zh_en
from .models import SearchResult


@dataclass
class QueryAnalysis:
    """查询理解与改写结果对象。"""

    # 用户原始输入
    original_query: str
    # 经过多轮上下文补全与同义术语扩展后的最终检索查询串
    rewritten_query: str
    # 本次触发的扩展关键词列表（用于在 UI 上透明展示“AI 为您扩展了哪些检索词”）
    expanded_terms: List[str] = field(default_factory=list)
    # 拆解出的子问题列表（当用户一句话问了多个独立问题时自动拆分多路召回）
    sub_queries: List[str] = field(default_factory=list)


@dataclass
class QualityMetrics:
    """单次 RAG 问答的三维在线评估指标（范围均为 0.0 ~ 1.0）。"""

    # 检索置信度：召回文档对问题核心词的覆盖与语义强度
    retrieval_confidence: float = 0.0
    # 忠实度（防幻觉分）：回答正文中源自参考资料的词汇证据比例
    groundedness: float = 0.0
    # 引用规范度：有效陈述句中附带 [编号] 引用角标的比例
    citation_rate: float = 0.0

    @property
    def overall_score(self) -> float:
        """加权综合质量分（百分制 0 ~ 100）。"""
        raw = (
            0.40 * self.retrieval_confidence
            + 0.40 * self.groundedness
            + 0.20 * self.citation_rate
        )
        return round(min(max(raw * 100.0, 0.0), 100.0), 1)


class QueryOptimizer:
    """
    轻量零延迟的本地查询理解、多子问题拆解与中英术语同义扩展器。
    """

    # 内置常见企业办公与研发技术同义词词典（双向/单向触发均可，支持用户自由扩充）
    SYNONYM_MAP: Dict[str, List[str]] = {
        "居家": ["远程办公", "WFH"],
        "在家办公": ["远程办公", "WFH"],
        "远程": ["居家", "WFH"],
        "wfh": ["远程办公", "居家"],
        "报错": ["错误码", "故障", "ERR"],
        "异常": ["故障", "错误码"],
        "故障": ["SLA", "响应时限", "修复时限"],
        "买书": ["技术成长基金", "报销", "补贴"],
        "补贴": ["技术成长基金", "福利", "报销"],
        "报销": ["技术成长基金", "发票", "补贴额度"],
        "电脑": ["办公电脑", "MacBook", "ThinkPad", "设备"],
        "休假": ["带薪年假", "病假", "育儿假", "陪产假"],
        "请假": ["年假", "全薪病假", "假期"],
        "年假": ["带薪年假", "司龄"],
        "混合检索": ["BM25", "稠密向量", "RRF"],
        "重排": ["MMR", "最大边际相关性"],
    }

    # 常见口语疑问停用词
    STOP_WORDS = {
        "什么", "怎么", "如何", "多少", "哪些", "请问", "一下", "可以",
        "是否", "为什么", "意思", "告诉", "帮我", "查一下", "呢", "吗", "啊",
    }

    def analyze_and_rewrite(
        self,
        query: str,
        chat_history: List[Dict[str, str]] | None = None,
    ) -> QueryAnalysis:
        """
        对用户输入执行：
        1. 多子问题边界识别（按 '？' / '?' / '；' / '以及' 拆分复合提问，支持多路召回合并）；
        2. 短句多轮上下文主题词继承；
        3. 同义词与专业缩写扩展。
        """
        cleaned = query.strip()
        if not cleaned:
            return QueryAnalysis(original_query=query, rewritten_query="")

        # 1. 拆分复合多子问题（例如：“年假有几天？技术成长基金是多少？” -> 2 个独立子查询）
        raw_parts = re.split(r"[？?；;]+|(?<=。)\s*", cleaned)
        sub_queries = [p.strip() for p in raw_parts if len(p.strip()) >= 3]
        if not sub_queries:
            sub_queries = [cleaned]

        expanded_terms: List[str] = []
        lower_q = cleaned.lower()

        # 2. 如果当前提问非常简短（<= 8 个字符，例如“那陪产假呢？”或“怎么解决？”），从上一轮用户问题提取核心背景词
        if len(cleaned) <= 10 and chat_history:
            last_user_msgs = [
                m["content"] for m in reversed(chat_history)
                if m.get("role") == "user" and m.get("content")
            ]
            if last_user_msgs:
                prev_tokens = tokenize_mixed_zh_en(last_user_msgs[0])
                # 挑选上一轮长度 >= 2 的核心实词补充上下文
                context_keywords = [
                    t for t in prev_tokens
                    if len(t) >= 2 and t not in self.STOP_WORDS and t not in lower_q
                ][:3]
                for kw in context_keywords:
                    if kw not in expanded_terms:
                        expanded_terms.append(kw)

        # 3. 扫描同义词映射表进行术语桥接扩展
        for trigger, synonyms in self.SYNONYM_MAP.items():
            if trigger in lower_q:
                for syn in synonyms:
                    if syn.lower() not in lower_q and syn not in expanded_terms:
                        expanded_terms.append(syn)

        if expanded_terms:
            rewritten = f"{cleaned} ({' '.join(expanded_terms)})"
        else:
            rewritten = cleaned

        return QueryAnalysis(
            original_query=cleaned,
            rewritten_query=rewritten,
            expanded_terms=expanded_terms,
            sub_queries=sub_queries,
        )


class RAGEvaluator:
    """
    在线无参考答案（Reference-Free）RAG 质量评估器。
    """

    @staticmethod
    def evaluate(
        query: str,
        answer: str,
        references: List[SearchResult],
    ) -> QualityMetrics:
        """根据提问、最终回答与召回参考片段实时计算三维健康度指标。"""
        if not references or not answer.strip():
            return QualityMetrics(0.0, 0.0, 0.0)

        # 1. 计算检索置信度 (Retrieval Confidence)
        # 综合考量：问题核心词在召回库中的命中率 (70%) + Top-1 向量与 BM25 信号饱和度 (30%)
        q_tokens = {
            t for t in tokenize_mixed_zh_en(query)
            if len(t) >= 2 and t not in QueryOptimizer.STOP_WORDS
        }
        all_ref_text = "\n".join(r.chunk.content for r in references)
        ref_tokens = set(tokenize_mixed_zh_en(all_ref_text))

        if q_tokens:
            term_coverage = len(q_tokens & ref_tokens) / len(q_tokens)
        else:
            term_coverage = 0.5

        top1 = references[0]
        # BM25 > 10 视为强关键词命中，dense_score > 0.25 视为强语义命中
        bm25_signal = min(top1.bm25_score / 15.0, 1.0)
        dense_signal = min(max(top1.dense_score, 0.0) / 0.30, 1.0)
        signal_strength = max(bm25_signal, dense_signal)

        retrieval_conf = round(0.60 * term_coverage + 0.40 * signal_strength, 3)

        # 2. 计算答案忠实度 (Answer Groundedness / Anti-Hallucination)
        # 剥离固定引导话术与引用出处页脚后，统计答案实词在召回原文中的证据支撑率
        body_lines = [
            line for line in answer.split("\n")
            if line.strip()
            and not line.strip().startswith("根据知识库检索到的相关文档")
            and not line.strip().startswith("> **引用出处**")
        ]
        clean_body = re.sub(r"\[\d+\]", "", "\n".join(body_lines))
        ans_tokens = [
            t for t in tokenize_mixed_zh_en(clean_body)
            if len(t) >= 2
        ]
        if ans_tokens:
            supported = sum(1 for t in ans_tokens if t in ref_tokens)
            groundedness = round(supported / len(ans_tokens), 3)
        else:
            groundedness = 1.0 if "暂未找到" in answer else 0.0

        # 3. 计算引用规范覆盖率 (Citation Coverage)
        bullet_or_fact_lines = [
            line.strip() for line in body_lines
            if len(line.strip()) >= 8
        ]
        if bullet_or_fact_lines:
            cited_lines = sum(
                1 for line in bullet_or_fact_lines if re.search(r"\[\d+\]", line)
            )
            citation_rate = round(cited_lines / len(bullet_or_fact_lines), 3)
        else:
            citation_rate = 1.0 if re.search(r"\[\d+\]", answer) else 0.0

        return QualityMetrics(
            retrieval_confidence=min(retrieval_conf, 1.0),
            groundedness=min(groundedness, 1.0),
            citation_rate=min(citation_rate, 1.0),
        )
