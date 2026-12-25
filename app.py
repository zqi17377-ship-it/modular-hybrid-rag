"""
Modular Hybrid-RAG 企业级智能知识中台 (app.py - v2.0 深度视觉与功能升级版)
================================================================================
启动命令：
    streamlit run app.py

v2.0 迭代升级亮点：
1. 【高颜值现代 SaaS 级 UI 设计】：
   - 定制全局 CSS 主题样式：深邃渐变顶部 Hero Banner、玻璃拟态指标卡片、圆角悬浮快捷问题卡、精致检索得分胶囊徽章；
2. 【三大专业工作台标签页】：
   - 💬 智能检索对话：支持多轮指代消解、同义词自动扩展提示、按选定文档范围精准限定检索（Metadata Filter）、实时 RAG 三维健康度徽章（检索置信度 / 防幻觉忠实度 / 引用覆盖率）、以及命中关键词高亮的原文溯源卡片；
   - 📚 知识库分块透视镜：可视化浏览每一篇已入库文档的分块分布、字符统计，支持在线直接粘贴笔记入库，以及单篇文档一键热移除；
   - ⚖️ 混合检索实验室：输入任意查询词，同屏并排直观对比【纯 BM25 (Alpha=0.0)】、【RRF 混合检索 (Alpha=0.6)】与【纯稠密向量 (Alpha=1.0)】的召回排名差异；
3. 【一键导出 Markdown 问答报告】：随时将当前多轮调研问答及引用出处导出保存。
"""

from __future__ import annotations

import html
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

# 将 src 加入模块路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_system import (
    LocalExtractiveGenerator,
    OpenAICompatibleGenerator,
    RAGConfig,
    RAGPipeline,
)
from rag_system.embedder import tokenize_mixed_zh_en

st.set_page_config(
    page_title="Modular Hybrid-RAG 智能知识中台",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== 注入现代定制化 CSS 美学样式 ====================
CUSTOM_CSS = """
<style>
/* 全局动态流体极光背景与侧边栏毛玻璃改造 */
@keyframes auroraShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.stApp {
    background: linear-gradient(125deg, #eef2ff 0%, #fdf2f8 48%, #ecfeff 100%) !important;
    background-size: 240% 240% !important;
    animation: auroraShift 14s ease infinite !important;
}
[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.72) !important;
    backdrop-filter: blur(22px) !important;
    border-right: 1.5px solid rgba(255, 255, 255, 0.85) !important;
}

/* 整体字体与主容器间距微调 */
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1260px !important;
}

/* 顶部渐变 Hero Banner */
.hero-banner {
    background: linear-gradient(125deg, #4f46e5 0%, #9333ea 45%, #ec4899 80%, #06b6d4 100%);
    background-size: 240% 240%;
    animation: auroraShift 10s ease infinite;
    border-radius: 26px;
    padding: 1.75rem 2.2rem;
    color: #f8fafc;
    box-shadow: 0 20px 44px -12px rgba(147, 51, 234, 0.42);
    margin-bottom: 1.25rem;
    position: relative;
    overflow: hidden;
    border: 1.5px solid rgba(255, 255, 255, 0.28);
}
.hero-banner h1 {
    margin: 0 !important;
    padding: 0 !important;
    font-size: 1.75rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em;
    color: #ffffff !important;
}
.hero-subtitle {
    margin-top: 0.45rem;
    font-size: 0.94rem;
    color: #cbd5e1;
    line-height: 1.55;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.9rem;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.13);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.2);
    color: #e0e7ff;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
}

/* 侧边栏统计指标小卡片 */
.stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.65rem;
    margin-bottom: 0.8rem;
}
.stat-card {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 55%, #ec4899 100%);
    background-size: 200% 200%;
    animation: auroraShift 8s ease infinite;
    border: none;
    border-radius: 20px;
    padding: 0.9rem 0.85rem;
    text-align: center;
    box-shadow: 0 10px 22px -8px rgba(168, 85, 247, 0.45);
}
.stat-val {
    font-size: 1.55rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.2;
}
.stat-label {
    font-size: 0.76rem;
    color: rgba(255, 255, 255, 0.92);
    margin-top: 0.2rem;
    font-weight: 600;
}

/* 查询扩展与在线 RAG 质量评估仪表条 */
.telemetry-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.55rem 0.85rem;
    margin: 0.55rem 0 0.75rem 0;
    font-size: 0.8rem;
}
.metric-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    padding: 0.2rem 0.6rem;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.77rem;
}
.badge-emerald { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
.badge-blue    { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
.badge-purple  { background: #f5f3ff; color: #6d28d9; border: 1px solid #ddd6fe; }
.badge-amber   { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }

/* 原文溯源证据卡片 */
.ref-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #2563eb;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
}
.ref-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.5rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px dashed #e2e8f0;
}
.ref-title {
    font-weight: 700;
    font-size: 0.86rem;
    color: #0f172a;
}
.ref-scores {
    display: flex;
    gap: 0.4rem;
    flex-wrap: wrap;
}
.score-chip {
    background: #f1f5f9;
    color: #334155;
    padding: 0.14rem 0.5rem;
    border-radius: 5px;
    font-size: 0.74rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.ref-body {
    font-size: 0.86rem;
    color: #334155;
    line-height: 1.65;
    white-space: pre-wrap;
}
mark.rag-hl {
    background: #fef08a;
    color: #713f12;
    padding: 0.05rem 0.22rem;
    border-radius: 4px;
    font-weight: 600;
}

/* 按钮圆角与悬停微动效优化 */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.18s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.14);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    """全局单例缓存 RAGPipeline，避免每次页面交互重复读取磁盘向量矩阵。"""
    cfg = RAGConfig()
    pipe = RAGPipeline(cfg)
    if pipe.vector_store.size == 0 and cfg.sample_docs_dir.exists():
        pipe.ingest_path(cfg.sample_docs_dir)
    return pipe


def highlight_evidence_html(content: str, query: str) -> str:
    """
    安全转义原文 HTML 后，将命中用户查询的核心双字及以上词元用柔和亮黄色 <mark> 高亮渲染，
    让用户一眼看清“这段参考原文究竟命中了哪些关键词”。
    """
    safe_text = html.escape(content)
    stop_words = {"什么", "怎么", "如何", "多少", "哪些", "请问", "可以", "是否", "为什么", "分别", "代表", "原因", "处理"}
    tokens = sorted(
        {
            t for t in tokenize_mixed_zh_en(query)
            if len(t) >= 2 and t not in stop_words
        },
        key=len,
        reverse=True,
    )[:10]

    if not tokens:
        return safe_text

    pattern = "|".join(re.escape(html.escape(tok)) for tok in tokens)
    return re.sub(
        f"({pattern})",
        r'<mark class="rag-hl">\1</mark>',
        safe_text,
        flags=re.IGNORECASE,
    )


def render_telemetry_and_references(
    msg: Dict[str, Any],
    query_for_hl: str,
    default_expanded: bool = False,
) -> None:
    """统一渲染单轮回答下方的【三维质量仪表条】与【高亮原文溯源卡片】。"""
    qm = msg.get("quality_metrics") or {}
    expanded_terms = msg.get("expanded_terms") or []
    ret_ms = msg.get("ret_ms", 0.0)
    gen_ms = msg.get("gen_ms", 0.0)

    badges_html: List[str] = []
    if qm:
        overall = qm.get("overall_score", 0.0)
        conf = int(round(qm.get("retrieval_confidence", 0.0) * 100))
        ground = int(round(qm.get("groundedness", 0.0) * 100))
        cite = int(round(qm.get("citation_rate", 0.0) * 100))
        badges_html.append(
            f'<span class="metric-badge badge-emerald">🛡️ 综合可信度 {overall}分</span>'
        )
        badges_html.append(
            f'<span class="metric-badge badge-blue">🎯 检索置信 {conf}% · 忠实防幻觉 {ground}% · 引用规范 {cite}%</span>'
        )

    badges_html.append(
        f'<span class="metric-badge badge-purple">⚡ 检索 {ret_ms}ms · 生成 {gen_ms}ms</span>'
    )

    if expanded_terms:
        exp_str = html.escape(" / ".join(expanded_terms[:5]))
        badges_html.append(
            f'<span class="metric-badge badge-amber">🔮 智能同义扩展: +{exp_str}</span>'
        )

    st.markdown(
        f'<div class="telemetry-bar">{"".join(badges_html)}</div>',
        unsafe_allow_html=True,
    )

    refs = msg.get("references") or []
    if refs:
        with st.expander(
            f"📎 展开查看 {len(refs)} 条命中原文溯源卡片与三路评分明细",
            expanded=default_expanded,
        ):
            for idx, ref in enumerate(refs, start=1):
                highlighted_body = highlight_evidence_html(ref["content"], query_for_hl)
                d_rank = f"#{ref['dense_rank']}" if ref.get("dense_rank") else "-"
                b_rank = f"#{ref['bm25_rank']}" if ref.get("bm25_rank") else "-"
                card_html = (
                    f'<div class="ref-card">'
                    f'  <div class="ref-header">'
                    f'    <span class="ref-title">[{idx}] 📄 {html.escape(ref["label"])}</span>'
                    f'    <div class="ref-scores">'
                    f'      <span class="score-chip">RRF: {ref["score"]:.5f}</span>'
                    f'      <span class="score-chip">语义向量: {ref["dense_score"]:.3f} ({d_rank})</span>'
                    f'      <span class="score-chip">BM25词频: {ref["bm25_score"]:.2f} ({b_rank})</span>'
                    f'    </div>'
                    f'  </div>'
                    f'  <div class="ref-body">{highlighted_body}</div>'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

        with st.expander("🛠️ 透视底层组装的完整防幻觉 Prompt"):
            st.code(msg.get("prompt_used", ""), language="markdown")


def export_chat_markdown(messages: List[Dict[str, Any]]) -> str:
    """将当前完整多轮问答记录与引用出处格式化导出为 Markdown 报告。"""
    lines = ["# Modular Hybrid-RAG 知识库问答调研记录", ""]
    for m in messages:
        if m["role"] == "user":
            lines.append(f"## 🙋 提问：{m['content']}")
        else:
            lines.append(m["content"])
            qm = m.get("quality_metrics") or {}
            if qm:
                lines.append(
                    f"\n> *质量评估：综合得分 {qm.get('overall_score', 0)} | "
                    f"检索耗时 {m.get('ret_ms', 0)}ms | 生成耗时 {m.get('gen_ms', 0)}ms*"
                )
            lines.append("\n---\n")
    return "\n".join(lines)


pipeline = get_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ==================== 左侧边栏：控制台 ====================
with st.sidebar:
    st.markdown("### 🎛️ 智能知识中台控制面板")
    stats = pipeline.stats()

    st.markdown(
        f"""
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-val">{stats['total_chunks']}</div>
                <div class="stat-label">已索引知识切片</div>
            </div>
            <div class="stat-card">
                <div class="stat-val">{stats['unique_documents']}</div>
                <div class="stat-label">收录源文档数</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📥 上传或同步知识文档", expanded=True):
        uploaded_files = st.file_uploader(
            "拖拽上传 (.md / .txt / .pdf / .docx)",
            type=["md", "txt", "pdf", "docx"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("🚀 立即解析并入库", use_container_width=True, type="primary"):
            added_total = 0
            with tempfile.TemporaryDirectory() as tmp_dir:
                for up_file in uploaded_files:
                    temp_path = Path(tmp_dir) / up_file.name
                    temp_path.write_bytes(up_file.getvalue())
                    rep = pipeline.ingest_path(temp_path)
                    added_total += rep["chunks_added"]
            st.success(f"新增入库 {added_total} 个知识切片！")
            st.rerun()

        col_s1, col_s2 = st.columns(2)
        if col_s1.button("📂 重载示例", use_container_width=True):
            rep = pipeline.ingest_path(pipeline.config.sample_docs_dir)
            st.toast(f"示例库已同步（新增 {rep['chunks_added']} 块）")
            st.rerun()
        if col_s2.button("🧹 清空会话", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.markdown("#### 🔍 检索范围与混合超参数")
    selected_docs = st.multiselect(
        "限定检索文档范围（留空则检索全库）",
        options=stats["document_names"],
        default=[],
        placeholder="全部已收录知识文档",
    )
    top_k = st.slider("Top-K 召回片段数", min_value=1, max_value=8, value=pipeline.config.top_k)
    alpha = st.slider(
        "RRF 稠密语义权重 (Alpha)",
        min_value=0.0,
        max_value=1.0,
        value=pipeline.config.hybrid_alpha,
        step=0.1,
        help="0.0 = 纯 BM25 关键词精确匹配；1.0 = 纯稠密向量语义检索；0.6 = 黄金混合比例",
    )
    col_chk1, col_chk2 = st.columns(2)
    enable_mmr = col_chk1.checkbox("MMR 多样重排", value=True)
    enable_rewrite = col_chk2.checkbox("同义查询扩展", value=True)

    st.divider()
    st.markdown("#### 🤖 回答生成引擎")
    llm_mode = st.selectbox(
        "当前激活生成器",
        options=["本地离线智能抽取合成（零配置即用）", "OpenAI / DeepSeek 兼容大模型 API"],
        index=0 if pipeline.config.llm_provider == "local" else 1,
    )
    if llm_mode.startswith("OpenAI"):
        api_base = st.text_input("API Base URL", value=pipeline.config.openai_base_url)
        api_model = st.text_input("模型名称", value=pipeline.config.openai_llm_model)
        api_key = st.text_input("API Key", value=pipeline.config.openai_api_key, type="password")
        if api_key:
            pipeline.generator = OpenAICompatibleGenerator(
                api_key=api_key,
                base_url=api_base,
                model=api_model,
            )
        else:
            st.info("填入 API Key 后即刻切换至云端大模型；当前暂由本地引擎兜底。")
            pipeline.generator = LocalExtractiveGenerator()
    else:
        pipeline.generator = LocalExtractiveGenerator()

    if st.session_state.messages:
        st.divider()
        st.download_button(
            label="📥 导出当前问答报告 (.md)",
            data=export_chat_markdown(st.session_state.messages),
            file_name="rag_research_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

# ==================== 顶部 Hero Banner ====================
st.markdown(
    """
    <div class="hero-banner">
        <h1>✨ Modular Hybrid-RAG 企业级智能知识中台</h1>
        <div class="hero-subtitle">
            融合 <b>Okapi BM25 稀疏精确检索</b> 与 <b>L2 稠密向量语义检索</b>，搭载智能同义查询扩展、RRF 倒数秩融合、MMR 去重重排与实时防幻觉三维质量评估。
        </div>
        <div class="hero-badges">
            <span class="hero-pill">🔮 智能查询改写与同义扩展</span>
            <span class="hero-pill">⚖️ BM25 + Dense RRF 混合召回</span>
            <span class="hero-pill">🧬 MMR 多样性去重</span>
            <span class="hero-pill">🛡️ RAG Triad 在线防幻觉评分</span>
            <span class="hero-pill">🖍️ 命中证据词高亮溯源</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==================== 三大核心功能标签页 ====================
tab_chat, tab_explorer, tab_arena = st.tabs(
    [
        "💬 智能检索问答工作台",
        "📚 知识库与分块透视镜",
        "⚖️ 混合检索对比实验室",
    ]
)

# -------------------- Tab 1: 智能检索问答工作台 --------------------
with tab_chat:
    st.markdown("##### 💡 推荐场景测试提问（点击卡片即刻检索）：")
    sample_questions = [
        "🚨 错误码 SC-ERR-409 和 SC-AUTH-902 分别代表什么原因？怎么处理？",
        "🏠 员工每月有几天居家办公额度？入职满一年有多少天带薪年假？",
        "⏱️ P0 级核心生产故障的响应时限和修复时限分别是多久？",
        "💻 买书和订阅 AI 编程工具可以报销吗？年度补贴额度是多少？",
    ]
    q_cols = st.columns(2)
    clicked_question: str | None = None
    for idx, sq in enumerate(sample_questions):
        if q_cols[idx % 2].button(sq, key=f"sq_{idx}", use_container_width=True):
            # 去掉开头的装饰 emoji 传给检索引擎更纯净
            clicked_question = re.sub(r"^[^\w\u4e00-\u9fff]+", "", sq).strip()

    # 渲染历史消息流
    for m_idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("references") is not None:
                prev_q = (
                    st.session_state.messages[m_idx - 1]["content"]
                    if m_idx > 0
                    else ""
                )
                render_telemetry_and_references(
                    msg,
                    query_for_hl=msg.get("rewritten_query") or prev_q,
                    default_expanded=False,
                )

    typed_question = st.chat_input("输入您的问题（支持口语同义提问，如“在家办公有几天”、“买书怎么报销”）...")
    active_query = typed_question or clicked_question

    if active_query:
        with st.chat_message("user"):
            st.markdown(active_query)

        history_for_llm: List[Dict[str, str]] = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        with st.chat_message("assistant"):
            with st.spinner("正在执行智能查询扩展、双路混合召回与三维防幻觉校验..."):
                resp = pipeline.ask(
                    query=active_query,
                    top_k=top_k,
                    alpha=alpha,
                    enable_mmr=enable_mmr,
                    enable_query_rewrite=enable_rewrite,
                    source_filter=selected_docs or None,
                    chat_history=history_for_llm,
                )
            st.markdown(resp.answer)

            serialized_refs: List[Dict[str, Any]] = [
                {
                    "label": r.chunk.citation_label,
                    "score": r.score,
                    "dense_score": r.dense_score,
                    "bm25_score": r.bm25_score,
                    "dense_rank": r.dense_rank,
                    "bm25_rank": r.bm25_rank,
                    "content": r.chunk.content,
                }
                for r in resp.references
            ]

            assistant_record: Dict[str, Any] = {
                "role": "assistant",
                "content": resp.answer,
                "references": serialized_refs,
                "prompt_used": resp.prompt_used,
                "ret_ms": resp.retrieval_time_ms,
                "gen_ms": resp.generation_time_ms,
                "rewritten_query": resp.rewritten_query,
                "expanded_terms": resp.expanded_terms,
                "quality_metrics": resp.quality_metrics,
            }

            render_telemetry_and_references(
                assistant_record,
                query_for_hl=resp.rewritten_query or active_query,
                default_expanded=True,
            )

        st.session_state.messages.append({"role": "user", "content": active_query})
        st.session_state.messages.append(assistant_record)

# -------------------- Tab 2: 知识库与分块透视镜 --------------------
with tab_explorer:
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("#### 📊 已收录文档资产清单与切片管理")
        if pipeline.vector_store.size == 0:
            st.info("当前知识库为空，请在左侧边栏点击【📂 重载示例】或上传您的文档。")
        else:
            doc_counts = Counter(
                str(c.metadata.get("file_name") or c.metadata.get("source", "未知"))
                for c in pipeline.vector_store.chunks
            )
            doc_chars = Counter()
            for c in pipeline.vector_store.chunks:
                fname = str(c.metadata.get("file_name") or c.metadata.get("source", "未知"))
                doc_chars[fname] += len(c.content)

            df_docs = pd.DataFrame(
                [
                    {
                        "文档名称": fname,
                        "切片数量 (Chunks)": cnt,
                        "总字符数": doc_chars[fname],
                        "平均块长": round(doc_chars[fname] / max(cnt, 1)),
                    }
                    for fname, cnt in sorted(doc_counts.items())
                ]
            )
            st.dataframe(df_docs, use_container_width=True, hide_index=True)

            del_col1, del_col2 = st.columns([3, 1])
            doc_to_remove = del_col1.selectbox(
                "选择要单独移除的文档",
                options=list(sorted(doc_counts.keys())),
                label_visibility="collapsed",
            )
            if del_col2.button("🗑️ 移除该文档", use_container_width=True):
                removed_n = pipeline.delete_document(doc_to_remove)
                st.success(f"已从索引库移除 `{doc_to_remove}`（共清理 {removed_n} 个切片）")
                st.rerun()

    with col_right:
        st.markdown("#### ✍️ 在线快速粘贴知识入库")
        note_title = st.text_input("知识标题 / 来源标识", value="team_quick_note")
        note_body = st.text_area(
            "粘贴规章条款、会议纪要或技术笔记正文",
            height=135,
            placeholder="例如：2027年起公司新增每年 500 元健身运动专项报销补贴...",
        )
        if st.button("➕ 切分并注入知识库", use_container_width=True):
            if note_body.strip():
                rep = pipeline.ingest_texts([note_body], source_prefix=note_title.strip() or "quick_note")
                st.success(f"成功切分并注入 {rep['chunks_added']} 个新知识块！")
                st.rerun()
            else:
                st.warning("请先输入非空文本内容。")

    if pipeline.vector_store.size > 0:
        st.divider()
        st.markdown("#### 🔬 切片级微观透视镜（检视 RecursiveTextSplitter 切分效果）")
        inspect_doc = st.selectbox(
            "筛选要检视的源文档",
            options=["全部文档"] + stats["document_names"],
        )
        matching_chunks = [
            c
            for c in pipeline.vector_store.chunks
            if inspect_doc == "全部文档" or c.metadata.get("file_name") == inspect_doc
        ]
        for ch in matching_chunks[:20]:
            st.markdown(
                f"""
                <div class="ref-card">
                    <div class="ref-header">
                        <span class="ref-title">🧩 {html.escape(ch.citation_label)}</span>
                        <div class="ref-scores">
                            <span class="score-chip">Chunk ID: {ch.chunk_id}</span>
                            <span class="score-chip">长度: {len(ch.content)} 字符</span>
                        </div>
                    </div>
                    <div class="ref-body">{html.escape(ch.content)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# -------------------- Tab 3: 混合检索对比实验室 --------------------
with tab_arena:
    st.markdown("#### ⚖️ 三路检索策略同屏对比（为什么需要 RRF 混合检索？）")
    st.caption(
        "输入包含**专有代号/数字**或**口语化同义词**的测试查询，一键同屏对比纯关键词检索、RRF 混合检索与纯稠密向量检索的 Top-3 召回差异。"
    )
    arena_q = st.text_input(
        "实验查询语句",
        value="遇到 SC-ERR-409 报错或者居家办公怎么申请？",
    )
    if st.button("🔬 运行三路检索对比实验", type="primary") and arena_q.strip():
        rewritten_arena = (
            pipeline.query_optimizer.analyze_and_rewrite(arena_q).rewritten_query
            if enable_rewrite
            else arena_q
        )
        if rewritten_arena != arena_q:
            st.info(f"🔮 查询优化器已自动扩展检索词：`{rewritten_arena}`")

        c_bm25, c_hybrid, c_dense = st.columns(3)
        strategies = [
            (c_bm25, "🔤 纯 BM25 稀疏检索 (Alpha=0.0)", 0.0),
            (c_hybrid, "⚡ RRF 混合检索 (Alpha=0.6 推荐)", 0.6),
            (c_dense, "🧭 纯稠密向量检索 (Alpha=1.0)", 1.0),
        ]
        for col, title, strat_alpha in strategies:
            with col:
                st.markdown(f"**{title}**")
                hits = pipeline.search(
                    query=rewritten_arena,
                    top_k=3,
                    alpha=strat_alpha,
                    enable_mmr=enable_mmr,
                )
                if not hits:
                    st.warning("无命中结果")
                for h_idx, h in enumerate(hits, start=1):
                    hl = highlight_evidence_html(h.chunk.content[:180] + ("..." if len(h.chunk.content) > 180 else ""), rewritten_arena)
                    st.markdown(
                        f"""
                        <div class="ref-card">
                            <div class="ref-header">
                                <span class="ref-title">Top {h_idx} · {html.escape(h.chunk.citation_label)}</span>
                            </div>
                            <div class="ref-scores" style="margin-bottom:0.4rem;">
                                <span class="score-chip">RRF: {h.score:.4f}</span>
                                <span class="score-chip">Vec: {h.dense_score:.3f}</span>
                                <span class="score-chip">BM25: {h.bm25_score:.1f}</span>
                            </div>
                            <div class="ref-body">{hl}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
