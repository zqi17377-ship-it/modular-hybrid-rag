"""
Streamlit 可视化 RAG 交互工作台 (app.py)
============================================================
启动命令：
    streamlit run app.py

功能亮点：
1. 左侧边栏支持一键加载内置示例知识库、拖拽上传自定义文档（.md / .txt / .pdf / .docx）或在线粘贴文本入库；
2. 实时调节混合检索权重 Alpha（直观对比纯 BM25 vs 纯向量 vs RRF 混合检索的召回差异）、Top-K 与 MMR 多样性开关；
3. 支持在页面内随时切换“本地离线抽取引擎”或填入 API Key 切换至 OpenAI/DeepSeek/通义千问等大模型；
4. 每轮回答下方均附带可展开的【原文溯源与三路打分卡片】以及【底层 Prompt 透视】，让 RAG 不再是黑盒。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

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

st.set_page_config(
    page_title="Modular Hybrid-RAG 知识库工作台",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    """全局单例缓存 RAGPipeline，避免每次前端交互重新加载磁盘向量矩阵。"""
    cfg = RAGConfig()
    pipe = RAGPipeline(cfg)
    # 首次启动若知识库为空，自动导入内置示例文档方便用户开箱体验
    if pipe.vector_store.size == 0 and cfg.sample_docs_dir.exists():
        pipe.ingest_path(cfg.sample_docs_dir)
    return pipe


pipeline = get_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ==================== 左侧边栏：知识库管理与超参数控制台 ====================
with st.sidebar:
    st.title("⚙️ 知识库与检索控制台")

    stats = pipeline.stats()
    col1, col2 = st.columns(2)
    col1.metric("已索引知识块", stats["total_chunks"])
    col2.metric("源文档数量", stats["unique_documents"])
    if stats["document_names"]:
        st.caption("📚 已收录文档：" + "、".join(stats["document_names"]))

    st.divider()
    st.subheader("📥 导入新知识")

    uploaded_files = st.file_uploader(
        "上传文档 (.md / .txt / .pdf / .docx)",
        type=["md", "txt", "pdf", "docx"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("🚀 解析并入库上传文件", use_container_width=True):
        added_total = 0
        with tempfile.TemporaryDirectory() as tmp_dir:
            for up_file in uploaded_files:
                temp_path = Path(tmp_dir) / up_file.name
                temp_path.write_bytes(up_file.getvalue())
                rep = pipeline.ingest_path(temp_path)
                added_total += rep["chunks_added"]
        st.success(f"成功新增 {added_total} 个知识片段！")
        st.rerun()

    c_btn1, c_btn2 = st.columns(2)
    if c_btn1.button("📂 重载示例库", use_container_width=True):
        rep = pipeline.ingest_path(pipeline.config.sample_docs_dir)
        st.toast(f"已同步示例文档（新增 {rep['chunks_added']} 块）")
        st.rerun()

    if c_btn2.button("🗑️ 清空索引", use_container_width=True):
        pipeline.clear_knowledge_base()
        st.session_state.messages = []
        st.toast("知识库已清空")
        st.rerun()

    st.divider()
    st.subheader("🎛️ 混合检索参数实时调优")
    top_k = st.slider("Top-K 召回片段数", min_value=1, max_value=8, value=pipeline.config.top_k)
    alpha = st.slider(
        "RRF 稠密语义权重 (Alpha)",
        min_value=0.0,
        max_value=1.0,
        value=pipeline.config.hybrid_alpha,
        step=0.1,
        help="0.0 = 纯 BM25 关键词检索；1.0 = 纯稠密向量检索；0.6 = 推荐混合比例",
    )
    enable_mmr = st.checkbox("启用 MMR 多样性去重重排", value=True)

    st.divider()
    st.subheader("🤖 生成引擎切换")
    llm_mode = st.radio(
        "选择回答生成方式",
        options=["本地离线抽取合成（无需 API Key）", "OpenAI 兼容大模型 API"],
        index=0 if pipeline.config.llm_provider == "local" else 1,
    )
    if llm_mode == "OpenAI 兼容大模型 API":
        api_base = st.text_input("Base URL", value=pipeline.config.openai_base_url)
        api_model = st.text_input("模型名称 (如 deepseek-chat / gpt-4o-mini)", value=pipeline.config.openai_llm_model)
        api_key = st.text_input("API Key", value=pipeline.config.openai_api_key, type="password")
        if api_key:
            pipeline.generator = OpenAICompatibleGenerator(
                api_key=api_key,
                base_url=api_base,
                model=api_model,
            )
        else:
            st.warning("请填入 API Key，未填写时将暂用本地离线引擎。")
            pipeline.generator = LocalExtractiveGenerator()
    else:
        pipeline.generator = LocalExtractiveGenerator()

# ==================== 主工作区：多轮检索增强问答 ====================
st.title("🔍 Modular Hybrid-RAG 智能知识库问答系统")
st.caption("架构特性：中英混合分词 Okapi BM25 + 归一化稠密向量检索 + RRF 倒数秩融合 + MMR 最大边际相关性重排 + 精确角标溯源")

# 快捷示例问题按钮
st.markdown("**💡 点击下方示例问题快速体验混合检索能力：**")
sample_questions = [
    "错误码 SC-ERR-409 和 SC-AUTH-902 分别代表什么原因？怎么处理？",
    "正式员工每年有多少天带薪年假？每月远程办公额度是几天？",
    "P0 级核心生产故障的响应时限和修复时限分别是多久？",
    "公司的年度技术成长基金有多少额度？可以报销哪些项目？",
]
q_cols = st.columns(2)
clicked_question: str | None = None
for idx, sq in enumerate(sample_questions):
    if q_cols[idx % 2].button(sq, use_container_width=True):
        clicked_question = sq

# 渲染历史对话流
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("references"):
            with st.expander(f"📎 查看原文溯源与混合检索评分明细（检索 {msg['ret_ms']}ms | 生成 {msg['gen_ms']}ms）"):
                for r_idx, ref_dict in enumerate(msg["references"], start=1):
                    st.markdown(
                        f"**[{r_idx}] `{ref_dict['label']}`** — "
                        f"RRF分: `{ref_dict['score']:.5f}` | "
                        f"向量分: `{ref_dict['dense_score']:.3f}` (排名 #{ref_dict['dense_rank'] or '-'}) | "
                        f"BM25分: `{ref_dict['bm25_score']:.2f}` (排名 #{ref_dict['bm25_rank'] or '-'})"
                    )
                    st.code(ref_dict["content"], language="markdown")
            with st.expander("🛠️ 查看底层防幻觉完整 Prompt"):
                st.text(msg.get("prompt_used", ""))

user_input = st.chat_input("请输入您想查询的知识库问题...") or clicked_question

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    history_for_llm: List[Dict[str, str]] = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("正在执行 BM25 + 向量双路检索与 RRF/MMR 重排..."):
            resp = pipeline.ask(
                query=user_input,
                top_k=top_k,
                alpha=alpha,
                enable_mmr=enable_mmr,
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

        if serialized_refs:
            with st.expander(
                f"📎 查看原文溯源与混合检索评分明细（检索 {resp.retrieval_time_ms}ms | 生成 {resp.generation_time_ms}ms）",
                expanded=True,
            ):
                for r_idx, ref_dict in enumerate(serialized_refs, start=1):
                    st.markdown(
                        f"**[{r_idx}] `{ref_dict['label']}`** — "
                        f"RRF分: `{ref_dict['score']:.5f}` | "
                        f"向量分: `{ref_dict['dense_score']:.3f}` (排名 #{ref_dict['dense_rank'] or '-'}) | "
                        f"BM25分: `{ref_dict['bm25_score']:.2f}` (排名 #{ref_dict['bm25_rank'] or '-'})"
                    )
                    st.code(ref_dict["content"], language="markdown")
            with st.expander("🛠️ 查看底层防幻觉完整 Prompt"):
                st.text(resp.prompt_used)

    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": resp.answer,
            "references": serialized_refs,
            "prompt_used": resp.prompt_used,
            "ret_ms": resp.retrieval_time_ms,
            "gen_ms": resp.generation_time_ms,
        }
    )
