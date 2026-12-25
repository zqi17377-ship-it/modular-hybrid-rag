"""
Modular Hybrid-RAG 现代流体渐变全栈 Web 服务 (web_server.py)
====================================================================
为什么新增原生 FastAPI + 定制动态 Web 工作台？
Streamlit 原生表单控件受限于 React 死板栅格与灰白底色，难以做出真正顺滑的动态流体渐变与圆润微动效。
本模块基于 FastAPI 直接驱动底层 `RAGPipeline`，并提供单页全动态流体玻璃拟态（Fluid Aurora Glassmorphism）前端界面：
- 支持 `python web_server.py` 一键启动（默认监听 http://localhost:8501，无缝替代旧界面）
- 涵盖：文件拖拽上传入库、在线粘贴知识、混合检索超参数圆润渐变滑块、多轮流光对话、关键词高亮溯源卡片、知识切片透视与三路对比实验室。
"""

from __future__ import annotations

import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# 将 src 加入模块路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_system import (
    LocalExtractiveGenerator,
    OpenAICompatibleGenerator,
    RAGConfig,
    RAGPipeline,
)

app = FastAPI(
    title="Modular Hybrid-RAG Fluid Web API",
    version="3.0.0",
)

# 初始化全局 RAG 核心管道（若本地知识库为空则自动注入内置示例知识库）
_config = RAGConfig()
pipeline = RAGPipeline(_config)
if pipeline.vector_store.size == 0 and _config.sample_docs_dir.exists():
    pipeline.ingest_path(_config.sample_docs_dir)

WEB_DIR = PROJECT_ROOT / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# ==================== 请求数据模型定义 ====================
class AskRequest(BaseModel):
    query: str
    top_k: int = Field(default=4, ge=1, le=10)
    alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    enable_mmr: bool = True
    enable_query_rewrite: bool = True
    source_filter: Optional[List[str]] = None
    chat_history: Optional[List[Dict[str, str]]] = None
    llm_mode: str = "local"
    api_base: Optional[str] = None
    api_model: Optional[str] = None
    api_key: Optional[str] = None


class IngestTextRequest(BaseModel):
    title: str = "quick_note"
    content: str


class ArenaRequest(BaseModel):
    query: str
    enable_mmr: bool = True
    enable_query_rewrite: bool = True


# ==================== 核心 REST API 路由 ====================
@app.get("/", response_class=HTMLResponse)
async def serve_index() -> Any:
    """返回全动态流体渐变单页应用主页。"""
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="前端页面文件 web/index.html 未找到")
    return FileResponse(index_file)


@app.get("/api/stats")
async def get_stats() -> Dict[str, Any]:
    """获取知识库实时统计指标、文档资产明细与前 30 个微观切片列表。"""
    base = pipeline.stats()
    doc_counts = Counter(
        str(c.metadata.get("file_name") or c.metadata.get("source", "未知"))
        for c in pipeline.vector_store.chunks
    )
    doc_chars: Counter[str] = Counter()
    for c in pipeline.vector_store.chunks:
        fname = str(c.metadata.get("file_name") or c.metadata.get("source", "未知"))
        doc_chars[fname] += len(c.content)

    documents_detail = [
        {
            "file_name": fname,
            "chunk_count": cnt,
            "char_count": doc_chars[fname],
            "avg_len": round(doc_chars[fname] / max(cnt, 1)),
        }
        for fname, cnt in sorted(doc_counts.items())
    ]

    chunks_preview = [
        {
            "chunk_id": c.chunk_id,
            "label": c.citation_label,
            "file_name": c.metadata.get("file_name") or c.metadata.get("source", "未知"),
            "char_count": len(c.content),
            "content": c.content,
        }
        for c in pipeline.vector_store.chunks[:40]
    ]

    return {
        **base,
        "documents_detail": documents_detail,
        "chunks_preview": chunks_preview,
    }


@app.post("/api/ask")
async def ask_question(req: AskRequest) -> Dict[str, Any]:
    """执行完整混合检索问答并返回三维质量指标与溯源引用明细。"""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    # 动态切换生成器（本地离线抽取 vs 云端大模型）
    if req.llm_mode == "openai" and req.api_key:
        pipeline.generator = OpenAICompatibleGenerator(
            api_key=req.api_key.strip(),
            base_url=(req.api_base or pipeline.config.openai_base_url).strip(),
            model=(req.api_model or pipeline.config.openai_llm_model).strip(),
        )
    else:
        pipeline.generator = LocalExtractiveGenerator()

    resp = pipeline.ask(
        query=req.query,
        top_k=req.top_k,
        alpha=req.alpha,
        enable_mmr=req.enable_mmr,
        enable_query_rewrite=req.enable_query_rewrite,
        source_filter=req.source_filter or None,
        chat_history=req.chat_history,
    )

    return {
        "query": resp.query,
        "answer": resp.answer,
        "rewritten_query": resp.rewritten_query,
        "expanded_terms": resp.expanded_terms,
        "generator_name": resp.generator_name,
        "retrieval_time_ms": resp.retrieval_time_ms,
        "generation_time_ms": resp.generation_time_ms,
        "quality_metrics": resp.quality_metrics,
        "prompt_used": resp.prompt_used,
        "references": [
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
        ],
    }


@app.post("/api/upload")
async def upload_documents(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    """接收前端多文件拖拽上传（支持 .md / .txt / .pdf / .docx）并增量入库。"""
    added_total = 0
    docs_loaded = 0
    with tempfile.TemporaryDirectory() as tmp_dir:
        for up in files:
            safe_name = Path(up.filename or "uploaded.txt").name
            target = Path(tmp_dir) / safe_name
            raw_bytes = await up.read()
            target.write_bytes(raw_bytes)
            report = pipeline.ingest_path(target)
            added_total += report["chunks_added"]
            docs_loaded += report["documents_loaded"]

    return {
        "documents_loaded": docs_loaded,
        "chunks_added": added_total,
        "total_chunks": pipeline.vector_store.size,
    }


@app.post("/api/ingest-text")
async def ingest_raw_text(req: IngestTextRequest) -> Dict[str, Any]:
    """将网页端在线输入的笔记或条款切分注入知识库。"""
    if not req.content.strip():
        raise HTTPException(status_code=400, detail="粘贴文本不能为空")
    rep = pipeline.ingest_texts([req.content], source_prefix=req.title.strip() or "quick_note")
    return rep


@app.post("/api/reload-samples")
async def reload_sample_docs() -> Dict[str, Any]:
    """一键重新同步内置示例文档库。"""
    return pipeline.ingest_path(pipeline.config.sample_docs_dir)


@app.delete("/api/document/{file_name}")
async def remove_single_document(file_name: str) -> Dict[str, Any]:
    """单独热删除某篇已入库文档。"""
    removed = pipeline.delete_document(file_name)
    return {"file_name": file_name, "removed_chunks": removed, "total_chunks": pipeline.vector_store.size}


@app.post("/api/clear")
async def clear_all_store() -> Dict[str, Any]:
    """清空整个本地持久化知识库。"""
    pipeline.clear_knowledge_base()
    return {"total_chunks": 0}


@app.post("/api/arena")
async def run_arena_comparison(req: ArenaRequest) -> Dict[str, Any]:
    """三路检索对比实验室接口：同屏对比纯 BM25 (0.0)、RRF 混合 (0.6) 与纯稠密向量 (1.0)。"""
    effective_q = (
        pipeline.query_optimizer.analyze_and_rewrite(req.query).rewritten_query
        if req.enable_query_rewrite
        else req.query
    )
    strategies = [
        ("bm25", "纯 BM25 稀疏检索 (Alpha = 0.0)", 0.0),
        ("hybrid", "RRF 混合检索 (Alpha = 0.6 黄金比例)", 0.6),
        ("dense", "纯稠密向量语义检索 (Alpha = 1.0)", 1.0),
    ]
    columns = []
    for key, title, alpha_val in strategies:
        hits = pipeline.search(
            query=effective_q,
            top_k=3,
            alpha=alpha_val,
            enable_mmr=req.enable_mmr,
        )
        columns.append(
            {
                "key": key,
                "title": title,
                "hits": [
                    {
                        "label": h.chunk.citation_label,
                        "score": h.score,
                        "dense_score": h.dense_score,
                        "bm25_score": h.bm25_score,
                        "content": h.chunk.content,
                    }
                    for h in hits
                ],
            }
        )
    return {"original_query": req.query, "rewritten_query": effective_q, "columns": columns}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8501)
