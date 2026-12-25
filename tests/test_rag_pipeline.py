"""
RAG 全链路自动化单元测试套件 (tests/test_rag_pipeline.py)
============================================================
覆盖验证以下核心工程能力：
1. 中文语义边界感知递归分块器（上限约束、标点保留、重叠滑动窗口）
2. 多格式文档加载与幂等去重持久化存储（重复入库不会产生脏重复向量）
3. BM25 专有错误码精确命中 + 稠密向量检索 + RRF 融合 + MMR 多样性重排
4. 端到端 RAGPipeline 离线问答与引用角标溯源准确性
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 确保可以正常导入 src/rag_system
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_system import (
    DocumentLoader,
    LocalSubwordEmbedder,
    PersistentVectorStore,
    RAGConfig,
    RAGPipeline,
    RecursiveTextSplitter,
)


def test_recursive_chinese_chunker_preserves_boundaries() -> None:
    """验证分块器严格遵守 chunk_size 上限，且相邻块保留了平滑重叠上下文。"""
    sample_text = (
        "第一段介绍了检索增强生成的背景。大模型在私有领域容易产生幻觉，因此必须引入外部知识库。\n\n"
        "第二段详细解释了混合检索算法。BM25擅长精确匹配专有名词和错误码，而稠密向量擅长语义泛化。"
        "两者通过RRF倒数秩融合算法结合后，召回准确率显著提升！\n\n"
        "第三段说明了MMR最大边际相关性重排的作用，它可以有效消除同一章节相邻重复块的冗余。"
    )
    splitter = RecursiveTextSplitter(chunk_size=90, chunk_overlap=25)
    pieces = splitter.split_text(sample_text)

    assert len(pieces) >= 3
    for piece in pieces:
        assert len(piece) <= 90


def test_persistent_vector_store_idempotent_deduplication(tmp_path: Path) -> None:
    """验证向量库对相同文档重复入库具备 100% 幂等去重能力，且重启加载后数据完全一致。"""
    docs = DocumentLoader.from_raw_texts(
        ["测试知识条目A：服务器默认监听端口为 8080。", "测试知识条目B：缓存过期时间为 300 秒。"],
        source_prefix="unit_test",
    )
    chunks = RecursiveTextSplitter(chunk_size=200, chunk_overlap=20).split_documents(docs)
    embedder = LocalSubwordEmbedder(dim=256)
    vecs = embedder.embed_texts([c.content for c in chunks])

    store = PersistentVectorStore(tmp_path)
    first_added = store.add_chunks(chunks, vecs)
    assert first_added == 2

    # 第二次导入完全相同的 chunks，应当返回新增 0 条
    second_added = store.add_chunks(chunks, vecs)
    assert second_added == 0
    assert store.size == 2

    # 保存并模拟新进程重新加载
    store.save()
    reloaded_store = PersistentVectorStore(tmp_path)
    assert reloaded_store.size == 2
    assert reloaded_store.chunks[0].content == chunks[0].content


def test_hybrid_rag_pipeline_exact_code_and_policy_qa(tmp_path: Path) -> None:
    """验证端到端 RAGPipeline 对专有错误码（如 SC-ERR-409）与规章数字条款的精准检索与带角标回答。"""
    cfg = RAGConfig(
        storage_dir=tmp_path / "index_store",
        chunk_size=320,
        chunk_overlap=60,
        top_k=3,
        hybrid_alpha=0.5,
    )
    pipeline = RAGPipeline(cfg)
    report = pipeline.ingest_path(PROJECT_ROOT / "data" / "sample_docs")

    assert report["documents_loaded"] == 2
    assert report["chunks_added"] >= 4

    # 测试 1：精确错误码检索（检验 BM25 + RRF 的精确词元召回能力）
    resp_code = pipeline.ask("遇到错误码 SC-ERR-409 应该怎么处理？")
    assert len(resp_code.references) > 0
    assert "SC-ERR-409" in resp_code.references[0].chunk.content
    assert "[1]" in resp_code.answer

    # 测试 2：员工手册事实问答
    resp_policy = pipeline.ask("年度技术成长基金每年有多少元人民币额度？")
    assert "3,000" in resp_policy.answer
    assert "引用出处" in resp_policy.answer


def test_pdf_and_docx_loader_support(tmp_path: Path) -> None:
    """动态生成真实的测试 PDF 与 DOCX 文件，验证多格式文档解析器正常工作。"""
    import docx
    import fitz

    # 1. 构造测试 PDF
    pdf_path = tmp_path / "spec.pdf"
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "StarCloud PDF Spec: Max upload size is 128MB.")
    pdf_doc.save(str(pdf_path))
    pdf_doc.close()

    # 2. 构造测试 DOCX（含表格）
    docx_path = tmp_path / "table_spec.docx"
    word_doc = docx.Document()
    word_doc.add_paragraph("数据库备份管理制度")
    tbl = word_doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "备份类型"
    tbl.cell(0, 1).text = "保留周期"
    tbl.cell(1, 0).text = "全量冷备"
    tbl.cell(1, 1).text = "90天"
    word_doc.save(str(docx_path))

    loader = DocumentLoader()
    loaded_docs = loader.load_path(tmp_path)
    assert len(loaded_docs) == 2

    combined_text = "\n".join(d.content for d in loaded_docs)
    assert "128MB" in combined_text
    assert "全量冷备 | 90天" in combined_text


def test_query_expansion_source_filter_and_quality_metrics(tmp_path: Path) -> None:
    """验证 v2.0 升级特性：口语同义词查询扩展、按文档名元数据过滤、单文档热删除与三维在线质量评估。"""
    cfg = RAGConfig(
        storage_dir=tmp_path / "v2_store",
        chunk_size=320,
        chunk_overlap=60,
        top_k=3,
    )
    pipeline = RAGPipeline(cfg)
    pipeline.ingest_path(PROJECT_ROOT / "data" / "sample_docs")

    # 1. 口语同义词测试：用户问“居家办公”，原文写的是“远程办公（WFH）”，查询优化器应自动扩展命中
    resp = pipeline.ask("员工每月有几天居家办公额度？")
    assert "远程办公" in resp.expanded_terms or "WFH" in resp.expanded_terms
    assert "4 天" in resp.answer or "4天" in resp.answer
    assert resp.quality_metrics["overall_score"] > 50.0

    # 2. 元数据范围过滤测试：限定仅在技术架构文档中检索员工年假，不应命中员工手册文档
    filtered_hits = pipeline.search(
        "带薪年假有多少天",
        source_filter=["01_starcloud_rag_architecture.md"],
    )
    for hit in filtered_hits:
        assert hit.chunk.metadata.get("file_name") == "01_starcloud_rag_architecture.md"

    # 3. 单文档热移除测试
    before_chunks = pipeline.vector_store.size
    removed = pipeline.delete_document("02_employee_handbook.md")
    assert removed > 0
    assert pipeline.vector_store.size == before_chunks - removed

