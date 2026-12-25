"""
命令行交互与管理工具 (cli.py)
============================================================
基于 `argparse` 与 `rich` 打造的彩色终端 RAG 工具，支持以下 4 种常用操作：
1. 一键导入文档目录（默认导入内置示例知识库）：
   `python cli.py ingest --path data/sample_docs`
2. 单次直接提问并查看三路检索得分明细：
   `python cli.py ask "错误码 SC-ERR-409 怎么排查？"`
3. 开启沉浸式多轮终端问答：
   `python cli.py chat`
4. 查看或清空本地知识库索引：
   `python cli.py stats` / `python cli.py clear`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

# 将 src 目录加入 Python 模块搜索路径，支持直接在项目根目录运行 `python cli.py`
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from rag_system import RAGConfig, RAGPipeline, RAGResponse

console = Console()


def render_rag_response(resp: RAGResponse, show_prompt: bool = False) -> None:
    """使用 Rich 美化打印生成的回答、三维质量评估、引用溯源表格与耗时统计。"""
    console.print()
    qm = resp.quality_metrics or {}
    quality_str = (
        f" | 可信度: {qm.get('overall_score', 0)}分"
        if qm
        else ""
    )
    if resp.expanded_terms:
        console.print(
            f"[dim yellow]🔮 智能同义扩展检索词: +{' / '.join(resp.expanded_terms)}[/dim yellow]"
        )
    console.print(
        Panel(
            Markdown(resp.answer),
            title=f"[bold green]RAG 回答[/bold green] [dim](引擎: {resp.generator_name}{quality_str} | 检索: {resp.retrieval_time_ms}ms | 生成: {resp.generation_time_ms}ms)[/dim]",
            border_style="green",
        )
    )

    if resp.references:
        table = Table(
            title="检索命中的 Top-K 参考片段明细",
            show_lines=True,
            header_style="bold cyan",
        )
        table.add_column("编号", justify="center", width=6)
        table.add_column("来源文档与位置", width=32)
        table.add_column("RRF 综合分", justify="right", width=11)
        table.add_column("向量分(排名)", justify="right", width=13)
        table.add_column("BM25分(排名)", justify="right", width=14)
        table.add_column("原文摘要")

        for idx, ref in enumerate(resp.references, start=1):
            d_rank = f"#{ref.dense_rank}" if ref.dense_rank else "-"
            b_rank = f"#{ref.bm25_rank}" if ref.bm25_rank else "-"
            snippet = ref.chunk.content.replace("\n", " ")
            if len(snippet) > 90:
                snippet = snippet[:90] + "..."
            table.add_row(
                f"[{idx}]",
                ref.chunk.citation_label,
                f"{ref.score:.5f}",
                f"{ref.dense_score:.3f} ({d_rank})",
                f"{ref.bm25_score:.2f} ({b_rank})",
                snippet,
            )
        console.print(table)

    if show_prompt:
        console.print(
            Panel(
                resp.prompt_used,
                title="[bold yellow]实际发送的完整防幻觉 Prompt[/bold yellow]",
                border_style="yellow",
            )
        )


def ensure_knowledge_loaded(pipeline: RAGPipeline) -> None:
    """若当前本地向量库为空，贴心地自动导入内置示例文档以便用户直接提问测试。"""
    if pipeline.vector_store.size == 0 and pipeline.config.sample_docs_dir.exists():
        console.print(
            "[yellow]提示：检测到本地索引库为空，正在自动导入内置示例知识库 (data/sample_docs)...[/yellow]"
        )
        report = pipeline.ingest_path(pipeline.config.sample_docs_dir)
        console.print(
            f"[green]✓ 自动建库完成！加载 {report['documents_loaded']} 篇文档，"
            f"切分并入库 {report['chunks_added']} 个知识块（耗时 {report['elapsed_ms']} ms）。[/green]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Modular Hybrid-RAG 命令行工具（支持 BM25 + 稠密向量 + RRF + MMR）"
    )
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # 1. ingest 子命令
    p_ingest = subparsers.add_parser("ingest", help="导入单个文件或整个文档目录构建索引")
    p_ingest.add_argument(
        "--path",
        type=str,
        default="data/sample_docs",
        help="要导入的文件或文件夹路径（默认: data/sample_docs）",
    )

    # 2. ask 子命令
    p_ask = subparsers.add_parser("ask", help="向知识库发起单次提问")
    p_ask.add_argument("question", type=str, help="您的自然语言问题")
    p_ask.add_argument("--top-k", type=int, default=None, help="检索参考块数量")
    p_ask.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="RRF 混合权重 (0.0=纯BM25, 1.0=纯向量, 默认0.6)",
    )
    p_ask.add_argument(
        "--show-prompt",
        action="store_true",
        help="同时打印底层拼接的完整 Prompt",
    )

    # 3. chat 子命令
    subparsers.add_parser("chat", help="启动交互式多轮 RAG 问答会话")

    # 4. stats 与 clear 子命令
    subparsers.add_parser("stats", help="查看当前知识库统计状态")
    subparsers.add_parser("clear", help="清空本地持久化的全部向量与元数据索引")

    args = parser.parse_args()
    config = RAGConfig()
    pipeline = RAGPipeline(config)

    if args.command == "ingest":
        report = pipeline.ingest_path(args.path)
        console.print(
            Panel(
                f"解析文档数: [bold]{report['documents_loaded']}[/bold]\n"
                f"切分片段数: [bold]{report['chunks_split']}[/bold]\n"
                f"新增入库数: [bold green]{report['chunks_added']}[/bold green] (重复片段已自动幂等跳过)\n"
                f"当前总库存: [bold cyan]{report['total_chunks_in_store']}[/bold cyan] 个知识块\n"
                f"处理总耗时: {report['elapsed_ms']} ms",
                title="[bold green]知识库导入报告[/bold green]",
            )
        )

    elif args.command == "ask":
        ensure_knowledge_loaded(pipeline)
        resp = pipeline.ask(
            query=args.question,
            top_k=args.top_k,
            alpha=args.alpha,
        )
        render_rag_response(resp, show_prompt=args.show_prompt)

    elif args.command == "stats":
        info = pipeline.stats()
        docs_str = ", ".join(info["document_names"]) if info["document_names"] else "暂无"
        console.print(
            Panel(
                f"索引存储路径: {info['storage_dir']}\n"
                f"知识块总数量: [bold cyan]{info['total_chunks']}[/bold cyan]\n"
                f"源文档总数量: [bold]{info['unique_documents']}[/bold] ({docs_str})\n"
                f"向量化引擎  : {info['embedder']}\n"
                f"回答生成引擎: {info['generator']}",
                title="[bold blue]知识库状态概览[/bold blue]",
            )
        )

    elif args.command == "clear":
        pipeline.clear_knowledge_base()
        console.print("[bold red]✓ 已清空本地全部向量与文本索引。[/bold red]")

    else:
        # 默认或显式执行 chat 时进入交互式会话
        ensure_knowledge_loaded(pipeline)
        console.print(
            Panel(
                "欢迎进入 [bold cyan]Modular Hybrid-RAG[/bold cyan] 交互式问答终端！\n"
                "- 直接输入问题并回车即可检索问答\n"
                "- 输入 [bold yellow]exit[/bold yellow] 或 [bold yellow]quit[/bold yellow] 退出会话",
                border_style="cyan",
            )
        )
        history: List[Dict[str, str]] = []
        while True:
            try:
                user_q = console.input("\n[bold cyan]提问 > [/bold cyan]").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]会话已结束。[/dim]")
                break

            if not user_q:
                continue
            if user_q.lower() in {"exit", "quit", "q"}:
                console.print("[dim]再见！[/dim]")
                break

            resp = pipeline.ask(query=user_q, chat_history=history)
            render_rag_response(resp)
            history.append({"role": "user", "content": user_q})
            history.append({"role": "assistant", "content": resp.answer})


if __name__ == "__main__":
    main()
