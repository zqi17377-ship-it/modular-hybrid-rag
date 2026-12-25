"""
多格式文档加载器模块 (loader.py)
============================================================
本模块负责将磁盘上的各种常见办公与技术文档统一读取为标准的 `Document` 对象列表。
目前已原生支持以下格式：
1. Markdown (.md) 与 纯文本 (.txt) —— 内置 UTF-8 / UTF-8-SIG / GB18030 多编码自动探测回退
2. PDF 文档 (.pdf)                 —— 基于 PyMuPDF (fitz) 逐页提取正文并记录真实页码
3. Word 文档 (.docx)               —— 基于 python-docx 同时提取段落文字与表格单元格数据
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List

from .models import Document


class DocumentLoader:
    """
    统一多格式文档加载器。
    支持传入单个文件路径或整个文件夹路径（递归扫描所有受支持的文件类型）。
    """

    # 系统支持解析的文件后缀集合（全部小写）
    SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}

    def load_path(self, target_path: str | Path) -> List[Document]:
        """
        自动判断传入路径是单文件还是目录，并返回解析后的 Document 列表。

        参数:
            target_path: 单个文件的路径，或包含知识库文档的文件夹路径
        返回:
            解析成功且非空的 Document 列表
        """
        path = Path(target_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"指定的文档路径不存在: {path}")

        if path.is_file():
            return self.load_file(path)

        # 若为文件夹，按文件名排序递归遍历所有支持格式的文档，保证入库顺序确定可复现
        documents: List[Document] = []
        all_files = sorted(
            p for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
        for file_path in all_files:
            documents.extend(self.load_file(file_path))
        return documents

    def load_file(self, file_path: str | Path) -> List[Document]:
        """根据文件扩展名分发到对应的专用解析函数。"""
        path = Path(file_path).resolve()
        ext = path.suffix.lower()

        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"暂不支持的文件格式 '{ext}' ({path.name})，"
                f"当前支持格式: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )

        if ext in {".txt", ".md", ".markdown"}:
            return self._load_text_or_markdown(path)
        if ext == ".pdf":
            return self._load_pdf(path)
        if ext == ".docx":
            return self._load_docx(path)

        return []

    def _load_text_or_markdown(self, path: Path) -> List[Document]:
        """
        读取纯文本或 Markdown 文件。
        依次尝试 utf-8、utf-8-sig（带 BOM）和 gb18030（兼容 GBK/GB2312 中文文件）。
        """
        raw_text: str | None = None
        for encoding in ("utf-8", "utf-8-sig", "gb18030"):
            try:
                raw_text = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue

        # 如果三种标准编码均遇到极个别损坏字节，使用 replace 兜底确保程序不崩溃
        if raw_text is None:
            raw_text = path.read_text(encoding="utf-8", errors="replace")

        cleaned = self._normalize_whitespace(raw_text)
        if not cleaned:
            return []

        return [
            Document(
                content=cleaned,
                metadata={
                    "source": str(path),
                    "file_name": path.name,
                    "file_type": path.suffix.lower().lstrip("."),
                },
            )
        ]

    def _load_pdf(self, path: Path) -> List[Document]:
        """
        使用 PyMuPDF (fitz) 按页解析 PDF 文档。
        每一页生成一个独立的 Document，并在 metadata['page'] 中保存页码（从 1 开始），
        这样在问答溯源时可以精确提示用户“答案出自某某 PDF 第 X 页”。
        """
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise ImportError(
                "解析 PDF 需要安装 PyMuPDF，请执行: pip install PyMuPDF"
            ) from exc

        docs: List[Document] = []
        with fitz.open(path) as pdf_doc:
            total_pages = len(pdf_doc)
            for page_idx, page in enumerate(pdf_doc):
                page_text = page.get_text("text") or ""
                cleaned = self._normalize_whitespace(page_text)
                if not cleaned:
                    # 跳过空白页或纯扫描无文字图层的页面
                    continue
                docs.append(
                    Document(
                        content=cleaned,
                        metadata={
                            "source": str(path),
                            "file_name": path.name,
                            "file_type": "pdf",
                            "page": page_idx + 1,
                            "total_pages": total_pages,
                        },
                    )
                )
        return docs

    def _load_docx(self, path: Path) -> List[Document]:
        """
        使用 python-docx 解析 Word (.docx) 文档。
        除了提取普通正文段落外，还会将文档中的表格按行转为 '列1 | 列2 | 列3' 文本形式，
        防止技术规范或报价单表格中的关键字段丢失。
        """
        try:
            import docx
        except ImportError as exc:
            raise ImportError(
                "解析 Word (.docx) 需要安装 python-docx，请执行: pip install python-docx"
            ) from exc

        doc = docx.Document(str(path))
        blocks: List[str] = []

        # 1. 提取所有非空段落
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                blocks.append(text)

        # 2. 提取所有表格中的行数据
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    blocks.append(" | ".join(cells))

        cleaned = self._normalize_whitespace("\n\n".join(blocks))
        if not cleaned:
            return []

        return [
            Document(
                content=cleaned,
                metadata={
                    "source": str(path),
                    "file_name": path.name,
                    "file_type": "docx",
                },
            )
        ]

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """
        文本清洗辅助函数：
        1. 统一 Windows (\r\n) 与旧式 Mac (\r) 换行符为标准 \n
        2. 去除行尾多余空格与不可见零宽字符
        3. 将连续 3 个及以上的空行压缩为标准的双换行段落分隔符 (\n\n)
        """
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\u200b", "").replace("\ufeff", "")
        # 清理每行末尾的无意义空白
        lines = [line.rstrip() for line in text.split("\n")]
        joined = "\n".join(lines)
        # 压缩过多连续空行
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()

    @staticmethod
    def from_raw_texts(
        texts: Iterable[str],
        source_prefix: str = "manual_input",
    ) -> List[Document]:
        """便捷工具方法：直接从内存字符串列表构造 Document 对象（常用于在线粘贴文本或单元测试）。"""
        docs: List[Document] = []
        for idx, raw in enumerate(texts):
            cleaned = DocumentLoader._normalize_whitespace(raw)
            if cleaned:
                docs.append(
                    Document(
                        content=cleaned,
                        metadata={
                            "source": f"{source_prefix}_{idx + 1}",
                            "file_name": f"{source_prefix}_{idx + 1}.txt",
                            "file_type": "inline",
                        },
                    )
                )
        return docs
