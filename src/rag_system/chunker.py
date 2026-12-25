"""
中文语义边界感知递归文本分块器模块 (chunker.py)
============================================================
在 RAG 系统中，分块（Chunking）质量直接决定了检索上限：
- 如果块太大：单个块掺杂多个无关主题，语义向量被稀释（噪声增加），且浪费 LLM 上下文窗口；
- 如果块太小或硬切分：一句话被拦腰截断，主语在前一块、谓语宾语在后一块，导致检索和回答双双失效。

本模块手写实现了针对中英文混合排版优化的 `RecursiveTextSplitter`：
1. 优先沿着段落 (\n\n) -> 换行 (\n) -> 中文句号/问号/叹号/分号 -> 英文句点 -> 逗号 -> 空格 的自然语义层级递归拆解；
2. split 时保留标点符号附着在前一句末尾（而不是把句号吞掉）；
3. 在组装目标大小的块时采用滑动窗口重叠（chunk_overlap），确保跨块上下文平滑衔接。
"""

from __future__ import annotations

import re
from typing import List

from .models import Chunk, Document


class RecursiveTextSplitter:
    """
    中英文语义边界感知的递归文本分块器。
    """

    # 默认分隔符优先级列表（从最大的段落结构逐步细化到单字兜底）
    DEFAULT_SEPARATORS: List[str] = [
        "\n\n",  # Markdown 章节与自然段空行
        "\n",    # 普通单行换行
        "。",    # 中文句号
        "！",    # 中文感叹号
        "？",    # 中文问号
        "；",    # 中文分号
        ". ",    # 英文句号（带空格避免误切版本号如 v1.2.3 或小数 3.14）
        "! ",    # 英文感叹号
        "? ",    # 英文问号
        "; ",    # 英文分号
        "，",    # 中文逗号
        ", ",    # 英文逗号
        " ",     # 单词空格
        "",      # 最终兜底：按单字符硬切（仅当出现超长无标点字符串如 Base64 时触发）
    ]

    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        separators: List[str] | None = None,
    ) -> None:
        if chunk_size <= 20:
            raise ValueError("chunk_size 必须大于 20 个字符")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须大于等于 0 且严格小于 chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or list(self.DEFAULT_SEPARATORS)

    def split_documents(self, documents: List[Document]) -> List[Chunk]:
        """
        批量将 Document 列表切分为标准 Chunk 列表，并自动继承父文档元数据。
        """
        all_chunks: List[Chunk] = []
        for doc in documents:
            text_pieces = self.split_text(doc.content)
            for idx, piece in enumerate(text_pieces):
                chunk = Chunk.create(
                    content=piece,
                    metadata=doc.metadata,
                    chunk_index=idx,
                )
                all_chunks.append(chunk)
        return all_chunks

    def split_text(self, text: str) -> List[str]:
        """
        将单篇长文本递归切分为不超过 `chunk_size` 且带 `chunk_overlap` 重叠的文本片段列表。
        """
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        # 第一步：递归打散为所有长度均 <= chunk_size 的原子语义单元（句子或短段落）
        atomic_units = self._recursive_break(cleaned, self.separators)

        # 第二步：采用滑动重叠窗口，将碎小的原子语义单元重新聚合成饱满的 Chunk
        return self._merge_units_with_overlap(atomic_units)

    def _recursive_break(self, text: str, separators: List[str]) -> List[str]:
        """
        内部核心递归函数：
        如果当前文本长度已小于等于 chunk_size，直接作为原子单元返回；
        否则挑选当前最高优先级且存在于文本中的分隔符拆开，对仍超长的子片段用下一级分隔符继续递归。
        """
        if len(text) <= self.chunk_size:
            return [text]

        # 若已经没有更细的分隔符，或到达空字符串分隔符，直接按固定步长硬切分兜底
        if not separators or separators[0] == "":
            step = self.chunk_size - self.chunk_overlap
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), max(1, step))
            ]

        current_sep = separators[0]
        next_separators = separators[1:]

        # 如果当前层级的分隔符在文本中根本不存在，直接尝试下一级更细的分隔符
        if current_sep not in text:
            return self._recursive_break(text, next_separators)

        raw_splits = self._split_keep_separator(text, current_sep)

        refined_units: List[str] = []
        for piece in raw_splits:
            if not piece:
                continue
            if len(piece) <= self.chunk_size:
                refined_units.append(piece)
            else:
                # 单个子段依然超过 chunk_size，使用下一级更细粒度的分隔符继续拆解
                refined_units.extend(self._recursive_break(piece, next_separators))

        return refined_units

    @staticmethod
    def _split_keep_separator(text: str, separator: str) -> List[str]:
        """
        按指定分隔符切分文本，同时把分隔符保留在前一个片段的末尾。
        例如按 '。' 切分 '第一句。第二句。' -> ['第一句。', '第二句。']，保证标点语义完整。
        """
        escaped = re.escape(separator)
        parts = re.split(f"({escaped})", text)

        results: List[str] = []
        # parts 结构为: [正文0, 分隔符0, 正文1, 分隔符1, ..., 正文N]
        for i in range(0, len(parts) - 1, 2):
            combined = parts[i] + parts[i + 1]
            if combined:
                results.append(combined)

        # 处理最后一个可能不带结尾分隔符的尾部片段
        if len(parts) % 2 == 1 and parts[-1]:
            results.append(parts[-1])

        return results

    def _merge_units_with_overlap(self, units: List[str]) -> List[str]:
        """
        滑动窗口合并算法：
        将细粒度语义单元依次拼入当前窗口，直到即将超出 chunk_size 时输出一个完整块；
        随后从当前窗口尾部回退保留不超过 chunk_overlap 长度的单元，作为下一个块的开头上下文。
        """
        merged_chunks: List[str] = []
        current_window: List[str] = []
        current_len = 0

        for unit in units:
            unit_len = len(unit)

            # 若加入当前单元后会超出上限，且当前窗口非空，则先封包输出当前块
            if current_window and (current_len + unit_len > self.chunk_size):
                chunk_text = "".join(current_window).strip()
                if chunk_text:
                    merged_chunks.append(chunk_text)

                # 从窗口左侧不断弹出旧单元，直到剩余长度不超过 chunk_overlap，形成平滑重叠区
                while current_window and (
                    current_len > self.chunk_overlap
                    or (current_len + unit_len > self.chunk_size and len(current_window) > 0)
                ):
                    # 如果剩下的总长已经 <= chunk_overlap 且加上新单元不超限，即可停止弹出
                    if (
                        current_len <= self.chunk_overlap
                        and current_len + unit_len <= self.chunk_size
                    ):
                        break
                    removed = current_window.pop(0)
                    current_len -= len(removed)

            current_window.append(unit)
            current_len += unit_len

        # 别忘了把窗口里最后剩余的内容封包收尾
        if current_window:
            final_text = "".join(current_window).strip()
            if final_text:
                merged_chunks.append(final_text)

        return merged_chunks
