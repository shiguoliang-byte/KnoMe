"""切块层：按文档结构选择切块策略。

- 含标题层级的 Markdown（论文/技术文档）→ 先按标题层级切
  （MarkdownHeaderTextSplitter，标题保留在块内），超大章节再按尺寸细切
  （RecursiveCharacterTextSplitter），细切后的子块继承章节元数据；
- 无标题的纯文本（如讲稿）→ 直接按尺寸递归切块。
"""

import re

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

_HEADERS_TO_SPLIT_ON = [(f"{'#' * level}", f"section_{level}") for level in range(1, 7)]
_HEADING_RE = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)


def split_markdown(
    markdown: str, *, chunk_size: int = 500, chunk_overlap: int = 50
) -> list[tuple[str, dict[str, str]]]:
    """切分为 (文本, 章节元数据) 列表。

    章节元数据形如 {"section_1": "3 方法", "section_2": "3.2 注意力机制"}，
    无章节信息的块（标题前导内容 / 无标题文档）元数据为空 dict。
    """
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    if not _HEADING_RE.search(markdown):
        return [(t, {}) for t in size_splitter.split_text(markdown) if t.strip()]

    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT_ON, strip_headers=False
    )
    pieces: list[tuple[str, dict[str, str]]] = []
    for doc in md_splitter.split_text(markdown):
        sections = {k: v for k, v in doc.metadata.items() if v}
        if len(doc.page_content) <= chunk_size:
            pieces.append((doc.page_content, sections))
        else:
            pieces.extend((t, sections) for t in size_splitter.split_text(doc.page_content))
    return [(text, sections) for text, sections in pieces if text.strip()]
