"""文档摄取层：识别（magic bytes）→ 路由 → 解析 → Markdown → 切块 → 规范化。

用法：
    from retrieval_graph.ingestion import convert_to_markdown, chunk_file

    markdown = convert_to_markdown("data/raw/论文.pdf")
    docs = chunk_file("data/raw/论文.pdf", user_id="alice")
    await index_graph.graph.ainvoke({"docs": docs}, context={"user_id": "alice"})

命令行：
    PYTHONPATH=src python -m retrieval_graph.ingestion 文件1 文件2 ... \
        -o data/markdown --chunks --user-id alice
"""

from retrieval_graph.ingestion.pipeline import chunk_file
from retrieval_graph.ingestion.router import (
    ParseError,
    ParsedDocument,
    UnsupportedFormatError,
    convert_to_markdown,
    detect_file_type,
    parse_document,
)

__all__ = [
    "ParseError",
    "ParsedDocument",
    "UnsupportedFormatError",
    "chunk_file",
    "convert_to_markdown",
    "detect_file_type",
    "parse_document",
]
