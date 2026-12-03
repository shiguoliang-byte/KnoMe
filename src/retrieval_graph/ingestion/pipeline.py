"""摄取管线：解析（识别+路由）→ 切块 → 规范化。

产出可直接进入 index_graph 的 Document 列表：

    docs = chunk_file("data/raw/论文.pdf", user_id="alice")
    await index_graph.graph.ainvoke({"docs": docs}, context={"user_id": "alice"})
"""
from pathlib import Path
from langchain_core.documents import Document

from retrieval_graph.ingestion.chunking import split_markdown
from retrieval_graph.ingestion.normalize import build_document, file_sha256
from retrieval_graph.ingestion.router import parse_document


def chunk_file(
    path: str | Path,
    *,
    user_id: str = "default-user",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """单文件 → 统一 schema 的 Document[]（确定性 id，可重复入库幂等）。"""
    path = Path(path)
    parsed = parse_document(path)
    file_hash = file_sha256(path)
    pieces = split_markdown(parsed.markdown, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        build_document(
            text,
            user_id=user_id,
            file_hash=file_hash,
            source=path.name,
            file_type=parsed.file_type,
            parser=parsed.parser,
            sections=sections,
            chunk_index=index,
        )
        for index, (text, sections) in enumerate(pieces)
    ]
