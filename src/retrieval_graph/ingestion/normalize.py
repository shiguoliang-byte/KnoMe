"""规范化层：统一 Document 元数据 schema 与确定性 id 生成。

id = sha256(user_id : file_hash : chunk_index)，性质：
- 同一用户重复上传同一文件 → id 不变，向量库 add_documents 按 id upsert，幂等覆盖；
- 文件内容修改 → file_hash 变化 → 写入新 id（旧记录需按 file_hash 另行清理）；
- 不同用户上传相同内容 → id 不同，避免跨用户 upsert 互踩（id 中含 user_id）。
"""

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

_SECTION_KEYS = [f"section_{i}" for i in range(1, 7)]


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def deterministic_id(user_id: str, file_hash: str, chunk_index: int) -> str:
    raw = f"{user_id}:{file_hash}:{chunk_index:05d}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def build_document(
    text: str,
    *,
    user_id: str,
    file_hash: str,
    source: str,
    file_type: str,
    parser: str,
    sections: dict[str, str],
    chunk_index: int,
) -> Document:
    """将切块文本 + 章节元数据规范为统一 schema 的 Document。"""
    section_path = " > ".join(sections[k] for k in _SECTION_KEYS if sections.get(k)) or None
    return Document(
        id=deterministic_id(user_id, file_hash, chunk_index),
        page_content=text,
        metadata={
            "user_id": user_id,
            "source": source,
            "file_type": file_type,
            "file_hash": file_hash,
            "parser": parser,
            "section_path": section_path,
            "chunk_index": chunk_index,
            "upload_time": datetime.now(tz=timezone.utc).isoformat(),
        },
    )
