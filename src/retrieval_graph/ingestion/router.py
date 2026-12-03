"""识别层与路由层。

识别层基于文件内容（magic bytes）判断真实类型，不信任扩展名；
路由层将文件分派到对应解析器（通过 register 注册，便于后续扩展 xlsx/csv 等）。
"""

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


class UnsupportedFormatError(Exception):
    """文件类型不受支持或无法识别。"""


class ParseError(Exception):
    """文件类型正确，但内容解析失败（如扫描件、损坏文件）。"""


@dataclass(frozen=True)
class ParsedDocument:
    """解析层的统一输出：Markdown 文本 + 溯源信息。"""

    markdown: str
    file_type: str  # "pdf" / "docx"
    parser: str  # 具体解析策略，如 "pdf-toc" / "pdf-font" / "docx"


ParserFn = Callable[[Path], ParsedDocument]


_PARSERS: dict[str, ParserFn] = {}
_PARSERS_LOADED = False

_PDF_MAGIC = b"%PDF"
_ZIP_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def register(file_type: str) -> Callable[[ParserFn], ParserFn]:
    """将解析器注册到路由表。"""

    def decorator(fn: ParserFn) -> ParserFn:
        _PARSERS[file_type] = fn
        return fn

    return decorator


def _load_parsers() -> None:
    global _PARSERS_LOADED
    if not _PARSERS_LOADED:
        from retrieval_graph.ingestion import parsers  # noqa: F401  触发注册

        _PARSERS_LOADED = True


def detect_file_type(path: str | Path) -> str:
    """识别文件真实类型，返回 "pdf" / "docx" 等；无法处理时抛 UnsupportedFormatError。"""
    path = Path(path)
    if not path.is_file():
        raise UnsupportedFormatError(f"文件不存在: {path}")

    with path.open("rb") as f:
        head = f.read(8)
    if not head:
        raise UnsupportedFormatError(f"空文件: {path}")

    ext = path.suffix.lower()

    if head.startswith(_PDF_MAGIC):
        return "pdf"

    if head.startswith(_ZIP_MAGIC):
        try:
            with zipfile.ZipFile(path) as zf:
                names = set(zf.namelist())
        except zipfile.BadZipFile as exc:
            raise UnsupportedFormatError(f"损坏的 Office 文件: {path}") from exc
        if "word/document.xml" in names:
            return "docx"
        kind = "xlsx" if "xl/workbook.xml" in names else "pptx" if "ppt/presentation.xml" in names else "zip"
        raise UnsupportedFormatError(
            f"暂不支持该格式（识别为 {kind}），当前仅支持 pdf / docx: {path}"
        )

    if head.startswith(_OLE_MAGIC):
        raise UnsupportedFormatError(
            f"老版 Office 二进制格式（.doc/.xls），请先另存为 .docx 后重试: {path}"
        )

    if ext in (".pdf", ".docx"):
        return ext.lstrip(".")

    raise UnsupportedFormatError(f"无法识别的文件类型: {path}（当前支持 pdf / docx）")


def parse_document(path: str | Path) -> ParsedDocument:
    """识别 → 路由 → 解析，返回 Markdown 与溯源信息。"""
    file_type = detect_file_type(path)
    _load_parsers()
    parser = _PARSERS.get(file_type)
    if parser is None:
        raise UnsupportedFormatError(f"类型 {file_type} 已识别但未注册解析器")
    return parser(Path(path))


def convert_to_markdown(path: str | Path) -> str:
    """识别 → 路由 → 解析，返回 Markdown 文本。"""
    return parse_document(path).markdown