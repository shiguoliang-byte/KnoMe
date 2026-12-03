"""DOCX → Markdown 解析器。

以段落样式（Heading 1-6 / 标题 / Title）识别标题层级，列表样式转列表，
表格转 Markdown 表格；无样式的文档（如纯讲稿）退化为纯段落输出，
"换页"段落转为水平分隔线。
"""

from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from retrieval_graph.ingestion.router import ParseError, ParsedDocument, register

_PAGE_BREAK_TEXTS = {"换页", "page break", "pagebreak"}

_HEADING_STYLES: dict[str, int] = {"Title": 1, "标题": 1}
_HEADING_STYLES.update({f"Heading {i}": i for i in range(1, 7)})
_HEADING_STYLES.update({f"标题 {i}": i for i in range(1, 7)})


def _list_marker(style_name: str) -> str | None:
    lower = style_name.lower()
    if "bullet" in lower or "项目符号" in style_name:
        return "-"
    if "number" in lower or "编号" in style_name:
        return "1."
    return None


def _table_markdown(table: Table) -> str:
    rows = [
        [cell.text.replace("|", "\\|").replace("\n", " ").strip() for cell in row.cells]
        for row in table.rows
    ]
    if not rows:
        return ""
    width = max(len(r) for r in rows)

    def pad(row: list[str]) -> list[str]:
        return row + [""] * (width - len(row))

    lines = [
        "| " + " | ".join(pad(rows[0])) + " |",
        "|" + " --- |" * width,
    ]
    lines.extend("| " + " | ".join(pad(r)) + " |" for r in rows[1:])
    return "\n".join(lines)


@register("docx")
def parse(path: Path) -> ParsedDocument:
    try:
        doc = Document(str(path))
    except Exception as exc:
        raise ParseError(f"无法打开 docx（可能已损坏）: {path}") from exc

    parts: list[str] = []
    numbered = 0
    prev_was_list = False
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                prev_was_list = False
                continue
            if text.lower() in _PAGE_BREAK_TEXTS:
                parts.append("---")
                prev_was_list = False
                continue
            style = para.style.name if para.style is not None else ""
            level = _HEADING_STYLES.get(style)
            marker = _list_marker(style)
            if level:
                parts.append(f"{'#' * level} {text}")
                prev_was_list = False
            elif marker == "-":
                parts.append(f"- {text}")
                prev_was_list = True
            elif marker == "1.":
                numbered = numbered + 1 if prev_was_list else 1
                parts.append(f"{numbered}. {text}")
                prev_was_list = True
            else:
                parts.append(text)
                prev_was_list = False
        elif child.tag == qn("w:tbl"):
            md = _table_markdown(Table(child, doc))
            if md:
                parts.append(md)
            prev_was_list = False

    if not parts:
        raise ParseError(f"docx 中没有可提取内容: {path}")
    return ParsedDocument("\n\n".join(parts) + "\n", "docx", "docx")
