"""PDF → Markdown 解析器。

策略（按优先级）：
1. TOC 驱动：PDF 内置书签目录给出标题层级时，按目录条目（页码+标题）定位标题块，最可靠。
2. 字号启发式：无目录时，以正文字号（按字符量取众数）为基准，显著更大的字号判定为标题，
   字号降序映射为标题层级。
共性处理：双栏阅读顺序重排、页眉页脚/页码剔除、被拆分的标题块合并、扫描件检测。
"""

import re
from collections import Counter
from pathlib import Path

import pymupdf

from retrieval_graph.ingestion.router import ParseError, ParsedDocument, register

_MIN_CHARS_PER_PAGE = 30
_MAX_HEADING_LEN = 120
_MERGE_GAP = 12


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF or 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF


def _join_lines(lines: list[str]) -> str:
    """按行拼接段落文本：CJK 边界直接拼接，西文边界补空格。"""
    if not lines:
        return ""
    out = lines[0]
    for ln in lines[1:]:
        if not ln:
            continue
        if out and (_is_cjk(out[-1]) or _is_cjk(ln[0])):
            out += ln
        else:
            out += " " + ln
    return out.strip()


def _norm(text: str) -> str:
    """标题匹配用的归一化：仅保留字母/数字/CJK，小写。"""
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]", "", text).lower()


_NUM_PREFIX = re.compile(r"^[\s\d.．、·０-９]+")


def _heading_prefix(
    block_text: str, nt: str, *, continuation: bool = False
) -> tuple[str, str] | None:
    """匹配标题前缀，返回尚未匹配的标题与块内剩余正文；不丢弃正文后缀。"""
    candidates = [block_text]
    if not continuation:
        candidates.append(_NUM_PREFIX.sub("", block_text))
    for text in candidates:
        normalized = _norm(text)
        if not normalized:
            continue
        if normalized.startswith(nt):
            # 将归一化后的标题长度映射回原文位置，保留正文中的标点和空格。
            positions = [i for i, ch in enumerate(text) if _norm(ch)]
            end = positions[len(nt) - 1] + 1
            return "", text[end:].strip() if normalized != nt else ""
        if (
            (continuation or len(normalized) >= 8)
            and len(text) <= _MAX_HEADING_LEN
            and nt.startswith(normalized)
        ):
            return nt[len(normalized):], ""
    return None


def _order_blocks(blocks: list[dict], page_width: float) -> None:
    """按阅读顺序重排块。

    - 无通栏块：双栏排版，左栏（按 y）在前、右栏（按 y）在后。
    - 全为通栏块：单栏，按 (y, x) 排。
    - 混合版面（如论文首页：通栏标题+双栏正文）：通栏块作"脊柱"，
      栏内块按 y 归入脊柱分隔的竖直带中，带内先左栏后右栏。
    """
    mid = page_width / 2

    def is_fullwidth(b: dict) -> bool:
        x0, _, x1, _ = b["bbox"]
        return x0 < mid - 15 and x1 > mid + 20

    if len(blocks) < 3 or all(is_fullwidth(b) for b in blocks):
        blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        return

    spine = sorted(
        (b for b in blocks if is_fullwidth(b)), key=lambda b: (b["bbox"][1], b["bbox"][0])
    )
    columns = [b for b in blocks if not is_fullwidth(b)]

    def col_key(b: dict):
        x0, y0, x1, _ = b["bbox"]
        return (0 if (x0 + x1) / 2 < mid else 1, y0, x0)

    bands: list[list[dict]] = [[] for _ in range(len(spine) + 1)]
    for b in columns:
        idx = sum(1 for s in spine if s["bbox"][3] <= b["bbox"][1])
        bands[idx].append(b)
    ordered: list[dict] = []
    for i, s in enumerate(spine):
        ordered.extend(sorted(bands[i], key=col_key))
        ordered.append(s)
    ordered.extend(sorted(bands[-1], key=col_key))
    blocks[:] = ordered


def _page_blocks(page: "pymupdf.Page") -> list[dict]:
    """提取一页的文本块，处理双栏阅读顺序。"""
    blocks = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        lines = []
        size_chars: Counter[int] = Counter()
        for line in b["lines"]:
            # 逐 span 拼接：按水平间距补空格（PDF 常把空格编码为定位而非字符）
            pieces: list[str] = []
            last_char = ""
            prev_x1: float | None = None
            for s in line["spans"]:
                text = s["text"]
                if not text:
                    continue
                x0, _, x1, _ = s["bbox"]
                if prev_x1 is not None and last_char:
                    gap = x0 - prev_x1
                    if (
                        not last_char.isspace()
                        and not text[0].isspace()
                        and gap > max(0.8, s["size"] * 0.14)
                        and not (_is_cjk(last_char) and _is_cjk(text[0]))
                    ):
                        pieces.append(" ")
                pieces.append(text)
                last_char = text[-1]
                prev_x1 = x1
                if text.strip():
                    size_chars[round(s["size"])] += len(text.strip())
            line_text = "".join(pieces).strip()
            if line_text:
                lines.append(line_text)
        if not lines:
            continue
        blocks.append({
            "bbox": b["bbox"],
            "page_height": page.rect.height,
            "text": _join_lines(lines),
            "size": size_chars.most_common(1)[0][0],
        })

    _order_blocks(blocks, page.rect.width)
    for i, b in enumerate(blocks):
        b["page"] = page.number
        b["index"] = i
    return blocks


def _strip_running_headers(pages: list[list[dict]]) -> None:
    """仅在页顶/页底边缘剔除重复短文本与数字页码，保留正文中的重复内容。"""
    n = len(pages)
    if n < 3:
        return
    def margin(b: dict) -> str | None:
        height = b["page_height"]
        if b["bbox"][3] <= height * 0.08:
            return "header"
        if b["bbox"][1] >= height * 0.92:
            return "footer"
        return None

    counter: Counter[tuple[str, str]] = Counter()
    for pg in pages:
        candidates = {
            (edge, re.sub(r"\s+", "", b["text"]))
            for b in pg if (edge := margin(b)) is not None
        }
        for edge, t in candidates:
            if 0 < len(t) <= 60:
                counter[(edge, t)] += 1
    repeated = {t for t, c in counter.items() if c > n / 2}
    for pg in pages:
        pg[:] = [
            b for b in pg
            if margin(b) is None or (
                not b["text"].strip().isdigit()
                and (margin(b), re.sub(r"\s+", "", b["text"])) not in repeated
            )
        ]


def _toc_markdown(pages: list[list[dict]], toc: list[tuple[int, str, int]]) -> str:
    """按书签目录定位标题并生成 Markdown。"""
    n_pages = len(pages)
    heading_at: dict[tuple[int, int], tuple[int, str]] = {}
    consumed: set[tuple[int, int]] = set()
    remainders: dict[tuple[int, int], str] = {}

    for raw_level, title, page_no in toc:
        level = min(max(raw_level, 1), 6)
        title = title.strip()
        nt = _norm(title)
        if not nt:
            continue
        pno = page_no - 1
        matched = None
        for pp in (pno, pno + 1, pno - 1):
            if not 0 <= pp < n_pages:
                continue
            for pos, b in enumerate(pages[pp]):
                if (b["page"], b["index"]) in consumed:
                    continue
                prefix = _heading_prefix(b["text"], nt)
                if prefix is not None:
                    matched = (pp, pos, b, prefix)
                    break
            if matched:
                break
        if not matched:
            continue
        pp, pos, b, (remaining_title, body) = matched
        key = (b["page"], b["index"])
        heading_at[key] = (level, title)
        consumed.add(key)
        remainders[key] = body
        # 吸收被拆分到后续块的标题余段（如长标题折行）
        for nb in pages[pp][pos + 1:]:
            next_key = (nb["page"], nb["index"])
            if not remaining_title or next_key in consumed:
                break
            prefix = _heading_prefix(nb["text"], remaining_title, continuation=True)
            if prefix is None:
                break
            remaining_title, body = prefix
            consumed.add(next_key)
            remainders[next_key] = body

    parts = []
    for pg in pages:
        for b in pg:
            key = (b["page"], b["index"])
            if key in heading_at:
                level, title = heading_at[key]
                parts.append(f"{'#' * level} {title}")
            elif key not in consumed:
                parts.append(b["text"])
            if remainders.get(key):
                parts.append(remainders[key])
    return "\n\n".join(parts)


def _font_markdown(pages: list[list[dict]]) -> str:
    """无目录时按字号判定标题层级。"""
    size_chars: Counter[int] = Counter()
    for pg in pages:
        for b in pg:
            size_chars[b["size"]] += len(b["text"])
    if not size_chars:
        raise ParseError("未能提取到文本")
    body_size = size_chars.most_common(1)[0][0]
    heading_sizes = sorted(
        (s for s, c in size_chars.items() if s >= body_size + 2 and c >= 4),
        reverse=True,
    )[:5]
    level_of = {s: i + 1 for i, s in enumerate(heading_sizes)}

    parts = []
    for pg in pages:
        i = 0
        while i < len(pg):
            b = pg[i]
            if b["size"] in level_of and b["text"].strip() and len(b["text"]) <= _MAX_HEADING_LEN:
                level = level_of[b["size"]]
                text = b["text"]
                cur_y1 = b["bbox"][3]
                j = i + 1
                while j < len(pg):
                    nb = pg[j]
                    gap = nb["bbox"][1] - cur_y1
                    if (
                        nb["size"] == b["size"]
                        and -5 <= gap <= _MERGE_GAP
                        and len(text) + len(nb["text"]) <= _MAX_HEADING_LEN
                    ):
                        text = _join_lines([text, nb["text"]])
                        cur_y1 = max(cur_y1, nb["bbox"][3])
                        j += 1
                    else:
                        break
                parts.append(f"{'#' * level} {text}")
                i = j
            else:
                if b["text"].strip():
                    parts.append(b["text"])
                i += 1
    return "\n\n".join(parts)


@register("pdf")
def parse(path: Path) -> ParsedDocument:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise ParseError(f"无法打开 PDF（可能已损坏或加密）: {path}") from exc
    try:
        if doc.needs_pass:
            raise ParseError(f"PDF 需要密码，请解密后重试: {path}")
        if doc.page_count == 0:
            raise ParseError(f"PDF 无页面: {path}")
        pages = [_page_blocks(page) for page in doc]
        _strip_running_headers(pages)
        total_chars = sum(len(b["text"]) for pg in pages for b in pg)
        if total_chars < _MIN_CHARS_PER_PAGE * doc.page_count:
            raise ParseError(
                f"疑似扫描件 PDF（平均每页仅 {total_chars // doc.page_count} 字符），"
                "无文本层，需 OCR 后再处理"
            )
        toc = [e for e in doc.get_toc() if e[1].strip()]
        markdown = _toc_markdown(pages, toc) if toc else _font_markdown(pages)
        if len(markdown.strip()) < 50:
            raise ParseError(f"未能从 PDF 提取到有效文本: {path}")
        return ParsedDocument(markdown, "pdf", "pdf-toc" if toc else "pdf-font")
    except ParseError:
        raise
    except (ValueError, RuntimeError, OSError) as exc:
        raise ParseError(f"无法解析 PDF（可能已损坏或加密）: {path}") from exc
    finally:
        doc.close()
