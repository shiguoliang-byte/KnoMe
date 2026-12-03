"""命令行入口（agent 友好：逐文件输出状态，单文件失败不中断整批）。

用法：
    python -m retrieval_graph.ingestion FILE [FILE ...] [-o OUT_DIR] [--chunks] [--user-id ID]
"""

import argparse
import json
import sys
from pathlib import Path

from retrieval_graph.ingestion import chunk_file, parse_document
from retrieval_graph.ingestion.router import ParseError, UnsupportedFormatError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m retrieval_graph.ingestion",
        description="将 pdf / docx 文档转换为 Markdown，可选输出切块结果",
    )
    parser.add_argument("files", nargs="+", help="待转换的文件路径")
    parser.add_argument(
        "-o", "--out-dir", default="data/markdown", help="输出目录（默认 data/markdown）"
    )
    parser.add_argument(
        "--chunks", action="store_true", help="额外输出切块结果（<文件名>.chunks.jsonl）"
    )
    parser.add_argument(
        "--user-id", default="default-user", help="切块元数据中的 user_id（默认 default-user）"
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = 0
    output_sources: dict[str, Path] = {}
    for file in args.files:
        path = Path(file)
        try:
            # Windows 文件名不区分大小写；Markdown 和切块文件共用同一名称。
            output_key = path.stem.casefold()
            if output_key in output_sources:
                raise ParseError(
                    f"输出文件名冲突: {path} 与 {output_sources[output_key]} "
                    f"均输出为 {path.stem}.md；请重命名或分别指定输出目录"
                )
            output_sources[output_key] = path
            parsed = parse_document(path)
            dest = out_dir / (path.stem + ".md")
            dest.write_text(parsed.markdown, encoding="utf-8")
            headings = sum(1 for line in parsed.markdown.splitlines() if line.startswith("#"))
            print(f"[OK] {path.name} ({parsed.file_type}/{parsed.parser}) -> {dest} "
                  f"({len(parsed.markdown) // 1024}KB, {headings} 个标题)")
            if args.chunks:
                docs = chunk_file(path, user_id=args.user_id)
                chunk_dest = out_dir / (path.stem + ".chunks.jsonl")
                with chunk_dest.open("w", encoding="utf-8") as f:
                    for doc in docs:
                        f.write(json.dumps(
                            {"id": doc.id, "text": doc.page_content, "metadata": doc.metadata},
                            ensure_ascii=False,
                        ) + "\n")
                print(f"[OK] {path.name} -> {chunk_dest} ({len(docs)} 个块)")
        except (UnsupportedFormatError, ParseError, OSError) as exc:
            failed += 1
            print(f"[FAIL] {path.name}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
