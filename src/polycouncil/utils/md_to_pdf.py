#!/usr/bin/env python3
"""Convert Markdown reports to PDF with proper CJK (Chinese) font support.

Usage:
    python md_to_pdf.py council_runs/polycouncil_report.md
    python md_to_pdf.py council_runs/*.md          # batch
    python md_to_pdf.py --all                      # convert all 3 latest reports
"""
import argparse
import pathlib
import sys

import markdown
from weasyprint import HTML

CSS = """
@page {
    size: A4;
    margin: 2cm 2.2cm;
}
body {
    font-family: "PingFang SC", "Hiragino Sans GB", "Songti SC",
                 "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
    font-size: 11pt;
    line-height: 1.65;
    color: #222;
}
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 4pt; }
h2 { font-size: 16pt; margin-top: 18pt; color: #1a1a1a; }
h3 { font-size: 13pt; margin-top: 14pt; }
code {
    font-family: "SF Mono", "Menlo", "Consolas", monospace;
    font-size: 9.5pt;
    background: #f4f4f4;
    padding: 1px 4px;
    border-radius: 3px;
}
pre {
    background: #f4f4f4;
    padding: 8px 12px;
    border-radius: 4px;
    overflow-x: auto;
    font-size: 9pt;
}
pre code { background: none; padding: 0; }
ul, ol { padding-left: 1.5em; }
li { margin-bottom: 2pt; }
strong { color: #111; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; }
th, td { border: 1px solid #ccc; padding: 4pt 8pt; font-size: 10pt; }
th { background: #f0f0f0; }
"""

EXTENSIONS = ["tables", "fenced_code", "toc", "sane_lists", "smarty"]


def convert(md_path: pathlib.Path, out_path: pathlib.Path | None = None):
    text = md_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(text, extensions=EXTENSIONS)
    html_full = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<style>{CSS}</style></head>
<body>{html_body}</body></html>"""
    if out_path is None:
        out_path = md_path.with_suffix(".pdf")
    HTML(string=html_full).write_pdf(str(out_path))
    print(f"  -> {out_path}  ({out_path.stat().st_size / 1024:.0f} KB)")


def main():
    parser = argparse.ArgumentParser(description="MD -> PDF with CJK support")
    parser.add_argument("files", nargs="*", help="Markdown files to convert")
    parser.add_argument("--all", action="store_true",
                        help="Convert qy/lex/lem council reports")
    args = parser.parse_args()

    council = pathlib.Path(__file__).resolve().parents[3] / "outputs" / "council_runs"

    if args.all:
        targets = [
            council / "polycouncil_report.md",
            council / "lex_council_report.md",
            council / "lem_council_report.md",
        ]
    elif args.files:
        targets = [pathlib.Path(f) for f in args.files]
    else:
        parser.print_help()
        sys.exit(1)

    for md in targets:
        if not md.exists():
            print(f"  SKIP (not found): {md}")
            continue
        print(f"Converting {md.name} ...")
        convert(md)


if __name__ == "__main__":
    main()
