#!/usr/bin/env python3
from pathlib import Path
from docx import Document
from docx.shared import Inches
import re

ROOT = Path("/workspace/UserBasedCF_24293753_Code")
REPORT_MD = ROOT/"reports"/"Academic_Report.md"
DOCX_OUT = ROOT/"reports"/"Academic_Report.docx"
FIG_DIR = ROOT/"graphs"


def add_heading_or_paragraph(doc: Document, line: str):
    # Map Markdown headings to Word styles
    if line.startswith('### '):
        doc.add_heading(line[4:], level=3)
    elif line.startswith('## '):
        doc.add_heading(line[3:], level=2)
    elif line.startswith('# '):
        doc.add_heading(line[2:], level=1)
    else:
        doc.add_paragraph(line)


def add_markdown_table(doc: Document, md: str):
    rows = [r.strip() for r in md.strip().splitlines() if r.strip()]
    if len(rows) < 2:
        return
    headers = [c.strip().strip('|').strip() for c in rows[0].split('|') if c]
    table = doc.add_table(rows=1, cols=len(headers))
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
    for r in rows[2:]:  # skip separator row
        cols = [c.strip() for c in r.split('|') if c]
        row_cells = table.add_row().cells
        for i, c in enumerate(cols[:len(headers)]):
            row_cells[i].text = c


def main():
    doc = Document()
    doc.core_properties.title = "Academic Report: Collaborative Filtering and Top-N Ensemble"

    if REPORT_MD.exists():
        content = REPORT_MD.read_text()
        # Split on images and tables to handle separately
        tokens = re.split(r'(!\[[^\]]*\]\([^\)]+\))', content)
        for tok in tokens:
            img_match = re.match(r'!\[[^\]]*\]\(([^\)]+)\)', tok)
            if img_match:
                rel_path = img_match.group(1)
                # Resolve relative to graphs dir when prefixed with ../graphs/
                if rel_path.startswith('../graphs/'):
                    img_path = FIG_DIR / rel_path.split('../graphs/')[1]
                else:
                    img_path = ROOT / rel_path
                if img_path.exists():
                    doc.add_picture(str(img_path), width=Inches(6.0))
                continue
            # Handle markdown tables
            if '|' in tok and re.search(r'^\|?\s*[^\n]+\|[^\n]+$', tok, flags=re.M):
                add_markdown_table(doc, tok)
                continue
            # Otherwise, add paragraphs/headings line by line
            for line in tok.splitlines():
                line = line.rstrip()
                if not line:
                    continue
                add_heading_or_paragraph(doc, line)
    else:
        doc.add_paragraph("Report markdown not found: " + str(REPORT_MD))

    DOCX_OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_OUT))
    print("Wrote DOCX:", DOCX_OUT)


if __name__ == '__main__':
    main()