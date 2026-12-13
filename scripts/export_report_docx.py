"""Export docs/report/BAO_CAO_TONG_HOP_ITS.md (including embedded figures & tables) to a formatted Word .docx."""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document
from docx.shared import Inches, Pt


def _clean_md(text):
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = text.replace('**', '').replace('`', '').replace('$$', '')
    return text.strip()


def export_docx(md_path, out_docx):
    md_path = Path(md_path)
    out_docx = Path(out_docx)
    lines = md_path.read_text(encoding='utf-8').splitlines()

    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(12)

    in_code = False
    code_buf = []
    table_buf = []

    def flush_table():
        nonlocal table_buf
        if len(table_buf) >= 2:
            rows = []
            for idx, r in enumerate(table_buf):
                cells = [c.strip() for c in r.strip().strip('|').split('|')]
                if idx == 1 and all(set(c) <= set('-: ') for c in cells):
                    continue
                rows.append(cells)
            if rows:
                ncols = max(len(r) for r in rows)
                tbl = doc.add_table(rows=len(rows), cols=ncols)
                tbl.style = 'Table Grid'
                for ri, row in enumerate(rows):
                    for ci in range(ncols):
                        val = _clean_md(row[ci]) if ci < len(row) else ''
                        cell = tbl.cell(ri, ci)
                        cell.text = val
                        if ri == 0:
                            for p in cell.paragraphs:
                                for run in p.runs:
                                    run.bold = True
        table_buf = []

    for raw in lines:
        line = raw.rstrip()
        if line.startswith('```'):
            flush_table()
            if in_code:
                p = doc.add_paragraph('\n'.join(code_buf))
                for run in p.runs:
                    run.font.name = 'Consolas'
                    run.font.size = Pt(9.5)
                code_buf = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue

        if line.strip().startswith('|') and line.strip().endswith('|'):
            table_buf.append(line)
            continue
        flush_table()

        if not line.strip() or line.strip() == '---':
            continue

        m_img = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)', line.strip())
        if m_img:
            caption, rel_img = m_img.group(1), m_img.group(2)
            img_file = (md_path.parent / rel_img).resolve()
            if img_file.is_file():
                doc.add_picture(str(img_file), width=Inches(6.0))
                cap = doc.add_paragraph(caption)
                cap.alignment = 1
                for r in cap.runs:
                    r.italic = True
                    r.font.size = Pt(10.5)
            continue

        if line.startswith('# '):
            doc.add_heading(_clean_md(line[2:]), level=0)
        elif line.startswith('## '):
            doc.add_heading(_clean_md(line[3:]), level=1)
        elif line.startswith('### '):
            doc.add_heading(_clean_md(line[4:]), level=2)
        elif line.startswith('#### '):
            doc.add_heading(_clean_md(line[5:]), level=3)
        elif line.lstrip().startswith(('- ', '* ')):
            doc.add_paragraph(_clean_md(line.lstrip()[2:]), style='List Bullet')
        elif re.match(r'^\s*\d+\.\s+', line):
            doc.add_paragraph(_clean_md(re.sub(r'^\s*\d+\.\s+', '', line)), style='List Number')
        else:
            doc.add_paragraph(_clean_md(line))

    flush_table()
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f'Exported Word report -> {out_docx} ({out_docx.stat().st_size:,} bytes)')


if __name__ == '__main__':
    export_docx(
        ROOT / 'docs/report/BAO_CAO_TONG_HOP_ITS.md',
        ROOT / 'docs/report/BAO_CAO_TONG_HOP_ITS.docx',
    )
