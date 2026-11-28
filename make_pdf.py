"""Build REPORT.pdf from REPORT.md (needs the Python packages markdown and weasyprint).

    python3 make_pdf.py
"""
import os

import markdown
from weasyprint import HTML

ROOT = os.path.dirname(os.path.abspath(__file__))

CSS = """
@page { size: A4; margin: 18mm 17mm; @bottom-center { content: counter(page); font-size: 9pt; } }
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; }
h1 { font-size: 20pt; }
h2 { font-size: 15pt; margin-top: 1.4em; border-bottom: 1px solid #999; }
h3 { font-size: 12pt; margin-top: 1.2em; }
h2, h3 { page-break-after: avoid; }
img { max-width: 80%; border: 1px solid #ccc; }
p.fig { text-align: center; page-break-before: avoid; }   /* keep with its heading */
p, table, pre { page-break-inside: avoid; }
table { border-collapse: collapse; margin: 0.6em 0; }
th, td { border: 1px solid #999; padding: 3px 8px; text-align: left; }
th { background: #eee; }
code, pre { font-family: "DejaVu Sans Mono", monospace; font-size: 9pt; }
pre { background: #f4f4f4; padding: 8px; }
"""

with open(os.path.join(ROOT, "REPORT.md")) as f:
    body = markdown.markdown(f.read(), extensions=["tables", "fenced_code"])
body = body.replace("<p><img", '<p class="fig"><img')

html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
HTML(string=html, base_url=ROOT).write_pdf(os.path.join(ROOT, "REPORT.pdf"))
print("wrote REPORT.pdf")
