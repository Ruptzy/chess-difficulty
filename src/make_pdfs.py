"""Render the Markdown documents in docs/ to PDF with headless Microsoft Edge.

Usage: python make_pdfs.py            (needs: pip install markdown)
"""
import subprocess
from pathlib import Path

import markdown

from common import HOME

DOCS = Path(__file__).resolve().parent.parent / "docs"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CSS = """
@page { size: Letter; margin: 0.85in 0.9in; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1F1D1A; }
h1 { font-family: Georgia, serif; font-size: 22pt; margin: 0 0 4pt 0; }
h2 { font-family: Georgia, serif; font-size: 14pt; margin: 18pt 0 6pt 0; border-bottom: 1px solid #DDD4BF; padding-bottom: 3pt; break-after: avoid; }
p { margin: 0 0 8pt 0; } li { margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt 0; font-size: 9.5pt; break-inside: avoid; }
th { background: #EDE6D3; text-align: left; } th, td { padding: 4pt 7pt; border-bottom: 1px solid #DDD4BF; vertical-align: top; }
img { display: block; margin: 8pt auto 2pt auto; max-height: 2.9in; max-width: 78%; background: #FBF7EC; border: 1px solid #DDD4BF; border-radius: 4px; padding: 8px; break-inside: avoid; }
em { color: #55504A; } code { font-size: 9pt; background: #F4EEDF; padding: 0 2px; }
pre { background: #F4EEDF; padding: 6pt 8pt; font-size: 8.5pt; white-space: pre-wrap; }
"""

for name in ["Project_report", "MODEL_CARD", "Prior_work_and_novelty"]:
    body = markdown.markdown((DOCS / f"{name}.md").read_text(encoding="utf-8"), extensions=["tables", "sane_lists", "fenced_code"])
    page = DOCS / f"_{name}.html"
    page.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{name.replace('_', ' ')}</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={HOME / 'tmp' / 'edge-profile'}", "--no-pdf-header-footer",
                    f"--print-to-pdf={DOCS / (name + '.pdf')}", page.as_uri()], capture_output=True)
    page.unlink()
    print(name, (DOCS / f"{name}.pdf").stat().st_size)
