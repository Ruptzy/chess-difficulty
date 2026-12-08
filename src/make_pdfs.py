"""Render the Markdown documents in docs/ to PDF with headless Microsoft Edge.

The project report is laid out as a short book: illustrated cover, title page,
abstract, a contents page with page numbers, and one chapter per section.
The other documents are plain single-flow PDFs.

Usage: python make_pdfs.py            (needs: pip install markdown pymupdf)
"""
import re
import subprocess
from pathlib import Path

import markdown

from common import HOME

DOCS = Path(__file__).resolve().parent.parent / "docs"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CSS = """
@page { size: Letter; margin: 0.85in 0.9in; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.5; color: #1F1D1A; overflow-wrap: break-word; }
h1 + p { font-size: 13pt; margin-bottom: 2pt; } h1 + p + p { color: #55504A; margin-bottom: 14pt; }
p, li { orphans: 3; widows: 3; } li { break-inside: avoid; }
p.cap { text-align: center; font-size: 9pt; margin: 2pt 6% 12pt 6%; break-before: avoid; }
p.tcap { font-size: 9pt; margin: 10pt 0 0 0; break-after: avoid; }
p.fig { margin: 0; break-after: avoid; break-inside: avoid; }
tr { break-inside: avoid; } td code { overflow-wrap: anywhere; }
td:first-child, th:first-child { min-width: 62pt; } th { hyphens: none; }
table.long { break-inside: auto; } p:has(+ p.fig), p.tcap { break-after: avoid; }
ol.toc { columns: 2; column-gap: 36pt; margin: 4pt 0 6pt 0; padding-left: 18pt; } ol.toc li { margin-bottom: 2pt; }
h1 { font-family: Georgia, serif; font-size: 22pt; margin: 0 0 4pt 0; }
h2 { font-family: Georgia, serif; font-size: 14pt; margin: 18pt 0 6pt 0; border-bottom: 1px solid #DDD4BF; padding-bottom: 3pt; break-after: avoid; }
p { margin: 0 0 8pt 0; } li { margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 12pt 0; font-size: 9pt; line-height: 1.38; break-inside: avoid; }
thead { display: table-header-group; }
th { background: #EDE6D3; text-align: left; } th, td { padding: 4pt 7pt; border-bottom: 1px solid #DDD4BF; vertical-align: top; }
img { display: block; margin: 8pt auto 2pt auto; max-height: 2.9in; max-width: 90%; background: #FBF7EC; border: 1px solid #DDD4BF; border-radius: 4px; padding: 8px; break-inside: avoid; }
em { color: #55504A; } code { font-size: 9pt; background: #F4EEDF; padding: 0 2px; }
pre { background: #F4EEDF; padding: 6pt 8pt; font-size: 8.5pt; white-space: pre-wrap; }
"""

# Extra rules for the report only: book layout.
BOOK_CSS = """
@page { margin: 0.9in 1in 0.85in 1in;
        @top-center { content: "How hard is this chess position for a human?"; font: italic 8.5pt Georgia, serif; color: #8A8375; }
        @bottom-center { content: counter(page); font: 9.5pt Georgia, serif; color: #55504A; } }
@page cover { margin: 0; @top-center { content: none; } @bottom-center { content: none; } }
@page titlepage { @top-center { content: none; } @bottom-center { content: none; } }
@page front { @top-center { content: none; } }
html { background: #fff; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.55; }
p { text-align: justify; hyphens: auto; } p.cap, p.tcap { text-align: center; hyphens: manual; } p.tcap { text-align: left; }
table, pre, code { font-family: 'Segoe UI', Arial, sans-serif; } td, th { hyphens: manual; text-align: left; }
.cover { page: cover; width: 8.5in; height: 11in; background: #0A0908; overflow: hidden; }
.cover img { display: block; width: 100%; height: 100%; max-width: none; max-height: none; object-fit: cover; margin: 0; padding: 0; border: 0; border-radius: 0; background: none; }
.titlepage { page: titlepage; text-align: center; height: 8.9in; display: flex; flex-direction: column; }
.titlepage .kind { margin-top: 1.5in; font: 600 9pt 'Segoe UI', sans-serif; letter-spacing: 3.5pt; color: #B8892E; }
.titlepage h1 { font-size: 31pt; line-height: 1.2; margin: 20pt 0.3in 14pt 0.3in; }
.titlepage .sub { font-style: italic; font-size: 15pt; color: #55504A; }
.titlepage .rule { width: 0.9in; border-top: 1.5px solid #B8892E; margin: 34pt auto; }
.titlepage .author { font-size: 15pt; } .titlepage .aff { font-size: 11.5pt; color: #55504A; margin-top: 5pt; }
.titlepage .foot { margin-top: auto; font: 9pt 'Segoe UI', sans-serif; color: #8A8375; line-height: 1.7; }
.front { page: front; break-before: page; }
p:has(+ ol), p:has(+ ul), p:has(+ p.tcap) { break-after: avoid; }
.front h2, .chap h2 { border: 0; font-size: 24pt; margin: 0 0 6pt 0; padding: 0; }
.front .head, .chap { margin: 0.25in 0 20pt 0; padding-bottom: 12pt; border-bottom: 1px solid #DDD4BF; break-after: avoid; }
.chap { break-before: page; } .chap .no { font: 42pt Georgia, serif; color: #B8892E; line-height: 1; margin-bottom: 8pt; }
.abstract p { font-size: 11pt; line-height: 1.65; } .abstract .kw { font-size: 9.5pt; margin-top: 16pt; text-align: left; }
.tocrow { display: flex; align-items: baseline; font-size: 11.5pt; margin-bottom: 11pt; }
.tocrow .n { width: 26pt; color: #B8892E; } .tocrow .dots { flex: 1; border-bottom: 1px dotted #A89F8C; margin: 0 6pt; }
"""


def to_html(name):
    body = markdown.markdown((DOCS / f"{name}.md").read_text(encoding="utf-8"), extensions=["tables", "sane_lists", "fenced_code"])
    body = (body.replace("<p><em>Figure", '<p class="cap"><em>Figure').replace("<p><em>Table", '<p class="tcap"><em>Table')
                .replace("<p><img", '<p class="fig"><img').replace("<h2>Contents</h2>\n<ol>", '<h2>Contents</h2>\n<ol class="toc">'))
    parts = body.split("<table>")           # only a table too long for one page may break across pages
    return parts[0] + "".join(("<table class=\"long\">" if len(q.split("</table>")[0]) > 3200 else "<table>") + q for q in parts[1:])


def print_pdf(name, html, css):
    page = DOCS / f"_{name}.html"
    page.write_text(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{name.replace('_', ' ')}</title>"
                    f"<style>{css}</style></head><body>{html}</body></html>", encoding="utf-8")
    subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={HOME / 'tmp' / 'edge-profile'}", "--no-pdf-header-footer",
                    f"--print-to-pdf={DOCS / (name + '.pdf')}", page.as_uri()], capture_output=True)
    page.unlink()


def book(body, pages):
    """Rearrange the report into cover, title page, abstract, contents and chapters.
    `pages` maps a chapter title to its page number (empty on the first pass)."""
    title = re.search(r"<h1>(.*?)</h1>", body).group(1)
    sub = re.search(r"<p><strong>(.*?)</strong></p>", body).group(1)
    author, aff, kind, date = [s.strip() for s in re.search(r"</strong></p>\s*<p>(.*?)</p>", body).group(1).split("·")]
    abstract = body.split("<h2>Abstract</h2>")[1].split("<h2>Contents</h2>")[0]
    rest = body[body.index("<h2>1. "):]
    chapters = re.findall(r"<h2>(?:(\d+)\. )?(.*?)</h2>", rest)
    rest = re.sub(r"<h2>(\d+)\. (.*?)</h2>", r'<div class="chap"><div class="no">\1</div><h2>\2</h2></div>', rest)
    rest = rest.replace("<h2>References</h2>", '<div class="chap"><h2>References</h2></div>')
    toc = "".join(f'<div class="tocrow"><span class="n">{n}</span><span>{t}</span><span class="dots"></span><span>{pages.get(t, "")}</span></div>'
                  for n, t in chapters)
    return f"""
<div class="cover"><img src="figures/cover.jpg" alt="Cover"></div>
<div class="titlepage"><div class="kind">A MACHINE LEARNING STUDY OF HUMAN ERROR</div><h1>{title}</h1><div class="sub">{sub}</div>
  <div class="rule"></div><div class="author">{author}</div><div class="aff">{aff}</div><div class="aff">{date}</div>
  <div class="foot">{kind}<br>Code and data pipeline: github.com/Ruptzy/chess-difficulty</div></div>
<div class="front abstract"><div class="head"><h2>Abstract</h2></div>{abstract}
  <p class="kw"><strong>Keywords:</strong> human error prediction, chess, deep learning, transfer learning, convolutional neural networks, Maia-2</p></div>
<div class="front"><div class="head"><h2>Contents</h2></div>{toc}</div>
{rest}""", [t for _, t in chapters]


def chapter_pages(pdf, titles):
    """Page number on which each chapter opens (its title stands alone on a line there)."""
    import pymupdf
    found = {}
    for i, page in enumerate(pymupdf.open(pdf)):
        if i < 4:
            continue
        lines = [ln.strip() for ln in page.get_text().splitlines()]
        for t in titles:
            if t not in found and t in lines:
                found[t] = i + 1
    return found


for name in ["Project_report", "MODEL_CARD", "Prior_work_and_novelty"]:
    body = to_html(name)
    if name == "Project_report":
        html, titles = book(body, {})
        print_pdf(name, html, CSS + BOOK_CSS)                       # first pass: find where the chapters fall
        html, _ = book(body, chapter_pages(DOCS / f"{name}.pdf", titles))
        print_pdf(name, html, CSS + BOOK_CSS)
    else:
        print_pdf(name, body, CSS)
    print(name, (DOCS / f"{name}.pdf").stat().st_size)
