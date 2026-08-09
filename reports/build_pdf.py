"""
Convert a report Markdown file to a styled PDF via markdown -> HTML -> WeasyPrint.
Embeds images referenced by relative path. Usage:
    python build_pdf.py final_report.md final_report.pdf
"""
import os
import sys
import base64
import re
import markdown
from xhtml2pdf import pisa

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

CSS = """
@page { size: a4; margin: 2cm 2.2cm; @frame footer { -pdf-frame-content: footerContent; bottom: 1cm; margin-left: 2cm; margin-right: 2cm; height: 1cm; } }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5px; line-height: 1.45; color:#1a1a1a; }
h1 { color:#065A82; font-size:18px; border-bottom:2px solid #065A82; padding-bottom:3px; }
h2 { color:#1C7293; font-size:14px; margin-top:14px; border-bottom:1px solid #CBD8E0; padding-bottom:2px; }
h3 { color:#065A82; font-size:12px; }
table { border-collapse:collapse; width:100%; margin:8px 0; font-size:9px; }
th { background:#065A82; color:#ffffff; padding:4px 6px; text-align:left; }
td { border:1px solid #CBD8E0; padding:3px 6px; }
code { background:#f0f4f7; font-size:9px; }
pre { background:#f6f8fa; padding:6px; border:1px solid #e1e4e8; font-size:8.4px; }
img { max-width:100%; }
strong { color:#0b3d54; }
blockquote { border-left:3px solid #1C7293; margin:6px 0; padding:2px 10px; color:#444; }
"""


def embed_images(html):
    def repl(m):
        src = m.group(1)
        path = src if os.path.isabs(src) else os.path.normpath(os.path.join(ROOT, src))
        if not os.path.exists(path):
            path = os.path.normpath(os.path.join(HERE, src))
        if os.path.exists(path):
            ext = os.path.splitext(path)[1].lstrip(".") or "png"
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            return f'src="data:image/{ext};base64,{b64}"'
        return m.group(0)
    return re.sub(r'src="([^"]+)"', repl, html)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "final_report.md"
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + ".pdf"
    src_path = src if os.path.isabs(src) else os.path.join(HERE, src)
    with open(src_path) as f:
        text = f.read()
    # strip pandoc-style %title metadata lines
    text = re.sub(r'^%.*$', '', text, flags=re.MULTILINE)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    body = embed_images(body)
    footer = '<div id="footerContent" style="text-align:center;font-size:8px;color:#888;">LogiEdge — page <pdf:pagenumber></div>'
    full = (f"<html><head><meta charset='utf-8'><style>{CSS}</style></head>"
            f"<body>{footer}{body}</body></html>")
    out_path = dst if os.path.isabs(dst) else os.path.join(HERE, dst)
    with open(out_path, "wb") as f:
        result = pisa.CreatePDF(full, dest=f)
    if result.err:
        raise SystemExit(f"PDF generation had {result.err} errors")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
