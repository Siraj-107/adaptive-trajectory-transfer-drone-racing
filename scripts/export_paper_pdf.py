"""
Export research paper manuscript (Markdown) to a publication-quality PDF
using native Windows Microsoft Edge headless printing engine.
"""

import os
import re
import sys
import base64
import subprocess
from pathlib import Path
import markdown

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def find_edge_binary() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("Microsoft Edge executable not found on host system.")

def encode_image_base64(img_path: Path) -> str:
    if not img_path.exists():
        print(f"[!] Warning: Image not found at {img_path}")
        return ""
    with open(img_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    ext = img_path.suffix.lower().replace(".", "")
    if ext == "jpg":
        ext = "jpeg"
    return f"data:image/{ext};base64,{data}"

def convert_markdown_to_html(md_path: Path, output_html: Path) -> str:
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 1. Base64 embed all Markdown images
    def replace_image(match):
        alt = match.group(1)
        rel_path = match.group(2).strip()
        
        # Resolve path relative to markdown file directory
        img_file = (md_path.parent / rel_path).resolve()
        if not img_file.exists():
            # Try from project root
            img_file = (PROJECT_ROOT / rel_path.lstrip("../")).resolve()

        b64 = encode_image_base64(img_file)
        if b64:
            return f'<div class="figure-container"><img class="paper-figure" src="{b64}" alt="{alt}" /></div>'
        else:
            return f'<p class="missing-figure">[Figure Missing: {rel_path}]</p>'

    content_with_imgs = re.sub(r'!\[(.*?)\]\((.*?)\)', replace_image, content)

    # 2. Protect display and inline math from Markdown parser emphasis (_ and *)
    math_tokens = []
    def save_math(match):
        idx = len(math_tokens)
        math_tokens.append(match.group(0))
        return f"%%MATH_TOKEN_{idx}%%"

    # Display math $$ ... $$
    protected = re.sub(r'\$\$(.+?)\$\$', save_math, content_with_imgs, flags=re.DOTALL)
    # Inline math $ ... $
    protected = re.sub(r'(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)', save_math, protected)

    # 3. Convert Markdown to HTML
    md_converter = markdown.Markdown(extensions=["tables", "fenced_code"])
    body_html = md_converter.convert(protected)

    # 4. Restore math tokens
    for idx, raw_math in enumerate(math_tokens):
        # Escape any raw HTML entities that KaTeX should process as math
        body_html = body_html.replace(f"%%MATH_TOKEN_{idx}%%", raw_math)

    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Vision-in-the-Loop Adaptive Trajectory Transfer for Autonomous Drone Racing via Sequential Convex Optimization</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js"></script>
<style>
  @page {{
    size: letter;
    margin: 18mm 16mm 20mm 16mm;
    @bottom-center {{
      content: counter(page);
      font-size: 9pt;
      font-family: 'Times New Roman', Times, serif;
    }}
  }}

  body {{
    font-family: 'Times New Roman', 'Nimbus Roman No9 L', Times, serif;
    font-size: 10pt;
    line-height: 1.42;
    color: #111;
    max-width: 820px;
    margin: 0 auto;
    padding: 10px;
    text-align: justify;
    background: #fff;
  }}

  h1:first-of-type {{
    font-size: 18pt;
    font-weight: bold;
    text-align: center;
    line-height: 1.25;
    margin-top: 10px;
    margin-bottom: 14px;
    color: #0b1a30;
  }}

  h2 {{
    font-size: 12pt;
    font-weight: bold;
    text-transform: uppercase;
    border-bottom: 1.5px solid #222;
    padding-bottom: 3px;
    margin-top: 24px;
    margin-bottom: 10px;
    letter-spacing: 0.5px;
    color: #111;
  }}

  h3 {{
    font-size: 10.5pt;
    font-weight: bold;
    margin-top: 16px;
    margin-bottom: 6px;
  }}

  h4 {{
    font-size: 10pt;
    font-weight: bold;
    font-style: italic;
    margin-top: 12px;
    margin-bottom: 4px;
  }}

  p {{
    margin-top: 0;
    margin-bottom: 8px;
    text-indent: 1.5em;
  }}

  p:first-of-type, h2 + p, h3 + p, h4 + p, .no-indent, .figure-caption {{
    text-indent: 0;
  }}

  /* Author block styling */
  body > p:nth-of-type(1) {{
    text-align: center;
    font-size: 11pt;
    text-indent: 0;
    margin-bottom: 4px;
  }}

  body > p:nth-of-type(2),
  body > p:nth-of-type(3),
  body > p:nth-of-type(4),
  body > p:nth-of-type(5) {{
    text-align: center;
    font-size: 9.5pt;
    text-indent: 0;
    line-height: 1.35;
    margin-bottom: 4px;
    color: #222;
  }}

  /* Abstract Box */
  h2#abstract + p {{
    font-size: 9.5pt;
    padding: 10px 14px;
    background: #fdfdfd;
    border-left: 3px solid #003366;
    margin-bottom: 16px;
    text-indent: 0;
  }}

  /* Figures */
  .figure-container {{
    text-align: center;
    margin: 18px 0 8px 0;
    page-break-inside: avoid;
  }}

  .paper-figure {{
    max-width: 95%;
    height: auto;
    border: 1px solid #d4d4d4;
    border-radius: 2px;
  }}

  .figure-caption {{
    font-size: 9pt;
    color: #222;
    text-align: justify;
    margin: 6px auto 16px auto;
    max-width: 95%;
    line-height: 1.35;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 16px 0;
    font-size: 8.5pt;
    page-break-inside: avoid;
  }}

  th, td {{
    border-top: 1px solid #c0c0c0;
    border-bottom: 1px solid #c0c0c0;
    padding: 5px 6px;
    text-align: center;
  }}

  th {{
    border-top: 2px solid #222;
    border-bottom: 1.5px solid #222;
    background-color: #f6f8fa;
    font-weight: bold;
    color: #111;
  }}

  tr:last-child td {{
    border-bottom: 2px solid #222;
  }}

  /* ASCII Diagrams & Code */
  pre {{
    background: #f8f9fa;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 8px 10px;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 7.5pt;
    line-height: 1.25;
    overflow-x: auto;
    page-break-inside: avoid;
  }}

  code {{
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 8.5pt;
    background-color: #f1f3f5;
    padding: 1px 4px;
    border-radius: 3px;
  }}

  pre code {{
    background: transparent;
    padding: 0;
  }}

  /* References */
  ol, ul {{
    margin-top: 4px;
    margin-bottom: 10px;
    padding-left: 22px;
  }}

  li {{
    margin-bottom: 4px;
  }}

  hr {{
    border: 0;
    border-top: 1px solid #e2e8f0;
    margin: 20px 0;
  }}

  .katex-display {{
    margin: 8px 0 !important;
  }}
</style>
</head>
<body>
{body_html}
<script>
document.addEventListener("DOMContentLoaded", function() {{
    renderMathInElement(document.body, {{
        delimiters: [
            {{left: '$$', right: '$$', display: true}},
            {{left: '$', right: '$', display: false}}
        ],
        throwOnError: false
    }});
}});
</script>
</body>
</html>
"""

    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html_template)
    
    return html_template

def render_pdf(html_path: Path, output_pdf: Path) -> bool:
    edge_exe = find_edge_binary()
    print(f"[*] Using Edge engine: {edge_exe}")
    print(f"[*] Rendering HTML: {html_path}")
    print(f"[*] Target PDF:     {output_pdf}")

    in_uri = html_path.resolve().as_uri()
    out_path_str = str(output_pdf.resolve())

    # Build command with --no-pdf-header-footer to suppress date and header URLs
    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={out_path_str}",
        in_uri,
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        print(f"[!] Edge error (code {proc.returncode}): {proc.stderr}")
        return False

    if output_pdf.exists() and output_pdf.stat().st_size > 1000:
        print(f"[+] PDF generated successfully: {output_pdf} ({output_pdf.stat().st_size} bytes)")
        return True
    else:
        print(f"[!] Failed to generate valid PDF.")
        return False

def main():
    md_file = PROJECT_ROOT / "research" / "paper_draft.md"
    html_file = PROJECT_ROOT / "research" / "paper_preview.html"
    pdf_file = PROJECT_ROOT / "research" / "paper.pdf"

    print("=" * 65)
    print("Generating Academic Research Paper PDF")
    print("=" * 65)

    convert_markdown_to_html(md_file, html_file)
    success = render_pdf(html_file, pdf_file)

    if success:
        doc_research = Path(r"C:\Users\Siraj\Documents\DroneRacingResearch\research")
        if doc_research.exists():
            import shutil
            shutil.copy2(pdf_file, doc_research / "paper.pdf")
            shutil.copy2(html_file, doc_research / "paper_preview.html")
            print(f"[+] Synced paper.pdf and preview to {doc_research}")
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()
