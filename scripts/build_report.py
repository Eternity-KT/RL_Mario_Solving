"""Xuất báo cáo Markdown thành PDF A4 (Mục 6 của đề: tối đa 8 trang).

    python scripts/build_report.py
    python scripts/build_report.py --src docs/bao-cao/bao-cao-nhap.md --out docs/bao-cao/bao-cao.pdf

Cần: `pip install markdown pypdf` và Microsoft Edge hoặc Google Chrome (in PDF bằng chế độ headless).
Script bỏ mục "Ghi chú cho nhóm" và các chú thích `<!-- ... -->`, cảnh báo nếu còn chỗ `[CHÈN`.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chromium-browser",
]

CSS = """
@page { size: A4; margin: 12mm 14mm 12mm 14mm; }
body { font-family: "Times New Roman", "Cambria", serif; font-size: 10pt; line-height: 1.25;
       color: #111; text-align: justify; }
h1 { font-size: 17pt; text-align: center; margin: 0 0 4pt; }
h1 + p { text-align: center; margin: 0 0 4pt; }
h2 { font-size: 13pt; margin: 10pt 0 4pt; border-bottom: 1px solid #999; padding-bottom: 1pt; }
h3 { font-size: 11.5pt; margin: 8pt 0 3pt; }
p, li { margin: 3pt 0; }
ul, ol { margin: 2pt 0; padding-left: 18pt; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 5pt; font-size: 8.2pt;
        text-align: left; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #888; padding: 1.5pt 3.5pt; vertical-align: top; }
th { background: #e8e8e8; }
img { display: block; margin: 4pt auto 0; max-width: 100%; }
img.wide { width: 100%; }
img.curve { width: 76%; }
img.map { width: 40%; }
img.fail { width: 62%; }
.row { display: flex; gap: 2%; page-break-inside: avoid; }
.row .fig { width: 49%; }
.row img { width: 100%; }
p.cap { text-align: center; font-size: 9pt; margin: 1pt 0 6pt; }
blockquote { margin: 3pt 10pt; padding-left: 6pt; border-left: 3px solid #aaa; color: #333; }
hr { display: none; }
.fig { page-break-inside: avoid; }
"""

# Cỡ ảnh theo tên tệp; mặc định là toàn bề ngang.
IMG_CLASS = {"ban_do_me_cung_4_4.png": "map", "learning_curves_6_panel.png": "curve",
             "08_failure_analysis.png": "fail"}


def prepare(md_text: str) -> str:
    md_text = md_text.split("## Ghi chú cho nhóm")[0]
    md_text = re.sub(r"<!--.*?-->\s*", "", md_text, flags=re.S)
    return md_text


def to_html(md_text: str, base: Path) -> str:
    body = markdown.markdown(md_text, extensions=["tables", "sane_lists"])
    # Ghép ảnh + chú thích in nghiêng ngay sau thành một khối không bị ngắt trang.
    def fig(m):
        alt, src, cap = m.group(1), m.group(2), m.group(3)
        cls = IMG_CLASS.get(Path(src).name, "wide")
        uri = (base / src).resolve().as_uri()
        return f'<div class="fig"><img class="{cls}" src="{uri}" alt="{alt}"><p class="cap">{cap}</p></div>'
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>\s*<p><em>(.*?)</em></p>', fig, body, flags=re.S)
    # Hai hình đứng liền nhau (không có chữ ở giữa) được đặt cạnh nhau trên một hàng.
    one = r'(<div class="fig"><img [^>]*><p class="cap">(?:(?!</p>).)*</p></div>)'
    body = re.sub(one + r'\s*' + one,
                  r'<div class="row">\1\2</div>', body, flags=re.S)
    return f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>'


def find_browser() -> str:
    for b in BROWSERS:
        p = shutil.which(b) or (b if Path(b).is_file() else None)
        if p:
            return p
    sys.exit("Không tìm thấy Edge/Chrome để in PDF.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="docs/bao-cao/bao-cao-nhap.md")
    ap.add_argument("--out", default="docs/bao-cao/bao-cao.pdf")
    ap.add_argument("--max-pages", type=int, default=8)
    a = ap.parse_args()
    src, out = ROOT / a.src, ROOT / a.out
    md_text = prepare(src.read_text(encoding="utf-8"))
    left = re.findall(r"\[CHÈN[^\]]*\]", md_text)
    html_path = out.with_suffix(".html")
    html_path.write_text(to_html(md_text, src.parent), encoding="utf-8")
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={out}", html_path.as_uri()],
                   check=True, capture_output=True, timeout=180)
    html_path.unlink()
    n = len(PdfReader(str(out)).pages)
    print(f"{out.relative_to(ROOT)}: {n} trang (giới hạn {a.max_pages})" + ("" if n <= a.max_pages else "  -> VƯỢT GIỚI HẠN"))
    if left:
        print(f"CẢNH BÁO: còn {len(left)} chỗ [CHÈN ...] chưa điền.")


if __name__ == "__main__":
    main()
