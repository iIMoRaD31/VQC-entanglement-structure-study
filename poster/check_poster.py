"""Checks on the built poster: forbidden words, leftover placeholders and brackets, page count,
and the bottom edge of each column in the PNG preview. Reads only files in poster/.

Run from the study folder after render_poster.sh:  python3 poster/check_poster.py
"""
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
DOCX, PDF, PNG = (HERE / f"Capstone_Poster.{e}" for e in ("docx", "pdf", "png"))
QR_BLOCK = {"Replace with verified QR", "Demo • Repository • Final Report"}  # left untouched on request
# "script" is matched except inside "descriptor(s)", a term the poster brief itself uses.
FORBIDDEN = [r"qiskit", r"pytorch", r"torch", r"repositor", r"(?<!de)script", r"config", r"hash", r"seed",
             r"run", r"worker", r"recipe", r"pilot", r"confirmation", r"preliminary", r"lock",
             r"int_", r"pair_", r"rand_", r"\bH[123]\b", r"rung", r"learning rate", r"epoch",
             r"batch", r"patience", r"initiali[sz]", r"\.py\b", r"\.ya?ml", r"\.json", r"\.csv",
             r"\.md\b", r"instruction", r"placeholder", r"\[names\]", r"\[program\]"]
REF = re.compile(r"^\[\d+(, \d+)*\]$")


def docx_paragraphs():
    xml = zipfile.ZipFile(DOCX).read("word/document.xml").decode("utf-8")
    out = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        text = "".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", p))
        if text.strip():
            out.append(text.replace("&amp;", "&"))
    return out


def scan(label, lines):
    bad = []
    for line in lines:
        if line.strip() in QR_BLOCK or any(q in line for q in QR_BLOCK):
            continue
        for pat in FORBIDDEN:
            for m in re.finditer(pat, line, flags=re.I):
                bad.append(f"{label}: forbidden {pat!r} in: ...{line[max(0, m.start()-40):m.end()+40]}...")
        for m in re.finditer(r"\[[^\]]*\]|\[|\]", line):
            if not REF.match(m.group(0)):
                bad.append(f"{label}: bracket {m.group(0)!r} in: {line[:90]}")
    return bad


def column_bottoms():
    im = Image.open(PNG).convert("L")
    w, h = im.size
    px = im.load()
    res = []
    for x0, x1 in ((int(0.03 * w), int(0.48 * w)), (int(0.52 * w), int(0.97 * w))):
        bottom = 0
        for y in range(h - 1, -1, -1):
            if any(px[x, y] < 235 for x in range(x0, x1, 3)):
                bottom = y
                break
        res.append(bottom)
    return res, h


def main():
    problems = scan("docx", docx_paragraphs())
    pdf_text = subprocess.run(["pdftotext", "-layout", str(PDF), "-"], capture_output=True,
                              text=True, check=True).stdout
    problems += scan("pdf", [l for l in pdf_text.splitlines() if l.strip()])
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(PDF)],
                capture_output=True, text=True, check=True).stdout).group(1))
    if pages != 1:
        problems.append(f"PDF has {pages} pages")
    (left, right), h = column_bottoms()
    print(f"pages: {pages}; column bottoms (px of {h}): left {left}, right {right}, "
          f"difference {abs(left - right)} px = {abs(left - right) / h * 19:.2f} in")
    for p in problems:
        print("PROBLEM", p)
    print("checks:", "PASS" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
