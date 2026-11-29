"""Fill a copy of the poster template with poster/poster_text.md and poster/figures/*.png.

The template is never written. Output: poster/Capstone_Poster.docx.
Render separately with poster/render_poster.sh (PDF + PNG preview and checks).

Run from the study folder:  python3 poster/build_poster.py
"""
import copy
import re
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = ROOT / "Final_Industry_Capstone_Poster_Template.docx"
TEXT = HERE / "poster_text.md"
FIG = HERE / "figures"
OUT = HERE / "Capstone_Poster.docx"

HEADERS = {
    "overview": "PROJECT OVERVIEW & VALUE PROPOSITION",
    "problem": "PROBLEM DEFINITION & INDUSTRY RELEVANCE",
    "existing": "EXISTING SOLUTIONS & INNOVATION",
    "objectives": "OBJECTIVES & ACHIEVED PERFORMANCE",
    "design": "FINAL SYSTEM / RESEARCH DESIGN",
    "solution": "FINAL SOLUTION & DEMONSTRATION",
    "implementation": "IMPLEMENTATION & TECHNICAL METHODOLOGY",
    "results": "RESULTS, TESTING & VALIDATION",
    "value": "INDUSTRY VALUE & ADOPTION POTENTIAL",
    "deployment": "DEPLOYMENT READINESS & LIMITATIONS",
    "ethics": "ETHICS, PRIVACY, SECURITY & RESPONSIBLE AI",
    "conclusion": "CONCLUSION & IMPACT",
    "references": "KEY REFERENCES",
}
# visual box per section: a figure file, or None to delete the box
VISUALS = {
    "existing": None,
    "design": ("fig1_design.png", 6.45),
    "solution": ("fig3_accuracy_vs_capability.png", 6.3),
    "implementation": ("fig2_pipeline.png", 6.45),
    "results": ("fig4_required_topology.png", 6.3),
}
BODY_INK = RGBColor(0x20, 0x24, 0x23)  # the template's own dark ink (header block)


# --------------------------------------------------------------------------- text file
def read_text():
    sections, key = {}, None
    for line in TEXT.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            key = line[3:].strip()
            sections[key] = {"para": [], "bullets": [], "rows": []}
        elif key is None or not line.strip():
            continue
        elif line.startswith("> "):
            sections[key]["para"].append(line[2:].strip())
        elif line.startswith("- "):
            sections[key]["bullets"].append(line[2:].strip())
        elif line.startswith("|"):
            sections[key]["rows"].append([c.strip() for c in line.strip().strip("|").split("|")])
    missing = set(HEADERS) - set(sections)
    if missing:
        sys.exit(f"poster_text.md lacks sections: {sorted(missing)}")
    return sections


# --------------------------------------------------------------------------- helpers
def set_text(par, text):
    """Put text into the paragraph's first run (keeping its formatting) and drop the others."""
    runs = par.runs
    if not runs:
        raise RuntimeError("paragraph without runs")
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def remove(element):
    element.getparent().remove(element)


def is_italic(par):
    return bool(par.runs) and all(r.italic for r in par.runs if r.text.strip())


def sections_of(doc):
    """Map header text -> (header cell, body cell) over every nested section table."""
    out = {}
    for col in doc.tables[1].rows[0].cells:
        for tbl in col.tables:
            if len(tbl.rows) == 2:
                head = tbl.rows[0].cells[0].text.strip()
                out[head] = tbl.rows[1].cells[0]
    return out


# --------------------------------------------------------------------------- filling
def fill_header(doc):
    cell = doc.tables[0].rows[0].cells[0]
    title, names, date = cell.paragraphs[:3]
    for r in title.runs:                     # project title left empty on purpose
        r.text = ""
    runs = names.runs
    assert runs[0].text.startswith("Student(s): [Names]"), runs[0].text
    runs[0].text = "Student(s):   |  Degree:  "
    assert "Supervisor: [Name]" in runs[4].text, runs[4].text
    runs[4].text = "\nSupervisor:   |  Industry Partner / Client: "
    set_text(date, "Date: ")


def fill_bullets(body, bullets, key):
    template = [p for p in body.paragraphs if p.text.startswith("• ")]
    by_label = {p.text[2:].split(":", 1)[0].strip(): p for p in template}
    used = set()
    for b in bullets:
        label, content = b.split(":", 1)
        label = label.strip()
        if label not in by_label:
            sys.exit(f"[{key}] bullet label {label!r} is not a template label {sorted(by_label)}")
        set_text(by_label[label], f"• {label}: {content.strip()}")
        used.add(label)
    unused = set(by_label) - used
    if unused:
        sys.exit(f"[{key}] template bullets without content: {sorted(unused)}")


def fill_visual(body, key):
    boxes = body.tables
    if key not in VISUALS:
        assert not boxes, key
        return
    assert len(boxes) == 1, (key, len(boxes))
    box = boxes[0]
    spec = VISUALS[key]
    if spec is None:                          # delete the box and the empty paragraph after it
        nxt = box._tbl.getnext()
        remove(box._tbl)
        if nxt is not None and nxt.tag == qn("w:p") and not "".join(nxt.itertext()).strip():
            remove(nxt)
        return
    name, width = spec
    cell = box.rows[0].cells[0]
    par = cell.paragraphs[0]
    for r in list(par.runs):
        remove(r._r)
    for extra in cell.paragraphs[1:]:
        remove(extra._p)
    par.add_run().add_picture(str(FIG / name), width=Inches(width))
    tr_pr = box.rows[0]._tr.trPr
    if tr_pr is not None:                     # the template fixes the placeholder height exactly
        for h in tr_pr.findall(qn("w:trHeight")):
            tr_pr.remove(h)


def fill_objectives(body, rows):
    tbl = body.tables[0]
    assert len(tbl.rows) == 4 and len(rows) == 3, (len(tbl.rows), len(rows))
    for i, values in enumerate(rows, start=1):
        assert len(values) == 3, values
        for j, v in enumerate(values):
            set_text(tbl.rows[i].cells[j].paragraphs[0], v)


def fill_references(body, refs):
    par = body.paragraphs[0]
    assert par.text.startswith("[1] Need"), par.text
    set_text(par, refs[0])
    anchor = par._p
    for ref in refs[1:]:
        new = copy.deepcopy(par._p)
        anchor.addnext(new)
        anchor = new
        p = docx.text.paragraph.Paragraph(new, par._parent)
        set_text(p, ref)


def fill_section(key, body, content):
    pars = body.paragraphs
    if key == "references":
        fill_references(body, content["bullets"])
        return
    first = pars[0]
    if is_italic(first):
        if key == "overview":                 # the one instruction line replaced by content
            assert len(content["para"]) == 1
            set_text(first, content["para"][0])
            r = first.runs[0]
            r.italic = False
            r.font.color.rgb = BODY_INK
            r.font.size = Pt(8.5)             # the size of this section's bullets
        else:
            remove(first._p)
    elif content["para"]:
        sys.exit(f"[{key}] the template has no paragraph slot")
    if key == "objectives":
        fill_objectives(body, content["rows"])     # its nested table is the objectives grid
        return
    fill_bullets(body, content["bullets"], key)
    fill_visual(body, key)


def main():
    text = read_text()
    doc = docx.Document(str(TEMPLATE))
    fill_header(doc)
    secs = sections_of(doc)
    for key, head in HEADERS.items():
        if head not in secs:
            sys.exit(f"section header not found in template: {head}")
        fill_section(key, secs[head], text[key])
    doc.save(str(OUT))
    print("written", OUT)


if __name__ == "__main__":
    main()
