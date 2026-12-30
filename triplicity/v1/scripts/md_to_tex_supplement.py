r"""Convert supplement/routeA_PLB_supplement.md to a LaTeX article source.

Handles the exact markdown constructs used in this file:
  #/##/### headings, --- rules, *italic* and **bold**, `code`,
  \( \) inline math, \[ \] display math, $...$ inline math,
  - and 1. lists, pipe tables, ![alt](path) figures with a
  following *Figure Sn.* caption line, and a [n]-style References list.
Math spans are protected first; escaping applies only to prose.
"""

import re
import sys
import os

MD = os.path.join(os.path.dirname(__file__), "..", "supplement", "routeA_PLB_supplement.md")
OUT = os.path.join(os.path.dirname(__file__), "..", "supplement", "routeA_PLB_supplement.tex")

MATH_OPEN = "\x01"
MATH_CLOSE = "\x02"

def protect_math(s, store):
    s = re.sub(r"\\\[.*?\\\]", lambda m: store_math(m.group(0), store), s, flags=re.S)
    s = re.sub(r"\\\(.+?\\\)", lambda m: store_math(m.group(0), store), s)
    s = re.sub(r"\$[^$\n]+\$", lambda m: store_math(m.group(0), store), s)
    return s

def store_math(text, store):
    store.append(text)
    return f"{MATH_OPEN}{len(store)-1}{MATH_CLOSE}"

UNI = {
    "\u2013": "--", "\u2014": "---", "\u2018": "`", "\u2019": "'",
    "\u201c": "``", "\u201d": "''", "\u2212": "$-$", "\u00b2": "$^2$",
    "\u03b2": "$\\beta$",
}

TOKEN_MATH = re.compile(r"(?<![\\\w$])[^ \t]*[_^][^ \t]*")

def wrap_bare_math(text):
    """Wrap space-free tokens containing bare _ or ^ (outside math/code)
    into \\(..\\) so they render as math instead of breaking LaTeX."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith("\\(", i) or text.startswith("\\[", i):
            close = "\\)" if text[i:i + 2] == "\\(" else "\\]"
            j = text.find(close, i + 2)
            j = n - len(close) if j == -1 else j
            out.append(text[i:j + len(close)])
            i = j + len(close)
            continue
        if text[i] == "$":
            j = text.find("$", i + 1)
            j = n if j == -1 else j
            out.append(text[i:j + 1])
            i = j + 1
            continue
        if text[i] == "`":
            j = text.find("`", i + 1)
            j = n if j == -1 else j
            out.append(text[i:j + 1])
            i = j + 1
            continue
        nxt = n
        for tok in ("\\(", "\\[", "$", "`"):
            k = text.find(tok, i)
            if k != -1:
                nxt = min(nxt, k)
        run = text[i:nxt]
        def repl(m):
            t = m.group(0)
            tail = ""
            while t and t[-1] in ".,;:":
                tail = t[-1] + tail
                t = t[:-1]
            return "\\(" + t + "\\)" + tail
        out.append(TOKEN_MATH.sub(repl, run))
        i = nxt
    return "".join(out)

def esc_prose(s):
    for k, v in UNI.items():
        s = s.replace(k, v)
    s = s.replace("\\", "\\textbackslash ")
    s = re.sub(r"([%&#_{}])", r"\\\1", s)
    s = s.replace("~", "\\textasciitilde{}")
    s = re.sub(r"(?<![=\w])-{1,2}>(?!\w)", r"$\\rightarrow$", s)
    return s

def inline(s):
    store = []
    s = wrap_bare_math(s)
    s = protect_math(s, store)
    s = esc_prose(s)
    s = re.sub(r"`([^`]+)`", lambda m: "\\texttt{" + m.group(1) + "}", s)
    s = re.sub(r"\*\*([^*]+?)\*\*", lambda m: "\\textbf{" + m.group(1) + "}", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", lambda m: "\\textit{" + m.group(1) + "}", s)
    for i, mm in enumerate(store):
        s = s.replace(f"{MATH_OPEN}{i}{MATH_CLOSE}", mm)
    return s

def conv_table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    ncol = max(len(r) for r in cells)
    aligns = ["l"] * ncol
    body_start = 0
    if len(cells) > 1 and re.fullmatch(r":?-{2,}:?", cells[1][0].replace(" ", "")):
        aligns = []
        for c in cells[1]:
            c = c.strip()
            if c.endswith(":") and c.startswith(":"):
                aligns.append("c")
            elif c.endswith(":"):
                aligns.append("r")
            else:
                aligns.append("l")
        body_start = 2
    else:
        body_start = 1
    aligns = (aligns + ["l"] * ncol)[:ncol]
    lines = [f"\\begin{{longtable}}{{{'@{}@'.join(aligns)}}}"] if False else [
        "\\begin{longtable}{" + " ".join("") + "".join(aligns) + "}"]
    lines.append("\\toprule")
    hdr = (cells[0] + [""] * (ncol - len(cells[0])))[:ncol]
    lines.append(" & ".join(inline(c) for c in hdr) + " \\\\")
    lines.append("\\midrule \\endfirsthead")
    lines.append("\\midrule \\endhead")
    lines.append("\\bottomrule \\endfoot")
    for r in cells[body_start:]:
        r = (r + [""] * (ncol - len(r)))[:ncol]
        lines.append(" & ".join(inline(c) for c in r) + " \\\\")
    lines.append("\\end{longtable}")
    return lines

def main():
    raw = open(MD, encoding="utf-8").read()
    lines = raw.split("\n")
    title_sub = ""
    for l in lines:
        if l.startswith("## "):
            title_sub = l[3:].strip()
            break
    out = []
    para = []
    mode = None  # None | 'display' | 'references'
    display_buf = []
    leftovers = []

    def flush_para():
        nonlocal para
        if para:
            text = " ".join(x.strip() for x in para).strip()
            if text:
                out.append(inline(text))
                out.append("")
            para = []

    i = 0
    while i < len(lines):
        line = lines[i]
        t = line.strip()

        if mode == "display":
            if t == "\\]":
                out.append("\\[")
                out.extend(display_buf)
                out.append("\\]")
                out.append("")
                display_buf = []
                mode = None
            elif line.strip():
                display_buf.append(line)
            i += 1
            continue

        if mode == "references":
            if not t:
                flush_para()
            elif re.match(r"^\[\d+\]", t):
                flush_para()
                m = re.match(r"^\[(\d+)\]\s*(.*)$", t)
                # reference lines may wrap: accumulate until blank
                ref = m.group(2)
                j = i + 1
                while j < len(lines) and lines[j].strip() and not re.match(r"^\[\d+\]", lines[j].strip()) and not lines[j].strip().startswith("#"):
                    ref += " " + lines[j].strip()
                    j += 1
                out.append(f"\\bibitem{{Sref{m.group(1)}}} {inline(ref)}")
                out.append("")
                i = j
                continue
            else:
                para.append(line)
            i += 1
            continue

        if t == "\\[":
            flush_para()
            mode = "display"
            i += 1
            continue
        if t.startswith("#"):
            flush_para()
            level = len(t) - len(t.lstrip("#"))
            title = t[level:].strip()
            if level == 1:
                pass  # title handled in preamble
            elif title == "References":
                mode = "references"
                out.append("\\section*{References}")
                out.append("\\begin{thebibliography}{99}")
            elif level == 2:
                if not out and title == title_sub:
                    pass  # subtitle already rendered in the title block
                else:
                    out.append(f"\\section{{{inline(title)}}}")
                    out.append("")
            else:
                out.append(f"\\subsection{{{inline(title)}}}")
                out.append("")
            i += 1
            continue
        if t == "---":
            flush_para()
            i += 1
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)$", t)
        if m:
            flush_para()
            alt, path = m.group(1), m.group(2)
            # next non-empty line may be *Figure Sn. ...* caption
            caption = alt
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and re.match(r"^\*Figure S\d+\..*\*$", lines[j].strip()):
                caption = lines[j].strip().strip("*")
                i = j
            out.append("\\begin{figure}[htbp]")
            out.append("  \\centering")
            out.append(f"  \\includegraphics[width=0.9\\textwidth]{{{path}}}")
            out.append(f"  \\caption{{{inline(caption)}}}")
            out.append("\\end{figure}")
            out.append("")
            i += 1
            continue
        if t.startswith("|"):
            flush_para()
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            out.extend(conv_table(block))
            out.append("")
            continue
        m = re.match(r"^([-*])\s+(.*)$", t)
        if m:
            flush_para()
            items = []
            while i < len(lines):
                mt = re.match(r"^\s*[-*]\s+(.*)$", lines[i])
                if not mt:
                    if lines[i].startswith("  ") and items:
                        items[-1] += " " + lines[i].strip()
                        i += 1
                        continue
                    break
                items.append(mt.group(1))
                i += 1
            out.append("\\begin{itemize}[leftmargin=1.4em,itemsep=2pt]")
            for it in items:
                out.append("  \\item " + inline(it))
            out.append("\\end{itemize}")
            out.append("")
            continue
        m = re.match(r"^(\d+)\.\s+(.*)$", t)
        if m:
            flush_para()
            items = []
            while i < len(lines):
                mt = re.match(r"^\s*(\d+)\.\s+(.*)$", lines[i])
                if not mt:
                    break
                items.append(mt.group(2))
                i += 1
            out.append("\\begin{enumerate}[leftmargin=1.6em,itemsep=2pt]")
            for it in items:
                out.append("  \\item " + inline(it))
            out.append("\\end{enumerate}")
            out.append("")
            continue
        if not t:
            flush_para()
            i += 1
            continue
        para.append(line)
        i += 1

    flush_para()
    if mode == "references":
        out.append("\\end{thebibliography}")
    out.append("")
    out.append("\\end{document}")

    # leftover bare math chars report on prose lines (outside math)
    body = "\n".join(out)
    stripped = re.sub(r"\\\[.*?\\\]", " ", body, flags=re.S)
    stripped = re.sub(r"\\\(.+?\\\)", " ", stripped)
    stripped = re.sub(r"\$[^$]+\$", " ", stripped, flags=re.S)
    for tok in ["_", "^", "{", "}"]:
        n = len(re.findall(r"(?<!\\)" + re.escape(tok), stripped))
        if n:
            leftovers.append((tok, n))

    header = []
    header.append("% Auto-generated from routeA_PLB_supplement.md by scripts/md_to_tex_supplement.py")
    header.append("% Do not edit by hand; edit the markdown source and regenerate.")
    header.append("\\documentclass[11pt,a4paper]{article}")
    header.append("\\usepackage[utf8]{inputenc}")
    header.append("\\usepackage[T1]{fontenc}")
    header.append("\\usepackage{amsmath,amssymb}")
    header.append("\\usepackage{graphicx}")
    header.append("\\usepackage{booktabs}")
    header.append("\\usepackage{longtable}")
    header.append("\\usepackage[margin=2.4cm]{geometry}")
    header.append("\\usepackage{enumitem}")
    header.append("\\usepackage{xcolor}")
    header.append("\\usepackage{sectsty}")
    header.append("\\usepackage{caption}")
    header.append("\\captionsetup[table]{font=small,skip=4pt}")
    header.append("\\captionsetup[figure]{font=small}")
    header.append("\\sectionfont{\\large}")
    header.append("\\subsectionfont{\\normalsize\\bfseries}")
    header.append("\\setlength{\\parskip}{4pt plus 1pt minus 1pt}")
    header.append("\\setlength{\\parindent}{0pt}")
    header.append("\\graphicspath{{../figures/}}")
    header.append("\\begin{document}")
    header.append("")
    header.append("\\begin{center}")
    header.append("{\\LARGE\\bfseries Supplementary Material}\\\\[6pt]")
    title_sub = ""
    for l in lines:
        if l.startswith("## "):
            title_sub = l[3:].strip()
            break
    header.append("{\\large " + inline(title_sub) + "}\\\\[6pt]")
    header.append("\\textit{Companion to the Physics Letters B manuscript\\ ``A percent-level naturalness ceiling and")
    header.append("the geometry--seesaw obstruction in three-family $SO(10)$ orbifold GUTs''.}")
    header.append("\\end{center}")
    header.append("\\vspace{2pt}\\hrule\\vspace{10pt}")
    header.append("")
    skip = True
    body_lines = header + out
    # drop the duplicate title/subtitle produced by first two headings (they were consumed as headings, fine)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(body_lines) + "\n")
    print("wrote:", OUT, "lines:", len(body_lines))
    print("leftover_prose_specials:", leftovers if leftovers else "none")

if __name__ == "__main__":
    main()
