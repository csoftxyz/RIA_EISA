#!/usr/bin/env python3
"""Static PLB package checks (pure stdlib)."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
tex = ROOT / "manuscript" / "routeA_PLB_letter.tex"
md = ROOT / "manuscript" / "routeA_PLB_letter.md"
sup = ROOT / "supplement" / "routeA_PLB_supplement.md"

errors = []
warnings = []

s = tex.read_text(encoding="utf-8")
# Brace balance ignoring escaped braces
clean = re.sub(r"\\[{}]", "", s)
if clean.count("{") != clean.count("}"):
    errors.append(f"unbalanced braces: {clean.count('{')} vs {clean.count('}')}")

bibkeys = set(re.findall(r"\\bibitem\{([^}]+)\}", s))
citekeys = set()
for grp in re.findall(r"\\cite\{([^}]+)\}", s):
    for k in grp.split(","):
        citekeys.add(k.strip())
missing = sorted(citekeys - bibkeys)
if missing:
    errors.append("cites missing bibitems: " + ", ".join(missing))
unused = sorted(bibkeys - citekeys)
if unused:
    warnings.append("uncited bibitems: " + ", ".join(unused))

labels = set(re.findall(r"\\label\{([^}]+)\}", s))
refs = set(re.findall(r"\\ref\{([^}]+)\}", s))
if refs - labels:
    errors.append("undefined refs: " + ", ".join(sorted(refs - labels)))

for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", s):
    p = (tex.parent / "../figures" / Path(g).name).resolve()
    if not p.exists():
        errors.append(f"missing figure: {g}")

for bad in ["Author names to be finalized", "Affiliation(s) to be finalized", "TODO", "PLACEHOLDER"]:
    if bad in s:
        errors.append(f"placeholder remains: {bad}")

m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", s, re.S)
if not m:
    errors.append("no abstract")
else:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", m.group(1))
    if len(words) > 220:
        errors.append(f"abstract too long: {len(words)} words")
    print(f"abstract_words={len(words)}")
# PLB Letter length target (body excluding title/abstract/bibliography)
body = s.split("\\section{Introduction}", 1)[1].split("\\section*{Declaration", 1)[0]
body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "", body, flags=re.S)
body = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " EQ ", body, flags=re.S)
body = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", body)
body_words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", body)
if len(body_words) > 2600:
    errors.append(f"Letter body too long for PLB: {len(body_words)} words")
print(f"letter_body_words={len(body_words)}")

if not re.search(r"\\section\{Anomaly-free skeleton and scope\}", s):
    errors.append("missing scope section")
for pat, msg in [
    (r"\\begin\{thebibliography\}", "missing bibliography"),
    (r"\\title\{A percent-level naturalness ceiling", "title not updated"),
    (r"Declaration of competing interest", "missing competing-interest statement"),
    (r"Data availability", "missing data-availability statement"),
]:
    if not re.search(pat, s):
        errors.append(msg)

if len(bibkeys) < 10:
    errors.append(f"only {len(bibkeys)} references")

# Markdown image link
ms = md.read_text(encoding="utf-8")
for img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", ms):
    p = (md.parent / img).resolve()
    if not p.exists():
        errors.append(f"missing Markdown image: {img}")

# Supplement required revision pieces
ss = sup.read_text(encoding="utf-8")
for pat, msg in [
    (r"### S0\.1 Scope, assumptions", "supplement S0.1 missing"),
    (r"S2\.4", "supplement S2.4 missing"),
    (r"\\det M_4=", "supplement 4x4 determinant missing"),
    (r"C_u.*magnitudes", "supplement Z12 coefficient table missing"),
    (r"\\tau_p\\simeq4\\times10\^\{35\}", "supplement proton formula missing"),
    (r"## S11\. Relation to prior work", "supplement S11 missing"),
    (r"SU\(2\)_\{4\+\}", "supplement SU(2)4+ caveat missing"),
    (r"Consistency with the full \\?\(F_S\\?\) potential", "supplement F_S^2 consistency paragraph missing"),
    (r"uniform upper bound for the \\?\(F\\?\)-term-complete singlet potential", "supplement uniform F_S bound missing"),
]:
    if not re.search(pat, ss):
        errors.append(msg)

# Proton-decay bound direction / numerical span (Section 223)
if "M_S\\gtrsim0.77" not in ss or "M_S\\gtrsim0.30" not in ss or "1.10\\times10^5" not in ss:
    errors.append("supplement corrected proton-decay bounds missing")
if "M_S\\lesssim0.3" in ss:
    errors.append("supplement still has reversed proton-decay bound")
if "M_S\\gtrsim0.77$--$4.8\\times10^3" not in s or "M_S\\gtrsim0.30" not in s:
    errors.append("Letter corrected proton-decay bounds missing")
if "M_S\\lesssim0.3" in s:
    errors.append("Letter still has reversed proton-decay bound")
if "M_S ≳ 0.77–4.8×10³" not in ms or "M_S ≳ 0.30 TeV" not in ms:
    errors.append("Markdown corrected proton-decay bounds missing")
if "M_S ≲ 0.3" in ms:
    errors.append("Markdown still has reversed proton-decay bound")

# ---------------------------------------------------------------------------
# Slim-Letter contract: the Letter states the three structural results and the
# conditional predictions; all scan tables and secondary details live in the
# Supplement (Section S12 collects the relocated values).  The Supplement must
# still contain every detailed number; the Letter must contain the headline
# values and theorem statements.
# ---------------------------------------------------------------------------
for pat, msg in [
    (r"6\.3627", "supplement 6.3627 missing"),
    (r"2\.00602899", "supplement 2.00602899 missing"),
    (r"6\.193", "supplement 6.193 missing"),
    (r"K=0\.05", "supplement K=0.05 missing"),
    (r"5-cycle", "supplement 5-cycle missing"),
    (r"gcd\(5,N\)", "supplement gcd(5,N) missing"),
    (r"0\.4284346", "supplement 0.4284346 missing"),
    (r"0\.34947", "supplement 0.34947 missing"),
    (r"0\.44912", "supplement 0.44912 missing"),
    (r"0\.78825", "supplement 0.78825 missing"),
    (r"0\.615999", "supplement Hessian 0.615999 missing"),
    (r"316", "supplement beta_lambda 316 missing"),
    (r"0\.1117", "supplement Landau 0.1117 missing"),
    (r"1\.241802", "supplement 1.241802 missing"),
    (r"1\.7205", "supplement 1.7205 missing"),
    (r"1\.0440347", "supplement 1.0440347 missing"),
    (r"1\.5420733", "supplement 1.5420733 missing"),
    (r"1\.9221", "supplement 1.9221 missing"),
    (r"1\.7562", "supplement 1.7562 missing"),
    (r"1\.0218", "supplement 1.0218 missing"),
    (r"1\.1137", "supplement 1.1137 missing"),
    (r"0\.1432", "supplement 0.1432 missing"),
    (r"1\.9\\times10\^\{-7\}", "supplement dim-8 correction missing"),
    (r"4\.64", "supplement 4.64 M_GUT missing"),
    (r"Section S12|## S12", "supplement S12 relocated evidence missing"),
    (r"0\.34947|0\.231285", "supplement Planck ceiling missing"),
]:
    if not re.search(pat, ss):
        errors.append(msg)

# Letter headline numbers and theorem statements
for pat, msg in [
    (r"2\.006\\%", "Letter naturalness cap missing"),
    (r"5-cycle", "Letter 5-cycle theorem missing"),
    (r"6\.36\\%", "Letter opposite-branch bound missing"),
    (r"6\.193", "Letter F-term-complete 6.193 missing"),
    (r"C=0\.0205", "Letter positive-branch point missing"),
    (r"0\.616", "Letter Hessian mode missing"),
    (r"0\.449", "Letter heavy Z-prime ratio missing"),
    (r"0\.788", "Letter Planck-strengthened bound missing"),
    (r"9\.0\\times10\^\{15\}", "Letter m_Z' GeV bound missing"),
    (r"0\.4284346", "Letter global island edge missing"),
    (r"3\.51", "Letter 3.51 factor missing"),
    (r"8\.02", "Letter 8.02 factor missing"),
    (r"316", "Letter 75 multiplicity beta_lambda missing"),
    (r"0\.112", "Letter Landau e-folds missing"),
    (r"0\.35", "Letter lambda ceiling missing"),
    (r"Landau pole", "Letter Landau pole statement missing"),
    (r"geometry--seesaw|geometry--seesaw", "Letter geometry-seesaw headline missing"),
    (r"234", "Letter Section 234 count missing"),
    (r"2418", "Letter assertion count missing"),
    (r"\\tan\\beta\\gtrsim20", "Letter proton-decay 100 TeV threshold not unified to tan beta~15"),
    (r"M_S\\gtrsim0\.77\$--\$4\.8\\times10\^3", "Letter conservative proton-decay bound missing"),
    (r"M_S\\gtrsim0\.30", "Letter chirality-suppressed bound missing"),
    (r"dimension-8", "Letter dimension-8 wording missing"),
]:
    if not re.search(pat, s):
        errors.append(msg)

if "M_{\\rm GUT}/M_*)^6" not in s:
    errors.append("Letter dimension-8 EFT scope missing")
if "renormalizable" not in s or "dimension-8" not in s:
    errors.append("Letter dimension-3/dimension-8 wording missing")

# Markdown headline numbers mirror the TeX Letter
for pat, msg in [
    (r"2\.006%", "MD naturalness cap missing"),
    (r"5-cycle", "MD 5-cycle theorem missing"),
    (r"6\.36%", "MD opposite-branch bound missing"),
    (r"6\.193", "MD F-term-complete 6.193 missing"),
    (r"C = 0\.0205", "MD positive-branch point missing"),
    (r"0\.616", "MD Hessian mode missing"),
    (r"0\.449", "MD heavy Z-prime ratio missing"),
    (r"0\.788", "MD Planck-strengthened bound missing"),
    (r"9\.0×10¹⁵", "MD m_Z' GeV bound missing"),
    (r"0\.4284346", "MD global island edge missing"),
    (r"316", "MD 75 multiplicity beta_lambda missing"),
    (r"0\.112", "MD Landau e-folds missing"),
    (r"0\.35", "MD lambda ceiling missing"),
    (r"Landau pole", "MD Landau pole statement missing"),
    (r"234", "MD Section 234 count missing"),
    (r"2418", "MD assertion count missing"),
    (r"tanβ ≳ 20", "MD proton-decay threshold not unified to tan beta~15"),
    (r"M_S ≳ 0\.77–4\.8×10³", "MD conservative proton-decay bound missing"),
    (r"M_S ≳ 0\.30 TeV", "MD chirality-suppressed bound missing"),
    (r"dimension-8 S² tr\(Φ⁶\)", "MD dimension-8 wording missing"),
    (r"1\.9×10⁻⁷", "MD dim-8 correction missing"),
    (r"4\.64 M_GUT", "MD 4.64 M_GUT cutoff missing"),
]:
    if not re.search(pat, ms):
        errors.append(msg)

# Scope/UV and singlet-coupling checks are now Supplement-only; ensure no
# stale forbidden claims remain in either manuscript surface.
if "Perturbativity does not forbid" in s or "Perturbativity does not forbid" in ms:
    errors.append("old claim that perturbativity does not forbid A=5 remains")
if "M_S\\lesssim0.3" in s or "M_S ≲ 0.3" in ms:
    errors.append("reversed proton-decay bound remains")

print(f"bibitems={len(bibkeys)} cites={len(citekeys)} labels={len(labels)} refs={len(refs)}")
print(f"tex_chars={len(s)} md_chars={len(ms)} supplement_chars={len(ss)}")
for w in warnings:
    print("WARNING:", w)
for e in errors:
    print("ERROR:", e)
print("RESULT:", "PASS" if not errors else "FAIL")
sys.exit(0 if not errors else 1)