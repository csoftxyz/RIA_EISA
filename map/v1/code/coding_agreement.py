#!/usr/bin/env python3
"""
coding_agreement.py -- agreement between the primary frame coding
(data/frame_census_coding.csv) and an independent blind recode.

Usage:
    python3 code/coding_agreement.py data/frame_recode_sheet_BLANK.csv

The recoder fills the blank sheet with 0/1 using only the PDG 2024 Review
text (Sec. 9.4, rpp2024-rev-qcd.pdf; see data/frame_coding_rubric.md),
without looking at data/frame_census_coding.csv. The script reports, per
field, the number of agreeing entries, the overall agreement, and Cohen's
kappa over all 36 x 5 binary decisions. A blank sheet (no 0/1 entries)
returns a clear error rather than a number.
"""
import csv, sys

FIELDS = ['order_stated','nonpert_stated','mass_scheme_stated',
          'scale_evolution_stated','continuation_stated']

def load(path):
    d = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            d[r['id']] = r
    return d

def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ref = load('data/frame_census_coding.csv')
    new = load(sys.argv[1])
    missing = [i for i in ref if i not in new]
    if missing:
        sys.exit('missing ids in recode sheet: ' + ', '.join(missing))
    vals = []
    for i in ref:
        for k in FIELDS:
            v = (new[i].get(k) or '').strip()
            if v not in ('0', '1'):
                sys.exit('cell %s/%s is not 0 or 1 (sheet not filled?)' % (i, k))
            vals.append((int(ref[i][k]), int(v)))
    n = len(vals)
    agree = sum(a == b for a, b in vals)
    p0 = agree / n
    pa = sum(a for a, _ in vals) / n
    pb = sum(b for _, b in vals) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (p0 - pe) / (1 - pe) if pe < 1 else float('nan')
    print('per-field agreement (of 36):')
    for k in FIELDS:
        a = sum(int(ref[i][k]) == int(new[i][k]) for i in ref)
        print('  %-24s %2d/36' % (k, a))
    print('overall agreement: %d/%d = %.3f' % (agree, n, p0))
    print("Cohen's kappa (all 36x5 decisions): %.3f" % kappa)

if __name__ == '__main__':
    main()
