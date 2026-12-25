#!/usr/bin/env python3
"""
verify_frame_census.py -- frame-documentation census of the 36 determinations
entering the PDG 2024 alpha_s(M_Z) world average.

Coding rule: a field is coded 1 if the PDG 2024 Review text (Sec. 9.4 of
rpp2024-rev-qcd.pdf) states its value for that determination, 0 otherwise.
Fields: (F6) perturbative order; (F5/F6) resummation or nonperturbative
treatment; (F3) heavy-quark mass scheme/definition; (F5) scale/flavour
evolution path; (F9) analytic-continuation prescription (FOPT/CIPT).

Source table: data/frame_census_coding.csv
Output: outputs/frame_census_results.json   Checks: C37-C38
"""
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "data", "frame_census_coding.csv")
OUT = os.path.join(ROOT, "outputs", "frame_census_results.json")

FIELDS = ["order_stated", "nonpert_stated", "mass_scheme_stated",
          "scale_evolution_stated", "continuation_stated"]
NICE = {"order_stated": "perturbative order", "nonpert_stated": "resummation / nonperturbative treatment",
        "mass_scheme_stated": "heavy-quark mass definition", "scale_evolution_stated": "scale / flavour evolution",
        "continuation_stated": "continuation prescription (FOPT/CIPT)"}

# determinations discussed in PDG 2024 Sec. 9.4 but not entering the average
NOT_IN_AVERAGE = {"nlo_fig93": 19, "analytic_power_corrections_excluded": 3, "mentioned_not_included": 2}


def main():
    rows = []
    with open(CSV, newline="") as f:
        for r in csv.DictReader(f):
            for k in FIELDS:
                r[k] = int(r[k])
            rows.append(r)
    n = len(rows)
    counts = {k: sum(r[k] for r in rows) for k in FIELDS}
    per_cat = {}
    cats = ["tau", "QQbar", "PDF", "jets", "hadron", "EW", "lattice"]
    # map ids to categories by prefix
    def cat_of(i):
        return {"T": "tau", "Q": "QQbar", "P": "PDF", "J": "jets", "H": "hadron", "E": "EW", "L": "lattice"}[i[0]]
    for c in cats:
        rs = [r for r in rows if cat_of(r["id"]) == c]
        per_cat[c] = {"n": len(rs), **{k: sum(r[k] for r in rs) for k in FIELDS}}
    complete = [r["id"] for r in rows if all(r[k] == 1 for k in FIELDS)]
    total_fields = sum(counts.values())
    res = {"n_entries": n, "field_counts": counts, "field_labels": NICE,
           "field_fraction": {k: counts[k] / n for k in FIELDS},
           "mean_fields_per_entry": total_fields / n,
           "per_category": per_cat, "complete_frame_entries": complete,
           "not_in_average": NOT_IN_AVERAGE,
           "universe_mentioned": n + sum(NOT_IN_AVERAGE.values())}
    ok = True

    def check(cid, name, cond, detail):
        nonlocal ok
        res.setdefault("checks", {})[cid] = {"name": name, "pass": bool(cond), "detail": detail}
        print(("PASS" if cond else "FAIL"), cid, name, "|", detail)
        ok = ok and bool(cond)

    check("C37", "census of 36 entries coded from PDG 2024 Sec. 9.4",
          n == 36 and counts["order_stated"] == 29 and counts["nonpert_stated"] == 10
          and counts["mass_scheme_stated"] == 2 and counts["scale_evolution_stated"] == 2
          and counts["continuation_stated"] == 4,
          f"N={n}; counts={counts}")
    check("C38", "no determination carries a complete frame tag",
          len(complete) == 0 and abs(total_fields / n - 47 / 36) < 1e-9,
          f"complete={len(complete)}; mean fields per entry={total_fields/n:.2f} of 5")
    res["all_pass"] = ok
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print("per-category:", json.dumps(per_cat))
    print("wrote", os.path.relpath(OUT, ROOT))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
