"""
build_reports.py - rebuilds the three results files that the original pipeline produced
by hand (no script existed): ALL_CLAIMS.csv, final_rates.json, manual_review_sample.csv,
plus recheck_incorrect_adjudicated.csv (= recheck_incorrect.csv + the manual decisions).

NOT part of the original pipeline. Validated first on the ORIGINAL run's data
(--validate), where every output must be byte-identical to the original file.

Inputs (all under --root, default this folder):
  runs/full_run/*.json                      judge_claims (claim, label, why)
  results/verify_db_headline.csv            v1 verdicts (the manual sample was drawn from v1)
  results/verify_db_headline_v2.csv         v2 verdicts (headline; ALL_CLAIMS row order)
  results/recheck_incorrect.csv             automated GENUINE / ABSENCE / TERMINOLOGY audit
  data/_gene_records.json                   cached UniProt / NCBI / GO records
  --manual FILE   manual decisions: gene_set, gene, claim, manual_category, manual_reason
  --sample FILE   manual-sample keys: label, gene_set, claim (rows of the sample, in order)

Usage:
  python build_reports.py --validate                      # rebuild the original, compare bytes
  python build_reports.py --manual results/manual_adjudication_final.csv --sample results/manual_review_keys.csv
"""
from __future__ import annotations
import argparse, csv, filecmp, glob, json, os, sys, tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]   # hallmark/ (this file is in hallmark/lib/)
LIB = Path(__file__).resolve().parent
ORIGINAL = BASE.parents[2] / "Enrich.AI" / "eval"     # read-only

ALL_COLS = ["gene_set", "claim", "genes_checked", "evidence_label", "evidence_reason",
            "db_label", "db_quoted_source", "source_db", "source_id", "source_url",
            "flag_adjudication_sonnet", "flag_reason_sonnet", "flag_adjudication_manual",
            "flag_reason_manual", "counts_as_hallucination"]
SAMPLE_COLS = ["label", "gene_set", "gene", "claim", "verdict_quote", "source_db", "source_url",
               "judge_label_from_ragas", "FULL_uniprot_function", "FULL_ncbi_summary", "FULL_go_terms"]


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, cols, rows):
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)


def judge_reasons(run_dir):
    """(gene_set, claim) -> judge 'why'. Last occurrence wins for duplicate claims (as in the original file)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        if os.path.basename(f).startswith("_"): continue
        rec = json.load(open(f, encoding="utf-8"))
        for c in rec.get("judge_claims") or []:
            out[(rec["gene_set"], c["claim"])] = c.get("why", "")
    return out


def build(root: Path, out: Path, manual_rows, sample_keys):
    res = root / "results"
    v1 = read_csv(res / "verify_db_headline.csv")
    v2 = read_csv(res / "verify_db_headline_v2.csv")
    audit = read_csv(res / "recheck_incorrect.csv")
    runs = root / "results" / "runs" if (root / "results" / "runs").exists() else root / "runs"   # new / original layout
    why = judge_reasons(runs / "full_run")
    data = root / "input" if (root / "input").exists() else root / "data"
    cache = json.load(open(data / "_gene_records.json", encoding="utf-8"))

    # 1. recheck_incorrect_adjudicated.csv
    man = {(m["gene_set"], m["gene"], m["claim"]): m for m in manual_rows}
    adj = []
    for a in audit:
        m = man.get((a["gene_set"], a["gene"], a["claim"]))
        if m is None:
            sys.exit(f"no manual decision for flag: {a['gene_set']} | {a['gene']} | {a['claim']}")
        adj.append({**a, "manual_category": m["manual_category"], "manual_reason": m["manual_reason"]})
    write_csv(out / "recheck_incorrect_adjudicated.csv", list(audit[0].keys()) + ["manual_category", "manual_reason"], adj)

    # 2. ALL_CLAIMS.csv - v2 rows in v2 order, plus evidence reason and flag adjudications
    flag = {(a["gene_set"], a["gene"], a["claim"]): a for a in adj}
    rows = []
    for r in v2:
        f = flag.get((r["gene_set"], r["gene"], r["claim"])) if r["label"] == "incorrect" else None
        rows.append({
            "gene_set": r["gene_set"], "claim": r["claim"], "genes_checked": r["gene"],
            "evidence_label": r["judge_label"], "evidence_reason": why.get((r["gene_set"], r["claim"]), ""),
            "db_label": r["label"], "db_quoted_source": r["quoted_source_sentence"],
            "source_db": r["source_db"], "source_id": r["source_id"], "source_url": r["source_url"],
            "flag_adjudication_sonnet": f["category"] if f else "",
            "flag_reason_sonnet": f["audit_reason"] if f else "",
            "flag_adjudication_manual": f["manual_category"] if f else "",
            "flag_reason_manual": f["manual_reason"] if f else "",
            "counts_as_hallucination": ("" if not f else
                                        "YES" if f["manual_category"] == "GENUINE" else "flagged-but-not-an-error"),
        })
    write_csv(out / "ALL_CLAIMS.csv", ALL_COLS, rows)

    # 3. final_rates.json
    correct = sum(r["label"] == "correct" for r in v2)
    incorrect = sum(r["label"] == "incorrect" for r in v2)
    rates = {"n_scored": correct + incorrect, "correct": correct, "upper_bound_k": incorrect,
             "manual_genuine_k": sum(a["manual_category"] == "GENUINE" for a in adj),
             "auto_genuine_k": sum(a["category"] == "GENUINE" for a in adj)}
    with open(out / "final_rates.json", "w", encoding="utf-8", newline="\r\n") as fh:
        json.dump(rates, fh, indent=2)

    # 4. manual_review_sample.csv - the listed rows, verdicts from v1, full records from cache
    # Original sample: keys drawn from v1. New run (2026-11-09): 200-claim keys carry a
    # "stratum" column and were drawn from v2 (the headline file); their extra columns are kept.
    new_format = bool(sample_keys) and "stratum" in sample_keys[0]
    src_by = {(r["gene_set"], r["claim"]): r for r in (v2 if new_format else v1)}
    cols = SAMPLE_COLS + (["stratum", "claude_verdict", "manual_category"] if new_format else [])
    sample = []
    for k in sample_keys:
        r = src_by[(k["gene_set"], k["claim"])]
        assert r["label"] == k["label"], (k, r["label"])
        rec = cache.get(r["gene"], {}) if r["gene"] else {}
        sample.append({"label": r["label"], "gene_set": r["gene_set"], "gene": r["gene"],
                       "claim": r["claim"], "verdict_quote": r["quoted_source_sentence"],
                       "source_db": r["source_db"], "source_url": r["source_url"],
                       "judge_label_from_ragas": r["judge_label"],
                       "FULL_uniprot_function": rec.get("uniprot", ""),
                       "FULL_ncbi_summary": rec.get("ncbi", ""),
                       "FULL_go_terms": " | ".join(rec.get("go") or [])})
        if new_format:
            m = man.get((r["gene_set"], r["gene"], r["claim"]))
            sample[-1].update({"stratum": k["stratum"], "claude_verdict": k.get("claude_verdict", ""),
                               "manual_category": m["manual_category"] if m else ""})
    write_csv(out / "manual_review_sample.csv", cols, sample)
    return rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true", help="rebuild the ORIGINAL run's files and compare bytes")
    ap.add_argument("--manual", help="manual decisions CSV (gene_set, gene, claim, manual_category, manual_reason)")
    ap.add_argument("--sample", help="manual-sample keys CSV (label, gene_set, claim)")
    args = ap.parse_args()

    if args.validate:
        orig = ORIGINAL / "results"
        manual = read_csv(orig / "recheck_incorrect_adjudicated.csv")
        keys = read_csv(orig / "manual_review_sample.csv")
        out = Path(tempfile.mkdtemp(prefix="build_reports_validate_"))
        build(ORIGINAL, out, manual, keys)
        ok = True
        for name in ("recheck_incorrect_adjudicated.csv", "ALL_CLAIMS.csv",
                     "final_rates.json", "manual_review_sample.csv"):
            same = filecmp.cmp(out / name, orig / name, shallow=False)
            ok &= same
            print(f"  {name:36} {'IDENTICAL' if same else 'DIFFERS'}  ({(out / name).stat().st_size:,} vs {(orig / name).stat().st_size:,} bytes)")
        print(f"rebuilt into {out}\n{'ALL IDENTICAL' if ok else 'MISMATCH'}")
        sys.exit(0 if ok else 1)

    rates = build(BASE, BASE / "results", read_csv(args.manual), read_csv(args.sample))
    print(json.dumps(rates, indent=2))


if __name__ == "__main__":
    main()
