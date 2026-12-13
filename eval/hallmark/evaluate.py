"""
Hallmark benchmark - EVALUATE (judge and database checks on results/runs/).
Run with the judge environment: hallmark/.venv_judge/Scripts/python.exe evaluate.py <step> [args]

Steps, in the order they were run:
  judge [--dir results/runs/reps] [args]   faithfulness judge (Sonnet 4.5 decomposer + judge, Batch API)
                                            -> judge_claims in each record, results/summary*.json
  consistency                               agreement of the full_run judgement with the same records re-judged
                                            (results/runs/_consistency, judged with `judge --dir ... --force`)
  db                                        factual check of gene claims against MyGene/UniProt/GO
                                            (verify_db --fetch, --run) -> results/verify_db_headline.csv
  multigene                                 any-gene contradiction check (verify_multigene --fetch, --run)
                                            -> results/verify_db_headline_v2.csv (headline)
  recheck                                   automated audit of the flagged claims (recheck_incorrect --run)
  reports [--validate]                      ALL_CLAIMS.csv, final_rates.json, manual_review_sample.csv,
                                            recheck_incorrect_adjudicated.csv from the files above plus the
                                            author's manual decisions (results/manual_adjudication_final.csv)
                                            and the 200-claim review keys (results/manual_review_keys.csv)
  figure                                    reproducibility figure from results/runs/reps + summary.json

API keys are read from ../../../Enrich.AI/.env (never printed). Paid steps: judge, db, multigene, recheck.
Note: results/summary.json was edited after `judge` for the n=49 decision (Interferon_Alpha_Response refused
by the judge and excluded); rerunning `judge --summary-only` on full_run would undo that edit.
"""
import os, re, runpy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE / "lib"
RES = HERE / "results"
ENV = HERE.parents[2] / "Enrich.AI" / ".env"          # read-only


def load_env():
    for line in ENV.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", line)
        if m and m.group(1) not in os.environ and m.group(2):
            os.environ[m.group(1)] = m.group(2).strip().strip('"').strip("'")


def run(script, *args):
    if str(LIB) not in sys.path:
        sys.path.insert(0, str(LIB))
    sys.argv = [str(LIB / script), *args]
    runpy.run_path(str(LIB / script), run_name="__main__")


def consistency():
    """Same records, judged twice: claim-label agreement (one group, one judge version)."""
    sys.path.insert(0, str(LIB))
    from collections import Counter
    import compare_judge_versions as c
    fr, cc = c.load(RES / "runs" / "full_run"), c.load(RES / "runs" / "_consistency")
    print("CONSISTENCY - full_run vs the SAME records re-judged (one judge version)")
    gs = gn = 0; gshift = Counter()
    for stem in sorted(cc):
        same, n, shifts = c.agreement(fr[stem], cc[stem])
        gs += same; gn += n; gshift += shifts
        _, _, a = c.rate(fr[stem]); _, _, b = c.rate(cc[stem])
        print(f"  {stem:<34} agree {same:>4}/{n:<4} = {same/n*100:>5.1f}%   rate {a:>5.1f}% -> {b:>5.1f}%")
    o, i = c.direction(gshift)
    print(f"  {'ALL':<34} agree {gs:>4}/{gn:<4} = {gs/gn*100:>5.1f}%   out of UNSUP {o}, into {i}")
    print(f"  shifts: {dict(gshift)}")


if __name__ == "__main__":
    step, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    load_env()
    if step == "judge":
        run("phase2_judge.py", "--yes", *rest)
    elif step == "consistency":
        consistency()
    elif step == "db":
        run("verify_db.py", "--fetch"); run("verify_db.py", "--run")
    elif step == "multigene":
        run("verify_multigene.py", "--fetch"); run("verify_multigene.py", "--run")
    elif step == "recheck":
        run("recheck_incorrect.py", "--run")
    elif step == "reports":
        run("build_reports.py", *(rest or ["--manual", str(RES / "manual_adjudication_final.csv"),
                                           "--sample", str(RES / "manual_review_keys.csv")]))
    elif step == "figure":
        run("make_figure_reproducibility.py")
    else:
        sys.exit(__doc__)
