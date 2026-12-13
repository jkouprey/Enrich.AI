"""
Hallmark benchmark - RUN (Gemini, via the app code in ../new_model).

  python run.py fetch     # input/msigdb_sets.json from Enrichr (MSigDB_Hallmark_2020); already present
  python run.py sets      # 50 gene sets, one conversation each  -> results/runs/full_run/{SET}.json
  python run.py reps      # reps 2-5 of the 10 sets in input/_triplicate_sets.json -> results/runs/reps/

`sets` and `reps` drive lib/phase1_run.py / lib/phase3_reps.py one record per call (lib/run_resume.py):
a record that met any Gemini 429 is deleted and rerun; daily-quota / credit / auth errors stop the run.
Existing records are kept (resume). Keys are read from ../../../Enrich.AI/.env (never printed).
The app's Python environment (revisions/EnrichAI/.venv) runs the conversations.
"""
import os, re, runpy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE / "lib"
ENV = HERE.parents[2] / "Enrich.AI" / ".env"          # read-only


def load_env():
    for line in ENV.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", line)
        if m and m.group(1) not in os.environ and m.group(2):
            os.environ[m.group(1)] = m.group(2).strip().strip('"').strip("'")


def run(script, *args):
    sys.path.insert(0, str(LIB))
    sys.argv = [str(LIB / script), *args]
    runpy.run_path(str(LIB / script), run_name="__main__")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    load_env()
    os.environ.setdefault("ENRICHAI_GEMINI_MODEL", "gemini-3.8-flash")
    if step == "fetch":
        run("fetch_msigdb.py")
    elif step == "sets":
        run("run_resume.py", "phase1")
    elif step == "reps":
        run("run_resume.py", "reps")
    else:
        sys.exit(__doc__)
