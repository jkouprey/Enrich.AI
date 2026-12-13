"""
run_resume.py - auto-resume driver for phase1_run.py / phase3_reps.py (Hallmark re-run).

NOT part of the original pipeline. It changes no script logic: it only calls the
original commands one new record at a time, as the user authorised (2026-11-08):

  * per-minute Gemini 429 only -> wait 60 s, rerun the same command
  * a record produced by an invocation that hit ANY 429 / RESOURCE_EXHAUSTED is deleted
    and rerun from scratch (the app swallows some 429s, e.g. in literature relevance
    scoring, and would otherwise save a degraded run with its papers silently dropped)
  * a pause between records
  * daily quota, credit or auth errors -> stop for real

One record per invocation:
  phase1:  phase1_run.py --limit k            (first k sets; only set k is missing)
  reps:    phase3_reps.py --reps r --sets S   (only S rep r is missing)

Usage:
  python run_resume.py phase1
  python run_resume.py reps
"""
from __future__ import annotations
import json, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]   # hallmark/ (this file is in hallmark/lib/)
LIB = Path(__file__).resolve().parent
APP_PY = BASE.parents[1] / "EnrichAI" / ".venv" / "Scripts" / "python.exe"
PAUSE_BETWEEN = 45        # s between records
WAIT_429 = 60             # s after a per-minute 429
MAX_TRIES = 30            # per record, then stop and report

HIT_429 = re.compile(r"RESOURCE_EXHAUSTED|\b429\b")
HARD_STOP = re.compile(r"PerDay|per day|daily limit|credit balance|spending cap|spend cap|API key not valid|API_KEY_INVALID|"
                       r"PERMISSION_DENIED|UNAUTHENTICATED|(?<!line )\b401\b|(?<!line )\b403\b", re.I)  # not traceback "line 403"
NOISE = re.compile(r"LangChainPendingDeprecationWarning|allowed_objects|warnings\.warn")


def log(msg, fh):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n"); fh.flush()


def one(cmd, outdir: Path, target: Path, fh) -> str:
    """Run until `target` exists from a clean invocation. Returns 'ok' or 'stop'."""
    for attempt in range(1, MAX_TRIES + 1):
        before = {p.name for p in outdir.glob("*.json")}
        proc = subprocess.run([str(APP_PY), *cmd], cwd=LIB, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        out = (proc.stdout or "") + (proc.stderr or "")
        fh.write("".join(l + "\n" for l in out.splitlines() if not NOISE.search(l))); fh.flush()
        new = [outdir / n for n in {p.name for p in outdir.glob("*.json")} - before]

        if HIT_429.search(out):
            if HARD_STOP.search(out):
                for p in new: p.unlink()
                log(f"STOP: 429 that is not per-minute (daily/credit/auth) on {target.name}", fh)
                return "stop"
            for p in new: p.unlink()
            log(f"429 per-minute on {target.name} (attempt {attempt}); deleted {len(new)} "
                f"new record(s); waiting {WAIT_429}s", fh)
            time.sleep(WAIT_429)
            continue
        if "Stopping: quota/credit exhausted" in out or HARD_STOP.search(out):
            log(f"STOP: fatal non-429 error on {target.name}; see log", fh)
            return "stop"
        if target.exists():
            log(f"ok {target.name}", fh)
            return "ok"
        log(f"{target.name} not produced (attempt {attempt}, transient/skip); retrying in {WAIT_429}s", fh)
        time.sleep(WAIT_429)
    log(f"STOP: {target.name} failed {MAX_TRIES} times", fh)
    return "stop"


def main():
    mode = sys.argv[1]
    names = sorted(json.load(open(BASE / "input" / "msigdb_sets.json", encoding="utf-8")))
    logf = BASE / "results" / "logs" / ("phase1_log.txt" if mode == "phase1" else "reps_toolruns_log.txt")
    with open(logf, "a", encoding="utf-8") as fh:
        log(f"=== run_resume {mode} start ===", fh)
        if mode == "phase1":
            outdir = BASE / "results" / "runs" / "full_run"
            jobs = [(["phase1_run.py", "--limit", str(k)], outdir / f"{n}.json")
                    for k, n in enumerate(names, 1)]
        else:
            outdir = BASE / "results" / "runs" / "reps"
            sets = json.load(open(BASE / "input" / "_triplicate_sets.json", encoding="utf-8"))
            jobs = [(["phase3_reps.py", "--reps", str(r), "--sets", s], outdir / f"{s}__rep{r}.json")
                    for s in sets for r in range(2, 6)]
        todo = [(c, t) for c, t in jobs if not t.exists()]
        log(f"{len(jobs) - len(todo)} already on disk, {len(todo)} to run", fh)
        for i, (cmd, target) in enumerate(todo, 1):
            log(f"[{i}/{len(todo)}] {target.stem}", fh)
            if one(cmd, outdir, target, fh) == "stop":
                sys.exit(1)
            if i < len(todo):
                time.sleep(PAUSE_BETWEEN)
        log(f"=== run_resume {mode} done ===", fh)


if __name__ == "__main__":
    main()
