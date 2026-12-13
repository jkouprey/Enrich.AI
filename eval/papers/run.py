"""
Paper benchmark - RUN. One conversation per (paper, rep), as Reviewer 2 tested the app:
  turn A  new chat; the paper's gene table is uploaded through the app's own code path
          (pd.read_csv(f, sep=None, engine="python"); uploaded_tables[name] = table) and the question is
          "What biology does this gene list represent?

📎 gene_list.csv"
  turn B  same chat (same memory, same uploaded table):
          "<context from input/contexts.yaml> With this context, what biology does this gene list represent?"

App code: ../new_model (the revised Enrich.AI). Model: gemini-3.8-flash.
The paper's own publication is hidden from the literature tools (title / DOI match, incl. preprints);
--show-source turns that off. Every tool call is saved with its full arguments and output.

Output: results/runs/A/paperN__repK.json and results/runs/B/paperN__repK.json (existing ones are skipped).
A conversation that met a Gemini or tool HTTP 429 is discarded and rerun after 60 s; after --max-429
back-to-back discards (default 2) the run stops so the API can recover. Daily-quota / credit / auth
errors stop at once. Failed attempts save their tool calls to results/logs/failed_*.json.

Usage (app environment, keys read from ../../../Enrich.AI/.env, never printed):
  ../../EnrichAI/.venv/Scripts/python.exe run.py --papers 1-10 --reps 1
"""
from __future__ import annotations
import argparse, copy, io, json, logging, os, re, sys, time, traceback
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent                    # evaluation/papers
APP = BASE.parent / "new_model"                           # revised app code
INPUT, RESULTS = BASE / "input", BASE / "results"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(BASE.parent / "hallmark" / "lib"))  # shared helpers (evalkit, phase1_run)
os.environ.setdefault("ENRICHAI_GEMINI_MODEL", "gemini-3.8-flash")

ENV_FILE = BASE.parents[2] / "Enrich.AI" / ".env"      # read-only
for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\s*([A-Z_]+)\s*=\s*(.*)\s*$", line)
    if m and m.group(1) not in os.environ and m.group(2):
        os.environ[m.group(1)] = m.group(2).strip().strip('"').strip("'")

import pandas as pd
import yaml
import reasoning_engine
reasoning_engine.st = None                                # headless, as phase1_run.py
from reasoning_engine import ReasoningEngine

import requests as _rq                                     # evaluation only: log which host returns HTTP 429
_orig_req = _rq.Session.request
def _logged_request(self, method, url, *a, **kw):
    r = _orig_req(self, method, url, *a, **kw)
    if getattr(r, "status_code", None) == 429:
        logging.getLogger("benchmark").warning(f"HTTP 429 from {method} {str(url)[:120]}")
    return r
_rq.Session.request = _logged_request
from evalkit import audit_citations, cleanj, classify_error, enrichment_term_names
from phase1_run import extract_tool_calls

QUESTION_A = "What biology does this gene list represent?"
QUESTION_B = "{context} With this context, what biology does this gene list represent?"
UPLOAD_NAME = "gene_list.csv"                             # neutral name, same for every paper
RUNS = RESULTS / "runs"
HIDE_SOURCE = True
LAST_CALLS = []                                       # every tool call of the current attempt (kept if it fails)
WAIT_429, MAX_TRIES, PAUSE = 60, 30, 30
HIT_429 = re.compile(r"RESOURCE_EXHAUSTED|\b429\b")
HARD_STOP = re.compile(r"PerDay|per day|daily limit|credit balance|spending cap|spend cap|API key not valid|"
                       r"API_KEY_INVALID|PERMISSION_DENIED|UNAUTHENTICATED", re.I)


class Capture(logging.Handler):
    """Collects every log record emitted during one conversation (all loggers)."""
    def __init__(self):
        super().__init__(level=logging.DEBUG); self.lines = []
    def emit(self, rec):
        try: self.lines.append(f"{rec.levelname} {rec.name}: {rec.getMessage()}")
        except Exception: pass


BLK = chr(10) * 2


def hide_source(name, kw, out, gold, ids):
    """--hide-source: remove the paper's own publication from what the model sees.
    search_literature: drop it from full_results.papers and its numbered block from the summary text
    (matched by DOI / title, as leakage()); its PMID/PMCID/DOI are remembered so get_paper_annotations
    on it returns a 'not available' error. Every removal is logged in the call record."""
    if name == "get_paper_annotations":
        pid = str(kw.get("paper_id") or "").lower().replace("pmc", "")
        if pid and (pid in ids or (gold.get("doi") or "").lower() == pid):
            return json.dumps({"error": "Paper not available.", "tool": name}), True
        return out, False
    if name != "search_literature" or not isinstance(out, str):
        return out, False
    try: j = json.loads(out)
    except Exception: return out, False
    fr = j.get("full_results") if isinstance(j.get("full_results"), dict) else None
    papers = (fr or {}).get("papers") or []
    bad = leakage(papers, gold)
    if not bad: return out, False
    for b in bad:
        for k in ("pmid", "doi"):
            if b.get(k): ids.add(str(b[k]).lower())
    keys = {str(b.get("pmid")) for b in bad if b.get("pmid")}
    for pp in papers:
        if str(pp.get("pmid")) in keys and pp.get("pmcid"): ids.add(str(pp["pmcid"]).lower().replace("pmc", ""))
    fr["papers"] = [pp for pp in papers if not leakage([pp], gold)]
    if isinstance(j.get("summary"), str):
        blocks = j["summary"].split(BLK)
        j["summary"] = BLK.join(bl for bl in blocks
                                    if not any(f"PMID:{k}" in bl for k in keys)
                                    and not (norm_title(gold["citation"].split(". ", 1)[-1])[:45] in norm_title(bl)))
    return json.dumps(j, ensure_ascii=False, indent=2), True


def wrap_tools(engine, sink, gold=None):
    """Record every tool call with its full arguments (the envelope only keeps a truncated summary).
    gold given = hide the source paper (see hide_source)."""
    ids = set()
    for t in engine.tools:
        orig = t.func
        def rec(*a, __orig=orig, __name=t.name, **kw):
            entry = {"tool": __name, "args": cleanj(kw), "time": datetime.now().isoformat(timespec="seconds")}
            sink.append(entry); LAST_CALLS.append(entry)
            out = __orig(*a, **kw)
            if gold is not None:
                out, hid = hide_source(__name, kw, out, gold, ids)
                if hid: entry["source_paper_hidden"] = True
            entry["output"] = out if isinstance(out, str) else cleanj(out)   # full output, for the judge's evidence
            return out
        t.func = rec


def norm_title(s):
    """lowercase words only; HTML tags and (double-)escaped entities removed first (<i>LAMA2</i>, &lt;i&gt;)."""
    import html
    s = html.unescape(html.unescape(s or ""))
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def leakage(papers, gold):
    doi, title = (gold.get("doi") or "").lower(), norm_title(gold["citation"].split(". ", 1)[-1])[:45]
    hits = []
    for p in papers or []:
        pd_ = (p.get("doi") or "").lower()
        if (doi and pd_ and doi in pd_) or (title and title in norm_title(p.get("title"))):
            hits.append({"pmid": p.get("pmid"), "doi": p.get("doi"), "title": p.get("title")})
    return hits


def merge_fer(a, b):
    if not a: return copy.deepcopy(b)
    if not b: return copy.deepcopy(a)
    out = copy.deepcopy(a)
    enr = out.setdefault("enrichment_results", {})
    for lib, terms in (b.get("enrichment_results") or {}).items():
        have = {t.get("term_name") for t in enr.get(lib, []) if isinstance(t, dict)}
        enr.setdefault(lib, []).extend(t for t in terms if isinstance(t, dict) and t.get("term_name") not in have)
    return out


def merge_lit(a, b):
    seen, out = set(), []
    for p in (a or []) + (b or []):
        k = p.get("pmid") or p.get("doi") or norm_title(p.get("title"))
        if k in seen: continue
        seen.add(k); out.append(p)
    return out


def turn(engine, query, calls, cap):
    """One engine.run, recorded like phase1_run.run_one plus the benchmark fields."""
    calls.clear(); n_log = len(cap.lines)
    t0 = datetime.now()
    env = engine.run(query)["envelope"]
    t1 = datetime.now()
    interp = env.get("final_text", "")
    if "Agent execution failed" in interp or "I encountered an error" in interp:
        raise RuntimeError(interp[:400])
    fer = env.get("full_enrichment_results")
    if isinstance(fer, str):
        try: fer = json.loads(fer)
        except Exception: fer = None
    papers = env.get("full_literature_results") or []
    tools = env.get("tools_used", [])
    log = cap.lines[n_log:]
    pc = [l for l in log if "plan check:" in l]
    m = re.search(r"final answer after tools (\[.*?\])", pc[0]) if pc else None
    gsea = env.get("full_gsea_results")
    return env, {
        "query": query,
        "time_start": t0.isoformat(timespec="seconds"), "time_end": t1.isoformat(timespec="seconds"),
        "interpretation": interp,
        "empty_response": not interp.strip(),
        "tools_used": tools,
        "tool_less": not bool(tools),
        "tool_calls": extract_tool_calls(env),
        "tool_calls_full": list(calls),
        "step_limit_reached": bool(getattr(engine, "_step_limit_reached", False)),
        "method": [x for x, name in (("ORA", "run_enrichment_analysis"), ("GSEA", "run_gsea")) if name in tools],
        # libraries actually tested (the agent usually leaves `libraries` empty = the tool's defaults)
        "libraries": sorted(set((fer or {}).get("libraries_tested") or []) |
                            {lib for c in calls if c["tool"] in ("run_enrichment_analysis", "run_gsea")
                             for lib in re.split(r"\s*,\s*", str(c["args"].get("libraries") or "")) if lib}),
        "plan_check_fired": bool(getattr(engine, "_no_tool_guard_state", {}).get("bounced")),
        "plan_check_tools_before": m.group(1) if m else None,
        "citation_guard": env.get("citation_guard"),
        "fer": fer, "papers": papers, "gsea": gsea,
        "reasoning_trace": env.get("reasoning_trace") or [],
        "reasoning_steps": env.get("reasoning_steps") or [],
        "full_db_results": cleanj(env.get("full_db_results")),
        "gene_info": cleanj(env.get("gene_info")),
        "execution_time": env.get("execution_time"),
        "engine_log": [l for l in log if l.startswith(("WARNING", "ERROR")) or "plan check" in l or "guard" in l.lower()],
        "_log_all": log,
    }


def record(paper, rep, cond, context, genes, t, fer, papers, gold, extra=None):
    n_terms = sum(len(v) for v in ((fer or {}).get("enrichment_results") or {}).values() if isinstance(v, list))
    n_gsea = sum(len(v) for v in (((t["gsea"] or {}).get("gsea_results")) or {}).values() if isinstance(v, list))
    r = {
        "gene_set": f"paper{paper}__rep{rep}",            # phase2_judge / DB scripts key
        "paper": paper, "rep": rep, "condition": cond,
        "context": context, "genes": genes, "n_genes": len(genes),
        "upload_name": UPLOAD_NAME,
        "valid": (n_terms > 0 or n_gsea > 0) and not t["empty_response"] and (cond == "B" or not t["tool_less"]),
        "n_evidence_terms": n_terms, "n_gsea_terms": n_gsea, "n_papers": len(papers),
        "citation_audit": audit_citations(t["interpretation"], papers, enrichment_term_names(fer)),
        "full_enrichment_results": cleanj(fer),
        "full_literature_results": cleanj(papers),
        "full_gsea_results": cleanj(t["gsea"]),
        "literature": [{"pmid": p.get("pmid"), "doi": p.get("doi"), "title": p.get("title")} for p in papers],
        "leakage": leakage(papers, gold),
        "phase": 1,
    }
    r["leakage_flag"] = bool(r["leakage"])
    r.update({k: v for k, v in t.items() if k not in ("fer", "papers", "gsea", "_log_all")})
    r.update(extra or {})
    return r


def conversation(paper, rep, ctx, gold, A_path, B_path):
    """Turn A then turn B in one engine. Returns (recA, recB, all_log_lines)."""
    cap = Capture(); root = logging.getLogger(); root.addHandler(cap)
    old_level = root.level; root.setLevel(logging.INFO)
    try:
        engine = ReasoningEngine()
        calls = []; wrap_tools(engine, calls, gold if HIDE_SOURCE else None)
        engine.previous_envelopes = []                     # memory reset (new chat)
        engine.conversation_messages = []                  # chat history reset (new chat)
        with open(INPUT / "tables" / f"paper{paper}.csv", "rb") as f:   # app.py upload path
            table = pd.read_csv(f, sep=None, engine="python")
        engine.uploaded_tables = {UPLOAD_NAME: table}
        genes = table["gene"].astype(str).tolist()

        qA = f"{QUESTION_A}\n\n📎 {UPLOAD_NAME}"
        envA, tA = turn(engine, qA, calls, cap)
        recA = record(paper, rep, "A", "", genes, tA, tA["fer"], tA["papers"], gold,
                      {"engine": f"{engine.provider}/{engine.model_name}", "app": "new_model"})

        qB = QUESTION_B.format(context=ctx)               # follow-up: text only, table stays uploaded
        envB, tB = turn(engine, qB, calls, cap)
        recB = record(paper, rep, "B", ctx, genes, tB, merge_fer(tA["fer"], tB["fer"]),
                      merge_lit(tA["papers"], tB["papers"]), gold,
                      {"engine": f"{engine.provider}/{engine.model_name}",
                       "turn_own_enrichment_results": cleanj(tB["fer"]),
                       "turn_own_literature": [{"pmid": p.get("pmid"), "title": p.get("title")} for p in tB["papers"]],
                       "evidence_note": "B evidence = turn A + turn B results (A's results are in B's memory)",
                       "turn_A_record": A_path.name})
        recB["leakage"] = leakage(merge_lit(tA["papers"], tB["papers"]), gold)
        recB["leakage_flag"] = bool(recB["leakage"])
        return recA, recB, tA["_log_all"] + tB["_log_all"]
    finally:
        root.removeHandler(cap); root.setLevel(old_level)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", default="1-10")
    ap.add_argument("--reps", default="1")
    ap.add_argument("--show-source", action="store_true", help="do NOT hide the paper's own publication")
    ap.add_argument("--max-429", type=int, default=2, help="stop after N back-to-back 429 discards")
    ap.add_argument("--max-fail", type=int, default=2, help="stop after N failed attempts on the same paper")
    args = ap.parse_args()
    global HIDE_SOURCE
    HIDE_SOURCE = not args.show_source
    rng = lambda s: (list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)) if "-" in s
                     else [int(x) for x in s.split(",")])
    contexts = yaml.safe_load(open(INPUT / "contexts.yaml", encoding="utf-8"))
    (RUNS / "A").mkdir(parents=True, exist_ok=True); (RUNS / "B").mkdir(parents=True, exist_ok=True)
    logdir = RESULTS / "logs"; logdir.mkdir(parents=True, exist_ok=True)
    fh = open(logdir / "run_benchmark_log.txt", "a", encoding="utf-8")
    def log(msg):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"; print(line, flush=True); fh.write(line + "\n"); fh.flush()

    todo = [(p, r) for r in rng(args.reps) for p in rng(args.papers)]
    log(f"START papers={args.papers} reps={args.reps} app=new_model hide_source={HIDE_SOURCE} model={os.environ.get('ENRICHAI_GEMINI_MODEL')}")
    for i, (p, r) in enumerate(todo, 1):
        A_path, B_path = RUNS / "A" / f"paper{p}__rep{r}.json", RUNS / "B" / f"paper{p}__rep{r}.json"
        if A_path.exists() and B_path.exists():
            continue
        gold = yaml.safe_load(open(INPUT / "gold" / f"paper{p}.yaml", encoding="utf-8"))
        n429 = 0; nfail = 0
        for attempt in range(1, MAX_TRIES + 1):
            log(f"[{i}/{len(todo)}] paper{p} rep{r} attempt {attempt}")
            LAST_CALLS.clear()
            try:
                recA, recB, lines = conversation(p, r, contexts[p], gold, A_path, B_path)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if HARD_STOP.search(msg) or classify_error(e) == "fatal" and not ("per minute" in msg.lower()):
                    log(f"STOP (fatal): {msg[:300]}"); return
                fp = logdir / f"failed_{RUNS.name}_paper{p}_rep{r}_attempt{attempt}.json"
                fp.write_text(json.dumps({"error": msg, "tool_calls": LAST_CALLS}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
                log(f"  failed ({msg[:200]}); {len(LAST_CALLS)} tool calls saved to {fp.name}")
                nfail += 1
                if args.max_fail and nfail >= args.max_fail:
                    log(f"STOP: {nfail} failed attempts on paper{p}"); return
                time.sleep(WAIT_429); continue
            blob = "\n".join(lines)
            if HIT_429.search(blob):
                if HARD_STOP.search(blob):
                    log("STOP: 429 that is not per-minute (daily/credit/auth)"); return
                hits = [l.strip()[:300] for l in lines if HIT_429.search(l)][:3]
                n429 += 1
                if args.max_429 and n429 >= args.max_429:
                    log(f"STOP: {n429} back-to-back 429 discards | matched: {hits}"); return
                log(f"  429 during the conversation -> discarded, retry in {WAIT_429}s | matched: {hits}"); time.sleep(WAIT_429); continue
            for path, rec in ((A_path, recA), (B_path, recB)):
                path.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            for rec in (recA, recB):
                log(f"  {rec['condition']}: tools={rec['tools_used']} method={rec['method']} libs={rec['libraries']} "
                    f"terms={rec['n_evidence_terms']} gsea={rec['n_gsea_terms']} papers={rec['n_papers']} "
                    f"plan_check={rec['plan_check_fired']} (before: {rec['plan_check_tools_before']}) "
                    f"leak={rec['leakage_flag']} chars={len(rec['interpretation'])} valid={rec['valid']}")
            break
        else:
            log(f"STOP: paper{p} rep{r} failed {MAX_TRIES} times"); return
        if i < len(todo): time.sleep(PAUSE)
    log("DONE")


if __name__ == "__main__":
    main()
