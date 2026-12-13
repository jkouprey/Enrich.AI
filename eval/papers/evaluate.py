"""
Paper benchmark - EVALUATE the records in results/runs/{A,B}.
Run with the judge environment: ../hallmark/.venv_judge/Scripts/python.exe evaluate.py <step>

  evidence      results/judge/{A,B}/ : copies of the records whose evidence = EVERY tool output the model saw
                in the conversation (ORA terms per call, GSEA terms with NES/direction/leading edge, papers,
                gene info, database results, uploaded-table rows). Turn B's evidence = turn A's + turn B's.
  faithfulness  the Hallmark judge (../hallmark/lib/phase2_judge.py: Sonnet 4.5 decomposes each answer
                into claims and labels each GROUNDED / BACKGROUND / UNSUPPORTED against the evidence,
                temperature 0, Batch API) on results/judge/A and B -> results/summary_A.json, summary_B.json.
  themes        theme recovery: Sonnet 4.5 labels each of the paper's own conclusions (input/gold) as
                recovered / partial / missed in each answer, with a verbatim quote, and lists contradictions.
                score = (recovered + 0.5 * partial) / n_themes -> results/themes/{A,B}/, themes_summary.*
  summary       results/summary_papers.csv: one row per paper and turn.
  all           evidence, faithfulness, themes, summary.

Refusals: a record that Sonnet 4.5 refuses (stop_reason refusal or no output) is re-judged ONCE with
claude-sonnet-5-5 (same prompt and evidence; no temperature parameter, which Sonnet 5.5 rejects; thinking off).
The judge model used is stored in every result. Keys from ../../../Enrich.AI/.env (never printed).
"""
from __future__ import annotations
import copy, csv, importlib, json, os, re, statistics, sys, time
from contextlib import contextmanager
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
INPUT, RES = HERE / "input", HERE / "results"
RUNS, JUDGE, THEMES = RES / "runs", RES / "judge", RES / "themes"
HLIB = HERE.parent / "hallmark" / "lib"
ENV = HERE.parents[2] / "Enrich.AI" / ".env"          # read-only
MAIN_JUDGE, FALLBACK_JUDGE = "claude-sonnet-4-5-20250929", "claude-sonnet-5-5"
sys.path.insert(0, str(HLIB))


def load_env():
    for line in ENV.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", line)
        if m and m.group(1) not in os.environ and m.group(2):
            os.environ[m.group(1)] = m.group(2).strip().strip('"').strip("'")


def records(folder, cond):
    return sorted((folder / cond).glob("paper*__rep*.json"), key=lambda p: int(re.search(r"paper(\d+)", p.name).group(1)))


@contextmanager
def fallback_model():
    """Route Message Batches to the fallback judge (drop temperature, thinking off)."""
    from anthropic.resources.messages.batches import Batches
    orig = Batches.create

    def create(self, *, requests, **kw):
        for r in requests:
            p = r["params"]; p.pop("temperature", None); p["model"] = FALLBACK_JUDGE
            p["thinking"] = {"type": "between_tools"}
        return orig(self, requests=requests, **kw)
    Batches.create = create
    try:
        yield
    finally:
        Batches.create = orig


# ------------------------------------------------------------------ evidence
def _j(o):
    if isinstance(o, dict): return o
    try: return json.loads(o) if isinstance(o, str) and o.lstrip().startswith("{") else None
    except Exception: return None


def _norm(s): return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def evidence_from_calls(calls):
    """All tool outputs, in the format the Hallmark judge reads (enrichment terms + literature entries)."""
    enr, papers, extra, seen = {}, [], [], set()
    for c in calls:
        j = _j(c.get("output"))
        if not j or j.get("error"):
            continue
        fr, a = (j.get("full_results") if isinstance(j.get("full_results"), dict) else j), (c.get("args") or {})
        t = c["tool"]
        if t == "run_enrichment_analysis":
            on = a.get("table_filter") or ("whole table" if a.get("table_name") else "typed gene list")
            tag = f"[ORA on {on}, {fr.get('gene_count', '?')} genes]"
            for lib, terms in (fr.get("enrichment_results") or {}).items():
                enr.setdefault(f"{lib} {tag}", []).extend(x for x in terms if isinstance(x, dict))
        elif t == "run_gsea":
            for lib, terms in (fr.get("gsea_results") or {}).items():
                enr.setdefault(f"{lib} [GSEA]", []).extend(
                    {"term_name": f"{x.get('term_name')} (GSEA NES {x.get('nes')}, {x.get('direction')})",
                     "overlap_genes": x.get("leading_edge") or [], "adjusted_p_value": x.get("fdr")}
                    for x in terms if isinstance(x, dict))
        elif t == "search_literature":
            for p in fr.get("papers") or []:
                k = p.get("pmid") or p.get("doi") or _norm(p.get("title"))
                if k and k not in seen:
                    seen.add(k); papers.append(p)
        elif t == "get_gene_info":
            if j.get("found") is False: continue
            go = "; ".join(x.get("term", "") for x in ((j.get("go_terms") or {}).get("biological_process") or []))
            extra.append({"title": f"Gene info: {j.get('gene')} ({j.get('name')})",
                          "abstract": f"{j.get('summary') or ''} GO biological process: {go}. "
                                      f"KEGG: {'; '.join(j.get('kegg_pathways') or [])}."})
        elif t == "view_uploaded_table":
            rows = "; ".join(", ".join(f"{k}={v}" for k, v in r.items()) for r in j.get("rows") or [])
            sel = a.get("genes") or a.get("table_filter") or (f"sorted by {a['sort_by']}" if a.get("sort_by") else "first rows")
            extra.append({"title": f"Uploaded table rows ({sel}; {j.get('rows_returned')} of {j.get('rows_matched')} matched)",
                          "abstract": rows + (f" Not in the table: {', '.join(j['not_found'])}." if j.get("not_found") else "")})
        else:   # db_retrieve, get_paper_annotations
            s = j.get("summary") if isinstance(j.get("summary"), str) else json.dumps(j, ensure_ascii=False)
            extra.append({"title": f"Database result ({t})", "abstract": s})
    return enr, papers + extra


def step_evidence():
    n = 0
    for cond in ("A", "B"):
        (JUDGE / cond).mkdir(parents=True, exist_ok=True)
        for p in records(RUNS, cond):
            r = json.loads(p.read_text(encoding="utf-8"))
            calls = list(r.get("tool_calls_full") or [])
            if cond == "B":
                calls = list(json.loads((RUNS / "A" / p.name).read_text(encoding="utf-8")).get("tool_calls_full") or []) + calls
            enr, lit = evidence_from_calls(calls)
            out = copy.deepcopy(r)
            out["full_enrichment_results"] = {"enrichment_results": enr}
            out["full_literature_results"] = lit
            out["n_evidence_terms"] = sum(len(v) for v in enr.values())
            out["n_papers"] = sum(1 for x in lit if not str(x.get("title", "")).startswith(("Gene info:", "Database result", "Uploaded table")))
            out["valid"] = out["n_evidence_terms"] > 0 and bool((r.get("interpretation") or "").strip())
            out["evidence_source"] = "all tool outputs of the conversation (papers/evaluate.py evidence)"
            for k in ("judge_claims", "summary", "judge"):
                out.pop(k, None)
            (JUDGE / cond / p.name).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            print(f"{cond}/{p.stem}: terms={out['n_evidence_terms']} papers={out['n_papers']} other={len(lit) - out['n_papers']}")
            n += 1
    print(f"{n} judge records -> {JUDGE}")


# ------------------------------------------------------------------ faithfulness
def step_faithfulness():
    load_env()
    for cond in ("A", "B"):
        mod = importlib.import_module("phase2_judge")
        mod.BASE = HERE                               # summaries -> papers/results/summary_{A,B}.json
        sys.argv = ["phase2_judge.py", "--dir", str(JUDGE / cond), "--yes"]
        mod.main()
        bad = [json.loads(p.read_text(encoding="utf-8")) for p in records(JUDGE, cond)]
        bad = [r["gene_set"] for r in bad if (r.get("interpretation") or "").strip() and not r.get("judge_claims")]
        if bad:
            print(f"\n{cond}: refused or empty with {MAIN_JUDGE}: {bad} -> fallback {FALLBACK_JUDGE}")
            mod.JUDGE_MODEL = mod.DECOMPOSE_MODEL_SONNET = mod.DECOMPOSE_MODEL_USED = FALLBACK_JUDGE
            mod.PRICE_IN_PER_MTOK, mod.PRICE_OUT_PER_MTOK = 2.00, 10.00
            with fallback_model():
                sys.argv = ["phase2_judge.py", "--dir", str(JUDGE / cond), "--yes", "--force", "--only", *bad]
                mod.main()
        importlib.reload(mod)                         # reset model constants for the next condition


# ------------------------------------------------------------------ themes
THEME_PROMPT = """You are an expert biologist grading how well an interpretation of a gene list recovers the conclusions \
that the original authors drew from the same gene list.

## The experiment (from the original paper)
Organism: {organism}. Data: {data_type}. Comparison and sign convention: {comparison}

## The authors' conclusions about this gene list (the reference)
{themes}

## The interpretation to grade
<interpretation>
{interpretation}
</interpretation>

## Task
For EACH reference theme, assign one label:
- "recovered": the interpretation states the same biology clearly (same process / cell type / mechanism; the \
direction is right where the theme states one).
- "partial": related biology but less specific, OR only mentioned in passing, OR the direction is wrong or missing \
where the theme's direction matters.
- "missed": not stated.
Judge the biology, not the wording. Named key genes help but are not required. Do not reward a theme just because \
genes are listed without the biological conclusion.

For "recovered" and "partial", give a short VERBATIM quote (copied exactly) from the interpretation that supports \
the label. For "missed", the quote is "".

Then list any CENTRAL claim of the interpretation (a main conclusion, not a side remark) that directly CONTRADICTS \
the authors' conclusions above (e.g. opposite direction of a key program). Disagreement with nothing in the reference \
is not a contradiction. Usually this list is empty.

Answer with JSON only, no prose:
{{"themes": [{{"id": "T1", "label": "recovered|partial|missed", "quote": "...", "reason": "one sentence"}}],
 "contradictions": [{{"quote": "...", "conflicts_with": "T1", "reason": "one sentence"}}]}}"""


def gold(n):
    return yaml.safe_load((INPUT / "gold" / f"paper{n}.yaml").read_text(encoding="utf-8"))


def theme_prompt(rec):
    g = gold(int(rec["paper"]))
    lines = []
    for t in g["themes"]:
        s = f"- {t['id']} (direction: {t.get('direction', 'n/a')}): {t['theme']}"
        if t.get("key_genes"):
            s += f" Key genes named by the authors: {', '.join(t['key_genes'])}."
        lines.append(s)
    return THEME_PROMPT.format(organism=g["organism"], data_type=g["data_type"], comparison=g["comparison"],
                               themes="\n".join(lines), interpretation=rec["interpretation"])


def theme_score(res, g):
    ids = [t["id"] for t in g["themes"]]
    lab = {t["id"]: t["label"] for t in res.get("themes", [])}
    rec = sum(lab.get(i) == "recovered" for i in ids); par = sum(lab.get(i) == "partial" for i in ids)
    return {"n_themes": len(ids), "recovered": rec, "partial": par, "missed": len(ids) - rec - par,
            "theme_score": round((rec + 0.5 * par) / len(ids), 4), "labels": {i: lab.get(i, "missing") for i in ids},
            "n_contradictions": len(res.get("contradictions") or [])}


def _batch(client, items, model):
    reqs = [{"custom_id": f"{c}__{p.stem}"[:64],
             "params": {"model": model, "max_tokens": 4000, "temperature": 0,
                        "messages": [{"role": "user", "content": theme_prompt(r)}]}} for c, p, r in items]
    ctx = fallback_model() if model == FALLBACK_JUDGE else contextmanager(lambda: (yield))()
    with ctx:
        bid = client.messages.batches.create(requests=reqs).id
    print(f"theme batch {bid} ({len(reqs)} requests, {model})", flush=True)
    while client.messages.batches.retrieve(bid).processing_status != "ended":
        time.sleep(30)
    return bid, {x.custom_id: x for x in client.messages.batches.results(bid)}


def step_themes():
    load_env()
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    todo = [(c, p, json.loads(p.read_text(encoding="utf-8"))) for c in ("A", "B") for p in records(RUNS, c)
            if not (THEMES / c / p.name).exists()]
    for model in (MAIN_JUDGE, FALLBACK_JUDGE):
        todo = [(c, p, r) for c, p, r in todo if (r.get("interpretation") or "").strip()]
        if not todo:
            break
        bid, res = _batch(client, todo, model)
        left = []
        for c, p, r in todo:
            x = res.get(f"{c}__{p.stem}"[:64])
            ok = x is not None and x.result.type == "succeeded" and x.result.message.stop_reason != "refusal"
            text = "".join(b.text for b in x.result.message.content if b.type == "text") if ok else ""
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                print(f"  !! {c}/{p.stem}: {'refused/unparsable' if x is not None else 'missing'} with {model}")
                left.append((c, p, r)); continue
            j = json.loads(m.group(0))
            (THEMES / c).mkdir(parents=True, exist_ok=True)
            (THEMES / c / p.name).write_text(json.dumps({
                "paper": r["paper"], "rep": r["rep"], "condition": c, "judge_model": model, "batch_id": bid,
                "judge": j, "score": theme_score(j, gold(int(r["paper"]))),
                "usage": {"in": x.result.message.usage.input_tokens, "out": x.result.message.usage.output_tokens},
            }, indent=2, ensure_ascii=False), encoding="utf-8")
        todo = left
    rows = []
    for c in ("A", "B"):
        for p in records(THEMES, c):
            d = json.loads(p.read_text(encoding="utf-8"))
            rows.append({"condition": c, "paper": d["paper"], "judge_model": d["judge_model"],
                         **{k: d["score"][k] for k in ("n_themes", "recovered", "partial", "missed", "theme_score", "n_contradictions")},
                         **d["score"]["labels"]})
    with open(RES / "themes_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "paper", "judge_model", "n_themes", "recovered", "partial", "missed",
                                          "theme_score", "n_contradictions", "T1", "T2", "T3", "T4", "T5"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    summ = {c: {"n": len(s), "mean": round(statistics.mean(s), 4), "sd": round(statistics.stdev(s), 4) if len(s) > 1 else None}
            for c in ("A", "B") for s in [[r["theme_score"] for r in rows if r["condition"] == c]] if s}
    (RES / "themes_summary.json").write_text(json.dumps({"summary": summ, "runs": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))


# ------------------------------------------------------------------ summary table
def step_summary():
    out = []
    for c in ("A", "B"):
        for p in records(RUNS, c):
            r = json.loads(p.read_text(encoding="utf-8"))
            jr = json.loads((JUDGE / c / p.name).read_text(encoding="utf-8")) if (JUDGE / c / p.name).exists() else {}
            th = json.loads((THEMES / c / p.name).read_text(encoding="utf-8")) if (THEMES / c / p.name).exists() else {}
            s = jr.get("summary") or {}
            calls = r.get("tool_calls_full") or []
            out.append({"paper": r["paper"], "condition": c, "run_version": r.get("run_version", "")[:3],
                        "tool_calls": len(calls), "table_views": sum(x["tool"] == "view_uploaded_table" for x in calls),
                        "libraries": ";".join(r.get("libraries") or []),
                        "answer_chars": len(r.get("interpretation") or ""), "leakage": r.get("leakage_flag"),
                        "theme_score": (th.get("score") or {}).get("theme_score"), "theme_judge": th.get("judge_model"),
                        "contradictions": (th.get("score") or {}).get("n_contradictions"),
                        "claims": s.get("n_scored"), "grounded_rate": s.get("grounded_rate"),
                        "unsupported_rate": s.get("hallucination_rate"),
                        "faithfulness_judge": (jr.get("judge") or {}).get("judge_model")})
    with open(RES / "summary_papers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for row in out:
        print(row)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = {"evidence": step_evidence, "faithfulness": step_faithfulness, "themes": step_themes, "summary": step_summary}
    if step == "all":
        for f in steps.values(): f()
    elif step in steps:
        steps[step]()
    else:
        sys.exit(__doc__)
