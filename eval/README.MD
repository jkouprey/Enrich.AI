# Enrich.AI evaluation

Evaluation of Enrich.AI (model under test: Gemini 3.8 Flash).

## What we did

- **Hallmark benchmark:** Enrich.AI interpreted the 50 MSigDB Hallmark gene sets (human gene lists, one question each).
  Ten sets were run 5 times to measure reproducibility.
- **Published studies:** Enrich.AI interpreted the gene tables of 9 published studies, first with the table only
  (turn A), then, in the same chat, after a short description of the experiment (turn B). The study's own publication
  was hidden from the literature search. The answers were compared with the authors' conclusions ("themes").
  Papers 3, 6 and 9 were run 3 times to check consistency.
- **Automatic scoring:** Claude (Sonnet 4.5, temperature 0) split each answer into single claims and labelled each
  GROUNDED (supported by the tool results), BACKGROUND (general knowledge) or UNSUPPORTED. It also scored how many of the
  authors' conclusions each answer recovered. For Hallmark, gene claims were also checked against UniProt, NCBI Gene
  and GO, and every flagged error was adjudicated by hand.
- **Manual review:** two biologists independently judged 200 Hallmark claims and 200 study claims plus the theme
  recovery. Their verdicts sit next to the automatic labels in the `manual_review_*.xlsx` files.

## Structure

```
hallmark/
  run.py, evaluate.py          run Enrich.AI on the sets / score the answers
  lib/                         the pipeline steps the two scripts call
  input/                       the 50 Hallmark gene sets
  results/
    summary.json               evidence faithfulness (n = 49 sets; one set excluded, judge refusal)
    summary_reps.json          the 5 repeat runs of 10 sets
    summary__consistency.json  judge consistency (same answers judged twice)
    ALL_CLAIMS.csv             every claim with its judge, database and manual verdict
    final_rates.json           factual error rates after database check and manual adjudication
    figure_reproducibility_data.csv
    manual_review_hallmark.xlsx    200 claims: judge vs reviewer 1 vs reviewer 2
    raw_outputs.zip            all Enrich.AI answers and tool outputs (runs/)

papers/
  run.py, evaluate.py          run Enrich.AI on the studies / score the answers (uses ../hallmark/lib)
  input/
    tables/                    each study's gene table
    gold/                      each study's conclusions (themes) and citation
    contexts.yaml              the experiment descriptions given in turn B
  results/
    summary_papers.csv         one row per study and turn: theme recovery, grounded / unsupported rates
    consistency_papers.csv     papers 3, 6, 9: the 3 runs compared
    manual_review_papers.xlsx  claims, themes and answers: judge vs reviewer 1 vs reviewer 2
    raw_outputs.zip            answers (runs/), claim labels (judge/), theme scores (themes/),
                               the repeat runs (consistency_reps/) and per-turn summaries
```

The Enrich.AI app code itself is in the main repository; `run.py` expects it next to this folder.
API keys (Gemini, Anthropic) are read from a local `.env` file and are not included.
