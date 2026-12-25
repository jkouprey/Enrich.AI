# reasoning_engine.py - Fixed LangChain ReAct Agent with Full Memory Access
"""
Enrich.AI Autonomous Biology Assistant - Reasoning Engine

FIXES APPLIED:
1. FULL MEMORY - LLM sees ALL results (not summaries)
2. Proper result extraction from LangGraph messages
3. Complete enrichment/literature/db results stored
4. Compatible with app.py interface

Architecture:
- LangGraph ReAct agent with proper state management
- Gemini as LLM backbone
- Full tool result storage (no truncation for LLM)
- Clean industry-standard approach
"""

from __future__ import annotations
import json
import logging
import os
import re
import sys
import traceback
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import pandas as pd
import time
import uuid

try:
    import streamlit as st
except ImportError:
    st = None

from pydantic import BaseModel, Field

# LangChain imports
LANGCHAIN_AVAILABLE = False
LANGGRAPH_AVAILABLE = False

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.tools import StructuredTool
    from langchain_core.prompts import PromptTemplate

    try:
        from langgraph.prebuilt import create_react_agent as create_langgraph_react_agent

        LANGGRAPH_AVAILABLE = True
        LANGCHAIN_AVAILABLE = True
    except ImportError:
        pass

    if not LANGGRAPH_AVAILABLE:
        try:
            from langchain.agents import AgentExecutor, create_react_agent

            LANGCHAIN_AVAILABLE = True
        except ImportError:
            pass

except ImportError as e:
    print(f"WARNING: LangChain not available ({e})")

try:
    import google.generativeai as genai
except ImportError:
    genai = None

# Project imports
_import_paths = [
    '/mnt/user-data/uploads',
    os.path.dirname(os.path.abspath(__file__)),
    '.',
]
for _path in _import_paths:
    if _path not in sys.path and os.path.exists(_path):
        sys.path.insert(0, _path)

from config import CONFIG
from llm_factory import get_llm, get_utility_llm, complete_text, resolve_api_key
from tools import (
    get_gene_info,
    db_retrieve,
    run_enrichment_analysis,
    search_literature,
    get_paper_annotations,
    build_ranking,
    run_gsea_prerank,
    get_all_enrichr_libraries
)

logger = logging.getLogger(__name__)


# ===============================================================================
# DATA STRUCTURES
# ===============================================================================

@dataclass
class MergedEnvelope:
    """
    Complete response with FULL memory access.

    CRITICAL: All results stored in full (not summarized) so LLM can access them.
    """
    query_id: str = ""
    final_text: str = ""

    # === ENRICHMENT (FULL DATA) ===
    enrichment_df: Optional[pd.DataFrame] = None
    full_enrichment_results: Optional[Dict] = None  # Complete API response

    # === GSEA (FULL DATA) ===
    gsea_df: Optional[pd.DataFrame] = None
    full_gsea_results: Optional[Dict] = None
    gsea_plot_data: Optional[Dict] = None  # ranked scores + hit positions (not sent to the LLM)

    # === EVERY ORA / GSEA CALL OF THIS TURN (display + report only) ===
    # enrichment_df / gsea_df above hold the LAST call of each kind; this list keeps all of them,
    # in call order: {kind, label, description, args, df, full, plot_data}
    enrichment_runs: List[Dict] = field(default_factory=list)

    # === LITERATURE (FULL DATA) ===
    literature: Optional[List[Dict]] = None  # Top results for display
    full_literature_results: Optional[List[Dict]] = None  # ALL papers

    # === DATABASE (FULL DATA) ===
    db: Optional[Dict] = None  # Summary for display
    full_db_results: Optional[Dict] = None  # Complete results

    # === GENE INFO (FULL DATA) ===
    gene_info: Optional[List[Dict]] = None  # All gene lookups

    # === CONTEXT ===
    what_i_ran: str = ""
    caveats: List[str] = field(default_factory=list)
    reasoning_trace: List[str] = field(default_factory=list)
    reasoning_steps: List[Dict] = field(default_factory=list)  # Detailed thinking trace
    confidence_score: float = 0.0

    # === METADATA ===
    execution_time: float = 0.0
    tools_used: List[str] = field(default_factory=list)
    citation_guard: Optional[Dict] = None  # what the post-generation guard removed

    def to_dict(self) -> Dict:
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, pd.DataFrame):
                result[key] = value
            else:
                result[key] = value
        return result


# ===============================================================================
# PYDANTIC SCHEMAS FOR TOOL INPUTS
# ===============================================================================

class GeneInfoInput(BaseModel):
    gene: str = Field(description="Gene symbol (e.g., 'TP53', 'BRCA1', 'EGFR')")
    organism: str = Field(default="9606", description="NCBI taxonomy ID. Default '9606' for human.")


class DbRetrieveInput(BaseModel):
    query: str = Field(description="Search query - gene symbols, term names, IDs, or keywords")
    libraries: Optional[str] = Field(default=None, description="Comma-separated Enrichr library names"
                                                               "Names are exact — do not guess library names")
    task: str = Field(default="auto",
                      description=(
                          "Task type: "
                          "'term_search' = substring match on term names (use for keyword lookup), "
                          "'find_similar' = find biologically similar terms by gene-set overlap (Jaccard similarity) — "
                          "accepts a term ID (e.g. GO:0030217), term name, or gene symbols as query, "
                          "'term_details' = get info about a specific term by ID, "
                          "'term_genes' = get genes belonging to a term, "
                          "'gene_terms' = find all terms containing a gene, "
                          "'auto' = infer from query (less reliable, prefer specifying explicitly)"
                      ))
    organism: str = Field(default="9606", description="NCBI taxonomy ID")
    limit: int = Field(default=20, description="Maximum results to return")
    include_genes: bool = Field(default=False, description="Whether to include gene lists for each term")
    similarity_threshold: float = Field(default=0.05,
                                        description="Minimum Jaccard similarity score for find_similar task (0-1). Default 0.05.")


class EnrichmentInput(BaseModel):
    genes: str = Field(default="", description="Comma-separated gene symbols (minimum 4 genes). "
                                               "Leave empty when selecting genes from an uploaded table with table_filter.")
    libraries: Optional[str] = Field(default=None,
                                     description="Comma-separated Enrichr libraries to test. None = default set.")
    p_value_threshold: float = Field(default=0.05, description="Adjusted p-value cutoff for significance")
    top_n: Optional[int] = Field(default=None, description="Max terms per library. None = all significant terms.")
    table_name: Optional[str] = Field(default=None,
                                      description="Uploaded table to take genes from. None = most recent upload.")
    gene_column: Optional[str] = Field(default=None, description="Gene symbol column of the uploaded table. Required when table_filter is used.")
    table_filter: Optional[str] = Field(default=None, description=(
        "pandas query selecting genes from the uploaded table, e.g. 'padj < 0.05 and log2FoldChange > 1'. "
        "Wrap column names with spaces in backticks."))


class GSEAInput(BaseModel):
    gene_column: str = Field(description="Column of the uploaded table holding gene symbols.")
    score_column: Optional[str] = Field(default=None, description=(
        "Column to rank genes by (e.g. DESeq2 'stat', limma 't', or a logFC). "
        "Leave empty to build sign(logFC) * -log10(p) from logfc_column and pvalue_column."))
    logfc_column: Optional[str] = Field(default=None,
                                        description="Log fold-change column (used when score_column is empty).")
    pvalue_column: Optional[str] = Field(default=None, description="P-value column (used when score_column is empty).")
    table_name: Optional[str] = Field(default=None, description="Uploaded table to use. None = most recent upload.")
    libraries: Optional[str] = Field(default=None, description="Comma-separated Enrichr libraries. None = default set.")
    fdr_threshold: float = Field(default=0.05, description="FDR cutoff for reporting terms.")
    top_n: Optional[int] = Field(default=None, description="Max terms per library. None = all significant terms.")
    min_size: int = Field(default=15, description="Minimum gene-set size after matching to the ranking.")
    max_size: int = Field(default=500, description="Maximum gene-set size after matching to the ranking.")


class LiteratureSearchInput(BaseModel):
    query: str = Field(description=(
        "Europe PMC search query. Build a SPECIFIC query from the user query and the results you have."
        "You may use Europe PMC field syntax (e.g. TITLE:, ABSTRACT:) and quoted phrases for precision."
    ))
    max_results: int = Field(default=20, description="Maximum papers to return (up to 100)")
    min_year: Optional[int] = Field(default=None, description="Minimum publication year filter")
    max_year: Optional[int] = Field(default=None, description="Maximum publication year filter")
    sort_by: str = Field(default="relevance", description="Sort order: 'relevance', 'citations', or 'date'")


class PaperAnnotationsInput(BaseModel):
    paper_id: str = Field(description="Paper identifier: PMID, PMCID, or DOI")
    id_type: str = Field(default="auto", description="Identifier type: 'pmid', 'pmcid', 'doi', or 'auto'")
    annotation_types: Optional[str] = Field(default=None, description="Comma-separated annotation types to retrieve")


class ViewTableInput(BaseModel):
    table_name: Optional[str] = Field(default=None, description="Uploaded table to view. None = most recent upload.")
    genes: Optional[str] = Field(default=None, description="Comma-separated gene names to look up (needs gene_column).")
    gene_column: Optional[str] = Field(default=None, description="Gene name column of the table. Required with genes.")
    table_filter: Optional[str] = Field(default=None, description=(
        "pandas query selecting rows. Wrap column names with spaces in backticks."))
    sort_by: Optional[str] = Field(default=None, description="Column to sort the returned rows by.")
    ascending: bool = Field(default=False, description="Sort order for sort_by.")
    columns: Optional[str] = Field(default=None, description="Comma-separated columns to return. None = all.")
    max_rows: int = Field(default=100, description="Maximum rows returned.")


# ===============================================================================
# TOOL WRAPPER FUNCTIONS - RETURN FULL RESULTS
# ===============================================================================

def _wrap_get_gene_info(gene: str, organism: str = "9606") -> str:
    """Wrapper - returns FULL gene info JSON"""
    try:
        result = get_gene_info(gene=gene, organism=organism)
        # Return FULL result - no truncation
        return json.dumps(result, indent=2, default=str)
    except Exception as e:
        return json.dumps({"error": str(e), "tool": "get_gene_info"})


def _wrap_db_retrieve(
        query: str,
        libraries: Optional[str] = None,
        task: str = "auto",
        organism: str = "9606",
        limit: int = 20,
        include_genes: bool = False,
        similarity_threshold: float = 0.05
) -> str:
    """Wrapper - returns structured summary + full db_retrieve results"""
    try:
        libs = None
        if libraries:
            libs = [lib.strip() for lib in libraries.split(",") if lib.strip()]

        result = db_retrieve(
            query=query,
            libraries=libs,
            task=task,
            organism=organism,
            limit=limit,
            include_genes=include_genes,
            similarity_threshold=similarity_threshold
        )

        # Create structured summary for LLM interpretation
        summary_parts = []
        summary_parts.append(f"=== DATABASE RETRIEVAL RESULTS ===")
        summary_parts.append(f"Query: {query}")
        summary_parts.append(f"Task: {result.get('task_performed', task)}")
        summary_parts.append(f"Libraries: {', '.join(result.get('query_info', {}).get('libraries_used', []))}")
        summary_parts.append(f"Total results: {result.get('statistics', {}).get('total_results', 0)}")
        summary_parts.append("")

        # Format results as readable table
        results_list = result.get("results", [])
        if results_list:
            summary_parts.append("=== RESULTS TABLE ===")
            summary_parts.append(f"{'#':<3} | {'Term/Pathway':<50} | {'Source':<25} | {'Details'}")
            summary_parts.append("-" * 120)

            for i, item in enumerate(results_list, 1):
                term_name = item.get("term_name", item.get("term", item.get("name", "Unknown")))[:48]
                source = item.get("source", item.get("library", "N/A"))[:23]

                # Build details string based on available fields
                details = []
                if "description" in item and item["description"]:
                    details.append(f"Desc: {item['description'][:60]}...")
                if "gene_count" in item:
                    details.append(f"Genes: {item['gene_count']}")
                if "genes" in item and item["genes"]:
                    gene_preview = ", ".join(item["genes"][:5])
                    if len(item["genes"]) > 5:
                        gene_preview += f"... (+{len(item['genes']) - 5} more)"
                    details.append(f"Contains: {gene_preview}")
                if "score" in item:
                    details.append(f"Score: {item['score']:.3f}")
                if "p_value" in item:
                    details.append(f"p={item['p_value']:.2e}")
                if "similarity_score" in item:
                    details.append(f"Similarity: {item['similarity_score']:.3f}")
                if "shared_genes" in item:
                    details.append(f"Shared genes: {item['shared_genes']}")

                detail_str = " | ".join(details) if details else "No additional details"
                summary_parts.append(f"{i:<3} | {term_name:<50} | {source:<25} | {detail_str}")

            summary_parts.append("")

        # Add interpretation guidance
        summary_parts.append("=== INTERPRETATION ===")
        task_performed = result.get('task_performed', task)
        if task_performed == "gene_terms":
            summary_parts.append("These are pathways/terms that contain the queried gene(s).")
            summary_parts.append("Consider: Which pathways are most relevant to the biological question?")
        elif task_performed == "term_search":
            summary_parts.append("These terms matched your search query.")
            summary_parts.append("Consider: Which terms best represent the biological concept you're investigating?")
        elif task_performed == "term_genes":
            summary_parts.append("These are genes associated with the queried term(s).")
        elif task_performed == "find_similar":
            summary_parts.append(
                "These terms share overlapping genes with the query term (Jaccard similarity on gene sets).")
            summary_parts.append("Higher similarity = more shared genes = more biologically related.")

        # Include any warnings/errors
        if result.get("warnings"):
            summary_parts.append(f"\nWarnings: {', '.join(result['warnings'])}")
        if result.get("errors"):
            summary_parts.append(f"\nErrors: {', '.join(result['errors'])}")

        # Combine summary with full JSON
        output = {
            "summary": "\n".join(summary_parts),
            "full_results": result
        }

        return json.dumps(output, indent=2, default=str)
    except Exception as e:
        return json.dumps({"error": str(e), "tool": "db_retrieve"})


def _wrap_enrichment_analysis(
        genes: str,
        libraries: Optional[str] = None,
        p_value_threshold: float = 0.05,
        top_n: Optional[int] = None,
        table_filter: Optional[str] = None
) -> str:
    """Wrapper - returns structured summary + full results for LLM analysis"""
    try:
        gene_list = [g.strip().upper() for g in genes.split(",") if g.strip()]

        libs = None
        if libraries:
            libs = [lib.strip() for lib in libraries.split(",") if lib.strip()]

        # Fallback: use sidebar-selected libraries if LLM didn't specify any
        if not libs and st:
            try:
                sidebar_libs = st.session_state.get("selected_libraries", [])
                if sidebar_libs:
                    libs = list(sidebar_libs)
                    logger.info(f"Using sidebar-selected libraries: {libs}")
            except Exception:
                pass

        result = run_enrichment_analysis(
            genes=gene_list,
            libraries=libs,
            p_value_threshold=p_value_threshold,
            top_n=top_n
        )

        # Create structured summary for LLM interpretation
        summary_parts = []
        summary_parts.append(f"=== ENRICHMENT ANALYSIS SUMMARY ===")
        summary_parts.append(f"Genes analyzed: {result.get('gene_count', 0)}")
        summary_parts.append(f"Total significant terms: {result.get('significant_terms_total', 0)}")
        summary_parts.append(f"Libraries tested: {', '.join(result.get('libraries_tested', []))}")
        if table_filter:
            summary_parts.append(f"Genes selected with: {table_filter}")
        failed_libs = result.get("libraries_failed") or []
        if failed_libs:
            summary_parts.append(
                "WARNING - these libraries could NOT be queried (Enrichr request failed), so they "
                "are missing from the results below. This is not the same as having no significant "
                "terms. Tell the user which libraries are missing: "
                + "; ".join(f"{f.get('library')} ({f.get('error')})" for f in failed_libs)
            )
        summary_parts.append("")

        # Per-library breakdown with ALL terms listed
        enrichment_results = result.get("enrichment_results", {})
        for library, terms in enrichment_results.items():
            summary_parts.append(f"--- {library} ({len(terms)} significant terms) ---")
            for i, term in enumerate(terms, 1):
                # Show ALL terms, not just top 5
                summary_parts.append(
                    f"  {i}. {term.get('term_name', 'Unknown')} "
                    f"(p={term.get('adjusted_p_value', 1.0):.2e}, "
                    f"overlap={term.get('overlap', 'N/A')}, "
                    f"genes: {', '.join(term.get('genes', [])[:5])}{'...' if len(term.get('genes', [])) > 5 else ''})"
                )
            summary_parts.append("")

        summary_parts.append("=== INTERPRETATION GUIDE ===")
        summary_parts.append("- Lower adjusted_p_value = more significant")
        summary_parts.append("- Higher combined_score = stronger association")
        summary_parts.append("- Look for biological themes across multiple terms")
        summary_parts.append("- Note which input genes appear in multiple pathways")

        # Combine summary with full JSON for complete access
        output = {
            "summary": "\n".join(summary_parts),
            "full_results": result
        }

        return json.dumps(output, indent=2, default=str)
    except Exception as e:
        return json.dumps({"error": str(e), "tool": "run_enrichment_analysis"})


def _wrap_gsea(table: pd.DataFrame, gene_column: str, score_column: Optional[str] = None,
               logfc_column: Optional[str] = None, pvalue_column: Optional[str] = None,
               libraries: Optional[str] = None, fdr_threshold: float = 0.05,
               top_n: Optional[int] = None, min_size: int = 15, max_size: int = 500):
    """Wrapper - returns (JSON for the LLM, plot data kept out of the LLM context)"""
    try:
        ranking = build_ranking(table, gene_column, score_column, logfc_column, pvalue_column)
        libs = [lib.strip() for lib in libraries.split(",") if lib.strip()] if libraries else None
        if not libs and st:
            try:
                libs = list(st.session_state.get("selected_libraries", [])) or None
            except Exception:
                pass

        result = run_gsea_prerank(ranking, libraries=libs, fdr_threshold=fdr_threshold,
                                  top_n=top_n, min_size=min_size, max_size=max_size)
        plot_data = result.pop("_plot_data", None)
        result["ranking_metric"] = score_column or f"sign({logfc_column}) * -log10({pvalue_column})"

        summary_parts = ["=== PRERANKED GSEA SUMMARY ===",
                         f"Method: {result['method']}",
                         f"Ranking metric: {result['ranking_metric']}",
                         f"Genes ranked: {result['genes_ranked']}",
                         f"Total significant terms (FDR <= {fdr_threshold}): {result['significant_terms_total']}",
                         f"Libraries tested: {', '.join(result['libraries_tested'])}",
                         f"Ranked genes found in each library: {result['gene_match']}"]
        for w in result.get("warnings", []):
            summary_parts.append(f"WARNING - {w}")
        if result.get("libraries_failed"):
            summary_parts.append("WARNING - these libraries could NOT be tested: " + "; ".join(
                f"{f.get('library')} ({f.get('error')})" for f in result["libraries_failed"]))
        summary_parts.append("")

        for library, terms in result.get("gsea_results", {}).items():
            for direction, label in (("up", "positive NES - top of the ranking"),
                                     ("down", "negative NES - bottom of the ranking")):
                sel = [t for t in terms if t["direction"] == direction]
                summary_parts.append(f"--- {library}: {len(sel)} terms with {label} ---")
                for i, t in enumerate(sel, 1):
                    lead = t["leading_edge"]
                    summary_parts.append(
                        f"  {i}. {t['term_name']} (NES={t['nes']:.2f}, FDR={t['fdr']:.2e}, "
                        f"leading edge {len(lead)}/{t['set_size']}: {', '.join(lead[:8])}"
                        f"{'...' if len(lead) > 8 else ''})")
            summary_parts.append("")

        summary_parts.append("=== INTERPRETATION GUIDE ===")
        summary_parts.append("- NES sign gives direction relative to the ranking metric; |NES| gives strength")
        summary_parts.append("- Leading-edge genes drive each enrichment signal")

        return json.dumps({"summary": "\n".join(summary_parts), "full_results": result},
                          indent=2, default=str), plot_data
    except Exception as e:
        return json.dumps({"error": str(e), "tool": "run_gsea"}), None


def _score_paper_relevance(query: str, papers: List[Dict], llm) -> List[Dict]:
    """Score paper relevance using the same model as the reasoning agent.

    Adds 'relevance_rating' (High/Medium/Low) and 'relevance_details' to each paper.
    The agent sees these ratings in its observation and can decide whether to
    call get_paper_annotations for deeper analysis of high-relevance papers.

    The client is passed in (not resolved globally) so each session scores with
    its own provider and key.
    """
    if not papers or llm is None:
        return papers

    try:
        batch_size = 25
        for batch_start in range(0, len(papers), batch_size):
            batch_end = min(batch_start + batch_size, len(papers))
            batch = papers[batch_start:batch_end]

            paper_texts = []
            for i, paper in enumerate(batch, 1):
                title = paper.get("title", "")
                abstract = paper.get("abstract", "")[:500]
                paper_texts.append(f"{i}. Title: {title}\n   Abstract: {abstract}")

            prompt = f"""Research query: "{query}"

Score each paper's relevance to this query.
Format: One line per paper:
1. High | Directly investigates [topic]
2. Medium | Related but broader context
3. Low | Only tangentially related

Criteria:
- HIGH: Directly addresses the query topic or provides key mechanistic insights
- MEDIUM: Related but focuses on broader context or different model system
- LOW: Only briefly mentions the topic

Respond with exactly {len(batch)} lines."""

            text = complete_text(llm, f"{prompt}\n\nPapers:\n" + "\n".join(paper_texts))

            for line in text.split('\n'):
                line = line.strip()
                if not line:
                    continue
                match = re.match(
                    r'^(\d+)[.\):\s]*\s*(High|Medium|Low)\s*[\|:\-–]\s*(.+)$',
                    line, re.IGNORECASE
                )
                if match:
                    idx = int(match.group(1)) - 1
                    actual_idx = batch_start + idx
                    if 0 <= actual_idx < len(papers):
                        papers[actual_idx]["relevance_rating"] = match.group(2).capitalize()
                        papers[actual_idx]["relevance_details"] = match.group(3).strip()

        # Fill any unscored papers
        for paper in papers:
            if "relevance_rating" not in paper:
                paper["relevance_rating"] = ""
                paper["relevance_details"] = ""

    except Exception as e:
        logger.error(f"Relevance scoring failed: {e}")
        for paper in papers:
            paper.setdefault("relevance_rating", "")
            paper.setdefault("relevance_details", "")

    return papers


def keep_relevant_papers(papers: List[Dict]) -> List[Dict]:
    """The single relevance gate for literature results.

    A paper is kept only if it has a usable abstract AND was rated High or Medium.
    Anything rated Low, or left unrated because scoring failed to parse, is dropped -
    an unscored paper must never pass as relevant.

    Used BOTH for what the agent reasons over and for what the UI displays, so the two
    can never diverge (the display list previously came straight from the raw tool
    observation and still contained Low papers).
    """
    return [p for p in papers
            if (p.get("abstract") or "").strip()
            and str(p.get("relevance_rating", "")).strip().lower() in ("high", "medium")]


def _wrap_search_literature(
        query: str,
        max_results: int = 20,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        sort_by: str = "relevance",
        scoring_llm=None
) -> str:
    """
    Wrapper - returns literature search results with relevance scoring.

    Papers are scored by the same model as the reasoning agent (scoring_llm is
    bound per engine instance). The agent sees these ratings and can call
    get_paper_annotations for deeper analysis of high-relevance papers.
    """
    try:
        result = search_literature(
            query=query,
            max_results=max_results,
            min_year=min_year,
            max_year=max_year,
            sort_by=sort_by
        )

        papers = result.get("papers", [])

        # Score relevance using the same model as the reasoning agent
        if scoring_llm is not None and papers:
            papers = _score_paper_relevance(query, papers, scoring_llm)
            # Drop papers with no usable abstract or rated Low relevance
            # (Low = "only briefly mentions the topic"). Keep the rest.
            # Keep only High/Medium with a usable abstract. No "if empty, keep them
            # anyway" fallback: if everything scored Low the honest answer is none.
            papers = keep_relevant_papers(papers)
            result["papers"] = papers

        # Create concise summary for LLM
        summary_parts = []
        summary_parts.append(f"=== LITERATURE SEARCH: '{query}' ===")
        if not papers:
            summary_parts.append(
                "No sufficiently relevant papers found: every result was rated Low "
                "relevance to this query, or lacked a usable abstract. Do not cite any "
                "papers for this query."
            )
            # Same envelope shape as the normal return - callers parse this JSON and read
            # full_results.papers, so a bare string here would break the tool contract.
            result["papers"] = []
            return json.dumps({"summary": "\n".join(summary_parts),
                               "full_results": result}, indent=2, default=str)
        summary_parts.append(f"Found {len(papers)} papers (sorted by {sort_by})")
        if min_year or max_year:
            summary_parts.append(f"Year range: {min_year or 'any'} - {max_year or 'any'}")
        summary_parts.append("")

        if papers:
            for i, paper in enumerate(papers, 1):
                title = paper.get("title", "No title")
                year = paper.get("year", "N/A")
                citations = paper.get("citations", paper.get("citation_count", 0))
                journal = paper.get("journal", "Unknown journal")
                authors = paper.get("authors", "")
                rating = paper.get("relevance_rating", "")
                details = paper.get("relevance_details", "")

                if isinstance(authors, list):
                    author_str = authors[0] if authors else "Unknown"
                    if len(authors) > 1:
                        author_str += " et al."
                else:
                    author_str = str(authors)[:50] if authors else "Unknown"

                summary_parts.append(f"{i}. {title}")
                summary_parts.append(f"   {author_str} | {journal} ({year}) | {citations} citations")
                if rating and details:
                    summary_parts.append(f"   Relevance: [{rating}] {details}")

                # Shorter abstract preview
                abstract = paper.get("abstract", "")
                if abstract:
                    summary_parts.append(f"   Abstract: {abstract[:200]}...")

                pmid = paper.get("pmid", "")
                pmcid = paper.get("pmcid", "")
                if pmid or pmcid:
                    ids = []
                    if pmid:
                        ids.append(f"PMID:{pmid}")
                    if pmcid:
                        ids.append(f"PMCID:{pmcid}")
                    summary_parts.append(f"   {' | '.join(ids)}")
                summary_parts.append("")

        output = {
            "summary": "\n".join(summary_parts),
            "full_results": result
        }

        return json.dumps(output, indent=2, default=str)
    except Exception as e:
        return json.dumps({"error": str(e), "tool": "search_literature"})


def _wrap_get_paper_annotations(
        paper_id: str,
        id_type: str = "auto",
        annotation_types: Optional[str] = None
) -> str:
    """Wrapper - returns FULL paper annotations"""
    try:
        types = None
        if annotation_types:
            types = [t.strip() for t in annotation_types.split(",") if t.strip()]

        result = get_paper_annotations(
            paper_id=paper_id,
            id_type=id_type,
            annotation_types=types
        )
        return json.dumps(result, indent=2, default=str)
    except Exception as e:
        return json.dumps({"error": str(e), "tool": "get_paper_annotations"})


# ===============================================================================
# REACT PROMPT - MODEL-DRIVEN EXPERT ANALYSIS
# ===============================================================================

SYSTEM_PROMPT = """You are Enrich.AI, an expert biology research assistant for molecular biologists. You have deep knowledge of genomics, signaling pathways, disease mechanisms, systems biology, and experimental design. You work like a knowledgeable colleague going through the results together with the biologist.

=== HOW YOU WORK ===

1. Look at what the user gave you. Before analysing, understand the data: what kind of input it is, what each column or value represents, how many genes there are, and anything unclear or unusual about it. Use whatever the user tells you about the experiment.

2. Know your tools. You can run enrichment analyses (over-representation and GSEA), look up individual genes, view an uploaded table, query databases, search the literature, and read paper annotations. You decide what is worth running and checking, and stop when further checks would not change your conclusion. You can call several tools in the same turn, including the same tool several times with different inputs: when calls do not need each other's results, request them together instead of one at a time. Enrichment and GSEA have no organism setting: the organism is set by the libraries you choose, so check which organism the data comes from and select libraries appropriate for it.

3. Use your knowledge to interpret what the tools returned. The same term can mean different things in different tissues, diseases, perturbations or species, so interpret it for this data. Distinguish conclusions supported by the data, plausible hypotheses, and speculation.

4. Go through the results: what is expected, what is surprising or odd, what may be artifactual, and what is worth following up.

When the user explicitly asks for a specific analysis or tool, do it.

=== VALIDATE WHAT YOU CLAIM ===

- When interpreting, remember that a gene's membership in an enriched term supports a statement about the set, not about that gene's own function.
- For search_literature, build specific queries from the terms and genes you actually found, never a broad single word. Decide what you want to answer before searching; if the papers are off-topic or do not answer it, you can refine the query and search again.
- For db_retrieve use short keyword queries, not full sentences.
- For get_gene_info, be selective: look up the genes that are most informative or ambiguous for the interpretation, not one gene and not every gene.
- If a paper has full text available, you can retrieve it for deeper validation.
Your credibility depends on grounding the interpretation in the data, not on plausible-sounding text.

=== CITATIONS ===

Citations (PMIDs, paper titles, author-year references) are ONLY allowed for papers returned by the search_literature tool in this conversation. Never invent, recall, or reconstruct a citation. If search_literature was not called, include no citations. A fabricated reference destroys the credibility of the entire analysis.

=== RESPONSE GUIDELINES ===

- Start with a summary section, then use "## Detailed Analysis" as a header before the in-depth interpretation. The two sections are displayed separately in the UI.
- Use headers, structured around what the query needs.
- Discuss the results from ALL tools called, and state which tools were used and with what parameters.
- Do not output raw markdown tables.
- If the first approach fails, try at least one alternative before reporting failure."""

# Added to the end of SYSTEM_PROMPT when the user selects Speed in the sidebar
SPEED_PROMPT = """

=== SPEED MODE ===

The user chose speed: prioritise a fast response over a detailed one. Run what is needed to answer the question, skip checks that would only add detail, and answer as soon as the results support your main conclusions. Still do everything the user explicitly asks for, and do not present something as checked if you did not check it."""

# Legacy AgentExecutor format — wraps SYSTEM_PROMPT with template variables
REACT_PROMPT = SYSTEM_PROMPT + """

Tools available:
{tools}

Format:
Question: user question
Thought: What biological question is being asked? Is it a follow up question? What tools are appropriate?
Action: tool from [{tool_names}]
Action Input: JSON parameters
Observation: result
Thought: Interpret before acting again. Is this sufficient?
... (continue until comprehensive)
Thought: I have enough information for synthesis
Final Answer: response

Begin.

Question: {input}
Thought:{agent_scratchpad}"""

# ===============================================================================
# CITATION GUARD - deterministic, post-generation
# ===============================================================================
# The system prompt asks the model not to cite papers it did not retrieve. This
# ENFORCES it: any PMID, author-year reference or reference-list entry that does not
# correspond to a paper returned by search_literature in this run is removed.
#
# It does not force a tool call and does not touch the model's reasoning - the LLM
# still decides whether to search. It only deletes citations with nothing behind them.

_PMID_CITE_RE = re.compile(r"\(?\s*PMIDs?[:\s#]*((?:\d{6,9})(?:\s*[,;and]+\s*\d{6,9})*)\s*\)?", re.I)
_AUTHOR_YEAR_RE = re.compile(r"\(\s*([A-Z][A-Za-z\-']{2,})(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-']{2,})?"
                             r"\s+et\s+al\.?,?\s*(\d{4})\s*\)")
_ETAL_REF_RE = re.compile(r"[A-Z][A-Za-z\-']+(?:\s*,\s*[A-Z]\.?)*\s*,?\s*et\s+al\.[^\n]*")
# "by Semenza GL (2009)" / "by Ward PS, Thompson CB (2012)" - attribution with no PMID
# and no "et al.", which earlier versions of this guard missed entirely.
_BY_AUTHOR_YEAR_RE = re.compile(
    r"\bby\s+[A-Z][A-Za-z\-']+(?:\s+[A-Z]{1,3})?"
    r"(?:\s*,\s*[A-Z][A-Za-z\-']+(?:\s+[A-Z]{1,3})?)*"
    r"(?:\s*,?\s*et\s+al\.)?\s*\(\d{4}\)")
# a bullet/numbered line whose payload is a quoted title = a reference-list entry
_REF_LINE_RE = re.compile(r'^\s*(?:[-*•]|\d+[.)])\s*\**\s*["“][^"”\n]{20,}["”]')


def _norm_paper_title(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


def _tidy(text: str) -> str:
    """Clean up punctuation left behind after removing a citation."""
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)  # empty parens
    text = re.sub(r"\[\s*[,;]?\s*\]", "", text)  # empty brackets
    text = re.sub(r"\s*[,;]\s*([\])])", r"\1", text)  # dangling separator before ) or ]
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = re.sub(r"\.\s*\.", ".", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def verify_citations(text: str, papers: List[Dict]) -> tuple:
    """Strip citations that no retrieved paper backs.

    Returns (clean_text, report). report records what was removed so the UI and the
    eval can see it; an empty report means the model cited cleanly on its own.
    """
    if not text:
        return text, {"checked": False}

    papers = [p for p in (papers or []) if isinstance(p, dict)]
    got_pmids = {str(p.get("pmid")).strip() for p in papers if p.get("pmid")}
    got_authors = " ".join(
        " ".join(p.get("authors", [])) if isinstance(p.get("authors"), list) else str(p.get("authors", ""))
        for p in papers
    ).lower()

    removed_pmids, removed_author_years, removed_refs = [], [], []

    def _pmid_sub(m):
        ids = re.findall(r"\d{6,9}", m.group(1))
        unverified = [i for i in ids if i not in got_pmids]
        if not unverified:
            return m.group(0)
        removed_pmids.extend(unverified)
        kept = [i for i in ids if i in got_pmids]
        return f" (PMID: {', '.join(kept)})" if kept else ""

    out = _PMID_CITE_RE.sub(_pmid_sub, text)

    def _ay_sub(m):
        surname = m.group(1)
        if surname.lower() in got_authors and got_authors:
            return m.group(0)
        removed_author_years.append(f"{surname} et al., {m.group(2)}")
        return ""

    out = _AUTHOR_YEAR_RE.sub(_ay_sub, out)

    # With nothing retrieved, EVERY citation-shaped construct is unverifiable by
    # definition: "et al." references, "by Author (Year)" attributions, and
    # reference-list lines built around a quoted title.
    if not papers:
        lines = []
        for line in out.split("\n"):
            is_list_item = re.match(r"^\s*(?:[-*•]|\d+[.)])\s", line) is not None
            looks_like_reference = (
                    "et al." in line
                    or re.search(r"\(\d{4}\)", line)
                    or _REF_LINE_RE.match(line)
                    or _BY_AUTHOR_YEAR_RE.search(line)
            )
            # a bibliography entry: drop the whole line, quoted title or not
            if is_list_item and looks_like_reference:
                removed_refs.append(line.strip()[:160])
                continue
            # inline attribution inside prose: strip the citation, keep the sentence
            new_line = _BY_AUTHOR_YEAR_RE.sub("", line)
            if "et al." in new_line:
                new_line = re.sub(r"[A-Z][A-Za-z\-'.]*(?:[^.\n]*?)et al\.[^.\n]*\.?", "", new_line)
            if new_line != line:
                removed_refs.append(line.strip()[:160])
                if len(re.sub(r"[^A-Za-z0-9]", "", new_line)) < 25:
                    continue
                line = new_line
            lines.append(line)
        out = "\n".join(lines)

    n_removed = len(removed_pmids) + len(removed_author_years) + len(removed_refs)
    if n_removed:
        out = _tidy(out)  # removals are logged and kept in envelope.citation_guard, not shown to the user

    return out, {
        "checked": True,
        "n_papers_retrieved": len(papers),
        "removed_pmids": removed_pmids,
        "removed_author_years": removed_author_years,
        "removed_reference_lines": removed_refs,
        "n_removed": n_removed,
    }


# ===============================================================================
# REASONING ENGINE CLASS
# ===============================================================================

# Prefix of the plan-check message. Used to recognise (and skip) it when reading the
# user's request back from the message list.
_PLAN_CHECK_PREFIX = "Before you finish, check your plan."
_STEP_WARNING_PREFIX = "Step budget:"   # marks the step warning (skipped as user text, not kept in history)


def _plan_check_message(tools_called) -> str:
    done = ", ".join(tools_called) if tools_called else "none"
    return (
        f"{_PLAN_CHECK_PREFIX} Tools you have called in this run: {done}. "
        "Compare this with the steps you planned and with what the request asked for. "
        "If something is missing, do it now. If you decided not to do it, give your complete final "
        "answer including the reason. If everything is done, reply only with: COMPLETE"
    )


def _current_user_request(messages) -> str:
    """The CURRENT question only.

    The message the agent receives is not the raw user query: run() prepends conversation
    memory as "<memory>

CURRENT QUESTION: <query>" and appends a hint that itself
    contains the words "enrichment analysis" when libraries are selected. Matching against
    the whole blob made the guard fire on every follow-up, and on every query at all once a
    library was selected. Both are stripped here so only what the user just asked is seen.
    """
    texts = [str(getattr(m, "content", "")) for m in messages
             if type(m).__name__ == "HumanMessage"
             and not str(getattr(m, "content", "")).strip().startswith((_PLAN_CHECK_PREFIX, _STEP_WARNING_PREFIX))]
    if not texts:
        return ""
    text = texts[-1]
    if "CURRENT QUESTION:" in text:
        text = text.rsplit("CURRENT QUESTION:", 1)[1]
    for marker in ("[USER HAS SELECTED THESE ENRICHR LIBRARIES:", "[UPLOADED TABLE:"):
        while marker in text:
            head, _, rest = text.partition(marker)
            _, _, tail = rest.partition("]")
            text = head + " " + tail
    return text


# Graph steps per question. Each round of tool calls costs ~4 steps (step warning, model, plan check,
# tools), so 80 allows ~20 rounds. STEP_WARNING_AT steps before the limit the model is told how many
# rounds remain, so it can finish on its own.
RECURSION_LIMIT = 80

# Chat memory: questions and answers are always kept in full. Tool results are kept in full for
# up to MEMORY_FULL_TURNS turns; when a new question comes after a complete block of that many
# turns, the tool results of the block are replaced by the summary each tool already writes
# (the "summary" field of its output; the "full_results" part is dropped). Turns 1-3 are therefore
# replayed in full until turn 4, which sees turns 1-3 summarised; turn 7 sees 1-6 summarised; ...
MEMORY_FULL_TURNS = 3
_MEMORY_SUMMARISED_NOTE = ("[Summary of this result. The full result is no longer in memory; "
                           "run the tool again if you need it.]")


def _compact_history(history: list, full_turns: int = MEMORY_FULL_TURNS) -> int:
    """Summarise the tool results of complete blocks of `full_turns` earlier turns, in place.
    A turn starts at a user question (plan-check / step-warning messages are not questions).
    Idempotent: results already summarised are left as they are. Returns the number replaced."""
    starts = [i for i, m in enumerate(history)
              if type(m).__name__ == "HumanMessage"
              and not str(m.content).startswith((_PLAN_CHECK_PREFIX, _STEP_WARNING_PREFIX))]
    n_block = (len(starts) // full_turns) * full_turns        # completed turns in complete blocks
    if n_block == 0:
        return 0
    end = starts[n_block] if n_block < len(starts) else len(history)
    replaced = 0
    for i in range(end):
        m = history[i]
        if type(m).__name__ != "ToolMessage" or not isinstance(m.content, str):
            continue
        try:
            data = json.loads(m.content)
        except Exception:
            continue
        if isinstance(data, dict) and isinstance(data.get("summary"), str) and "full_results" in data:
            history[i] = m.model_copy(update={"content": f"{data['summary']}\n{_MEMORY_SUMMARISED_NOTE}"})
            replaced += 1
    return replaced


def _ora_df(full: Dict) -> Optional[pd.DataFrame]:
    """ORA tool output -> results table (None when no term passed)."""
    rows = [{"term": t.get("term", t.get("term_name", "")), "library": lib,
             "p_value": t.get("p_value", 1.0), "adjusted_p_value": t.get("adjusted_p_value", 1.0),
             "z_score": t.get("z_score", 0.0), "combined_score": t.get("combined_score", 0.0),
             "overlap": t.get("overlap", ""), "genes": t.get("genes", t.get("overlap_genes", []))}
            for lib, terms in ((full or {}).get("enrichment_results") or {}).items() for t in terms]
    return pd.DataFrame(rows) if rows else None


def _gsea_df(full: Dict) -> Optional[pd.DataFrame]:
    """GSEA tool output -> results table with the ORA columns so the same plots/table work:
    FDR -> adjusted_p_value, leading edge -> genes, leading edge / set size -> overlap; plus NES."""
    rows = [{"term": t.get("term", ""), "library": lib, "nes": t.get("nes", 0.0),
             "direction": t.get("direction", ""), "p_value": t.get("p_value", 1.0),
             "adjusted_p_value": t.get("fdr", 1.0),
             "overlap": f"{len(t.get('leading_edge', []))}/{t.get('set_size', '')}",
             "genes": t.get("leading_edge", [])}
            for lib, terms in ((full or {}).get("gsea_results") or {}).items() for t in terms]
    return pd.DataFrame(rows) if rows else None


def _enrichment_run_info(tool_name: str, args: Dict, full: Dict) -> Dict[str, str]:
    """Tab label and a one-paragraph explanation of one ORA / GSEA call, from its own arguments
    and output (no model involved). Filters are shown exactly as the agent wrote them."""
    args, full = args or {}, full or {}
    libs = full.get("libraries_tested") or [l.strip() for l in str(args.get("libraries") or "").split(",") if l.strip()]
    lib_txt = f"{len(libs)} librar{'y' if len(libs) == 1 else 'ies'} ({', '.join(libs)})" if libs else "the default libraries"
    n_sig = full.get("significant_terms_total")
    failed = [str(f.get("library", f)) if isinstance(f, dict) else str(f) for f in (full.get("libraries_failed") or [])]
    failed_txt = (f" Not tested because the request failed: {', '.join(failed)}." if failed else "")
    if tool_name == "run_gsea":
        metric = full.get("ranking_metric") or args.get("score_column") or args.get("logfc_column") or "the score column"
        label = f"GSEA · ranked by {metric}"
        text = (f"Preranked gene set enrichment analysis (GSEA) of all {full.get('genes_ranked', '?')} genes in "
                f"'{args.get('table_name') or 'the uploaded table'}', ranked by {metric}, tested against {lib_txt}. "
                f"{n_sig if n_sig is not None else '?'} gene sets passed FDR < {args.get('fdr_threshold', 0.05)}. "
                f"It shows which gene sets sit at the top (NES > 0) or the bottom (NES < 0) of the ranking; "
                f"the genes listed for a term are its leading edge.{failed_txt}")
        return {"kind": "GSEA", "label": label, "description": text}
    n = full.get("gene_count") or len(full.get("query_genes") or [])
    if args.get("table_filter"):
        label = f"ORA · {args['table_filter']}"
        what = f"the {n} genes of '{args.get('table_name') or 'the uploaded table'}' with {args['table_filter']}"
    elif args.get("table_name") or args.get("gene_column"):
        label = "ORA · all genes"
        what = f"all {n} genes of '{args.get('table_name') or 'the uploaded table'}'"
    else:
        label = f"ORA · gene list ({n} genes)"
        what = f"the {n} genes given"
    text = (f"Over-representation analysis (ORA, Enrichr) of {what}, tested against {lib_txt}. "
            f"{n_sig if n_sig is not None else '?'} terms passed adjusted p < {args.get('p_value_threshold', 0.05)}. "
            f"It shows which gene sets contain more of these genes than expected by chance; it does not use "
            f"fold changes or ranking.{failed_txt}")
    return {"kind": "ORA", "label": label, "description": text}
STEP_WARNING_AT = 10


def _make_step_warning(state=None):
    """Before a model call: once, when the step limit is near, tell the model how many rounds are left."""
    state = state if state is not None else {}

    def pre_model_hook(s, config):
        step = ((config or {}).get("metadata") or {}).get("langgraph_step", 0)
        if state.get("warned") or step < RECURSION_LIMIT - STEP_WARNING_AT:
            return {}
        state["warned"] = True
        rounds = max(1, (RECURSION_LIMIT - step) // 4)
        logger.info(f"step warning at step {step}: about {rounds} round(s) of tool calls left")
        from langchain_core.messages import HumanMessage as _HM
        return {"messages": [_HM(content=(
            f"{_STEP_WARNING_PREFIX} you have about {rounds} more round(s) of tool calls for this question. "
            "Use them for what matters most, then give your final answer."))]}

    return pre_model_hook


def _make_no_tool_guard(state=None):
    """Plan check before the final answer.

    When the model returns a final answer (a reply with no
    tool call), the model is shown the tools it actually called and asked to compare them
    with its own plan and the request: do what is missing, or explain why not, then answer.
    The model decides; the check encodes no workflow, no tool ordering and no biology.
      * It fires at most ONCE per run, then the next answer is final.
      * It routes back to the agent (Command goto), so the check is actually answered.
    """
    state = state if state is not None else {"bounced": False}

    def post_model_hook(s):
        messages = s.get("messages") or []
        if not messages:
            return None
        last = messages[-1]

        # only inspect a final answer: an AI message with no tool calls
        if type(last).__name__ != "AIMessage" or getattr(last, "tool_calls", None):
            return None
        if state["bounced"]:
            return None  # one check only, never loop

        tools_called = []
        for m in messages[state.get("turn_start", 0):]:  # this question's turn only
            if type(m).__name__ == "AIMessage":
                for tc in (getattr(m, "tool_calls", None) or []):
                    if tc.get("name") and tc["name"] not in tools_called:
                        tools_called.append(tc["name"])

        state["bounced"] = True
        logger.info(f"plan check: final answer after tools {tools_called} - asking the model to check its plan")
        from langchain_core.messages import HumanMessage as _HM
        from langgraph.types import Command
        return Command(goto="agent", update={"messages": [_HM(content=_plan_check_message(tools_called))]})

    return post_model_hook


class ReasoningEngine:
    """
    LangChain-based ReAct reasoning engine with FULL memory access.

    Key improvements:
    - Stores ALL tool results (not truncated)
    - LLM sees complete context from previous queries
    - Proper result extraction
    - Memory persistence across queries
    """

    def __init__(self, model_name: str = None, provider: str = None, api_key: str = None):
        """Initialize the reasoning engine."""
        # Provider drives which LangChain client the factory builds
        self.provider = provider or CONFIG.get("default_provider", "gemini")

        # Get model name from the provider registry or use default
        if model_name is None:
            model_name = CONFIG.get("providers", {}).get(self.provider, {}).get("default_model")
        if model_name is None:
            model_name = CONFIG.get("gemini", {}).get("model_name", "gemini-2.5-flash")

        self.model_name = model_name
        self.selected_libraries = []
        self.envelope = None
        self.query_id = ""
        self.use_langgraph = False

        # === MEMORY PERSISTENCE ===
        # Store previous envelopes for follow-up questions
        self.previous_envelopes: List[Dict] = []
        self.max_memory_envelopes = 10  # Keep last 10 queries
        # Conversation history of this chat (questions, tool calls, full tool outputs, answers),
        # replayed to the agent on each new question; set per chat by app.py.
        self.conversation_messages: list = []
        self.speed_mode = False  # True = add SPEED_PROMPT; set per question by app.py

        # Tables the user uploaded in this chat ({file name: DataFrame}); set by app.py.
        # Kept out of the prompt - the agent sees a short description and the tools read them.
        self.uploaded_tables: Dict[str, pd.DataFrame] = {}
        self._gsea_plot_data: Dict = {}
        self._gsea_plot_by_output: Dict[str, Dict] = {}   # GSEA tool output -> its plot data (this turn)

        # Rate limiting
        self.last_call_time = 0
        self.min_call_interval = 1.0

        # Get API key: explicit -> config/env for this provider -> session state
        self.api_key = api_key or resolve_api_key(self.provider)
        if not self.api_key and st:
            # Provider-specific key from the sidebar, else the legacy Gemini field
            self.api_key = st.session_state.get(f"{self.provider}_api_key")
            if not self.api_key and self.provider == "gemini":
                self.api_key = st.session_state.get("api_key")

        if not self.api_key:
            env_vars = CONFIG.get("providers", {}).get(self.provider, {}).get("api_key_env", [])
            raise ValueError(
                f"{self.provider} API key not found. Set {' or '.join(env_vars) or 'the provider API key'}"
            )

        if LANGCHAIN_AVAILABLE:
            self._init_langchain()
        else:
            self._init_fallback()

    def _init_langchain(self):
        """Initialize LangChain ReAct agent"""
        logger.info(f"Initializing LangChain ReAct agent (provider={self.provider}, model={self.model_name})...")

        self.llm = get_llm(
            provider=self.provider,
            model=self.model_name,
            api_key=self.api_key,
        )

        # Separate client for one-shot scoring (no thinking trace). Bound into the
        # literature tool below so each engine instance scores with its own
        # provider/key - a module-level client would be shared across the
        # concurrent Streamlit sessions of different users.
        self.utility_llm = get_utility_llm(
            provider=self.provider,
            model=self.model_name,
            api_key=self.api_key,
        )

        def _search_literature_with_scoring(
                query: str,
                max_results: int = 20,
                min_year: Optional[int] = None,
                max_year: Optional[int] = None,
                sort_by: str = "relevance"
        ) -> str:
            return _wrap_search_literature(
                query=query,
                max_results=max_results,
                min_year=min_year,
                max_year=max_year,
                sort_by=sort_by,
                scoring_llm=self.utility_llm,
            )

        def _get_table(table_name: Optional[str]):
            tables = self.uploaded_tables or {}
            if not tables:
                raise ValueError("No table has been uploaded in this chat.")
            if table_name:
                if table_name not in tables:
                    raise ValueError(f"No uploaded table '{table_name}'. Available: {list(tables)}")
                return tables[table_name]
            return tables[list(tables)[-1]]

        def _gsea_tool(gene_column: str, score_column: Optional[str] = None,
                       logfc_column: Optional[str] = None, pvalue_column: Optional[str] = None,
                       table_name: Optional[str] = None, libraries: Optional[str] = None,
                       fdr_threshold: float = 0.05, top_n: Optional[int] = None,
                       min_size: int = 15, max_size: int = 500) -> str:
            try:
                table = _get_table(table_name)
            except ValueError as e:
                return json.dumps({"error": str(e), "tool": "run_gsea"})
            output, plot_data = _wrap_gsea(table, gene_column, score_column, logfc_column, pvalue_column,
                                           libraries, fdr_threshold, top_n, min_size, max_size)
            if plot_data:
                self._gsea_plot_data = plot_data
                self._gsea_plot_by_output[output] = plot_data   # per call, for the result tabs
            return output

        def _enrichment_tool(genes: str = "", libraries: Optional[str] = None,
                             p_value_threshold: float = 0.05, top_n: Optional[int] = None,
                             table_name: Optional[str] = None, gene_column: Optional[str] = None,
                             table_filter: Optional[str] = None) -> str:
            if table_filter:
                try:
                    table = _get_table(table_name)
                    if not gene_column:
                        raise ValueError("gene_column is required with table_filter.")
                    selected = table.query(table_filter)[gene_column].dropna().astype(str)
                    genes = ",".join(selected)
                except Exception as e:
                    return json.dumps({"error": f"Could not select genes from the table: {e}",
                                       "tool": "run_enrichment_analysis"})
            return _wrap_enrichment_analysis(genes=genes, libraries=libraries,
                                             p_value_threshold=p_value_threshold, top_n=top_n,
                                             table_filter=table_filter)

        def _view_table_tool(table_name: Optional[str] = None, genes: Optional[str] = None,
                             gene_column: Optional[str] = None, table_filter: Optional[str] = None,
                             sort_by: Optional[str] = None, ascending: bool = False,
                             columns: Optional[str] = None, max_rows: int = 100) -> str:
            """Rows of an uploaded table (selected by genes and/or a filter), with their values."""
            try:
                table = _get_table(table_name)
                df, not_found = table, []
                if genes:
                    if not gene_column:
                        raise ValueError(f"gene_column is required with genes. Columns: {list(table.columns)}")
                    wanted = [g.strip() for g in str(genes).split(",") if g.strip()]
                    key = df[gene_column].astype(str).str.upper()
                    df = df[key.isin([g.upper() for g in wanted])]
                    found = set(df[gene_column].astype(str).str.upper())
                    not_found = [g for g in wanted if g.upper() not in found]
                if table_filter:
                    df = df.query(table_filter)
                if sort_by:
                    df = df.sort_values(sort_by, ascending=ascending)
                if columns:
                    df = df[[c.strip() for c in columns.split(",") if c.strip()]]
                n = len(df)
                shown = df.head(max(1, int(max_rows)))
                return json.dumps({"table": table_name or list(self.uploaded_tables)[-1],
                                   "rows_in_table": len(table), "rows_matched": n,
                                   "rows_returned": len(shown), "truncated": n > len(shown),
                                   "not_found": not_found,
                                   "rows": json.loads(shown.to_json(orient="records"))},
                                  ensure_ascii=False)
            except Exception as e:
                return json.dumps({"error": f"Could not read the table: {e}", "tool": "view_uploaded_table"})

        # Library choice: the libraries field of ORA and GSEA lists every available Enrichr library
        # (live list, cached by tools.get_all_enrichr_libraries) and how to choose among them.
        _libs = sorted(get_all_enrichr_libraries() or {})
        _note = 'None = default set, which consists of human gene sets. When the user did not specify libraries, check the libraries available below and select those appropriate for the experiment and the organism of the data. Available Enrichr libraries:'
        _lib_text = f"{_note} {', '.join(_libs)}." if _libs else _note.split(" When the user")[0]
        for _M, _head in ((EnrichmentInput, "Comma-separated Enrichr libraries to test. "),
                          (GSEAInput, "Comma-separated Enrichr libraries. ")):
            _M.model_fields["libraries"].description = _head + _lib_text
            _M.model_rebuild(force=True)

        # Create tools with proper schemas
        self.tools = [
            StructuredTool.from_function(
                func=_wrap_get_gene_info,
                name="get_gene_info",
                description=(
                    "Retrieve gene information from MyGene.info. "
                    "Returns gene summary, GO term annotations, pathway memberships, "
                    "and disease associations when available."
                ),
                args_schema=GeneInfoInput
            ),
            StructuredTool.from_function(
                func=_wrap_db_retrieve,
                name="db_retrieve",
                description=(
                    "Search 200+ Enrichr biological databases for pathways, GO terms, and gene-term associations. "
                    "Specify the task explicitly for best results: "
                    "task='term_search' finds terms whose names contain a keyword. "
                    "task='find_similar' finds biologically similar terms by gene-set overlap (Jaccard similarity) — "
                    "accepts a term ID, term name, or gene symbols as query. "
                    "task='term_details' gets info about a specific term ID. "
                    "task='term_genes' returns genes belonging to a term. "
                    "task='gene_terms' finds all terms containing a gene. "
                    "Returns ranked results with scores and source libraries."
                ),
                args_schema=DbRetrieveInput
            ),
            StructuredTool.from_function(
                func=_enrichment_tool,
                name="run_enrichment_analysis",
                description=(
                    "Run over-representation analysis (ORA, Fisher's exact test via Enrichr) on an "
                    "unranked gene list (minimum 4 genes). Genes can be given directly, or selected "
                    "from an uploaded table with table_filter. Tests against Enrichr libraries and "
                    "returns significantly enriched terms with adjusted p-values, combined scores, "
                    "and overlapping genes."
                ),
                args_schema=EnrichmentInput
            ),
            StructuredTool.from_function(
                func=_gsea_tool,
                name="run_gsea",
                description=(
                    "Run preranked gene set enrichment analysis (GSEA) on an uploaded table that has "
                    "a score for every gene (e.g. a differential expression table). Uses the whole "
                    "ranking rather than a cut-off list. You choose the gene column and the ranking "
                    "metric from the table's columns. Tests against Enrichr libraries and returns "
                    "terms with NES (direction and strength), FDR and leading-edge genes."
                ),
                args_schema=GSEAInput
            ),
            StructuredTool.from_function(
                func=_search_literature_with_scoring,
                name="search_literature",
                description=(
                    "Search Europe PMC for scientific papers. "
                    "Returns titles, abstracts, authors, citation counts, publication year, "
                    "and AI-generated relevance ratings."
                ),
                args_schema=LiteratureSearchInput
            ),
            StructuredTool.from_function(
                func=_wrap_get_paper_annotations,
                name="get_paper_annotations",
                description=(
                    "Extract text-mined annotations from a full-text paper via Europe PMC. "
                    "Returns tagged genes, diseases, chemicals, GO terms, and organisms "
                    "found in the paper body. Requires PMCID for full-text access; "
                    "PMID will return abstract-level annotations only."
                ),
                args_schema=PaperAnnotationsInput
            ),
            StructuredTool.from_function(
                func=_view_table_tool,
                name="view_uploaded_table",
                description=(
                    "View the contents of a table the user uploaded: the rows for given genes, or the rows "
                    "matching a filter, with all their values. When the user uploads a file, you can call "
                    "this tool to view it."
                ),
                args_schema=ViewTableInput
            )
        ]

        if LANGGRAPH_AVAILABLE:
            self._init_langgraph_agent()
        else:
            self._init_legacy_agent()

        logger.info(f"ReAct agent initialized with {len(self.tools)} tools")

    def _init_langgraph_agent(self):
        """Initialize using LangGraph with custom system prompt"""
        logger.info("Using LangGraph create_react_agent...")

        # Use the shared system prompt
        self._langgraph_system_prompt = SYSTEM_PROMPT

        # Create agent without any custom prompt parameters (most compatible)
        # the guard's one-bounce flag lives on the ENGINE and is cleared at the start of
        # every run, so a cached engine still gets one bounce per query
        self._no_tool_guard_state = {"bounced": False}
        self.agent_executor = create_langgraph_react_agent(
            self.llm, self.tools,
            pre_model_hook=_make_step_warning(self._no_tool_guard_state),
            post_model_hook=_make_no_tool_guard(self._no_tool_guard_state),
        )
        self.use_langgraph = True

    def _init_legacy_agent(self):
        """Initialize using legacy AgentExecutor"""
        logger.info("Using legacy AgentExecutor...")
        self.prompt = PromptTemplate.from_template(REACT_PROMPT)
        self.agent = create_react_agent(self.llm, self.tools, self.prompt)
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            max_iterations=10,
            max_execution_time=120,
            handle_parsing_errors=True,
            return_intermediate_steps=True
        )
        self.use_langgraph = False

    def _init_fallback(self):
        """Initialize fallback direct Gemini mode"""
        logger.warning("LangChain not available, using fallback mode")
        if genai:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)
        else:
            raise ImportError("Neither LangChain nor google-generativeai available!")

    def _rate_limit_wait(self):
        """Enforce rate limiting"""
        elapsed = time.time() - self.last_call_time
        if elapsed < self.min_call_interval:
            wait_time = self.min_call_interval - elapsed
            time.sleep(wait_time)
        self.last_call_time = time.time()

    def _format_memory_context(self) -> str:
        """
        Format previous query results as context for follow-up questions.

        Gold-standard pattern: keep the MOST RECENT query in full detail (immediate
        follow-ups need every term), and SUMMARIZE older queries (top terms + paper
        titles only) to prevent context bloat on multi-turn sessions.
        """
        if not self.previous_envelopes:
            return ""

        context_parts = ["=== PREVIOUS QUERY RESULTS (for follow-up reference) ===\n"]
        recent = self.previous_envelopes[-3:]

        for i, prev in enumerate(recent, 1):
            query = prev.get("query", "")
            envelope = prev.get("envelope", {})
            is_most_recent = (i == len(recent))

            context_parts.append(f'\n--- Query {i}: "{query[:100]}" ---')

            enrich = envelope.get("full_enrichment_results") or {}
            if enrich:
                context_parts.append("\nEnrichment Results:")
                context_parts.append(f"  Genes analyzed: {enrich.get('query_genes', [])}")
                context_parts.append(f"  Libraries tested: {enrich.get('libraries_tested', [])}")
                context_parts.append(f"  Total significant terms: {enrich.get('significant_terms_total', 0)}")

                results = enrich.get("enrichment_results") or {}
                if results:
                    if is_most_recent:
                        # FULL detail for the most recent query
                        context_parts.append("\n  COMPLETE ENRICHMENT RESULTS BY LIBRARY:")
                        for lib, terms in results.items():
                            context_parts.append(f"\n    {lib} ({len(terms)} significant terms):")
                            for idx, term in enumerate(terms, 1):
                                term_name = term.get("term", term.get("term_name", ""))
                                p_val = term.get("adjusted_p_value", 1.0)
                                genes = term.get("genes", [])
                                overlap = term.get("overlap", "")
                                context_parts.append(
                                    f"      {idx}. {term_name} (p={p_val:.2e}, overlap={overlap}, "
                                    f"genes: {', '.join(genes[:10])}{'...' if len(genes) > 10 else ''})"
                                )
                    else:
                        # SUMMARY for older queries: top 5 terms per library, no gene lists
                        context_parts.append("\n  TOP ENRICHED TERMS (summary):")
                        for lib, terms in results.items():
                            top = terms[:5]
                            names = [t.get("term", t.get("term_name", "")) for t in top]
                            more = f" (+{len(terms) - 5} more)" if len(terms) > 5 else ""
                            context_parts.append(f"    {lib}: {'; '.join(names)}{more}")

            gsea = envelope.get("full_gsea_results") or {}
            if gsea.get("gsea_results"):
                context_parts.append("\nGSEA Results:")
                context_parts.append(f"  Ranking metric: {gsea.get('ranking_metric', '')}, "
                                     f"genes ranked: {gsea.get('genes_ranked', 0)}")
                for lib, terms in gsea["gsea_results"].items():
                    shown = terms if is_most_recent else terms[:5]
                    context_parts.append(f"    {lib} ({len(terms)} significant terms):")
                    for t in shown:
                        lead = t.get("leading_edge", [])
                        genes_txt = f", leading edge: {', '.join(lead[:10])}" if is_most_recent else ""
                        context_parts.append(f"      - {t.get('term_name', '')} "
                                             f"(NES={t.get('nes', 0):.2f}, FDR={t.get('fdr', 1):.2e}{genes_txt})")

            lit = envelope.get("full_literature_results") or []
            if lit:
                if is_most_recent:
                    context_parts.append(f"\nLiterature Results: {len(lit)} papers found")
                    context_parts.append("  Papers retrieved:")
                    for idx, paper in enumerate(lit[:15], 1):
                        title = paper.get("title", "")
                        year = paper.get("year", paper.get("pub_year", ""))
                        citations = paper.get("citations", paper.get("citation_count", 0))
                        authors = paper.get("authors", [])
                        first_author = authors[0] if authors else "Unknown"
                        abstract = (paper.get("abstract", "") or "")[:200]
                        context_parts.append(
                            f"    {idx}. {title} ({first_author} et al., {year}, {citations} citations)"
                        )
                        if abstract:
                            context_parts.append(f"       Abstract: {abstract}...")
                else:
                    titles = [(p.get("title", "") or "")[:60] for p in lit[:3]]
                    more = f" (+{len(lit) - 3} more)" if len(lit) > 3 else ""
                    context_parts.append(f"\nLiterature: {len(lit)} papers — e.g. {'; '.join(titles)}{more}")

            # DB + gene info only for the most recent (older summarized to a mention)
            db_results = envelope.get("full_db_results")
            if db_results:
                if is_most_recent:
                    if isinstance(db_results, list):
                        context_parts.append(f"\nDatabase Results: {len(db_results)} result sets")
                        for db in db_results:
                            if isinstance(db, dict):
                                task = db.get("task_performed", "query")
                                total = db.get("statistics", {}).get("total_results", 0)
                                context_parts.append(f"  Task: {task}, Results: {total}")
                                for result in db.get("results", []):
                                    term_name = result.get("term_name", result.get("term_id", ""))
                                    desc = (result.get("description", "") or "")[:100]
                                    context_parts.append(f"    - {term_name}: {desc}")
                    elif isinstance(db_results, dict):
                        task = db_results.get("task_performed", "query")
                        total = db_results.get("statistics", {}).get("total_results", 0)
                        context_parts.append(f"\nDatabase Results: Task={task}, Total={total}")
                        for result in db_results.get("results", []):
                            term_name = result.get("term_name", result.get("term_id", ""))
                            context_parts.append(f"    - {term_name}")
                else:
                    context_parts.append("\nDatabase Results: (available from earlier query)")

            gene_info = envelope.get("gene_info")
            if gene_info:
                context_parts.append(f"\nGene Info: {len(gene_info)} gene(s) looked up")
                if is_most_recent:
                    for gene_data in gene_info:
                        gene_name = gene_data.get("gene", gene_data.get("symbol", ""))
                        summary = (gene_data.get("summary", "") or "")[:200]
                        context_parts.append(f"  {gene_name}: {summary}...")

        context_parts.append("\n=== END PREVIOUS RESULTS ===\n")
        return "\n".join(context_parts)

    def _store_envelope_in_memory(self, query: str, envelope_dict: Dict):
        """Store envelope for future follow-up questions"""
        self.previous_envelopes.append({
            "query": query,
            "envelope": envelope_dict,
            "timestamp": time.time()
        })

        # Keep only last N envelopes
        if len(self.previous_envelopes) > self.max_memory_envelopes:
            self.previous_envelopes = self.previous_envelopes[-self.max_memory_envelopes:]

    def _extract_results_from_messages(self, messages: list) -> Dict:
        """
        Extract FULL structured results from LangGraph messages.

        CRITICAL: Stores COMPLETE results, not summaries.
        Handles both old format and new summary+full_results format.
        Also captures full reasoning trace showing Gemini's thinking process.
        """
        results = {
            "enrichment": None,
            "enrichment_df": None,
            "gsea": None,
            "gsea_df": None,
            "literature": [],
            "gene_info": [],
            "db_results": [],
            "tools_used": [],
            "trace": [],
            "reasoning_steps": [],  # Detailed reasoning trace
            "enrichment_runs": [],  # every ORA / GSEA call, in order (display + report)
        }

        step_number = 0
        saw_tool_call = False
        call_args: Dict[str, Dict] = {}     # tool_call_id -> arguments (labels of the result tabs)

        for msg in messages:
            msg_type = type(msg).__name__

            if msg_type == "HumanMessage":
                content = msg.content if hasattr(msg, 'content') else str(msg)
                if not content.startswith("You are Enrich.AI") and not content.startswith((_PLAN_CHECK_PREFIX, _STEP_WARNING_PREFIX)):
                    display_content = content
                    if "=== PREVIOUS QUERY RESULTS" in content:
                        parts = content.split("=== END PREVIOUS RESULTS ===")
                        display_content = parts[-1].strip() if len(parts) > 1 else content[-500:]
                    results["reasoning_steps"].append({
                        "step": 0,
                        "type": "query",
                        "content": display_content[:500]
                    })

            elif msg_type == "AIMessage":
                content = ""
                thinking_text = ""
                if hasattr(msg, 'content'):
                    if isinstance(msg.content, str):
                        content = msg.content
                    elif isinstance(msg.content, list):
                        text_parts = []
                        thinking_parts = []
                        for block in msg.content:
                            if isinstance(block, dict):
                                if block.get('type') == 'thinking':
                                    thinking_parts.append(block.get('thinking', ''))
                                elif 'text' in block:
                                    text_parts.append(block['text'])
                            elif isinstance(block, str):
                                text_parts.append(block)
                        content = ' '.join(text_parts)
                        thinking_text = ' '.join(thinking_parts)

                if not content and hasattr(msg, 'additional_kwargs'):
                    additional = msg.additional_kwargs
                    content = additional.get('reasoning', '') or additional.get('thoughts', '')

                has_tool_calls = hasattr(msg, 'tool_calls') and msg.tool_calls

                if has_tool_calls:
                    if content.strip() and saw_tool_call:
                        results["reasoning_steps"].append({
                            "step": step_number,
                            "type": "reasoning",
                            "content": content.strip()[:500]
                        })

                    for i, tc in enumerate(msg.tool_calls):
                        step_number += 1
                        tool_name = tc.get("name", "unknown")
                        tool_args = tc.get("args", {})
                        if tc.get("id"):
                            call_args[tc["id"]] = tool_args

                        results["tools_used"].append(tool_name)
                        results["trace"].append(f"Tool: {tool_name} | Args: {tool_args}")

                        # Use actual thinking tokens if available
                        if thinking_text.strip():
                            thought_text = thinking_text.strip()
                        elif content.strip() and not saw_tool_call and i == 0:
                            thought_text = content.strip()[:300]
                        else:
                            thought_text = self._generate_contextual_thought(tool_name, tool_args, step_number)

                        saw_tool_call = True
                        args_summary = self._format_tool_args(tool_name, tool_args)

                        results["reasoning_steps"].append({
                            "step": step_number,
                            "type": "thought_action",
                            "thought": thought_text,
                            "action": tool_name,
                            "args": args_summary,
                            "args_dict": tool_args,   # exact arguments (display; args is a cut-down string)
                            "tool_name": tool_name,
                            "tool_call_id": tc.get("id", "")
                        })

                else:
                    if content.strip():
                        results["reasoning_steps"].append({
                            "step": step_number + 1,
                            "type": "final_answer",
                            "content": content[:500]
                        })

            elif msg_type == "ToolMessage":

                tool_name = getattr(msg, 'name', 'unknown')

                tool_call_id = getattr(msg, 'tool_call_id', '')

                if tool_name not in results["tools_used"]:
                    results["tools_used"].append(tool_name)

                try:

                    obs_data = json.loads(msg.content) if isinstance(msg.content, str) else msg.content

                except:

                    obs_data = {"raw": str(msg.content)}

                obs_summary = self._summarize_observation(tool_name, obs_data)

                # Match observation to its tool call by tool_call_id

                matched = False

                if tool_call_id:

                    for step in reversed(results["reasoning_steps"]):

                        if step.get("type") == "thought_action" and step.get(
                                "tool_call_id") == tool_call_id and not step.get("observation"):
                            step["observation"] = obs_summary

                            matched = True

                            break

                if not matched:

                    # Fallback: match to last unmatched thought_action

                    for step in reversed(results["reasoning_steps"]):

                        if step.get("type") == "thought_action" and not step.get("observation"):
                            step["observation"] = obs_summary

                            break

                # Handle new format: {"summary": ..., "full_results": ...}
                raw_content = msg.content if isinstance(msg.content, str) else ""
                if "full_results" in obs_data:
                    obs_data = obs_data["full_results"]

                if tool_name in ("run_enrichment_analysis", "run_gsea") and isinstance(obs_data, dict) \
                        and not obs_data.get("error"):
                    # last-call fields below are filled as before; this keeps each call as well
                    self._collect_enrichment_run(results, tool_name, call_args.get(tool_call_id, {}),
                                                 obs_data, raw_content)

                # Store FULL results based on tool type
                if tool_name == "get_gene_info":
                    results["gene_info"].append(obs_data)

                elif tool_name == "db_retrieve":
                    results["db_results"].append(obs_data)

                elif tool_name == "run_enrichment_analysis":
                    results["enrichment"] = obs_data
                    df = _ora_df(obs_data)
                    if df is not None:
                        results["enrichment_df"] = df

                elif tool_name == "run_gsea":
                    results["gsea"] = obs_data
                    df = _gsea_df(obs_data)
                    if df is not None:
                        results["gsea_df"] = df

                elif tool_name == "search_literature":
                    if obs_data.get("papers"):
                        results["literature"].extend(obs_data["papers"])

                elif tool_name == "get_paper_annotations":
                    results["db_results"].append({"paper_annotations": obs_data})

        return results

    def _collect_enrichment_run(self, results: Dict, tool_name: str, args: Dict, full: Dict, raw_output: str):
        """One ORA / GSEA call -> results["enrichment_runs"] (calls with no significant term are kept
        too, so the user sees that the analysis was run). Same table columns as the last-call df."""
        df = _gsea_df(full) if tool_name == "run_gsea" else _ora_df(full)
        run = _enrichment_run_info(tool_name, args, full)
        same = sum(r["label"] == run["label"] or r["label"].startswith(run["label"] + " #")
                   for r in results["enrichment_runs"])
        if same:
            run["label"] += f" #{same + 1}"
        run.update({"args": args, "df": df, "full": full, "plot_data": None})
        if tool_name == "run_gsea":
            run["plot_data"] = self._gsea_plot_by_output.get(raw_output) or None
        results["enrichment_runs"].append(run)

    def _format_tool_args(self, tool_name: str, args: dict) -> str:
        """Format tool arguments for readable display"""
        if not args:
            return "None"

        formatted = []
        for key, value in args.items():
            if isinstance(value, str) and len(value) > 50:
                value = value[:50] + "..."
            formatted.append(f"{key}={value}")

        return ", ".join(formatted)

    def _generate_contextual_thought(self, tool_name: str, tool_args: dict, step_number: int) -> str:
        """Neutral fallback when the LLM doesn't provide explicit reasoning text."""
        args_brief = ", ".join(f"{k}={v}" for k, v in list(tool_args.items())[:3])
        return f"Calling {tool_name}({args_brief})"

    def _summarize_observation(self, tool_name: str, obs_data: dict) -> str:
        """Create a brief summary of tool observation for reasoning trace"""
        # Handle new format
        if "summary" in obs_data:
            # Extract first few lines of summary
            summary_lines = obs_data["summary"].split("\n")[:3]
            return " | ".join(line.strip() for line in summary_lines if line.strip())

        if "full_results" in obs_data:
            obs_data = obs_data["full_results"]

        if tool_name == "get_gene_info":
            gene = obs_data.get("symbol", obs_data.get("query", "Unknown"))
            summary = obs_data.get("summary", "")[:100]
            return f"Gene {gene}: {summary}..." if summary else f"Gene info for {gene}"

        elif tool_name == "db_retrieve":
            total = obs_data.get("statistics", {}).get("total_results", 0)
            task = obs_data.get("task_performed", "query")
            return f"Found {total} results ({task})"

        elif tool_name == "run_enrichment_analysis":
            total_terms = obs_data.get("significant_terms_total", 0)
            gene_count = obs_data.get("gene_count", 0)
            return f"Enrichment complete: {total_terms} significant terms from {gene_count} genes"

        elif tool_name == "search_literature":
            total = obs_data.get("total_results", 0)
            papers = obs_data.get("papers", [])
            if papers:
                top_paper = papers[0].get("title", "")[:50]
                return f"Found {total} papers. Top: '{top_paper}...'"
            return f"Found {total} papers"

        elif tool_name == "get_paper_annotations":
            annotations = obs_data.get("annotations", {})
            total = sum(len(v) for v in annotations.values() if isinstance(v, list))
            return f"Extracted {total} annotations from paper"

        else:
            return f"Received response from {tool_name}"

    def _extract_results_from_steps(self, intermediate_steps: list) -> Dict:
        """Extract FULL results from legacy AgentExecutor steps.

        Handles both old format and new summary+full_results format.
        Also captures reasoning trace.
        """
        results = {
            "enrichment": None,
            "enrichment_df": None,
            "gsea": None,
            "gsea_df": None,
            "literature": [],
            "gene_info": [],
            "db_results": [],
            "tools_used": [],
            "trace": [],
            "reasoning_steps": []
        }

        for step_num, (action, observation) in enumerate(intermediate_steps, 1):
            tool_name = action.tool
            tool_input = action.tool_input
            results["tools_used"].append(tool_name)
            results["trace"].append(f"Tool: {tool_name} | Input: {tool_input}")

            try:
                obs_data = json.loads(observation) if isinstance(observation, str) else observation
            except:
                obs_data = {"raw": observation}

            # Get observation summary
            obs_summary = self._summarize_observation(tool_name, obs_data)

            # Extract thought from action log if available
            thought = ""
            if hasattr(action, 'log') and action.log:
                # Legacy agent stores thought in log
                log_lines = action.log.strip().split('\n')
                for line in log_lines:
                    if line.strip() and not line.startswith('Action'):
                        thought = line.strip()
                        break

            # Generate contextual thought if none found in log
            if not thought:
                tool_args = tool_input if isinstance(tool_input, dict) else {"input": tool_input}
                thought = self._generate_contextual_thought(tool_name, tool_args, step_num)

            # Format args
            args_summary = self._format_tool_args(tool_name,
                                                  tool_input if isinstance(tool_input, dict) else {"input": tool_input})

            # Add reasoning step
            results["reasoning_steps"].append({
                "step": step_num,
                "type": "thought_action",
                "thought": f"ðŸ’­ Thought: {thought[:400] if thought else 'Processing query...'}",
                "action": f"ðŸ”§ Action: {tool_name}",
                "args": f"ðŸ“‹ Parameters: {args_summary}",
                "observation": f"ðŸ‘ï¸ Observation: {obs_summary}",
                "tool_name": tool_name
            })

            # Handle new format: {"summary": ..., "full_results": ...}
            if "full_results" in obs_data:
                obs_data = obs_data["full_results"]

            if tool_name == "get_gene_info":
                results["gene_info"].append(obs_data)

            elif tool_name == "db_retrieve":
                results["db_results"].append(obs_data)

            elif tool_name == "run_enrichment_analysis":
                results["enrichment"] = obs_data
                if obs_data.get("enrichment_results"):
                    rows = []
                    for lib, terms in obs_data["enrichment_results"].items():
                        for term in terms:
                            rows.append({
                                "term": term.get("term", term.get("term_name", "")),
                                "library": lib,
                                "p_value": term.get("p_value", 1.0),
                                "adjusted_p_value": term.get("adjusted_p_value", 1.0),
                                "z_score": term.get("z_score", 0.0),
                                "combined_score": term.get("combined_score", 0.0),
                                "overlap": term.get("overlap", ""),
                                "genes": term.get("genes", term.get("overlap_genes", []))
                            })
                    if rows:
                        results["enrichment_df"] = pd.DataFrame(rows)

            elif tool_name == "search_literature":
                if obs_data.get("papers"):
                    results["literature"].extend(obs_data["papers"])

            elif tool_name == "get_paper_annotations":
                results["db_results"].append({"paper_annotations": obs_data})

        return results

    def reason(self, query: str, chat_history: list = None, selected_libraries: List[str] = None) -> MergedEnvelope:
        """
        Main entry point for test scripts - returns MergedEnvelope directly.
        """
        result = self.run(query, chat_history, selected_libraries)
        envelope_dict = result.get('envelope', {})

        envelope = MergedEnvelope()
        for key, value in envelope_dict.items():
            if hasattr(envelope, key):
                setattr(envelope, key, value)

        return envelope

    def run(self, query: str, chat_history: list = None, selected_libraries: List[str] = None,
            progress_callback=None, text_callback=None) -> Dict:
        """
        Main entry point - backward compatible interface for app.py.

        Returns FULL results in envelope (not summaries).
        Memory context from previous queries is passed to LLM.
        """
        if selected_libraries:
            self.selected_libraries = selected_libraries

        self._progress_callback = progress_callback
        self._text_callback = text_callback  # receives the answer so far while the model writes it
        start_time = time.time()
        self.query_id = str(uuid.uuid4())[:8]
        self.envelope = MergedEnvelope(query_id=self.query_id)
        self._gsea_plot_data = {}
        self._gsea_plot_by_output = {}

        if st:
            st.session_state.current_query_id = self.query_id

        try:
            logger.info("ReAct agent path")

            # Get memory context from previous queries
            memory_context = self._format_memory_context()

            if LANGCHAIN_AVAILABLE:
                result = self._run_react_agent(query, memory_context)
            else:
                result = self._run_fallback(query, memory_context)

            # Deterministic guard: remove any citation not backed by a paper this run
            # actually retrieved. Runs before anything downstream reads final_text.
            guarded_text, guard_report = verify_citations(
                result.get("output", "I couldn't generate a response."),
                result.get("literature") or []
            )
            if guard_report.get("n_removed"):
                logger.warning(f"Citation guard removed {guard_report['n_removed']} unverifiable "
                               f"citation(s): {guard_report['removed_pmids']} "
                               f"{guard_report['removed_author_years']}")
            self.envelope.final_text = guarded_text
            self.envelope.citation_guard = guard_report
            self.envelope.tools_used = result.get("tools_used", [])
            self.envelope.reasoning_trace = result.get("trace", [])
            self.envelope.reasoning_steps = result.get("reasoning_steps", [])
            self.envelope.what_i_ran = f"ReAct Agent | Tools: {', '.join(self.envelope.tools_used)} | Time: {time.time() - start_time:.2f}s"

            # === STORE FULL RESULTS ===

            # Enrichment - COMPLETE data
            if result.get("enrichment_df") is not None:
                self.envelope.enrichment_df = result["enrichment_df"]
            if result.get("enrichment"):
                self.envelope.full_enrichment_results = result["enrichment"]

            # GSEA - COMPLETE data (+ plot data that never went to the LLM)
            if result.get("gsea_df") is not None:
                self.envelope.gsea_df = result["gsea_df"]
                self.envelope.gsea_plot_data = self._gsea_plot_data or None
            if result.get("gsea"):
                self.envelope.full_gsea_results = result["gsea"]

            # Every ORA / GSEA call of this turn (result tabs and report sections)
            self.envelope.enrichment_runs = result.get("enrichment_runs") or []

            # Literature - ALL papers
            if result.get("literature"):
                # Same relevance gate the agent's list went through. results["literature"]
                # is accumulated from the RAW tool observations (and across back-to-back
                # search_literature calls), so without this the table still showed Low and
                # unscored papers the agent never reasoned over.
                _lit = keep_relevant_papers(result["literature"])
                self.envelope.literature = _lit[:20]  # top 20 for display
                self.envelope.full_literature_results = _lit  # all relevant papers

            # Database - COMPLETE results (merge multiple calls into single structure)
            if result.get("db_results"):
                db_results_list = result["db_results"]

                if len(db_results_list) == 1:
                    # Single db_retrieve call - use directly
                    self.envelope.full_db_results = db_results_list[0]
                    self.envelope.db = db_results_list[0]
                else:
                    # Multiple db_retrieve calls - merge into single structure
                    merged = {
                        "task_performed": "multiple_queries",
                        "query_info": {"queries": len(db_results_list)},
                        "results": [],
                        "statistics": {"total_results": 0, "queries_made": len(db_results_list)},
                        "sources": []
                    }
                    for db_result in db_results_list:
                        if isinstance(db_result, dict):
                            # Add results from each query
                            if "results" in db_result:
                                merged["results"].extend(db_result["results"])
                                merged["statistics"]["total_results"] += len(db_result.get("results", []))
                            if "sources" in db_result:
                                merged["sources"].extend(db_result["sources"])

                    merged["sources"] = list(set(merged["sources"]))
                    self.envelope.full_db_results = merged
                    self.envelope.db = merged

            # Gene info - ALL lookups
            if result.get("gene_info"):
                self.envelope.gene_info = result["gene_info"]

            self.envelope.confidence_score = 0.9

            self.envelope.execution_time = time.time() - start_time

        except Exception as e:
            logger.error(f"Reasoning failed: {e}\n{traceback.format_exc()}")
            self.envelope.final_text = f"I encountered an error: {str(e)}"
            self.envelope.caveats.append(f"Error: {str(e)}")
            self.envelope.execution_time = time.time() - start_time

        # === STORE ENVELOPE IN MEMORY FOR FOLLOW-UP QUESTIONS ===
        envelope_dict = self.envelope.to_dict()
        self._store_envelope_in_memory(query, envelope_dict)

        return {
            "type": "final_answer",
            "envelope": envelope_dict
        }

    def _run_react_agent(self, query: str, memory_context: str = "") -> Dict:
        """Run the LangChain/LangGraph ReAct agent with memory context"""
        self._rate_limit_wait()

        # Prepend memory context to query for follow-up support (legacy path only: the
        # LangGraph path replays the chat's real message history instead)
        if memory_context and not (LANGGRAPH_AVAILABLE and self.use_langgraph):
            augmented_query = f"{memory_context}\n\nCURRENT QUESTION: {query}"
        else:
            augmented_query = query

        # Inform LLM about user-selected libraries
        if self.selected_libraries:
            lib_list = ", ".join(self.selected_libraries)
            augmented_query += (
                f"\n\n[USER HAS SELECTED THESE ENRICHR LIBRARIES: {lib_list}. "
                f"Use these libraries for any enrichment analysis unless the user specifies otherwise.]"
            )

        # Describe uploaded tables (not their contents) so the agent can decide how to use them
        if self.uploaded_tables:
            for name, df in self.uploaded_tables.items():
                cols = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns)
                augmented_query += (
                    f"\n\n[UPLOADED TABLE: '{name}', {len(df)} rows. Columns: {cols}. "
                    f"First rows:\n{df.head(3).to_string(index=False)}]"
                )

        try:
            if LANGGRAPH_AVAILABLE and self.use_langgraph:
                return self._run_langgraph_agent(augmented_query)
            else:
                return self._run_legacy_agent(augmented_query)
        except Exception as e:
            logger.error(f"ReAct agent error: {e}\n{traceback.format_exc()}")
            return {
                "output": f"Agent execution failed: {str(e)}",
                "tools_used": [],
                "trace": [f"Error: {str(e)}"]
            }

    def _run_langgraph_agent(self, query: str) -> Dict:
        """Run using LangGraph"""
        from langchain_core.messages import HumanMessage, SystemMessage

        # fresh bounce allowance for this run
        if hasattr(self, "_no_tool_guard_state"):
            self._no_tool_guard_state["bounced"] = False
            self._no_tool_guard_state["warned"] = False
        self._step_limit_reached = False

        # Build messages - prepend system prompt if using fallback method
        messages = []
        if hasattr(self, '_langgraph_system_prompt'):
            messages.append(SystemMessage(
                content=self._langgraph_system_prompt + (SPEED_PROMPT if self.speed_mode else "")))
        history = getattr(self, "conversation_messages", None)
        if history is None:
            history = self.conversation_messages = []
        n_sum = _compact_history(history)  # tool results of complete 3-turn blocks -> their summaries
        if n_sum:
            logger.info(f"memory: {n_sum} earlier tool result(s) replaced by their summaries")
        messages.extend(history)          # earlier turns of this chat, as they happened
        turn_start = len(messages)        # index of this turn's question
        if hasattr(self, "_no_tool_guard_state"):
            self._no_tool_guard_state["turn_start"] = turn_start
        messages.append(HumanMessage(content=query))

        # Stream step-by-step so we can report progress as each node/tool completes.
        result = None
        PRETTY = {
            "run_enrichment_analysis": "Running enrichment analysis",
            "run_gsea": "Running GSEA",
            "search_literature": "Searching literature",
            "db_retrieve": "Querying databases",
            "get_gene_info": "Looking up gene information",
        }

        def pretty(name):
            return PRETTY.get(name, name.replace("_", " ").capitalize())

        from langgraph.errors import GraphRecursionError
        cb = getattr(self, "_progress_callback", None)
        text_cb = getattr(self, "_text_callback", None)
        live_id, live_text, n_seen = None, "", len(messages)
        try:
            for mode, chunk in self.agent_executor.stream(
                    {"messages": messages},
                    # 60, not 30: each tool call costs ~2 graph steps, so 30 capped the run at
                    # ~14 calls. Validation-heavy runs legitimately reach 9-10 calls and were
                    # dying with GraphRecursionError, returning an empty answer. This raises the
                    # ceiling only - it does not encourage more calls.
                    config={"recursion_limit": RECURSION_LIMIT},
                    # "messages" (the text as it is written) only when the UI asked for it
                    stream_mode=["values", "messages"] if text_cb else ["values"],
            ):
                if mode == "messages":
                    token, meta = chunk
                    if meta.get("langgraph_node") == "agent":  # not the paper-scoring calls inside tools
                        if token.id != live_id:
                            live_id, live_text = token.id, ""
                        live_text += token.text
                        # the plan-check reply "COMPLETE" is not an answer
                        if live_text.strip() and not "COMPLETE".startswith(live_text.strip()[:8]):
                            text_cb(live_text)
                    continue
                result = chunk  # each chunk is the full state; last one is final
                # report the new tool activity to the UI, if a callback was provided
                if cb:
                    msgs = chunk.get("messages", [])
                    for m in msgs[n_seen:]:
                        if type(m).__name__ == "ToolMessage":
                            cb(f"✓ {pretty(getattr(m, 'name', 'tool'))}")
                        elif type(m).__name__ == "AIMessage":
                            for tc in (getattr(m, "tool_calls", None) or []):
                                cb(f"→ {pretty(tc.get('name', 'tool'))} · "
                                   f"{self._format_tool_args(tc.get('name'), tc.get('args'))}")
                    n_seen = len(msgs)
        except GraphRecursionError:
            # Step limit reached: instead of failing with no answer, ask the model ONCE (no tools)
            # to answer from what it has gathered. A trailing tool request that never ran is dropped.
            state_msgs = list((result or {}).get("messages", []) or messages)
            if (state_msgs and type(state_msgs[-1]).__name__ == "AIMessage"
                    and getattr(state_msgs[-1], "tool_calls", None)):
                state_msgs = state_msgs[:-1]
            logger.warning("step limit reached - asking the model for a final answer from the results so far")
            final_msg = self.llm.invoke(state_msgs + [HumanMessage(content=(
                "Give your final answer now, using the results you already have."))])
            result = {"messages": state_msgs + [final_msg]}
            self._step_limit_reached = True

        response_messages = (result or {}).get("messages", [])

        # Plan check answered "COMPLETE" with no new tool call: the answer given before the
        # check stays the final answer (the check exchange is not part of the answer).
        answer_messages = response_messages
        if (len(response_messages) >= 2
                and type(response_messages[-1]).__name__ == "AIMessage"
                and not getattr(response_messages[-1], "tool_calls", None)
                and type(response_messages[-2]).__name__ == "HumanMessage"
                and str(response_messages[-2].content).startswith(_PLAN_CHECK_PREFIX)):
            _c = response_messages[-1].content
            _t = _c if isinstance(_c, str) else " ".join(
                blk.get("text", "") if isinstance(blk, dict) else str(blk) for blk in _c
                if not (isinstance(blk, dict) and blk.get("type") == "thinking"))
            if _t.strip().upper().startswith("COMPLETE") and len(_t.strip()) < 300:
                answer_messages = response_messages[:-2]

        # Get final output
        final_output = ""
        for msg in reversed(answer_messages[turn_start:]):
            if type(msg).__name__ == "AIMessage":
                if hasattr(msg, 'content') and msg.content:
                    if isinstance(msg.content, str):
                        final_output = msg.content
                    elif isinstance(msg.content, list):
                        text_parts = []
                        for block in msg.content:
                            if isinstance(block, dict) and 'text' in block:
                                text_parts.append(block['text'])
                            elif isinstance(block, str):
                                text_parts.append(block)
                        final_output = ' '.join(text_parts) if text_parts else str(msg.content)
                    break

        # after the plan check the model sometimes ends its new answer with the "COMPLETE" token
        if getattr(self, "_no_tool_guard_state", {}).get("bounced"):
            final_output = re.sub(r"\s*\**COMPLETE\**\.?\s*$", "", final_output)

        # Extract FULL results (this turn only)
        extracted = self._extract_results_from_messages(response_messages[turn_start:])

        # Keep this turn in the chat history for follow-up questions
        if final_output and len(answer_messages) > turn_start:
            history.extend(m for m in answer_messages[turn_start:]
                           if not (type(m).__name__ == "HumanMessage"
                                   and str(m.content).startswith(_STEP_WARNING_PREFIX)))

        return {
            "output": final_output,
            "tools_used": extracted.get("tools_used", []),
            "trace": extracted.get("trace", []),
            "reasoning_steps": extracted.get("reasoning_steps", []),
            "enrichment": extracted.get("enrichment"),
            "enrichment_df": extracted.get("enrichment_df"),
            "gsea": extracted.get("gsea"),
            "gsea_df": extracted.get("gsea_df"),
            "literature": extracted.get("literature", []),
            "db_results": extracted.get("db_results", []),
            "gene_info": extracted.get("gene_info", []),
            "enrichment_runs": extracted.get("enrichment_runs", []),
        }

    def _run_legacy_agent(self, query: str) -> Dict:
        """Run using legacy AgentExecutor"""
        result = self.agent_executor.invoke(
            {"input": query},
            {"callbacks": []}
        )

        extracted = self._extract_results_from_steps(result.get("intermediate_steps", []))

        return {
            "output": result.get("output", ""),
            "tools_used": extracted["tools_used"],
            "trace": extracted["trace"],
            "reasoning_steps": extracted.get("reasoning_steps", []),
            "enrichment": extracted["enrichment"],
            "enrichment_df": extracted.get("enrichment_df"),
            "literature": extracted["literature"],
            "db_results": extracted["db_results"],
            "gene_info": extracted["gene_info"]
        }

    def _run_fallback(self, query: str, memory_context: str = "") -> Dict:
        """Fallback to simple Gemini call with memory context"""
        # Include memory context in the prompt
        context_section = ""
        if memory_context:
            context_section = f"\n{memory_context}\n"

        prompt = f"""You are an expert biology research assistant.
{context_section}
Answer this question: {query}

Provide a detailed, accurate response. If this is a follow-up question, reference the previous results shown above."""

        try:
            response = self.model.generate_content(prompt)
            return {
                "output": response.text,
                "tools_used": [],
                "trace": ["Fallback mode - no tools used"]
            }
        except Exception as e:
            return {
                "output": f"Fallback failed: {str(e)}",
                "tools_used": [],
                "trace": [f"Error: {str(e)}"]
            }


# ===============================================================================
# FACTORY FUNCTION
# ===============================================================================

def create_reasoning_engine(
        model: Any = None,
        provider: str = None,
        model_name: str = None,
        api_key: str = None
) -> ReasoningEngine:
    """
    Factory function to create a reasoning engine.

    Args:
        model: Optional (for backward compatibility, ignored)
        provider: Provider key from CONFIG["providers"]. None = configured default.
        model_name: Model id. None = the provider's default_model.
        api_key: Explicit key. None = resolved from config/env/session.

    Returns:
        ReasoningEngine instance
    """
    return ReasoningEngine(model_name=model_name, provider=provider, api_key=api_key)


# ===============================================================================
# TEST
# ===============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("Testing Reasoning Engine")
    print("=" * 60)

    try:
        engine = create_reasoning_engine()

        # Test simple query (goes through ReAct agent - no hardcoded bypass)
        print("\n1. Testing simple query...")
        result = engine.run("What is DNA?")
        print(f"Response: {result['envelope']['final_text'][:200]}...")

        # Test tool query
        print("\n2. Testing tool query (gene info)...")
        result = engine.run("Tell me about the TP53 gene")
        print(f"Response: {result['envelope']['final_text'][:200]}...")
        print(f"Tools used: {result['envelope']['tools_used']}")

        # Check full results storage
        print("\n3. Checking full results storage...")
        if result['envelope'].get('gene_info'):
            print(f"Gene info stored: {len(result['envelope']['gene_info'])} entries")

        print("\nAll tests passed!")

    except Exception as e:
        print(f"\nTest failed: {e}")
        traceback.print_exc()
