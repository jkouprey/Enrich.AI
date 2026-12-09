# visualizer.py - Enhanced visualization with improved memory and error handling
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import networkx as nx
from itertools import combinations
import logging
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, leaves_list
from typing import Dict, List, Optional, Tuple

from config import CONFIG
from llm_factory import complete_text

logger = logging.getLogger(__name__)


# -------------------- Cluster keywords (as simplifyEnrichment) --------------------
# Follows simplifyEnrichment R/keywords.R (make_term_document_matrix, keyword_enrichment) and
# R/word_cloud.R (anno_word_cloud_from_GO): stat="pvalue" -> mode "enrichment", stat="count" -> "frequency".

# tm::stopwords("english"), the list the package removes
_TM_STOPWORDS = (
    "i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers "
    "herself it its itself they them their theirs themselves what which who whom this that these those am is are "
    "was were be been being have has had having do does did doing would should could ought i'm you're he's she's "
    "it's we're they're i've you've we've they've i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll "
    "they'll isn't aren't wasn't weren't hasn't haven't hadn't doesn't don't didn't won't wouldn't shan't "
    "shouldn't can't cannot couldn't mustn't let's that's who's what's here's there's when's where's why's how's "
    "a an the and but if or because as until while of at by for with about against between into through during "
    "before after above below to from up down in out on off over under again further then once here there when "
    "where why how all any both each few more most other some such no nor not only own same so than too very").split()
GO_EXCLUDE_WORDS = {"via", "protein", "factor", "side", "type", "specific", "regulation", "process"}
KEYWORD_DEFAULTS = {"mode": "enrichment", "max_words": 10, "min_term": 2, "min_bg": 5, "pvalue": 0.05}

# IDs Enrichr appends to term names: "(GO:0006954)", "CL:0000236", "R-HSA-449147", "WP4478"
_TERM_ID = re.compile(r"\(?\b[A-Za-z]+:\d+\)?|\bR-[A-Z]{3}-\d+\b|\bWP\d+\b")
_STOP_RE = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, _TM_STOPWORDS), reverse=True)) + r")\b")
_BG_TOKENS: Dict[str, Dict[str, frozenset]] = {}     # library -> {term name: its words}, one download each


def tokenize_term(term: str) -> List[str]:
    """Words of a term name, cleaned in the package's order: IDs removed, lower case, numbers removed,
    stopwords removed, punctuation replaced by a space (deviation: tm deletes it, which merges hyphenated
    words, "Toll-like" -> "tolllike"), split on white space, the package's exclude words removed, words
    shorter than 2 letters dropped."""
    t = _TERM_ID.sub(" ", str(term)).lower()
    t = re.sub(r"\d+", "", t)
    t = _STOP_RE.sub("", t)
    t = re.sub(r"[^\w\s]|_", " ", t)   # split on punctuation (tm deletes it: "toll-like" -> "tolllike")
    return [w for w in t.split() if len(w) >= 2 and w not in GO_EXCLUDE_WORDS]


def _library_term_words(library: str) -> Optional[Dict[str, frozenset]]:
    """Words of every term of an Enrichr library (the background), downloaded once per library."""
    if library not in _BG_TOKENS:
        try:
            from tools import _get_library_gmt_cache          # cached Enrichr library download
            names = list(_get_library_gmt_cache(library).keys())
        except Exception as e:
            logger.warning(f"keyword background: {library} not available ({e})")
            names = []
        if not names:
            return None                                       # not cached: retried next time
        _BG_TOKENS[library] = {n: frozenset(tokenize_term(n)) for n in names}
    return _BG_TOKENS[library]


def cluster_keywords(terms: List[str], libraries=(), keyword_params: Optional[Dict] = None):
    """Keywords of one cluster of terms -> (words [(word, value)], p-values {word: p} or {}, note).
    enrichment: one-sided Fisher test per word, terms as units (in cluster / not x contains word / not),
                background = all terms of the libraries used; keep p <= pvalue, >= min_term cluster terms,
                >= min_bg background terms; value = -log10(p).
    frequency:  word count in the cluster's terms; keep words in >= min_term terms; value = count.
    No word passes -> the most frequent words, so a panel is never empty."""
    from collections import Counter
    kw = {**KEYWORD_DEFAULTS, **(keyword_params or {})}
    docs = [tokenize_term(t) for t in terms]
    n_docs = Counter(w for d in docs for w in set(d))
    note, pvals, words = "", {}, []
    mode = kw["mode"]
    if mode == "enrichment":
        bg = {}
        for lib in dict.fromkeys(libraries or []):
            bg.update(_library_term_words(lib) or {})
        if not bg:
            mode, note = "frequency", ("Keyword enrichment needs the libraries' term lists, which could not "
                                       "be downloaded; keywords are shown by frequency.")
        else:
            from scipy.stats import fisher_exact
            extra = [frozenset(d) for t, d in zip(terms, docs) if t not in bg]   # cluster terms are in the background
            n_bg_total, n_in = len(bg) + len(extra), len(terms)
            for w, s11 in n_docs.items():
                if s11 < kw["min_term"]:
                    continue
                n_bg = sum(w in s for s in bg.values()) + sum(w in s for s in extra)
                if n_bg < kw["min_bg"]:
                    continue
                s21 = n_bg - s11
                p = fisher_exact([[s11, n_in - s11], [s21, n_bg_total - n_in - s21]], alternative="greater")[1]
                if p <= kw["pvalue"]:
                    pvals[w] = p
            words = [(w, float(-np.log10(max(p, 1e-300)))) for w, p in sorted(pvals.items(), key=lambda x: x[1])]
    if mode == "frequency":
        count = Counter(w for d in docs for w in d)
        words = sorted(((w, c) for w, c in count.items() if n_docs[w] >= kw["min_term"]), key=lambda x: -x[1])
    if not words:                                             # e.g. clusters of 1-2 terms
        words = Counter(w for d in docs for w in d).most_common()
    return words[:kw["max_words"]], pvals, note


# -------------------- PDF Export Utility --------------------

def export_figure_to_pdf(fig: go.Figure, filename: str = "plot.pdf", width: int = 1200, height: int = 800) -> Optional[
    bytes]:
    """
    Export a Plotly figure to PDF format.

    Parameters:
    -----------
    fig : go.Figure
        The Plotly figure to export
    filename : str
        Suggested filename for the download
    width : int
        Width of the exported image in pixels
    height : int
        Height of the exported image in pixels

    Returns:
    --------
    bytes or None
        PDF bytes if successful, None if export failed
    """
    try:
        # Try to use kaleido for PDF export
        # PDF is a VECTOR format: scale does not improve quality, it only multiplies the
        # page. scale=2 produced a ~23x10in page, so viewers/printers cropped the edges
        # and the file no longer matched the screen. 1:1 keeps the page = figure size.
        pdf_bytes = fig.to_image(format="pdf", width=width, height=height)
        return pdf_bytes
    except Exception as e:
        logger.warning(f"PDF export failed: {e}")
        return None


def add_pdf_download_button(fig: go.Figure, filename: str, key: str, width: int = None, height: int = None):
    """
    Add a PDF download button for a Plotly figure.

    Parameters:
    -----------
    fig : go.Figure
        The Plotly figure to export
    filename : str
        Filename for the downloaded PDF
    key : str
        Unique key for the Streamlit button
    width : int, optional
        Width override (uses figure's width if not specified)
    height : int, optional
        Height override (uses figure's height if not specified)
    """
    # Get dimensions from figure if not specified
    if width is None:
        width = fig.layout.width or 1200
    if height is None:
        height = fig.layout.height or 800

    pdf_bytes = export_figure_to_pdf(fig, filename, width=width, height=height)

    if pdf_bytes:
        st.download_button(
            label="📄️ Download as PDF",
            data=pdf_bytes,
            file_name=filename,
            mime="application/pdf",
            key=key
        )
    else:
        st.caption(" PDF export requires 'kaleido' package. Install with: `pip install kaleido`")



# -------------------- Utilities --------------------


@st.cache_data
def get_llm_interpretation(_llm, prompt: str, payload_json: str, model_id: str = "") -> str:
    """Get an LLM interpretation with caching.

    model_id is part of the cache key on purpose: _llm is excluded from hashing
    (leading underscore), so without it a provider/model switch would keep
    serving the previous model's interpretation.
    """
    if not _llm:
        return "LLM not available."

    try:
        return complete_text(_llm, f"{prompt}\n\nDATA (JSON):\n{payload_json}") or \
            "Could not generate interpretation."
    except Exception as e:
        logger.error(f"Interpretation failed: {e}")
        return f"Interpretation failed: {str(e)}"


# -------------------- Main Visualizer Class --------------------

class Visualizer:
    """Enhanced visualizer with improved memory and error handling"""

    def __init__(self, llm=None):
        # LangChain chat client from llm_factory (any provider), or None for
        # plot-only rendering which needs no AI.
        self.llm = llm
        # Color palettes
        self.COLOR_PALETTES = {
            "Viridis": px.colors.sequential.Viridis,
            "Plasma": px.colors.sequential.Plasma,
            "Inferno": px.colors.sequential.Inferno,
            "Magma": px.colors.sequential.Magma,
            "Cividis": px.colors.sequential.Cividis,
            "Blues": px.colors.sequential.Blues,
            "Reds": px.colors.sequential.Reds,
            "Greens": px.colors.sequential.Greens,
            "Rainbow": px.colors.sequential.Rainbow,
            "Turbo": px.colors.sequential.Turbo
        }

    # ── Plot interpretation ──

    PLOT_DESCRIPTIONS = {
        "bar": "Bar Plot showing -log10(p-value) significance. Longer bars = more significant enrichment.",
        "bubble": "Bubble Chart: X-axis is significance, bubble size is gene count. Larger rightward bubbles are key terms.",
        "dendrogram": "Hierarchical Clustering groups similar terms by gene overlap. Close branches share genes.",
        "upset": "UpSet Plot shows gene set intersections. Bars indicate shared genes between term combinations.",
        "similarity": "Similarity Clusters group terms by semantic and gene overlap similarity.",
        "cnetplot": "Concept Network shows term-gene relationships. Terms connected to their member genes.",
        "running_score": "GSEA Enrichment Plot: running enrichment score along the ranked gene list for one term; "
                         "black ticks mark where the term's genes sit in the ranking, the peak is the enrichment score.",
    }

    def get_plot_interpretation(self, plot_type: str, df: pd.DataFrame) -> str:
        """Generate AI interpretation for a specific plot type."""
        if not self.llm:
            return "Enable an API key for interpretation."

        top = df.nsmallest(8, 'adjusted_p_value') if 'adjusted_p_value' in df.columns else df.head(8)
        is_gsea = 'nes' in df.columns
        top_terms = ([f"{t} (NES {n:+.2f})" for t, n in zip(top['term'], top['nes'])]
                     if is_gsea else top['term'].tolist())

        desc = self.PLOT_DESCRIPTIONS.get(plot_type, "visualization")
        if is_gsea:  # same plots, GSEA meaning: p = FDR, genes = leading edge, NES sign = direction
            desc += (" These are preranked GSEA results: significance is FDR, genes are leading-edge genes, "
                     "NES > 0 = enriched at the top of the ranking, NES < 0 = at the bottom.")
        prompt = f"""This is a {desc}.

For these enrichment results with top terms: {top_terms[:5]}

Provide 2-3 sentences explaining what this plot reveals about this specific data."""

        try:
            return complete_text(self.llm, prompt) or "Interpretation unavailable."
        except Exception:
            return "Interpretation unavailable."


    def _compute_term_similarity_matrix(self, df: pd.DataFrame, n_terms: int = 30) -> Tuple[
        np.ndarray, List[str], pd.DataFrame]:
        """Compute Jaccard similarity matrix between terms based on gene overlap"""
        if 'adjusted_p_value' in df.columns:
            df_top = df.nsmallest(n_terms, 'adjusted_p_value').copy()
        else:
            df_top = df.head(n_terms).copy()

        terms = df_top['term'].tolist()
        n = len(terms)
        sim_matrix = np.zeros((n, n))

        for i in range(n):
            genes_i = set(df_top.iloc[i].get('genes', []) or [])
            for j in range(n):
                if i == j:
                    sim_matrix[i, j] = 1.0
                else:
                    genes_j = set(df_top.iloc[j].get('genes', []) or [])
                    if genes_i and genes_j:
                        intersection = len(genes_i & genes_j)
                        union = len(genes_i | genes_j)
                        sim_matrix[i, j] = intersection / union if union > 0 else 0

        return sim_matrix, terms, df_top

    keyword_note = ""   # set when enrichment mode had to fall back to frequency (shown under the plot)

    @staticmethod
    def _libraries(df: pd.DataFrame) -> List[str]:
        return list(df["library"].dropna().unique()) if "library" in df.columns else []

    def _cluster_keywords(self, terms: List[str], df: pd.DataFrame,
                          keyword_params: Optional[Dict] = None) -> List[Tuple[str, float]]:
        """Keywords of one cluster (cluster_keywords), background = the libraries in df."""
        words, _, note = cluster_keywords(terms, self._libraries(df), keyword_params)
        if note:
            self.keyword_note = note
        return words

    def _cluster_name(self, terms: List[str], df: pd.DataFrame, keyword_params: Optional[Dict] = None,
                      fallback: str = "") -> str:
        """The cluster label in every plot and in the report's cluster table: the top 2 keywords."""
        return " / ".join(w.title() for w, _ in self._cluster_keywords(terms, df, keyword_params)[:2]) or fallback


    def render_dendrogram(self, df: pd.DataFrame, n_terms: int = 25, method: str = "average",
                          font_size: int = 10, tree_scale: float = 0.3,
                          dot_size: int = 12, keyword_params: Optional[Dict] = None) -> go.Figure:
        """
        Hierarchical Clustering Dendrogram with AUTOMATIC cluster detection.

        Clusters are determined by the hierarchical structure using distance threshold,
        NOT by a user-specified number.

        Layout (left to right):
        1. Tree (compressed via tree_scale)
        2. Colored cluster backgrounds
        3. Dots (colored by p-value, sized by gene count)
        4. Term labels
        5. Cluster name labels (right side)
        6. Legends (far right)

        Full interactivity enabled (zoom, pan, hover, etc.)
        """
        # Prepare data
        if 'adjusted_p_value' in df.columns:
            df_subset = df.nsmallest(n_terms, 'adjusted_p_value').copy()
        else:
            df_subset = df.head(n_terms).copy()

        if 'genes' not in df_subset.columns:
            return None

        df_subset['gene_count'] = df_subset['genes'].apply(lambda x: len(x) if isinstance(x, list) else 0)
        df_subset['-log10p'] = -np.log10(df_subset['adjusted_p_value'].replace(0, np.finfo(float).tiny))
        is_gsea = 'nes' in df_subset.columns
        p_lbl = "-log10(FDR)" if is_gsea else "-log10(p)"
        nes_by_term = dict(zip(df_subset['term'], df_subset['nes'])) if is_gsea else {}

        # Compute similarity matrix
        sim_matrix, terms, df_top = self._compute_term_similarity_matrix(df_subset, len(df_subset))

        if len(terms) < 3:
            return None

        n_terms_plot = len(terms)

        # Convert to distance and do hierarchical clustering
        dist_matrix = 1 - sim_matrix
        np.fill_diagonal(dist_matrix, 0)
        dist_matrix = (dist_matrix + dist_matrix.T) / 2
        condensed = squareform(dist_matrix, checks=False)
        condensed = np.nan_to_num(condensed, nan=0.5)
        condensed = np.clip(condensed, 0, 1)

        Z = linkage(condensed, method=method)

        # Get leaf order from dendrogram
        order = leaves_list(Z)

        # === CLUSTER BASED ON MAXCLUST - gives balanced leaf-based clusters ===
        # Automatically determine number of clusters based on data size
        # Target: ~5 terms per cluster on average
        target_clusters = max(2, min(8, n_terms_plot // 5))

        # Use fcluster with maxclust criterion - this cuts the tree to get exactly N clusters
        # This groups terms by their hierarchical similarity, giving balanced clusters
        clusters = fcluster(Z, t=target_clusters, criterion='maxclust')
        n_clusters_auto = len(set(clusters))

        # Reorder everything by dendrogram leaf order
        terms_ordered = [terms[i] for i in order]
        clusters_ordered = [clusters[i] for i in order]

        term_to_data = {row['term']: row for _, row in df_top.iterrows()}
        gene_counts = [term_to_data.get(t, {}).get('gene_count', 5) for t in terms_ordered]
        log_pvals = [term_to_data.get(t, {}).get('-log10p', 1) for t in terms_ordered]

        # Cluster colors (pastel)
        cluster_colors = [
            '#FFB3BA', '#BAFFC9', '#BAE1FF', '#FFFFBA', '#FFDFBA',
            '#E0BBE4', '#FEC8D8', '#D4F0F0', '#CCE2CB', '#B6CFB6',
            '#F0E68C', '#DDA0DD', '#87CEEB', '#98FB98', '#FFA07A'
        ]

        # Build cluster ranges - track CONTIGUOUS segments for each cluster
        # A cluster may have multiple non-contiguous segments due to dendrogram ordering
        cluster_segments = []  # List of (cluster_id, start_y, end_y, indices)

        current_cluster = clusters_ordered[0]
        segment_start = 0
        segment_indices = [0]

        for i in range(1, len(clusters_ordered)):
            if clusters_ordered[i] == current_cluster:
                # Same cluster, extend segment
                segment_indices.append(i)
            else:
                # Different cluster, save current segment and start new one
                cluster_segments.append({
                    'cluster_id': current_cluster,
                    'min_y': segment_start,
                    'max_y': i - 1,
                    'indices': segment_indices
                })
                current_cluster = clusters_ordered[i]
                segment_start = i
                segment_indices = [i]

        # Save final segment
        cluster_segments.append({
            'cluster_id': current_cluster,
            'min_y': segment_start,
            'max_y': len(clusters_ordered) - 1,
            'indices': segment_indices
        })

        # Count unique visual segments (this is what user sees)
        n_visual_clusters = len(cluster_segments)

        # === FIXED X POSITIONS (proportional to plot width) ===
        TREE_END = 25 * tree_scale  # Tree takes 0 to TREE_END
        DOT_X = 30  # Dots at fixed position
        LABEL_X = 35  # Labels start here
        CLUSTER_LABEL_X = 90  # Cluster names on right

        # Create figure
        fig = go.Figure()

        # === 1. CLUSTER BACKGROUND RECTANGLES (using segments) ===
        for seg in cluster_segments:
            c = seg['cluster_id']
            color = cluster_colors[(c - 1) % len(cluster_colors)]
            fig.add_shape(
                type='rect',
                x0=0, x1=CLUSTER_LABEL_X - 2,
                y0=seg['min_y'] - 0.45, y1=seg['max_y'] + 0.45,
                fillcolor=color,
                opacity=0.3,
                line=dict(width=1, color=color),
                layer='below'
            )

        # === 2. DENDROGRAM TREE ===
        dendro = dendrogram(Z, orientation='left', no_plot=True, labels=list(range(len(terms))))

        icoord = np.array(dendro['icoord'])
        dcoord = np.array(dendro['dcoord'])

        if len(icoord) > 0:
            # Scale y coordinates to match term positions (0 to n_terms-1)
            y_min, y_max = icoord.min(), icoord.max()
            y_range = y_max - y_min if y_max > y_min else 1

            # Scale x (distance) coordinates
            d_max = dcoord.max() if dcoord.max() > 0 else 1

            for i in range(len(icoord)):
                y_coords = [(y - y_min) / y_range * (n_terms_plot - 1) for y in icoord[i]]
                x_coords = [TREE_END * (1 - d / d_max) for d in dcoord[i]]

                fig.add_trace(go.Scatter(
                    x=x_coords,
                    y=y_coords,
                    mode='lines',
                    line=dict(color='#333333', width=1.2),
                    hoverinfo='skip',
                    showlegend=False
                ))

        # === 3. DOTS (colored by p-value, sized by gene count) ===
        max_genes = max(gene_counts) if gene_counts else 1
        min_genes = min(gene_counts) if gene_counts else 1

        node_sizes = [dot_size + 8 * ((g - min_genes) / max(1, max_genes - min_genes)) for g in gene_counts]

        fig.add_trace(go.Scatter(
            x=[DOT_X] * n_terms_plot,
            y=list(range(n_terms_plot)),
            mode='markers',
            marker=dict(
                size=node_sizes,
                color=log_pvals,
                colorscale='Reds',
                cmin=min(log_pvals) if log_pvals else 0,
                cmax=max(log_pvals) if log_pvals else 5,
                colorbar=dict(
                    title=dict(text=p_lbl, font=dict(size=font_size, color='black')),
                    x=1.02,
                    len=0.4,
                    y=0.8,
                    thickness=12,
                    tickfont=dict(size=font_size - 1, color='black')
                ),
                line=dict(width=0.5, color='black')
            ),
            hovertext=[f"{t}<br>{'Leading-edge genes' if is_gsea else 'Genes'}: {g}<br>{p_lbl}: {p:.2f}"
                       + (f"<br>NES: {nes_by_term[t]:+.2f}" if t in nes_by_term else "")
                       for t, g, p in zip(terms_ordered, gene_counts, log_pvals)],
            hoverinfo='text',
            showlegend=False
        ))

        # === 4. TERM LABELS ===
        for i, term in enumerate(terms_ordered):
            label = term[:50] + '...' if len(term) > 50 else term
            fig.add_annotation(
                x=LABEL_X, y=i,
                text=label,
                showarrow=False,
                font=dict(size=font_size, color='black'),
                xanchor='left',
                yanchor='middle'
            )

        # === 5. CLUSTER NAME LABELS (right side with connecting line) ===
        for seg in cluster_segments:
            c = seg['cluster_id']
            color = cluster_colors[(c - 1) % len(cluster_colors)]
            mid_y = (seg['min_y'] + seg['max_y']) / 2

            # Extract keywords for cluster name
            cluster_terms = [terms_ordered[i] for i in seg['indices']]
            name = self._cluster_name(cluster_terms, df, keyword_params, f"Cluster {c}")

            # Vertical line marking cluster extent
            fig.add_shape(
                type='line',
                x0=CLUSTER_LABEL_X - 5, x1=CLUSTER_LABEL_X - 5,
                y0=seg['min_y'] - 0.3, y1=seg['max_y'] + 0.3,
                line=dict(color=color, width=3)
            )

            # Cluster name label - ALL TEXT BLACK
            fig.add_annotation(
                x=CLUSTER_LABEL_X, y=mid_y,
                text=f"<b>{name}</b>",
                showarrow=False,
                font=dict(size=font_size, color='black'),
                bgcolor=color,
                bordercolor='black',
                borderwidth=1,
                borderpad=3,
                xanchor='left',
                yanchor='middle'
            )

        # === 6. SIZE LEGEND (Gene Count) - ALL TEXT BLACK ===
        legend_y_base = -2

        fig.add_annotation(
            x=DOT_X, y=legend_y_base,
            text="<b>Gene Count:</b>",
            showarrow=False,
            font=dict(size=font_size, color='black'),
            xanchor='left'
        )

        legend_values = [min_genes, (min_genes + max_genes) // 2, max_genes]
        legend_sizes_display = [dot_size, dot_size + 4, dot_size + 8]

        for i, (val, sz) in enumerate(zip(legend_values, legend_sizes_display)):
            x_pos = DOT_X + 15 + i * 12
            fig.add_trace(go.Scatter(
                x=[x_pos], y=[legend_y_base],
                mode='markers+text',
                marker=dict(size=sz, color='#d9534f', line=dict(width=0.5, color='black')),
                text=[str(val)],
                textposition='bottom center',
                textfont=dict(size=font_size - 1, color='black'),
                hoverinfo='skip',
                showlegend=False
            ))

        # === LAYOUT - FULL INTERACTIVITY ENABLED ===
        fig.update_layout(
            title=dict(
                text=f"Hierarchical Clustering Dendrogram ({n_visual_clusters} clusters shown)",
                font=dict(size=14, color='black')
            ),
            height=max(450, n_terms_plot * 22 + 80),
            width=950,
            plot_bgcolor='white',
            paper_bgcolor='white',
            showlegend=False,
            margin=dict(l=20, r=120, t=50, b=60),
            # Full interactivity - removed fixedrange
            xaxis=dict(
                range=[-2, 105],
                showticklabels=False,
                showgrid=False,
                zeroline=False,
                showline=False
            ),
            yaxis=dict(
                range=[-3.5, n_terms_plot - 0.5],
                showticklabels=False,
                showgrid=False,
                zeroline=False,
                showline=False
            ),
            # Enable modebar with all tools
            modebar=dict(
                bgcolor='rgba(255,255,255,0.8)',
                color='black',
                activecolor='#2563eb'
            )
        )

        # Enable all interactive features
        config = {
            'displayModeBar': True,
            'displaylogo': False,
            'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'eraseshape'],
            'scrollZoom': True
        }

        return fig

    def render_dendrogram_with_clusters(self, df: pd.DataFrame, n_terms: int = 25, method: str = "average",
                                        font_size: int = 10, tree_scale: float = 0.3,
                                        dot_size: int = 12,
                                        keyword_params: Optional[Dict] = None) -> Tuple[Optional[go.Figure], Dict, Dict]:
        """
        Wrapper that returns both figure and cluster data for expanders.
        Clusters are automatically detected from hierarchical structure.
        """
        # Prepare data
        if 'adjusted_p_value' in df.columns:
            df_subset = df.nsmallest(n_terms, 'adjusted_p_value').copy()
        else:
            df_subset = df.head(n_terms).copy()

        if 'genes' not in df_subset.columns or len(df_subset) < 3:
            return None, {}, {}

        df_subset['gene_count'] = df_subset['genes'].apply(lambda x: len(x) if isinstance(x, list) else 0)
        df_subset['-log10p'] = -np.log10(df_subset['adjusted_p_value'].replace(0, np.finfo(float).tiny))

        # Compute similarity matrix
        sim_matrix, terms, df_top = self._compute_term_similarity_matrix(df_subset, len(df_subset))

        if len(terms) < 3:
            return None, {}, {}

        # Convert to distance
        dist_matrix = 1 - sim_matrix
        np.fill_diagonal(dist_matrix, 0)
        dist_matrix = (dist_matrix + dist_matrix.T) / 2
        condensed = squareform(dist_matrix, checks=False)
        condensed = np.nan_to_num(condensed, nan=0.5)
        condensed = np.clip(condensed, 0, 1)

        # Linkage and AUTOMATIC clustering
        Z = linkage(condensed, method=method)
        order = leaves_list(Z)

        # Same cut as render_dendrogram, so the cluster lists match the drawn clusters
        clusters = fcluster(Z, t=max(2, min(8, len(terms) // 5)), criterion='maxclust')

        # Reorder data according to dendrogram leaves
        terms_ordered = [terms[i] for i in order]
        clusters_ordered = [clusters[i] for i in order]

        # Build cluster_ranges
        cluster_ranges = {}
        for i, c in enumerate(clusters_ordered):
            if c not in cluster_ranges:
                cluster_ranges[c] = {'indices': []}
            cluster_ranges[c]['indices'].append(i)

        # Build cluster data for expanders with descriptive names
        cluster_term_data = {}
        cluster_names = {}
        for c, info in cluster_ranges.items():
            term_list = [terms_ordered[i] for i in info['indices']]
            cluster_term_data[c] = term_list

            cluster_names[c] = self._cluster_name(term_list, df, keyword_params, f"Cluster {c}")

        # Render the figure using the main method
        fig = self.render_dendrogram(df, n_terms=n_terms, method=method,
                                     font_size=font_size, tree_scale=tree_scale, dot_size=dot_size,
                                     keyword_params=keyword_params)

        return fig, cluster_term_data, cluster_names

    # ========================================================================
    # FIXED ENRICHMENT MAP - Smaller nodes, smaller hulls, category names above
    # ========================================================================


    def render_upset_plot(self, df: pd.DataFrame, n_terms: int = 8,
                          bar_color: str = "#1a1a2e", dot_color: str = "#16213e",
                          line_color: str = "#888888", font_size: int = 10) -> go.Figure:
        """
        FIXED UpSet Plot:
        - Proper intersection calculation (more terms = more potential intersections)
        - Much smaller bars
        - Main emphasis on dot matrix
        - Increased figure height
        - All black letters

        Parameters:
        -----------
        line_color : str
            Color for connecting lines between dots (default grey "#888888")
        font_size : int
            Base font size for labels (default 10)
        """
        if 'adjusted_p_value' in df.columns:
            df_top = df.nsmallest(n_terms, 'adjusted_p_value').copy()
        else:
            df_top = df.head(n_terms).copy()

        # Get gene sets
        term_genes = {}
        for _, row in df_top.iterrows():
            genes = row.get('genes', []) or []
            if genes:
                term_name = row['term']
                # Wrap long names after ~20 characters
                if len(term_name) > 20:
                    words = term_name.split()
                    lines = []
                    current_line = ""
                    for word in words:
                        if len(current_line) + len(word) + 1 <= 20:
                            current_line = current_line + " " + word if current_line else word
                        else:
                            if current_line:
                                lines.append(current_line)
                            current_line = word
                    if current_line:
                        lines.append(current_line)
                    term_name = "<br>".join(lines)
                term_genes[term_name] = set(genes)

        if len(term_genes) < 2:
            return None

        terms = list(term_genes.keys())

        # Compute ALL intersections properly
        # For each gene, find which terms contain it
        all_genes = set()
        for genes in term_genes.values():
            all_genes.update(genes)

        gene_memberships = {}
        for gene in all_genes:
            membership = frozenset([t for t in terms if gene in term_genes[t]])
            if membership not in gene_memberships:
                gene_memberships[membership] = []
            gene_memberships[membership].append(gene)

        # Convert to intersections list
        intersections = []
        for membership, genes in gene_memberships.items():
            if membership:  # Skip empty membership
                intersections.append({
                    'terms': membership,
                    'count': len(genes),
                    'genes': genes
                })

        # Sort by count and take top 25
        intersections.sort(key=lambda x: x['count'], reverse=True)
        intersections = intersections[:25]

        if not intersections:
            return None

        # Create figure with subplots - EMPHASIS ON DOTPLOT (larger ratio)
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.35, 0.65],  # Smaller bars, larger dotplot
            vertical_spacing=0.05,
            shared_xaxes=True
        )

        # === BAR CHART - SMALLER BARS ===
        x_pos = list(range(len(intersections)))
        counts = [inter['count'] for inter in intersections]

        fig.add_trace(
            go.Bar(
                x=x_pos,
                y=counts,
                marker_color=bar_color,
                width=0.3,  # Smaller bars
                hovertemplate='%{y} genes<extra></extra>'
            ),
            row=1, col=1
        )

        # === DOT MATRIX ===
        dot_inactive = '#e0e0e0'
        dot_size_active = 14
        dot_size_inactive = 5
        # Use the line_color parameter for connecting lines

        for i, inter in enumerate(intersections):
            for j, term in enumerate(terms):
                y_pos = j * 3.0  # MORE spacing between term rows

                if term in inter['terms']:
                    # Active dot
                    fig.add_trace(go.Scatter(
                        x=[i], y=[y_pos],
                        mode='markers',
                        marker=dict(size=dot_size_active, color=dot_color, line=dict(width=1, color='black')),
                        showlegend=False, hoverinfo='skip'
                    ), row=2, col=1)
                else:
                    # Inactive dot
                    fig.add_trace(go.Scatter(
                        x=[i], y=[y_pos],
                        mode='markers',
                        marker=dict(size=dot_size_inactive, color=dot_inactive),
                        showlegend=False, hoverinfo='skip'
                    ), row=2, col=1)

            # Connect active dots with GREY lines
            terms_in_inter = [t for t in terms if t in inter['terms']]
            if len(terms_in_inter) > 1:
                y_vals = sorted([terms.index(t) * 3.0 for t in terms_in_inter])
                fig.add_trace(go.Scatter(
                    x=[i, i],
                    y=[min(y_vals), max(y_vals)],
                    mode='lines',
                    line=dict(color=line_color, width=2),  # Customizable line color
                    showlegend=False, hoverinfo='skip'
                ), row=2, col=1)

        # Calculate dynamic height - INCREASED for more spacing
        matrix_height = max(400, len(terms) * 70)  # More height for spacing
        total_height = 250 + matrix_height

        fig.update_layout(
            title=dict(text="Gene Set Intersections (UpSet Plot)", font=dict(color='black', size=font_size + 4)),
            height=total_height,
            showlegend=False,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(color='black', size=font_size),
            margin=dict(l=180)  # More space for term names
        )

        fig.update_yaxes(
            title_text="Intersection Size",
            row=1, col=1,
            tickfont=dict(color='black', size=font_size),
            title_font=dict(color='black', size=font_size)
        )
        fig.update_yaxes(
            ticktext=terms,
            tickvals=[j * 3.0 for j in range(len(terms))],  # Match new spacing
            tickfont=dict(size=font_size, color='black'),
            title_text="",
            row=2, col=1,
            range=[-1.5, (len(terms) - 1) * 3.0 + 1.5]  # Adjusted range
        )
        fig.update_xaxes(showticklabels=False, row=1, col=1)
        fig.update_xaxes(showticklabels=False, row=2, col=1)

        return fig

    # ========================================================================
    # FIXED SIMILARITY CLUSTERS - SimplifyEnrichment style with word clouds
    # ========================================================================

    # --- word-cloud geometry helpers (used only by render_similarity_clusters) ---
    # Plotly exposes no text-measurement API, so word packing is driven by an estimate of
    # bold sans-serif glyph width. It deliberately OVER-estimates: a word that under-runs
    # its slot looks fine, a word that over-runs collides with its neighbour.
    _SIM_CHAR_W = 0.67      # glyph width as a fraction of font size
    _SIM_LINE_H = 1.32      # line height as a fraction of font size
    _SIM_WORD_GAP = 0.42    # gap before a word, as a fraction of THAT word's font size

    @staticmethod
    def _sim_segments(clusters_ordered):
        """[(cluster_id, first_row, last_row), ...] - contiguous blocks only, so every
        colour band maps to exactly one word box and one connector."""
        segs, start = [], 0
        for i in range(1, len(clusters_ordered) + 1):
            if i == len(clusters_ordered) or clusters_ordered[i] != clusters_ordered[start]:
                segs.append((clusters_ordered[start], start, i - 1))
                start = i
        return segs

    @staticmethod
    def _sim_slots(segments, n, gap=0.45, min_h=2.0):
        """Proportional, gapped, NON-OVERLAPPING vertical slots for the word boxes.

        The previous implementation used max(cluster_height * 0.7, 3.0); that 3.0 floor
        made a small cluster's box taller than its own span, so neighbouring boxes
        overlapped and one cluster's words were drawn on top of another cluster's box -
        which is what made word colours look mismatched with the cluster bar.
        """
        k = len(segments)
        sizes = [max(1, e - s + 1) for _, s, e in segments]
        avail = (n - 1) - gap * (k - 1)
        h = [max(min_h, avail * s / sum(sizes)) for s in sizes]
        if sum(h) > avail:
            f = avail / sum(h)
            h = [x * f for x in h]
        y = ((n - 1) - (sum(h) + gap * (k - 1))) / 2
        out = []
        for hi in h:
            out.append((y, y + hi))
            y += hi + gap
        return out

    def _sim_pack_words(self, words, box_w_px, box_h_px, base_font, pad=0.90):
        """Flow words into centred rows inside a box, shrinking until the block fits.

        Returns [(cx_frac, cy_frac, word, font_px, span)] as 0..1 fractions of the box.
        No overlap is possible by construction: a row never exceeds the usable width and
        rows are stacked by their own heights.
        """
        if not words:
            return []
        fmax, fmin = words[0][1], words[-1][1]
        spans = [(f - fmin) / ((fmax - fmin) or 1) for _, f in words]
        usable_w, usable_h = box_w_px * pad, box_h_px * pad
        pool = list(zip([w for w, _ in words], spans))

        while pool:
            scale = 1.0
            for _ in range(14):
                sizes = [max(7.0, (base_font + 6 * sp) * scale) for _, sp in pool]
                widths = [self._SIM_CHAR_W * s * len(w) for (w, _), s in zip(pool, sizes)]
                if max(widths) > usable_w:
                    scale *= 0.85
                    continue
                gaps = [self._SIM_WORD_GAP * s for s in sizes]
                rows, cur, cur_w = [], [], 0.0
                for i, wpx in enumerate(widths):
                    add = wpx if not cur else wpx + gaps[i]
                    if cur and cur_w + add > usable_w:
                        rows.append(cur); cur, cur_w = [i], wpx
                    else:
                        cur.append(i); cur_w += add
                if cur:
                    rows.append(cur)
                row_h = [self._SIM_LINE_H * max(sizes[i] for i in r) for r in rows]
                if sum(row_h) <= usable_h:
                    out, y = [], (box_h_px - sum(row_h)) / 2
                    for r, rh in zip(rows, row_h):
                        rw = sum(widths[i] for i in r) + sum(gaps[i] for i in r[1:])
                        x = (box_w_px - rw) / 2
                        for k, i in enumerate(r):
                            if k:
                                x += gaps[i]
                            out.append(((x + widths[i] / 2) / box_w_px,
                                        (y + rh / 2) / box_h_px,
                                        pool[i][0], sizes[i], pool[i][1]))
                            x += widths[i]
                        y += rh
                    return out
                scale *= 0.86
            pool = pool[:-1]        # cannot fit even shrunk - drop the rarest word
        return []

    def render_similarity_clusters(self, df: pd.DataFrame, n_terms: int = 50, n_clusters: int = 8,
                                   width: int = 1200, height: int = 650,
                                   word_font_size: int = 12,
                                   heatmap_palette: str = "Reds",
                                   max_words: int = 10,
                                   lock_view: bool = True,
                                   keyword_params: Optional[Dict] = None) -> Optional[go.Figure]:
        """
        Similarity Clusters (SimplifyEnrichment style) on ONE shared coordinate system.

        The heatmap, cluster colour bar, connectors, word boxes, the words themselves AND
        the similarity legend are all drawn on the single x/y axis pair, so they move as a
        rigid unit and cannot drift apart.

        Previous implementation used three axis pairs (x/y, x2/y2, x3/y3). The heatmap
        autoranged from its trace data while x2/y2 and x3/y3 set BOTH `range` and
        `autorange` - `autorange` wins, and those axes carried no traces (shapes and
        annotations do not drive autorange), so they fell back to an arbitrary scale
        unrelated to the heatmap. Any resize or autoscale pulled the panels apart and
        broke the connectors.

        Parameters
        ----------
        word_font_size : int   base font size for keywords (scaled up by frequency)
        heatmap_palette : str  "Reds", "Viridis", "Blues", "YlOrRd", ...
        max_words : int        maximum keywords per cluster box; the packer will use fewer
                               if they do not fit
        lock_view : bool       True disables zoom/pan. Plotly font sizes are in PIXELS with
                               no data-unit option, so zooming out shrinks the boxes while
                               the words stay put and they collide. Locking the view is the
                               only way to keep the packing valid without custom JS.
        """
        from plotly.colors import sample_colorscale

        sim_matrix, terms, df_top = self._compute_term_similarity_matrix(df, n_terms)
        if len(terms) < 3:
            return None

        dist = 1 - sim_matrix
        np.fill_diagonal(dist, 0)
        dist = (dist + dist.T) / 2
        condensed = np.clip(np.nan_to_num(squareform(dist, checks=False), nan=0.5), 0, 1)

        Z = linkage(condensed, method='average')
        clusters = fcluster(Z, n_clusters, criterion='maxclust')
        order = leaves_list(Z)

        sim_ord = sim_matrix[order][:, order]
        terms_ord = [terms[i] for i in order]
        clus_ord = [clusters[i] for i in order]
        n = len(terms_ord)

        muted_colors = [
            '#c44e52', '#55a868', '#4c72b0', '#8172b3', '#ccb974',
            '#64b5cd', '#dd8452', '#da8bc3', '#8c8c8c', '#937860',
            '#6acc64', '#d65f5f', '#6b8ba4', '#a079bf', '#b5a14a'
        ]

        def _rgb(hex_color):
            h = hex_color.lstrip('#')
            return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

        def _shade(hex_color, factor):
            r, g, b = _rgb(hex_color)
            return f'rgb({int(r * factor)},{int(g * factor)},{int(b * factor)})'

        segments = self._sim_segments(clus_ord)
        slots = self._sim_slots(segments, n)

        # --- geometry, in heatmap-column units so proportions hold for any n ---
        HM0, HM1 = -0.5, n - 0.5
        BAR0, BAR1 = n * 1.03, n * 1.08
        CON0, CON1 = n * 1.08, n * 1.34
        BOX0, BOX1 = n * 1.34, n * 1.94
        CB0, CB1 = n * 2.00, n * 2.05
        X_MAX = n * 2.28

        # data units -> pixels, so text packing is decided in the unit fonts use
        px_x = max(1.0, (width - 38)) / (X_MAX - HM0)
        px_y = max(1.0, (height - 88)) / max(1, n)

        fig = go.Figure()

        fig.add_trace(go.Heatmap(
            z=sim_ord, x=list(range(n)), y=list(range(n)),
            colorscale=heatmap_palette, zmin=0, zmax=1,
            showscale=False,          # the legend is drawn in data space below
            xaxis='x', yaxis='y',
            text=[[f"{terms_ord[i][:40]}<br>{terms_ord[j][:40]}<br>Similarity: {sim_ord[i, j]:.3f}"
                   for j in range(n)] for i in range(n)],
            hovertemplate='%{text}<extra></extra>',
        ))

        for _, s, e in segments[:-1]:
            fig.add_shape(type='line', xref='x', yref='y', x0=HM0, x1=HM1,
                          y0=e + 0.5, y1=e + 0.5, line=dict(color='black', width=1))
            fig.add_shape(type='line', xref='x', yref='y', y0=HM0, y1=HM1,
                          x0=e + 0.5, x1=e + 0.5, line=dict(color='black', width=1))

        for (cid, s, e), (by0, by1) in zip(segments, slots):
            color = muted_colors[(cid - 1) % len(muted_colors)]
            band0, band1 = s - 0.5, e + 0.5
            r, g, b = _rgb(color)

            fig.add_shape(type='rect', xref='x', yref='y', layer='above',
                          x0=BAR0, x1=BAR1, y0=band0, y1=band1,
                          fillcolor=color, line=dict(width=0))
            fig.add_shape(type='path', xref='x', yref='y', layer='below',
                          path=(f"M {CON0},{band0} L {CON1},{by0} "
                                f"L {CON1},{by1} L {CON0},{band1} Z"),
                          fillcolor='rgba(0,0,0,0.06)', line=dict(color='#BBBBBB', width=1))
            fig.add_shape(type='rect', xref='x', yref='y', layer='below',
                          x0=BOX0, x1=BOX1, y0=by0, y1=by1,
                          fillcolor=f'rgba({r},{g},{b},0.10)',
                          line=dict(color=color, width=1.4))

            words = self._cluster_keywords([terms_ord[i] for i in range(s, e + 1)], df_top,
                                           {"max_words": max_words, **(keyword_params or {})})

            for fx, fy, word, fpx, span in self._sim_pack_words(
                    words, (BOX1 - BOX0) * px_x, (by1 - by0) * px_y, word_font_size):
                fig.add_annotation(
                    xref='x', yref='y',
                    x=BOX0 + fx * (BOX1 - BOX0), y=by0 + fy * (by1 - by0),
                    text=f"<b>{word}</b>", showarrow=False,
                    font=dict(size=fpx, color=_shade(color, 0.55 + 0.45 * span)),
                    xanchor='center', yanchor='middle')

        # --- similarity legend, drawn in DATA space so it travels with everything ---
        # Plotly's built-in colorbar= is positioned in PAPER coordinates and is therefore
        # structurally incapable of moving with the data, which is why it used to stay put.
        steps = 28
        cb_top, cb_bot = n * 0.30, n * 0.70
        try:
            cols = sample_colorscale(heatmap_palette, [i / (steps - 1) for i in range(steps)])
        except Exception:
            cols = sample_colorscale('Reds', [i / (steps - 1) for i in range(steps)])
        for i, col in enumerate(cols):
            y0 = cb_bot - (i / steps) * (cb_bot - cb_top)
            y1 = cb_bot - ((i + 1) / steps) * (cb_bot - cb_top)
            fig.add_shape(type='rect', xref='x', yref='y', layer='above',
                          x0=CB0, x1=CB1, y0=y0, y1=y1, fillcolor=col, line=dict(width=0))
        fig.add_shape(type='rect', xref='x', yref='y', layer='above',
                      x0=CB0, x1=CB1, y0=cb_top, y1=cb_bot,
                      fillcolor='rgba(0,0,0,0)', line=dict(color='#888888', width=1))
        fig.add_annotation(xref='x', yref='y', x=(CB0 + CB1) / 2, y=cb_top - n * 0.045,
                           text="Similarity", showarrow=False, xanchor='center',
                           yanchor='bottom', font=dict(size=11, color='black'))
        for frac, lab in ((0.0, '1.0'), (0.5, '0.5'), (1.0, '0.0')):
            fig.add_annotation(xref='x', yref='y', x=CB1 + n * 0.012,
                               y=cb_top + frac * (cb_bot - cb_top),
                               text=lab, showarrow=False, xanchor='left', yanchor='middle',
                               font=dict(size=9, color='black'))

        fig.update_layout(
            title=dict(text=f"Semantic Similarity Clustering ({n} terms, {len(segments)} clusters)",
                       font=dict(color='black', size=16), x=0.5, xanchor='center'),
            height=height, width=width,
            plot_bgcolor='white', paper_bgcolor='white',
            font=dict(color='black'), showlegend=False,
            margin=dict(t=60, b=28, l=18, r=20),
            dragmode=(False if lock_view else 'pan'),
            xaxis=dict(domain=[0, 1], range=[HM0, X_MAX], autorange=False,
                       fixedrange=lock_view, showticklabels=False, showgrid=False,
                       zeroline=False, constrain='domain'),
            yaxis=dict(domain=[0, 1], range=[n - 0.5, -0.5], autorange=False,
                       fixedrange=lock_view, showticklabels=False, showgrid=False,
                       zeroline=False, constrain='domain'),
        )
        return fig

    def render_similarity_clusters_with_data(self, df: pd.DataFrame, n_terms: int = 50, n_clusters: int = 8,
                                             width: int = 1100, height: int = 900,
                                             word_font_size: int = 12,
                                             heatmap_palette: str = "Reds",
                                             keyword_params: Optional[Dict] = None) -> Tuple[Optional[go.Figure], Dict]:
        """
        Wrapper that returns both figure and cluster data for expanders.

        Parameters:
        -----------
        word_font_size : int
            Base font size for keywords inside word cloud boxes (default 12)
        heatmap_palette : str
            Color palette for similarity heatmap (default "Reds")
        """
        sim_matrix, terms, df_top = self._compute_term_similarity_matrix(df, n_terms)

        if len(terms) < 3:
            return None, {}

        # Cluster terms
        dist = 1 - sim_matrix
        np.fill_diagonal(dist, 0)
        dist = (dist + dist.T) / 2
        condensed = squareform(dist, checks=False)
        condensed = np.nan_to_num(condensed, nan=0.5)
        condensed = np.clip(condensed, 0, 1)

        Z = linkage(condensed, method='average')
        clusters = fcluster(Z, n_clusters, criterion='maxclust')
        order = leaves_list(Z)

        terms_ordered = [terms[i] for i in order]
        clusters_ordered = [clusters[i] for i in order]

        # Build cluster data for expanders with descriptive names
        cluster_term_data = {}
        cluster_names = {}
        for i, (term, c) in enumerate(zip(terms_ordered, clusters_ordered)):
            if c not in cluster_term_data:
                cluster_term_data[c] = []
            cluster_term_data[c].append(term)

        # Generate descriptive names for each cluster
        for c, term_list in cluster_term_data.items():
            cluster_names[c] = self._cluster_name(term_list, df_top, keyword_params, f"Cluster {c}")

        # Render the figure with heatmap_palette
        fig = self.render_similarity_clusters(df, n_terms=n_terms, n_clusters=n_clusters,
                                              width=width, height=height, word_font_size=word_font_size,
                                              heatmap_palette=heatmap_palette, keyword_params=keyword_params)

        return fig, cluster_term_data, cluster_names

    # ========================================================================
    # FIXED CNETPLOT - Black letters, triangles for clusters, grouped colors
    # ========================================================================


    def render_cnetplot(self, df: pd.DataFrame, n_terms: int = 25, n_clusters: int = 5,
                        show_genes: bool = True, max_genes: int = 50, font_size: int = 10,
                        show_labels: bool = True, keyword_params: Optional[Dict] = None) -> go.Figure:
        """
        FIXED Concept Network Plot:
        - All black letters
        - Triangle markers for cluster nodes (not circles)
        - Same color nodes grouped closer together
        - max_genes: maximum genes to show per cluster
        """
        sim_matrix, terms, df_top = self._compute_term_similarity_matrix(df, n_terms)

        if len(terms) < 3:
            return None

        # Cluster terms
        dist = 1 - sim_matrix
        np.fill_diagonal(dist, 0)
        dist = (dist + dist.T) / 2
        condensed = squareform(dist, checks=False)
        condensed = np.nan_to_num(condensed, nan=0.5)
        Z = linkage(condensed, method='average')
        clusters = fcluster(Z, n_clusters, criterion='maxclust')

        # Build cluster info
        cluster_info = {}
        term_to_cluster = {}
        term_to_data = {row['term']: row for _, row in df_top.iterrows()}

        for term, c in zip(terms, clusters):
            if c not in cluster_info:
                cluster_info[c] = {'terms': [], 'all_genes': set()}
            cluster_info[c]['terms'].append(term)
            term_to_cluster[term] = c

            if term in term_to_data:
                genes = term_to_data[term].get('genes', []) or []
                cluster_info[c]['all_genes'].update(genes)

        # Get keywords for cluster names
        # Limit genes per cluster based on max_genes
        genes_per_cluster = max(1, max_genes // max(len(cluster_info), 1))
        for c in cluster_info:
            cluster_info[c]['name'] = self._cluster_name(cluster_info[c]['terms'], df_top, keyword_params,
                                                         f"Cluster {c}")
            cluster_info[c]['top_genes'] = list(cluster_info[c]['all_genes'])[:genes_per_cluster]

        # Create network
        G = nx.Graph()

        cluster_colors = px.colors.qualitative.Set1

        # Add cluster center nodes
        for c, info in cluster_info.items():
            G.add_node(
                f"cluster_{c}",
                node_type='cluster',
                name=info['name'],
                size=50,
                color=cluster_colors[(c - 1) % len(cluster_colors)],
                cluster=c,
                n_terms=len(info['terms'])
            )

        # Add term nodes
        for term in terms:
            c = term_to_cluster[term]
            row = term_to_data.get(term, {})
            pval = row.get('adjusted_p_value', 0.01) if isinstance(row, dict) else 0.01
            gene_count = len(row.get('genes', []) or []) if isinstance(row, dict) else 0

            G.add_node(
                term,
                node_type='term',
                cluster=c,
                pval=pval,
                gene_count=gene_count,
                color=cluster_colors[(c - 1) % len(cluster_colors)]
            )
            G.add_edge(f"cluster_{c}", term)

        # Add gene nodes
        if show_genes:
            for c, info in cluster_info.items():
                for gene in info['top_genes']:
                    G.add_node(
                        f"gene_{gene}",
                        node_type='gene',
                        name=gene,
                        cluster=c,
                        color=cluster_colors[(c - 1) % len(cluster_colors)]
                    )
                    G.add_edge(f"cluster_{c}", f"gene_{gene}")

        # Custom layout - group same-color nodes together
        # First, position cluster centers
        n_clusters_actual = len(cluster_info)
        cluster_positions = {}
        for i, c in enumerate(cluster_info.keys()):
            angle = 2 * np.pi * i / n_clusters_actual
            cluster_positions[f"cluster_{c}"] = (2 * np.cos(angle), 2 * np.sin(angle))

        # Position nodes around their cluster
        pos = {}
        for c, info in cluster_info.items():
            center = cluster_positions[f"cluster_{c}"]
            pos[f"cluster_{c}"] = center

            # Position terms around cluster
            n_nodes = len(info['terms']) + len(info['top_genes']) if show_genes else len(info['terms'])
            for j, term in enumerate(info['terms']):
                angle = 2 * np.pi * j / max(n_nodes, 1)
                radius = 0.8
                pos[term] = (center[0] + radius * np.cos(angle), center[1] + radius * np.sin(angle))

            # Position genes
            if show_genes:
                for k, gene in enumerate(info['top_genes']):
                    angle = 2 * np.pi * (len(info['terms']) + k) / max(n_nodes, 1)
                    radius = 1.0
                    pos[f"gene_{gene}"] = (center[0] + radius * np.cos(angle), center[1] + radius * np.sin(angle))

        # Apply spring layout to fine-tune but keep initial positions
        pos = nx.spring_layout(G, pos=pos, k=0.5, iterations=30, seed=42)

        fig = go.Figure()

        # Draw edges
        edge_x, edge_y = [], []
        for e in G.edges():
            x0, y0 = pos[e[0]]
            x1, y1 = pos[e[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(width=0.5, color='rgba(150,150,150,0.3)'),
            hoverinfo='skip',
            showlegend=False
        ))

        # Draw nodes by type
        # Gene nodes
        gene_nodes = [n for n, d in G.nodes(data=True) if d.get('node_type') == 'gene']
        if gene_nodes:
            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in gene_nodes],
                y=[pos[n][1] for n in gene_nodes],
                mode='markers+text' if show_labels else 'markers',
                marker=dict(
                    size=12,
                    color=[G.nodes[n]['color'] for n in gene_nodes],
                    symbol='circle',
                    line=dict(width=1, color='white')
                ),
                text=[G.nodes[n]['name'] for n in gene_nodes],
                textposition='top center',
                textfont=dict(size=font_size, color='black'),
                hovertemplate='<b>%{text}</b><extra></extra>',
                name='Genes',
                showlegend=True
            ))

        # Term nodes - RECTANGLES (squares)
        term_nodes = [n for n, d in G.nodes(data=True) if d.get('node_type') == 'term']
        if term_nodes:
            max_gc = max([G.nodes[n].get('gene_count', 1) for n in term_nodes]) or 1
            term_sizes = [max(10, min(25, 10 + 15 * (G.nodes[n].get('gene_count', 1) / max_gc))) for n in term_nodes]

            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in term_nodes],
                y=[pos[n][1] for n in term_nodes],
                mode='markers+text' if show_labels else 'markers',
                marker=dict(
                    size=term_sizes,
                    color=[G.nodes[n]['color'] for n in term_nodes],
                    symbol='square',  # RECTANGLES (squares)
                    line=dict(width=1, color='white')
                ),
                text=[n[:25] + '...' if len(n) > 25 else n for n in term_nodes] if show_labels else None,
                textposition='bottom center',
                textfont=dict(size=font_size - 1, color='black'),
                hovertemplate='<b>%{customdata}</b><extra></extra>',
                customdata=[n[:30] for n in term_nodes],
                name='Terms',
                showlegend=True
            ))

        # Cluster nodes - TRIANGLES
        cluster_nodes = [n for n, d in G.nodes(data=True) if d.get('node_type') == 'cluster']
        if cluster_nodes:
            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in cluster_nodes],
                y=[pos[n][1] for n in cluster_nodes],
                mode='markers+text',
                marker=dict(
                    size=35,
                    color=[G.nodes[n]['color'] for n in cluster_nodes],
                    symbol='triangle-up',  # TRIANGLES
                    line=dict(width=2, color='black')
                ),
                text=[G.nodes[n]['name'] for n in cluster_nodes],
                textposition='middle center',
                textfont=dict(size=font_size + 1, color='black'),  # BLACK text, scaled by font_size
                hovertemplate='<b>%{text}</b><br>%{customdata} terms<extra></extra>',
                customdata=[G.nodes[n]['n_terms'] for n in cluster_nodes],
                name='Clusters',
                showlegend=True
            ))

        fig.update_layout(
            title=dict(text="Concept Network", font=dict(color='black')),
            height=700,
            showlegend=True,
            legend=dict(x=1.02, y=1, font=dict(color='black')),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(color='black')
        )

        return fig

    def render_cnetplot_with_clusters(self, df: pd.DataFrame, n_terms: int = 25, n_clusters: int = 5,
                                      max_genes: int = 50, font_size: int = 10,
                                      show_labels: bool = True,
                                      keyword_params: Optional[Dict] = None) -> Tuple[Optional[go.Figure], Dict]:
        """
        Wrapper that returns both figure and cluster data for expanders.
        """
        sim_matrix, terms, df_top = self._compute_term_similarity_matrix(df, n_terms)

        if len(terms) < 3:
            return None, {}

        # Cluster terms
        dist = 1 - sim_matrix
        np.fill_diagonal(dist, 0)
        dist = (dist + dist.T) / 2
        condensed = squareform(dist, checks=False)
        condensed = np.nan_to_num(condensed, nan=0.5)
        Z = linkage(condensed, method='average')
        clusters = fcluster(Z, n_clusters, criterion='maxclust')

        # Build cluster data for expanders with descriptive names
        cluster_term_data = {}
        cluster_names = {}
        for term, c in zip(terms, clusters):
            if c not in cluster_term_data:
                cluster_term_data[c] = []
            cluster_term_data[c].append(term)

        # Generate descriptive names for each cluster
        for c, term_list in cluster_term_data.items():
            cluster_names[c] = self._cluster_name(term_list, df_top, keyword_params, f"Cluster {c}")  # as on the plot

        # Render the figure
        fig = self.render_cnetplot(df, n_terms=n_terms, n_clusters=n_clusters, show_genes=True,
                                   max_genes=max_genes, font_size=font_size, show_labels=show_labels,
                                   keyword_params=keyword_params)

        return fig, cluster_term_data, cluster_names

    # ── GSEA plots ──

    def render_gsea_running_score(self, ranking: List[float], hits: List[int], title: str,
                                  nes: float, fdr: float, font_size: int = 12) -> go.Figure:
        """Classic GSEA plot: running enrichment score, gene-set hits, ranked metric."""
        scores = np.asarray(ranking, dtype=float)
        hit = np.zeros(len(scores))
        hit[hits] = 1
        weight = np.abs(scores) * hit
        res = np.cumsum(weight) / weight.sum() - np.cumsum(1 - hit) / (len(scores) - hit.sum())
        x = np.arange(len(scores))

        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.12, 0.28],
                            vertical_spacing=0.02)
        fig.add_trace(go.Scatter(x=x, y=res, mode="lines", line=dict(color="#2ca02c", width=2),
                                 hovertemplate="Rank %{x}<br>ES %{y:.3f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=np.repeat(hits, 3), y=np.tile([0, 1, None], len(hits)), mode="lines",
                                 line=dict(color="black", width=1), hoverinfo="skip"), row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=scores, mode="lines", fill="tozeroy", line=dict(color="#7f7f7f"),
                                 hovertemplate="Rank %{x}<br>Score %{y:.2f}<extra></extra>"), row=3, col=1)
        fig.update_layout(
            title=dict(text=f"{title}<br><sup>NES = {nes:.2f}, FDR = {fdr:.2e}</sup>",
                       font=dict(color="black", size=font_size + 2)),
            showlegend=False, height=480, paper_bgcolor="white", plot_bgcolor="white",
            font=dict(color="black", size=font_size), margin=dict(l=80, r=10, t=70, b=40),
        )
        fig.update_yaxes(automargin=True)
        fig.update_yaxes(title_text="Enrichment score", gridcolor="#eee", zerolinecolor="black",
                         color="black", row=1, col=1)
        fig.update_yaxes(showticklabels=False, showgrid=False, row=2, col=1)
        fig.update_yaxes(title_text="Ranked metric", gridcolor="#eee", color="black", row=3, col=1)
        fig.update_xaxes(title_text="Rank in ordered gene list", color="black", row=3, col=1)
        return fig
