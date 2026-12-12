"""Dashboard for the entity resolution warehouse.

Reads warehouse.duckdb (built by er_warehouse_final.ipynb) and shows what the
resolution run produced: the deduplicated product dimension, the stage funnel,
the price disagreement inside matched products, and the configuration comparison.

Run with:  streamlit run app.py
"""

import os
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

DATASET_LABELS = {
    "abt_buy": "Abt-Buy",
    "amazon_google": "Amazon-Google",
}
BAR_COLOR = "#3b6ea5"
MUTED_COLOR = "#b0b7bf"

st.set_page_config(page_title="Entity resolution warehouse", layout="wide")

st.markdown(
    """
    <style>
      #MainMenu, [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none;}
      .block-container {padding-top: 2.2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def warehouse_path() -> Path:
    """warehouse.duckdb next to this file, or the path in ER_WAREHOUSE_DB."""
    override = os.environ.get("ER_WAREHOUSE_DB")
    return Path(override) if override else Path(__file__).resolve().parent / "warehouse.duckdb"


DB_PATH = warehouse_path()

if not DB_PATH.exists():
    st.error(
        "warehouse.duckdb was not found next to app.py. Run er_warehouse_final.ipynb "
        "first so it builds the warehouse, or set ER_WAREHOUSE_DB to its location."
    )
    st.stop()


@st.cache_resource(show_spinner=False)
def get_connection(path: str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(path, read_only=True)


@st.cache_data(show_spinner=False)
def query(sql: str) -> pd.DataFrame:
    return get_connection(str(DB_PATH)).sql(sql).df()


@st.cache_data(show_spinner=False)
def query_params(sql: str, params: tuple) -> pd.DataFrame:
    return get_connection(str(DB_PATH)).execute(sql, list(params)).df()


def label(dataset: str) -> str:
    return DATASET_LABELS.get(dataset, dataset)


def thousands(value) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{int(value):,}"


def percent(value) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:.1f}%"


# --------------------------------------------------------------------------- #
# Headline numbers
# --------------------------------------------------------------------------- #

st.title("Entity resolution warehouse")
st.caption(
    "Two supplier catalogs resolved into one product dimension with pyJedAI. "
    "Every number below is read from warehouse.duckdb."
)

headline = query(
    """
    WITH src AS (
        SELECT dataset, count(*) AS source_records
        FROM staging.stg_product_record GROUP BY dataset
    ),
    gold AS (
        SELECT dataset, count(*) AS golden_products
        FROM dw.dim_product_golden GROUP BY dataset
    ),
    chosen AS (
        SELECT dataset, threshold, cluster_precision, cluster_recall, cluster_f1
        FROM dw.fact_er_run WHERE is_selected
    )
    SELECT src.dataset, src.source_records, gold.golden_products,
           src.source_records - gold.golden_products AS duplicates_resolved,
           round(100.0 * (1 - gold.golden_products * 1.0 / src.source_records), 1) AS shrink_pct,
           chosen.threshold, chosen.cluster_precision, chosen.cluster_recall, chosen.cluster_f1
    FROM src
    JOIN gold USING (dataset)
    JOIN chosen USING (dataset)
    ORDER BY src.dataset
    """
)

st.subheader("Headline numbers")

for _, row in headline.iterrows():
    st.markdown(f"**{label(row['dataset'])}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source records", thousands(row["source_records"]),
              help="Rows in staging.stg_product_record from both source systems.")
    c2.metric("Golden products", thousands(row["golden_products"]),
              help="Rows in dw.dim_product_golden: one per real product.")
    c3.metric("Duplicates resolved", thousands(row["duplicates_resolved"]),
              help="Source records minus golden products: records folded into another "
                   f"product, {percent(row['shrink_pct'])} of the catalog.")
    c4.metric("Cluster F1", f"{row['cluster_f1']:.4f}",
              help=f"Cluster-level F1 of the golden dimension at threshold "
                   f"{row['threshold']:.2f} (precision {row['cluster_precision']:.4f}, "
                   f"recall {row['cluster_recall']:.4f}).")

st.divider()

# --------------------------------------------------------------------------- #
# Stage funnel
# --------------------------------------------------------------------------- #

st.subheader("Stage funnel")
st.caption(
    "Pairs surviving each stage of the selected run, log scale. "
    "The percentage is the reduction against the previous stage."
)

funnel = query(
    """
    SELECT dataset, stage_order, stage_name, output_pairs, reduction_pct
    FROM dw.fact_er_stage
    ORDER BY dataset, stage_order
    """
)

fig, axes = plt.subplots(1, len(DATASET_LABELS), figsize=(11.5, 3.9))
axes = axes if hasattr(axes, "__len__") else [axes]
for ax, (dataset, part) in zip(axes, funnel.groupby("dataset")):
    part = part.sort_values("stage_order")
    positions = range(len(part))
    ax.bar(positions, part["output_pairs"], color=BAR_COLOR, width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(700, 4_000_000)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(part["stage_name"], rotation=28, ha="right", fontsize=8)
    ax.set_title(label(dataset), fontsize=10)
    ax.set_ylabel("pairs (log scale)", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for pos, value, reduction in zip(positions, part["output_pairs"], part["reduction_pct"]):
        text = f"{int(value):,}"
        if pd.notna(reduction) and reduction > 0:
            text += f"\n-{reduction:.0f}%"
        ax.text(pos, value * 1.25, text, ha="center", va="bottom", fontsize=7)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

with st.expander("Stage counts as a table"):
    table = funnel.copy()
    table["dataset"] = table["dataset"].map(label)
    st.dataframe(
        table.rename(columns={
            "dataset": "Dataset", "stage_order": "Order", "stage_name": "Stage",
            "output_pairs": "Pairs", "reduction_pct": "Reduction %",
        })[["Dataset", "Order", "Stage", "Pairs", "Reduction %"]],
        hide_index=True,
        use_container_width=True,
        column_config={
            "Pairs": st.column_config.NumberColumn(format="localized"),
            "Reduction %": st.column_config.NumberColumn(format="%.1f"),
        },
    )

st.divider()

# --------------------------------------------------------------------------- #
# Price gap inside matched products
# --------------------------------------------------------------------------- #

st.subheader("Price gap inside matched products")
st.caption(
    "Products built from two source records where the two systems disagree on the price. "
    "This is the duplicate that used to reach finance as two different prices."
)

gap = query(
    """
    SELECT dataset,
           count(*) AS matched_products,
           sum(CASE WHEN price_max > price_min THEN 1 ELSE 0 END) AS with_price_gap,
           round(avg(CASE WHEN price_max > price_min
                          THEN 100.0 * (price_max - price_min) / price_min END), 1) AS avg_gap_pct,
           round(max(100.0 * (price_max - price_min) / NULLIF(price_min, 0)), 1) AS max_gap_pct
    FROM dw.dim_product_golden
    WHERE n_records > 1 AND price_min > 0
    GROUP BY dataset
    ORDER BY dataset
    """
)

for _, row in gap.iterrows():
    st.markdown(f"**{label(row['dataset'])}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matched products with a price", thousands(row["matched_products"]),
              help="Golden products with two or more source records and a usable price.")
    c2.metric("With a price gap", thousands(row["with_price_gap"]),
              help="Of those, how many hold a higher and a lower price inside the product.")
    c3.metric("Average gap", percent(row["avg_gap_pct"]),
              help="Mean of (price max - price min) / price min over the products with a gap.")
    c4.metric("Largest gap", percent(row["max_gap_pct"]),
              help="Largest relative gap in the dataset.")

widest = query(
    """
    SELECT g.dataset, g.golden_key, g.canonical_title,
           round(g.price_min, 2) AS price_min,
           round(g.price_max, 2) AS price_max,
           round(100.0 * (g.price_max - g.price_min) / g.price_min, 1) AS gap_pct
    FROM dw.dim_product_golden g
    WHERE g.n_records > 1 AND g.price_min > 0 AND g.price_max > g.price_min
    ORDER BY gap_pct DESC
    LIMIT 10
    """
)

st.markdown("**Largest gaps**")
widest_show = widest.copy()
widest_show["dataset"] = widest_show["dataset"].map(label)
st.dataframe(
    widest_show.rename(columns={
        "dataset": "Dataset", "golden_key": "Golden key", "canonical_title": "Product",
        "price_min": "Low price", "price_max": "High price", "gap_pct": "Gap %",
    }),
    hide_index=True,
    use_container_width=True,
    column_config={
        "Low price": st.column_config.NumberColumn(format="%.2f"),
        "High price": st.column_config.NumberColumn(format="%.2f"),
        "Gap %": st.column_config.NumberColumn(format="%.1f"),
    },
)

st.divider()

# --------------------------------------------------------------------------- #
# Browse golden products
# --------------------------------------------------------------------------- #

st.subheader("Browse golden products")

search_col, dataset_col = st.columns([2, 1])
search = search_col.text_input("Search a product title or a golden key", "")
choice = dataset_col.selectbox(
    "Dataset",
    options=["Both"] + [label(d) for d in headline["dataset"]],
    index=0,
)

where = " WHERE 1 = 1"
params: list = []
if choice != "Both":
    where += " AND dataset = ?"
    params.append([k for k, v in DATASET_LABELS.items() if v == choice][0])
if search.strip():
    where += " AND (canonical_title ILIKE ? OR golden_key ILIKE ?)"
    like = f"%{search.strip()}%"
    params.extend([like, like])

total_matches = query_params(
    f"SELECT count(*) AS n FROM dw.dim_product_golden{where}", tuple(params)
)["n"].iloc[0]

browse = query_params(
    f"""
    SELECT dataset, golden_key, canonical_title, n_records, n_sources,
           round(price_min, 2) AS price_min, round(price_max, 2) AS price_max,
           round(max_similarity, 3) AS max_similarity
    FROM dw.dim_product_golden{where}
    ORDER BY dataset, n_records DESC, max_similarity DESC NULLS LAST
    LIMIT 500
    """,
    tuple(params),
)

shown = f"{len(browse):,} of {total_matches:,} golden products"
if total_matches > len(browse):
    shown += " (first 500, largest clusters first)"
st.caption(shown)

browse_show = browse.copy()
browse_show["dataset"] = browse_show["dataset"].map(label)
for column in ("price_min", "price_max"):
    browse_show[column] = browse_show[column].map(
        lambda value: "" if pd.isna(value) else f"{value:,.2f}"
    )
st.dataframe(
    browse_show.rename(columns={
        "dataset": "Dataset", "golden_key": "Golden key", "canonical_title": "Product",
        "n_records": "Records", "n_sources": "Sources",
        "price_min": "Price min", "price_max": "Price max",
        "max_similarity": "Best similarity",
    }),
    hide_index=True,
    use_container_width=True,
    height=420,
    column_config={
        "Product": st.column_config.TextColumn(width="large"),
        "Best similarity": st.column_config.NumberColumn(format="%.3f"),
    },
)

st.divider()

# --------------------------------------------------------------------------- #
# Configuration comparison
# --------------------------------------------------------------------------- #

st.subheader("Configuration comparison")
st.caption(
    "The selected run against the alternatives that were rejected. "
    "Cluster F1 is the quality of the golden dimension."
)

configs = query(
    """
    SELECT dataset, is_selected, blocking, clustering, threshold, candidate_pairs,
           cluster_precision, cluster_recall, cluster_f1, n_clusters
    FROM dw.fact_er_run
    WHERE is_selected OR run_kind = 'config_variant'
    ORDER BY dataset, is_selected DESC, cluster_f1 DESC
    """
)

short_blocking = {"StandardBlocking": "Standard", "QGramsBlocking(6)": "QGrams(6)"}
short_clustering = {"UniqueMapping": "UniqueMapping", "ConnectedComponents": "ConnectedComp."}

fig, axes = plt.subplots(1, len(DATASET_LABELS), figsize=(11.5, 2.4))
axes = axes if hasattr(axes, "__len__") else [axes]
for ax, (dataset, part) in zip(axes, configs.groupby("dataset")):
    part = part.sort_values("cluster_f1")
    names = [
        f"{short_blocking.get(b, b)} + {short_clustering.get(c, c)}"
        for b, c in zip(part["blocking"], part["clustering"])
    ]
    colors = [BAR_COLOR if s else MUTED_COLOR for s in part["is_selected"]]
    ax.barh(range(len(part)), part["cluster_f1"], color=colors, height=0.6)
    ax.set_yticks(range(len(part)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("cluster F1", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title(label(dataset), fontsize=10)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for pos, value in zip(range(len(part)), part["cluster_f1"]):
        ax.text(value + 0.01, pos, f"{value:.4f}", va="center", fontsize=7)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)
st.caption("Blue is the selected run, grey the rejected ones.")

configs_show = configs.copy()
configs_show["dataset"] = configs_show["dataset"].map(label)
configs_show["status"] = configs_show["is_selected"].map({True: "selected", False: "rejected"})
st.dataframe(
    configs_show.rename(columns={
        "dataset": "Dataset", "status": "Status", "blocking": "Blocking",
        "clustering": "Clustering", "threshold": "Threshold",
        "candidate_pairs": "Candidate pairs", "cluster_precision": "Precision",
        "cluster_recall": "Recall", "cluster_f1": "F1", "n_clusters": "Clusters",
    })[["Dataset", "Status", "Blocking", "Clustering", "Threshold",
        "Candidate pairs", "Precision", "Recall", "F1", "Clusters"]],
    hide_index=True,
    use_container_width=True,
    column_config={
        "Threshold": st.column_config.NumberColumn(format="%.2f"),
        "Candidate pairs": st.column_config.NumberColumn(format="localized"),
        "Precision": st.column_config.NumberColumn(format="%.4f"),
        "Recall": st.column_config.NumberColumn(format="%.4f"),
        "F1": st.column_config.NumberColumn(format="%.4f"),
        "Clusters": st.column_config.NumberColumn(format="localized"),
    },
)

st.caption(
    "QGramsBlocking(6) lands on the same cluster F1 as the selected StandardBlocking run on both "
    "datasets, so the simpler blocking was kept. ConnectedComponents collapses on both datasets "
    "because one wrong edge merges a chain of products."
)

with st.sidebar:
    st.markdown("**Warehouse**")
    st.caption(f"Database: {DB_PATH}")
    st.caption(
        f"{thousands(headline['source_records'].sum())} source records, "
        f"{thousands(headline['golden_products'].sum())} golden products. "
        "Opened read-only: the dashboard never writes to the warehouse."
    )
