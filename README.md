# Entity resolution inside a data warehouse

Golden product dimension built from two supplier catalogs with **pyJedAI**, loaded into a small star schema in **DuckDB**.

Team project for the Data Warehousing Architecture course: find a data warehousing idea, add AI to it, and implement it.

## The problem

Two source systems describe the same products in different words. A naive load keeps both records, so the same real product exists twice in the product dimension, under two different keys. Every report downstream then counts stock, prices and product counts twice.

This project runs an entity resolution (ER) pipeline over the two sources and writes its output **into the warehouse**:

- one clean row per real product (`dim_product_golden`)
- a mapping from every source record to its golden product (`bridge_product_record`)
- every scored pair with its decision (`fact_match_pair`)
- the evaluation of every pipeline configuration and every stage (`fact_er_run`, `fact_er_stage`)

Data: two product matching benchmarks, **Abt-Buy** (products from Abt.com and Buy.com) and **Amazon-Google** (software products), both taken from the pyJedAI repository.

## Warehouse design

Two schemas: `staging` for the raw rows and `dw` for the star schema.

| table | grain | what it is |
|---|---|---|
| `staging.stg_product_record` | one source record | raw rows from both systems, normalised to a stable key (`ABT-00042`, `BUY-00042`, `AMZ-00042`, `GOO-00042`) |
| `dw.dim_product_golden` | one real product | the deduplicated product dimension: canonical title, member count, price min/max, best similarity |
| `dw.bridge_product_record` | one source record | maps each source record to its golden product (the many-to-one bridge between staging and the dimension) |
| `dw.fact_match_pair` | one scored pair | candidate pair, similarity, decision at the chosen threshold, resulting golden product |
| `dw.fact_er_run` | one pipeline configuration | blocking and clustering used, threshold, candidate count, precision/recall/F1 at pair level and at cluster level |
| `dw.fact_er_stage` | one stage of one run | pairs entering and leaving each stage, reduction percent, runtime |

Records that found no partner still get their own single-member golden product, so the dimension covers 100% of the staging rows. A fact table joined to a dimension with holes is a classic warehouse bug, and the bridge table is what makes that coverage checkable.

Sizes after the run: 4,222 golden products, 6,545 bridge rows, 62,247 scored pairs, 34 pipeline runs, 12 stage rows.

## The ER pipeline

Five stages, all from pyJedAI:

```
source A + source B
   -> 1. Blocking             StandardBlocking on the title
   -> 2. Block cleaning       BlockFiltering
   -> 3. Comparison cleaning  WeightedEdgePruning, EJS weights
   -> 4. Matching             TF-IDF cosine over character 3-grams
   -> 5. Clustering           UniqueMapping (one partner per record)
   -> dim_product_golden + bridge_product_record
```

Why each choice:

- **Blocking** compares only records that share a token in the title. Comparing every pair would be 1.16M comparisons for Abt-Buy and 4.11M for Amazon-Google.
- **Comparison cleaning** keeps, per record, only the candidates whose block weight is above the average edge weight. This is what shrinks the candidate set from tens of thousands of pairs to a few thousand.
- **Matching** scores each surviving pair with a TF-IDF cosine over character 3-grams of the title. Character n-grams handle the codes and abbreviations product titles share (`PSLX350H`, `128GB`) that word tokenisation splits away.
- **Clustering** walks pairs from highest to lowest similarity and gives each record at most one partner, which is what a product catalog needs.

## Where the AI sits

Entity resolution is the AI step, and it sits inside the dimension-building stage of the warehouse load, not beside it:

- The matcher is a **TF-IDF vector model with cosine similarity** over character 3-grams. It runs untrained; the labelled ground truth is used only to pick the similarity threshold and to evaluate the result, never to fit the matcher.
- The AI output is **persisted as warehouse tables**, not printed as a report: the decisions land in `fact_match_pair`, the merged products in `dim_product_golden`, and the quality of each configuration in `fact_er_run`. Analysts can query the deduplicated dimension directly, and audit any single decision back to its pair score.
- The threshold is selected on **cluster-level F1**, not pair-level F1, because the golden dimension is the deliverable. The notebook records both curves, and they disagree: the candidate set is deliberately wide, so at low thresholds pair precision looks poor while the one-to-one constraint in clustering removes those pairs again.

## Results

All numbers below are the notebook's own executed outputs.

**Deduplication**

| dataset | source records | golden products | multi-record products | shrink |
|---|---|---|---|---|
| Abt-Buy | 2,152 | 1,141 | 1,011 | 47.0% |
| Amazon-Google | 4,393 | 3,081 | 1,312 | 29.9% |

**Golden dimension quality at the selected threshold (0.25), measured against benchmark ground truth**

| dataset | cluster precision | cluster recall | cluster F1 |
|---|---|---|---|
| Abt-Buy | 0.917 | 0.862 | **0.888** |
| Amazon-Google | 0.646 | 0.768 | **0.701** |

**Stage funnel (pairs surviving each stage, selected run)**

| stage | Abt-Buy | reduction | Amazon-Google | reduction |
|---|---|---|---|---|
| all cross-source pairs | 1,157,776 | - | 4,114,806 | - |
| blocking | 237,518 | 79.5% | 547,767 | 86.7% |
| block cleaning | 78,024 | 67.2% | 178,611 | 67.4% |
| comparison cleaning | 16,599 | 78.7% | 45,648 | 74.4% |
| matching + threshold | 6,485 | 60.9% | 10,104 | 77.9% |
| clustering | 1,141 | 82.4% | 3,081 | 69.5% |

**Price disagreement inside matched products** (the reason the duplicate hurt finance)

| dataset | matched products | with a price gap | average gap | max gap |
|---|---|---|---|---|
| Abt-Buy | 748 | 192 | 41.9% | 292.0% |
| Amazon-Google | 1,125 | 1,029 | 60.6% | 5,898.0% |

**Configuration comparison**

`QGramsBlocking(6)` matches `StandardBlocking` on quality here (Abt-Buy F1 0.891 vs 0.888, Amazon-Google 0.701 both), so the simpler option wins. `ConnectedComponents` clustering collapses badly (F1 0.130 on Abt-Buy, 0.200 on Amazon-Google) because one wrong edge merges a whole chain of products.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook er_warehouse_final.ipynb
```

Run the first cell (it installs `pyjedai` and `duckdb`), then Run all.

The notebook downloads its own data: the two catalogs and their ground truth are fetched from the pyJedAI repository into `data/D2` and `data/D3`. **Nothing is vendored in this repository**, so a fresh clone needs a network connection for the first run.

Outputs land next to the notebook: `warehouse.duckdb` (the DuckDB database with the `staging` and `dw` schemas) and `charts/` (the four figures used in the presentation).

Requirements: Python 3.10+, and the packages in `requirements.txt` (`pyjedai`, `duckdb`, `pandas`, `numpy`, `matplotlib`). No GPU and no API keys.

## Dashboard

`app.py` is a small Streamlit app that reads `warehouse.duckdb` and shows what the
resolution run produced:

- headline numbers: source records, golden products, duplicates resolved, cluster F1;
- the stage funnel: pairs surviving each stage, for both datasets;
- the price gap inside matched products (count, average and largest gap);
- a searchable view of the golden product dimension;
- the selected configuration against the rejected alternatives.

### Run it

From the repository root, with `warehouse.duckdb` next to `app.py`:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. The app opens the warehouse read-only, needs no GPU
and no internet, and starts in a few seconds.

If the database is somewhere else, point the app at it:

```bash
ER_WAREHOUSE_DB=/path/to/warehouse.duckdb streamlit run app.py
```

The warehouse has to exist first: run `er_warehouse_final.ipynb` end to end, which
writes `warehouse.duckdb` next to the notebook.

### Screenshots

Put the three screenshots in `docs/` and they render here:

![Headline numbers and stage funnel](docs/dashboard-1-headline-funnel.png)

![Price gap and golden products](docs/dashboard-2-price-gap-browse.png)

![Configuration comparison](docs/dashboard-3-config-comparison.png)

## Reference

Papadakis et al., *pyJedAI: a library with resolution-related structures and procedures for products*, INFORMS Journal on Computing (2024), doi:10.1287/ijoc.2023.0410.

## Team

- Ahmed Samir El-Sherbiny
- Habiba Mostafa Faramawy
- Haneen Ali El-Bastaweesy

Course: Data Warehousing Architecture.
