# Experiment Log

| Experiment | Method | Kaggle Recall@10 | Notebook |
|---|---|---:|---|
| 01 | BM25 baseline | 0.43629 | `01_bm25.ipynb` |

## Experiment 02: TF-IDF retrieval

Evaluated both methods on the same 2,000 validation queries against the full catalog of 50,000 products.

| Method | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 | Kaggle Recall@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.1705 | 0.4195 | 0.7515 | 0.43629 |
| TF-IDF | 0.1095 | 0.3305 | 0.7070 | 0.34605 |

BM25 led TF-IDF by 8.90 percentage points on validation Recall@10 and 9.02 percentage points on Kaggle Recall@10.
