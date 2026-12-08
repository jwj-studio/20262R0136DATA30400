# Experiment Log

All experiments use the same 2,000 validation queries (seed 42) and the full catalog of 50,000 products. Model selection uses validation Recall@10.

| ID | Method | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 | Kaggle Recall@10 | Notebook |
|---|---|---:|---:|---:|---:|---|
| 01 | BM25 baseline | 0.1705 | 0.4195 | 0.7515 | 0.43629 | `01_bm25.ipynb` |
| 02 | TF-IDF | 0.1095 | 0.3305 | 0.7070 | 0.34605 | `02_tfidf.ipynb` |
| 03 | BM25, title weight 3 | 0.1900 | 0.4375 | 0.7680 | 0.44928 | `01_bm25.ipynb` |
| 04 | BM25, title weight 3, review IDF power 0.5 | 0.2290 | 0.5020 | 0.8325 | 0.50981 | `01_bm25.ipynb` |
| 05 | Dense retrieval, BERT without fine-tuning | X | X | X | 0.02920 | `03_bert_dense_retrieval.ipynb` |

## Experiment 03 title weight comparison

| Title weight | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 |
|---:|---:|---:|---:|
| 1 (baseline) | 0.1705 | 0.4195 | 0.7515 |
| 2 | 0.1845 | 0.4315 | 0.7675 |
| 3 | 0.1900 | 0.4375 | 0.7680 |
| 4 | 0.1860 | 0.4345 | 0.7635 |
| 5 | 0.1840 | 0.4315 | 0.7655 |

Title weight 3 improved Recall@10 over the baseline by 1.80 percentage points on validation and 1.30 percentage points on Kaggle.

## Experiment 04 review weighting

Gains and losses count validation queries whose top-10 hit status changed relative to Experiment 03. Review IDF was estimated on the 18,000 fit queries.

| Review IDF power | Recall@1 | Recall@10 | Recall@100 | Gained | Lost | Net |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.1805 | 0.4190 | 0.7590 | 76 | 113 | -37 |
| 0.5 | 0.2290 | 0.5020 | 0.8325 | 203 | 74 | +129 |

Power 0.5 improved validation Recall@10 by 6.45 percentage points and Kaggle Recall@10 by 6.05 percentage points over Experiment 03.

## Experiment 05 dense retrieval without fine-tuning

Encoder: `bert-base-uncased`, masked mean pooling, L2-normalized embeddings, cosine similarity. Products are truncated to 256 tokens; each review is cut to 30 words before the five reviews are joined.

| Measure | Value |
|---|---:|
| Validation Recall@1 | 0.0045 |
| Validation Recall@10 | 0.0235 |
| Validation Recall@100 | 0.1080 |
| Kaggle Recall@10 | 0.02920 |
| BM25 (Experiment 04) top-100 misses recovered by dense top-100 | 13 of 335 |
| Candidate union Recall@100 (BM25 or dense) | 0.8390 (BM25 alone: 0.8325) |

The pretrained encoder was never trained to match reviews with products, so its embeddings barely separate the correct product from the other 49,999 (Recall@10 of 0.0235 against 0.5020 for BM25). Adding its top-100 to the BM25 candidates recovers only 13 queries. This result motivates fine-tuning the encoder with a learning-to-rank objective in the next experiment.