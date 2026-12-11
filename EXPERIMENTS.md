# Experiment Log

All experiments use the same 2,000 validation queries (seed 42) and the full catalog of 50,000 products. Model selection uses validation Recall@10.

| ID | Method | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 | Kaggle Recall@10 | Notebook |
|---|---|---:|---:|---:|---:|---|
| 01 | BM25 baseline | 0.1705 | 0.4195 | 0.7515 | 0.43629 | `01_bm25.ipynb` |
| 02 | TF-IDF | 0.1095 | 0.3305 | 0.7070 | 0.34605 | `02_tfidf.ipynb` |
| 03 | BM25, title weight 3 | 0.1900 | 0.4375 | 0.7680 | 0.44928 | `01_bm25.ipynb` |
| 04 | BM25, title weight 3, review IDF power 0.5 | 0.2290 | 0.5020 | 0.8325 | 0.50981 | `01_bm25.ipynb` |
| 05 | Dense retrieval, BERT without fine-tuning | 0.0045 | 0.0235 | 0.1080 | 0.02920 | `03_bert_dense_retreival.ipynb` |
| 06 | Dense retrieval, BERT fine-tuned with contrastive loss | 0.1915 | 0.4765 | 0.8475 | 0.51394 | `04_bert_finetune.ipynb` |
| 07 | Hybrid: Experiment 04 BM25 + Experiment 06 BERT (RRF, alpha 0.5) | 0.2855 | 0.6155 | 0.9080 | 0.64346 | `04_bert_finetune.ipynb` |
| 08 | Dense retrieval, BERT fine-tuned 6 epochs, batch 64 | 0.2115 | 0.5085 | 0.8660 | — | `05_bert_finetune_long.ipynb` |
| 08h | Hybrid: Experiment 04 BM25 + Experiment 08 BERT (RRF, alpha 0.5) | 0.2870 | 0.6200 | 0.9135 | — | `05_bert_finetune_long.ipynb` |
| 09a | Hybrid: BM25 (k1 4, b 1.0) + Experiment 06 BERT (RRF, alpha 0.6) | 0.3030 | 0.6330 | 0.9150 | 0.65505 | `06_hybrid_one_to_one.ipynb` |
| 09b | 09a + one-to-one assignment (tau 0.1, beta 2.0) | 0.3080 | 0.6455 | 0.9150 | 0.67227 | `06_hybrid_one_to_one.ipynb` |
| 11 | Experiment 08 BERT + tuned BM25 (alpha 0.5) + one-to-one; training-review neighbours tested but not selected | 0.2970 | 0.6415 | 0.9220 | 0.67781 | `07_train_review_propagation.ipynb` |
| 12a | Cross-encoder rerank (top-50) + RRF with first stage (w=0.5) | 0.3385 | 0.6580 | — | 0.69825 | `08_cross_encoder.ipynb` |
| 12b | 12a + one-to-one assignment (τ=0.1, β=2.0) | 0.2870 | 0.6660 | — | 0.68697 | `08_cross_encoder.ipynb` |
| 15a | ELECTRA-base Top-100 CE (512tok Salience, G=16, LCE+BCE) + 5-fold OOF LR meta-reranker | 0.4025 | 0.7340 | 0.9445 | 0.75425 | `12_cross_encoder_electra.ipynb` |
| 15b | 15a + val+test joint-simulated capacity Sinkhorn (T_mult=1.0, lam=0.25) | 0.4070 | 0.7365 | 0.9445 | 0.75667 | `12_cross_encoder_electra.ipynb` |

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

## Experiment 06 fine-tuned BERT and Experiment 07 hybrid

The Experiment 05 encoder (`bert-base-uncased`, masked mean pooling, L2-normalized) was fine-tuned on the 18,000 fit queries with the list-wise contrastive loss: in-batch negatives (31 per query) plus one BM25 hard negative sampled from BM25 ranks 1-30 and resampled every epoch. Batch 32, learning rate 2e-5 with 10% warmup, temperature 0.05, 3 epochs, bf16. Queries keep 40 words per review and 256 tokens; products keep 256 tokens. The best epoch on validation Recall@10 was kept.

| Epoch | Loss | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 | Minutes |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.8910 | 0.1645 | 0.4515 | 0.8210 | 7.7 |
| 2 | 0.4217 | 0.1820 | 0.4660 | 0.8310 | 7.6 |
| 3 | 0.3204 | 0.1915 | 0.4765 | 0.8475 | 7.6 |

Fine-tuning raised validation Recall@10 from 0.0235 (Experiment 05) to 0.4765 and Kaggle Recall@10 from 0.02920 to 0.51394. Validation Recall@10 was still rising at epoch 3, so more epochs may help.

On validation, fine-tuned BERT alone is below BM25 (0.4765 against 0.5020), but on Kaggle it is slightly above (0.51394 against 0.50981). The validation products are never seen in training, while some test products may also appear among the training products; the fine-tuned encoder can benefit from those, which would explain its larger gain from validation to Kaggle (+3.74 points against +0.79 for BM25).

Experiment 07 fuses the BM25 ranking of Experiment 04 with the Experiment 06 ranking by reciprocal rank fusion, score = alpha / (60 + BM25 rank) + (1 - alpha) / (60 + BERT rank). alpha was chosen on validation Recall@10.

| alpha (BM25 weight) | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 |
|---:|---:|---:|---:|
| 0.3 | 0.2735 | 0.5860 | 0.8790 |
| 0.4 | 0.2805 | 0.6085 | 0.9045 |
| 0.5 | 0.2855 | 0.6155 | 0.9080 |
| 0.6 | 0.2895 | 0.6075 | 0.8915 |
| 0.7 | 0.2885 | 0.5885 | 0.8625 |
| 0.8 | 0.2845 | 0.5610 | 0.8325 |

The hybrid improved validation Recall@10 by 11.35 percentage points over BM25 alone (Experiment 04) and by 13.90 points over BERT alone. On Kaggle it improved by 13.37 points over Experiment 04 and by 12.95 points over Experiment 06. The two retrievers fail on different queries, so their combination outperforms both.

## Experiment 08 longer training with a larger batch

Same as Experiment 06 except 6 epochs instead of 3 and batch 64 instead of 32 (63 in-batch negatives per query instead of 31). Gradient checkpointing was enabled to fit batch 64 in 24 GB.

| Epoch | Loss | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 | Minutes |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.3426 | 0.1680 | 0.4540 | 0.8315 | 9.3 |
| 2 | 0.5567 | 0.1925 | 0.4900 | 0.8600 | 9.3 |
| 3 | 0.4073 | 0.1985 | 0.4910 | 0.8585 | 9.3 |
| 4 | 0.3256 | 0.2040 | 0.4995 | 0.8610 | 9.3 |
| 5 | 0.2719 | 0.2065 | 0.5050 | 0.8660 | 9.4 |
| 6 | 0.2436 | 0.2115 | 0.5085 | 0.8660 | 9.3 |

Validation Recall@10 of BERT alone improved from 0.4765 (Experiment 06) to 0.5085 and was still rising slowly at epoch 6. The loss starts higher than in Experiment 06 (1.34 against 0.89) because each query now competes with 127 products instead of 63.

| alpha (BM25 weight) | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 |
|---:|---:|---:|---:|
| 0.3 | 0.2765 | 0.6000 | 0.8935 |
| 0.4 | 0.2805 | 0.6155 | 0.9150 |
| 0.5 | 0.2870 | 0.6200 | 0.9135 |
| 0.6 | 0.2905 | 0.6055 | 0.9010 |
| 0.7 | 0.2880 | 0.5910 | 0.8650 |
| 0.8 | 0.2885 | 0.5600 | 0.8325 |

With the Experiment 04 BM25, the hybrid improved only slightly over Experiment 07 (0.6155 to 0.6200). Experiment 10 combines the Experiment 08 encoder with the tuned BM25 and one-to-one assignment of Experiment 09.

## Experiment 09 tuned BM25 in the hybrid and one-to-one assignment

No training; the saved Experiment 06 dense runs were reused.

**09a.** The BM25 side of the hybrid was changed from the default k1 1.5, b 0.75 to k1 4, b 1.0 (title weight 3 and review IDF power 0.5 unchanged). BM25 alone improved from validation Recall@10 0.5020 to 0.5650. alpha was chosen again on validation.

| alpha (BM25 weight) | Validation Recall@1 | Validation Recall@10 | Validation Recall@100 |
|---:|---:|---:|---:|
| 0.3 | 0.2695 | 0.5835 | 0.8840 |
| 0.4 | 0.2880 | 0.6085 | 0.9075 |
| 0.5 | 0.3015 | 0.6240 | 0.9195 |
| 0.6 | 0.3030 | 0.6330 | 0.9150 |
| 0.7 | 0.3110 | 0.6330 | 0.8905 |
| 0.8 | 0.3090 | 0.6115 | 0.8755 |

**09b.** Every test instance describes a different product, but each query is ranked independently, so some products appear near the top for many queries. For each candidate, the fused score s (divided by the query's best score) is lowered according to how strongly the other queries rank the same product:

claim(q, d) = sum over queries q' != q of exp((s(q', d) - 1) / tau),  s'(q, d) = s(q, d) - beta * tau * log(1 + claim(q, d))

A product that no other query retrieves keeps its score. tau and beta were chosen on validation (best five of 16 settings shown).

| tau | beta | Validation Recall@1 | Validation Recall@10 |
|---:|---:|---:|---:|
| 0.10 | 2.0 | 0.3080 | 0.6455 |
| 0.20 | 1.0 | 0.2985 | 0.6440 |
| 0.10 | 1.0 | 0.3105 | 0.6405 |
| 0.10 | 0.5 | 0.3115 | 0.6400 |
| 0.20 | 0.5 | 0.3115 | 0.6400 |

The tuned BM25 raised Kaggle Recall@10 by 1.16 points (0.64346 to 0.65505) and the one-to-one assignment by a further 1.72 points (to 0.67227). The assignment helped more on Kaggle than on validation (+1.25 points): the test set has 19,858 queries against 2,000 for validation, so products compete for many more queries. It changed the set of top-10 products for 98.5% of test queries.

## Experiment 11 training reviews as neighbours (label propagation) + 10

Each training review set was treated as a node labelled with its product, and a query received the products of its most similar training review sets as extra candidates (cosine similarity of the Experiment 08 encoder, and BM25 over review text). A query-level gate added these candidates only when the closest training review set had similarity above a threshold.

Two validation views use the 2,000 validation instances, which the encoder never saw. Cold: the query is all five reviews and the neighbour pool (18,000 fit review sets) does not contain its product. Warm: the query is reviews 1-3 and reviews 4-5 are added to the pool, mimicking a test product that has training reviews.

| Ranking | Cold Recall@10 | Warm Recall@10 |
|---|---:|---:|
| BM25 (reviews vs metadata) | 0.5650 | 0.4600 |
| BERT (reviews vs metadata) | 0.5085 | 0.3845 |
| BERT neighbours (reviews vs training reviews) | 0.0000 | 0.3885 |
| BM25 neighbours (reviews vs training reviews) | 0.0000 | 0.2160 |

| Gate threshold (quantile of cold top-1 similarity) | Cold queries passing | Warm queries passing |
|---|---:|---:|
| 0.71 (q50) | 50.0% | 48.4% |
| 0.81 (q90) | 10.0% | 8.4% |
| 0.86 (q99) | 1.0% | 1.0% |

The gate could not separate warm from cold queries: review sets of other products of the same kind are as similar as the review set of the same product. The encoder was trained to match reviews with product metadata, so review-to-review similarity is no stronger than review-to-metadata similarity (warm 0.3885 against 0.3845). Every setting with neighbours lowered the mean of cold and warm Recall@10, so the neighbours were not used (w = 0). The submitted ranking is therefore the Experiment 08 encoder with the tuned BM25 of Experiment 09 and one-to-one assignment, which improved Kaggle Recall@10 from 0.67227 (Experiment 09b) to 0.67781.

## Experiment 12: Cross-encoder reranking (08_cross_encoder.ipynb)

**Idea.** A bi-encoder encodes the reviews and the product separately, so the
two texts never attend to each other. A cross-encoder reads them together
(`[CLS] reviews [SEP] product [SEP]`) and outputs one relevance score. It is
too slow to score all 50,000 products, so it only reranks the top-50
candidates from the first stage (multi-stage ranking).

**First stage.** Same as experiment 11: tuned BM25 (k1=4, b=1.0, title weight 3,
review-aware query weights) and the experiment 08 bi-encoder, fused with RRF
(α=0.5). Validation recall of the first stage: R@10 0.6345, R@50 0.855,
R@100 0.922. R@50 is the upper bound for reranking.

**Training.** bert-base-uncased with a linear scoring head. Each training group
has the gold product plus 7 negatives sampled from the first-stage top-50
(resampled every epoch). Loss: list-wise softmax cross-entropy over the
8 candidates. Input: 30 words per review, 120 product words, max 384 tokens.
2 epochs, batch of 8 groups (64 pairs), lr 2e-5, warmup 10%, bf16.
About 30 minutes per epoch on an L4.

| Epoch | Loss | Rerank R@1 | Rerank R@10 |
|---|---|---|---|
| 1 | 1.513 | 0.3165 | 0.624 |
| 2 | 1.178 | 0.3200 | 0.631 |

**Combination.** The cross-encoder alone improves R@1 (0.303 → 0.320) but not
R@10 (0.6345 → 0.631). Fusing its ranking with the first-stage ranking by RRF
works better; weight 0.5 was best on validation (R@1 0.3385, R@10 0.658).
Higher cross-encoder weights decrease R@10 steadily (0.9: 0.639).

**Results.** 12a (rerank + RRF) scored 0.69825 on Kaggle, the best so far
(+0.020 over experiment 11). Adding one-to-one assignment (12b) improved
validation R@10 (0.658 → 0.666) but lowered the Kaggle score to 0.68697.

**Observations.**
- The two stages make different errors: the cross-encoder is better at the
  very top, the first stage is more robust in the top-10.
- The loss was still decreasing at epoch 2, so the model is likely
  under-trained.
- One-to-one assignment helped on validation but hurt on test for the first
  time. RRF scores are rank-based and nearly flat, so the "claim" of other
  queries is a weaker signal; the test set may also violate the one-product-
  per-query assumption more than the cold validation split does.
  Decision: submit without one-to-one from now on.