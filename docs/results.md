# Evaluation and verification

## Public results

The entrant supplied the public scores. The private leaderboard was unavailable.

| Variant | Public Recall@10 |
|---|---:|
| BM25 | 0.43629 |
| Tuned BM25 | 0.50981 |
| Untuned BERT dense retrieval | 0.02920 |
| Contrastive BERT | 0.51394 |
| Hybrid rank fusion | 0.64346 |
| Cross-encoder reranking with fusion | 0.69825 |
| Fine-tuned encoders and LambdaRank (83A) | 0.86856 |
| Full-data refinement (89full) | 0.86876 |
| Joint model (89joint) | 0.88165 |

The 0.01289 increase over 89full combines metadata matching, date similarity and competition. This particular comparison combines the effects of all three components.

## Development checks

Both versions of a query stay in the same fold. Warm3 uses three query reviews and includes the matching pair of held-out reference reviews. Cold3 excludes that reference. Cold5 excludes all development products from the reference gallery and uses all five query reviews. The same 2,000 development products are reused. The following results apply to 83A. The full-data update includes these products in training, so these figures do not estimate the final joint score independently.

| Condition | Hits | Recall@10 |
|---|---:|---:|
| Warm3 | 1516 | 0.7580 |
| Cold3 | 1340 | 0.6700 |
| Cold5 | 1585 | 0.7925 |

## Replay checks

The submission ZIP was extracted to a new directory and tested on Windows with CPython 3.12.10 in a separate CPU virtual environment populated from local copies of the pinned packages. PyTorch, the original research caches and raw project files were unnecessary for this replay.

| Check | Observed result |
|---|---|
| Default execution | Completed and matched the original 89joint CSV byte for byte |
| Refit both final rankers | Completed and matched the same CSV byte for byte |
| Output validation | 19,858 unique query IDs, 11 columns and ten distinct products per row |
| Unit tests | All ten passed, including source staging and overwrite protection |
| Paired 83A validation | Reproduced all three hit counts above |

The separate upstream rebuild reached the end of BM25 retrieval and was stopped before GPU training.

- 89joint SHA-256  33b7418bbfea2be5804e1cadfd6df41c925bb790ddc58d65e1b38c27bbe7dc34
- 89full SHA-256  ed5cc99e0b64f1bd1bd252e10265f6c5f357c93b685ae3f8f87ffa2362de43cf
- 83A SHA-256  df687978733d062f04231299025a2ca3455d356086ddffc15b39feb54053c55d
