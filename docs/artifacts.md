# Intermediate data and score construction

All arrays load with NumPy and allow_pickle=False. Product IDs are strings. Candidate integers are zero-based indices into the catalog. A reference index of -1 means no labeled reviews are available.

| File | Contents |
|---|---|
| metadata.npz | Catalog and query IDs, five numeric attributes per review, training product indices, permutation, development rows and gallery assignment |
| test.npz | 19,858 rows of 40 candidate indices, reference indices, raw retrieval values, document and review scores, and prior evidence |
| proxy0.npz, proxy1.npz | Two reference scenarios for the same 2,000 development products |
| val.npz | Five-review development queries with all development references excluded |
| encoder_update.npz | Top 100 updated BERT indices plus positions and new ELECTRA scores for 24,946 boundary pairs |
| linear.npy, lambdarank.txt | Linear coefficients and tree model |
| manifest.json | SHA-256 for each intermediate file |

Numeric attributes are time in milliseconds, rating, verified purchase indicator, helpful votes and review text length. The package contains no raw review text.

## Feature order

1. Four position and reference flags, twelve normalized retrieval features, ten normalized signal and tail features, and eleven prior features give 37 search features.
2. Eight date comparisons and sixteen behavior comparisons bring the width to 61. For five-review inputs, the ranker averages 30 three-versus-two time comparisons and 10 behavioral comparisons. The separate classifier compares all five reviews on both sides at test time.
3. The tree model scores all candidates. The linear model scores positions 6 to 40. Both center on the fifth highest score among positions 6 to 28. The weighted sum uses 0.60 linear and 0.55 tree. The tree anchor is restored and known candidates receive a 0.35 deduction.
4. The updated BERT bonus uses 0.24 times 10 / (10 + zero-based rank). When the gap between positions 10 and 11 is under 0.15, the two ELECTRA changes are centered, clipped to the interval from -1 to 1, then multiplied by 0.07.
5. The joint branch starts from 83A and adds 0.15 times calibrated match evidence and 0.08 times date similarity. It deducts 0.65 times log(1 + 10m), where m is the summed softmax mass for that item across the other queries at temperature 0.65. The full-data update is added once. Products may occur in multiple result lists.
