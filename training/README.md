# Training and candidate generation

For the scored submission, run **python main.py** at the repository root. It reproduces the joint model from the supplied intermediates. This directory contains the optional workflow that generated the upstream scores. The [model notes](../docs/models.md) identify the three public checkpoints.

## Inspect the workflow

Run these commands from the repository root. The first two use only the Python standard library and leave the training workspace untouched.

~~~sh
python training/rebuild.py
python training/rebuild.py --list
~~~

The first command checks all 101 stage scripts and the 102 top-level jobs. The second prints the commands in execution order. Several jobs call other scripts. Stage numbers organize the source by function, and [workflow.py](workflow.py) defines the actual order.

## Report experiments and source

| Source | Experiments | What to inspect |
|---|---|---|
| [01 Hybrid retrieval](stages/01_hybrid_retrieval/) | 36 | BM25, contrastive BERT, hard negatives, ELECTRA, RRF and initial ranking |
| [02 RoBERTa](stages/02_roberta/) | 37 | Training and selective cross-encoder scoring |
| [03 Multi-view retrieval](stages/03_multiview/) | 39–40 | Review views, category prediction and the 140-item pool |
| [04 Category graph](stages/04_category_graph/) | 43–49 | GNN training and category-aware negative selection |
| [05 Attributes](stages/05_attributes/) | 51 | Attribute and phrase matches |
| [06 Catalog expansion](stages/06_catalog_expansion/) | 52–54 | Expand to 160 items with graph-based retrieval and rescore |
| [07 Individual reviews](stages/07_review_scoring/) | 55–57 | Per-review scoring, aggregation and baseline comparisons |
| [08 Context reranking](stages/08_context_reranking/) | 61–65 | Nested rankings and candidate-specific context |
| [09 Reference training](stages/09_reference_training/) | 67–71 | Disjoint review sets, review retrieval and matching models |
| [10 Reference search](stages/10_reference_search/) | 72 | Merge catalog and review results into 28 candidates |
| [11 Review ensemble](stages/11_review_ensemble/) | 73–77B | Pair variants and calibrated review evidence |
| [12 Candidate search](stages/12_candidate_search/) | 78–82 | Reverse scores, individual votes, item graph and 40 candidates |
| [13 Ranking](stages/13_ranking/) | 83A | Date and behavior comparisons, LambdaRank, ablations and ranking |
| [14 Refinement](stages/14_refinement/) | 89 full and joint | Encoder updates, metadata classifier and competition correction |

The [analysis folder](stages/analysis/) contains two optional diagnostics for ranker stability and candidate recall. The training plan does not execute them. The portable implementation of joint scoring is in [src/joint.py](../src/joint.py).

## Runtime layout

The checked-in scripts live under **stages/**. Some historical scripts load a sibling by filename or use its source to define shared features. The launcher copies each script byte for byte into its original relative location under **training/outputs/** using [layout.json](layout.json). That directory is ignored by Git. It may also contain the public model files and generated caches.

~~~sh
python training/rebuild.py --prepare
~~~

This optional command stages the Python sources without starting training. It reuses identical files and refuses to overwrite a conflicting script. Edit the tracked source in stages. If runtime files differ, use a clean working copy. The GPU execution command also prepares this layout automatically.

## Optional GPU rebuild

Use a separate checkout with ample disk space. The original system used Windows, CPython 3.12.10, PyTorch 2.11.0+cu128 and an RTX 5060 Ti with 16 GB. Budget more than 13 hours on comparable hardware. Runtime depends on the hardware and available caches.

1. Install a compatible CUDA build of PyTorch and the packages in training/requirements.txt.
2. Place the four unmodified release files under training/data/project_release/.
3. Place the BERT, ELECTRA and RoBERTa inputs in training/outputs/36_bert_electra_only/bert, training/outputs/36_bert_electra_only/electra_base and training/outputs/37_roberta/base, respectively. [inputs.json](inputs.json) lists every input filename and SHA-256. The launcher verifies these files before training. It does not download checkpoints.
4. Start the GPU workflow from the repository root.

~~~sh
python training/rebuild.py --execute
~~~

GPU training can vary across runs. Historical drift checks print warnings for differences from original checkpoints, validation counts or earlier predictions. Input integrity, shape and split checks remain mandatory. The previous raw-data run reached BM25 retrieval and was stopped before transformer training. The complete GPU schedule has not been verified end to end. The verified entry point uses the included intermediate data.

## Exporting the intermediate files

The GPU workflow ends by converting its results to training/regenerated/. To repeat only this conversion after all stages have completed, run the following command.

~~~sh
python scripts/export_artifacts.py training training/regenerated
~~~

The exporter reads the course release, split, candidate arrays, model outputs and fitted parameters. It does not consume a submission CSV. The original export was tested with the completed research cache. The portable artifacts at the repository root remain unchanged.
