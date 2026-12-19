# DATA304 · Matching five reviews to one product

**Kaggle public Recall@10 · 0.88165** on the joint ranking submission.

Given five reviews, the system ranks ten distinct products from a catalog of 50,000. BM25 and BERT retrieve candidates. ELECTRA, RoBERTa and review-level models refine the shortlist. For each of 19,858 queries, the final ranker combines 61 features across 40 candidates, then adjusts scores using metadata and competition across queries.

![Retrieval, reranking and joint scoring pipeline](assets/pipeline.png)

## Quick start

Run from the repository root with 64-bit Python 3.12 in a fresh environment. The default CPU run uses the [included intermediates](artifacts/manifest.json). It needs no external data or weights. On Linux, LightGBM requires an OpenMP runtime.

~~~sh
python -m pip install -r requirements.txt
python main.py
~~~

The program checks the inputs and writes `outputs/2022320325_final.csv`. Keep all queries together because the final adjustment compares products across queries.

## Saved weights

Download the files you need from [Google Drive](https://drive.google.com/drive/folders/1c3PssBsvvbV-h64_2hsEKXahMG8qDVNt?usp=sharing) into `../Drive_Weight/` beside the repository. Keep ZIP files intact. All scripts and the [weight checksums](inference_steps/weights.json) are in this repository.

**Replay the final ranking on CPU.** Download only `07_fusion.zip` and `10_matcher.npz` (5.1 MB total). This uses the included candidates and encoder scores with the saved classifier and rankers. Choose a fresh output path on each run.

~~~sh
python scripts/replay.py --output outputs/verified_joint.csv
~~~

**Verify or extract the full bundle.** Download all ten numbered files. The first command checks the archives and their contents. The second also extracts to a new directory. Both scripts accept `--weights PATH` for a different download location.

~~~sh
python scripts/restore.py
python scripts/restore.py ../restored_89joint
~~~

## Optional GPU inference and training

For inference, use the ten numbered files, a BF16-capable CUDA GPU, compatible PyTorch and 30 GB of free space. Place `catalog.json`, `train_gold.json`, `test_queries.json` and `category_taxonomy.txt` in `../data/project_release/`. Extraction is automatic.

~~~sh
python -m pip install -r training/requirements.txt
python main.py --inference
~~~

For training from the original checkpoints, see the [training guide](training/README.md). Only the initial stages of the raw-data GPU workflows have been verified.

## Reproducibility

The default run, CPU replay and ranker refit reproduce the same submission CSV byte for byte. The program checks the reference SHA-256 automatically.

~~~text
33b7418bbfea2be5804e1cadfd6df41c925bb790ddc58d65e1b38c27bbe7dc34
~~~

~~~sh
python main.py --refit --output outputs/refit.csv
python -m unittest discover -s tests
~~~

Use `--variant 83A` for the base ensemble, `--variant full` for the encoder update or `--evaluate` for five-fold development evaluation of 83A.

## Pretrained checkpoints

The training workflow uses the course release for task-specific training. [Input hashes](training/inputs.json) identify the checkpoint files.

| Checkpoint | Pretraining and supporting documentation |
|---|---|
| [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | Masked language modeling and next sentence prediction on BooksCorpus and English Wikipedia. [Devlin et al.](https://arxiv.org/abs/1810.04805) |
| [FacebookAI/roberta-large](https://huggingface.co/FacebookAI/roberta-large) | Masked language modeling on BookCorpus, Wikipedia, CC-News, OpenWebText and Stories. [Liu et al., Section 3.2](https://arxiv.org/abs/1907.11692) |
| [google/electra-base-discriminator](https://huggingface.co/google/electra-base-discriminator) | Replaced token detection. [Released models](https://github.com/google-research/electra#released-models) relates the public Base to Base++. [Clark et al., Appendix D](https://arxiv.org/abs/2003.10555) and [Yang et al., Section 3.1](https://arxiv.org/abs/1906.08237) describe the XLNet mixture of Wikipedia, BooksCorpus, Giga5, ClueWeb and Common Crawl. |

## Repository guide

| Path | Contents |
|---|---|
| [src/](src/) | Feature construction, ranking, joint scoring and evaluation |
| [artifacts/](artifacts/) | Candidate IDs, numeric review metadata, encoder scores and rankers. No raw review text. |
| [scripts/](scripts/) | Export, weight verification, extraction and replay |
| [inference_steps/](inference_steps/) | Frozen-model inference stages and weight checksums |
| [training/](training/) | Training and candidate generation |
| [tests/](tests/) | Integrity, ranking and inference checks |

The [experiments branch](https://github.com/jwj-studio/20262R0136DATA30400/tree/experiments) preserves the earlier Git history through Exp16.
