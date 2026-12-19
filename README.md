# DATA304 · Matching five reviews to one product

**Kaggle public Recall@10 · 0.88165** on the joint ranking submission.

## Run the project

**To reproduce the submitted CSV, use option A.** For inference from the original course files, use option C.

| Option | What runs | Download from [Google Drive](https://drive.google.com/drive/folders/1c3PssBsvvbV-h64_2hsEKXahMG8qDVNt?usp=sharing) | Course files |
|---|---|---|---|
| [A. CPU reproduction](#a-cpu-reproduction) | Final ranking from bundled intermediates | None | None |
| [B. CPU replay](#b-cpu-replay) | Saved classifier and rankers on the same intermediates | Files 07 and 10 (5.1 MB) | None |
| [C. GPU inference](#c-gpu-inference) | Retrieval through final ranking with frozen weights | All ten numbered files (10.84 GB) | Four original files |

### Setup

Open a terminal in the repository root, the folder containing `main.py`. Use a fresh 64-bit Python 3.12 environment. On Linux, LightGBM also requires an OpenMP runtime.

~~~sh
python -m pip install -r requirements.txt
~~~

### A. CPU reproduction

~~~sh
python main.py
~~~

Open `outputs/2022320325_final.csv` for the predictions. The program verifies the [bundled files](artifacts/manifest.json) and the final CSV checksum. Expect 19,858 rows with ten distinct product IDs per query. **You can stop here** if you only need the submitted predictions.

### Download and placement for B and C

1. Open [Drive_Weight on Google Drive](https://drive.google.com/drive/folders/1c3PssBsvvbV-h64_2hsEKXahMG8qDVNt?usp=sharing). Select the numbered files listed for your option. The repository already includes the Python scripts and [checksums](inference_steps/weights.json).
2. Create `Drive_Weight` **beside the repository folder**. For example, if `main.py` is in `C:/work/DATA304_final/`, put `07_fusion.zip` in `C:/work/Drive_Weight/`.
3. If Drive packages the download in an extra ZIP, unpack only that outer layer. Keep the numbered ZIPs intact, directly inside `Drive_Weight/`. Avoid a nested `Drive_Weight/Drive_Weight/` folder.
4. For C only, obtain the unmodified course release separately and put the four files directly in `data/project_release/` as shown below.

~~~text
work/
    DATA304_final/             (your clone can have any name)
    |   main.py
    |   requirements.txt
    |   scripts/
    |   artifacts/
    Drive_Weight/              (B needs only 07 and 10)
    |   01_retrieval_ce.zip
    |   02_roberta.zip
    |   03_category.zip
    |   04_review.zip
    |   05_review_roberta.zip
    |   06_full.zip
    |   07_fusion.zip
    |   08_public_bert_electra.zip
    |   09_public_roberta.zip
    |   10_matcher.npz
    data/                      (C only)
        project_release/
            catalog.json
            category_taxonomy.txt
            test_queries.json
            train_gold.json
~~~

### B. CPU replay

From the repository root, load the saved rankers and classifier with the included candidate and encoder scores.

~~~sh
python scripts/replay.py --output outputs/verified_joint.csv
~~~

The script verifies both downloads and writes `outputs/verified_joint.csv`. On repeat runs, choose a new filename to avoid overwriting an existing CSV. If your files are elsewhere, add `--weights "D:/models/Drive_Weight"`.

### C. GPU inference

Use a BF16-capable CUDA GPU and allow 30 GB of additional free space. Install the training dependencies with a CUDA-enabled build of the pinned PyTorch version. The hardware check should print `True`.

~~~sh
python -m pip install -r training/requirements.txt
python -c "import torch; print(torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
python main.py --inference
~~~

The launcher extracts weights automatically into a new or empty `../inference_89joint/` workspace. Keep this directory private because it contains course data. Predictions go to `outputs/89joint_inference.csv`. Only the initial GPU stages have been verified.

If your folders differ from the example, supply the directories explicitly. Replace these example paths with your own.

~~~sh
python main.py --inference --weights "D:/models/Drive_Weight" --release "D:/data/project_release" --work-dir "D:/runs/inference_89joint"
~~~

To resume an interrupted run, repeat the same command with `--resume` using the same inputs, code and workspace containing `progress.json`.

### Optional weight checks and training

With all ten files present, run `python scripts/restore.py` to verify the full bundle. To also extract a standalone copy, run `python scripts/restore.py ../restored_89joint` with a new destination. Neither step is required for inference. For training from the original checkpoints, see the [training guide](training/README.md).

## Pipeline

Given five reviews, the system ranks ten distinct products from a catalog of 50,000. BM25 and BERT retrieve candidates. ELECTRA, RoBERTa and review-level models refine the shortlist. For each of 19,858 queries, the final ranker combines 61 features across 40 candidates, then adjusts scores using metadata and competition across queries.

![Retrieval, reranking and joint scoring pipeline](assets/pipeline.png)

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
