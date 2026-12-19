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

After setup, run **one** of these equivalent commands from the repository root.

~~~sh
# Linux, macOS or Git Bash on Windows
sh run_all.sh
~~~

~~~powershell
# Windows PowerShell or any terminal with Python
python main.py
~~~

[run_all.sh](run_all.sh) switches to the repository root and passes all arguments to [main.py](main.py). It uses the active environment's `python` by default. To select a different interpreter, run `PYTHON=python3 sh run_all.sh`.

Open `outputs/2022320325_final.csv` for the predictions. The program verifies the [bundled files](artifacts/manifest.json) and the final CSV checksum. Expect 19,858 rows with ten distinct product IDs per query. **You can stop here** if you only need the submitted predictions.

### B. CPU replay

~~~sh
python scripts/replay.py --download --output outputs/verified_joint.csv
~~~

This downloads only `07_fusion.zip` and `10_matcher.npz` (5.1 MB), then runs the saved classifier and rankers on the bundled candidates and encoder scores. Choose a new output filename on repeat runs.

### C. GPU inference

1. Place the four original course files in `../data/project_release/` beside the repository, as shown [below](#folder-layout). You must obtain them separately.
2. Use a CUDA GPU with BF16 support and a CUDA-enabled build of the pinned PyTorch version. Allow 10.84 GB for downloads plus 30 GB of working space. Check that the second command prints `True`.
3. Run inference from the repository root. The last command fetches all missing weights, extracts them and starts scoring.

~~~sh
python -m pip install -r training/requirements.txt
python -c "import torch; print(torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
python main.py --inference --download
~~~

For the same GPU run via the shell script, replace the last command with `sh run_all.sh --inference --download`.

Predictions go to `outputs/89joint_inference.csv`. Only the initial GPU stages have been verified. Keep the new or empty `../inference_89joint/` workspace private because it contains course data.

For custom paths, replace the example directories below. To resume scoring, append `--resume` to the same command with unchanged inputs and a workspace containing `progress.json`.

~~~sh
python main.py --inference --download --weights "D:/models/Drive_Weight" --release "D:/data/project_release" --work-dir "D:/runs/inference_89joint"
~~~

### Download weights separately

For advance setup, choose **one** command. The downloader uses only the Python 3.12 standard library.

~~~sh
# CPU replay only
python scripts/download_weights.py --minimal

# All ten files for GPU inference
python scripts/download_weights.py
~~~

- Downloads go to `../Drive_Weight/` by default. Pass `--weights PATH` to use the same custom folder for downloading and running.
- Existing files with matching [SHA-256 checksums](inference_steps/weights.json) are skipped. Rerun after an interruption to resume `.part` files where supported. Run one downloader per folder. If verification fails, move the reported file aside before retrying.
- For offline runs after downloading, omit `--download` from B or C. Option A never downloads weights.

### Folder layout

The downloader creates `Drive_Weight` **beside the repository**. For example, if `main.py` is in `C:/work/DATA304_final/`, the fusion archive belongs at `C:/work/Drive_Weight/07_fusion.zip`.

If Drive limits automated access, [download manually](https://drive.google.com/drive/folders/1c3PssBsvvbV-h64_2hsEKXahMG8qDVNt?usp=sharing). Extract only the outer ZIP that Drive may add. Leave the numbered archives intact and avoid nesting `Drive_Weight/Drive_Weight/`.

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
| [run_all.sh](run_all.sh), [main.py](main.py) | Shell and Python entry points for CPU reproduction and GPU inference |
| [src/](src/) | Feature construction, ranking, joint scoring and evaluation |
| [artifacts/](artifacts/) | Candidate IDs, numeric review metadata, encoder scores and rankers. No raw review text. |
| [scripts/](scripts/) | Export, weight verification, extraction and replay |
| [inference_steps/](inference_steps/) | Frozen-model inference stages and weight checksums |
| [training/](training/) | Training and candidate generation |
| [tests/](tests/) | Integrity, ranking and inference checks |

The [experiments branch](https://github.com/jwj-studio/20262R0136DATA30400/tree/experiments) preserves the earlier Git history through Exp16.
