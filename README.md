# DATA304 · Matching five reviews to one product

**Our best Kaggle public Recall@10 is 0.88165 (Exp89 Joint).** The program ranks ten distinct products from 50,000 for each of 19,858 queries. The private leaderboard score is not available to us.

## Quick start

Use 64-bit CPython 3.12 in a fresh environment. Run these commands at the repository root.

~~~sh
python -m pip install -r requirements.txt
python main.py
~~~

The default run writes **outputs/2022320325_final.csv**. It creates the directory automatically. It verifies the intermediate files before loading them and checks the final CSV against the reference SHA-256.

~~~text
33b7418bbfea2be5804e1cadfd6df41c925bb790ddc58d65e1b38c27bbe7dc34
~~~

The alternative shell entry point is **sh run_all.sh**. It forwards arguments to the same program. Set PYTHON to a Python executable if required. LightGBM needs an OpenMP runtime on Linux. CPU inference requires no external services, pretrained downloads, local project paths or GPU. All default inputs ship in [artifacts](artifacts/manifest.json). Keep the entire directory. Running queries in separate batches would change the cross-query correction.

## Optional model archive

[Download Drive_Weight from Google Drive](https://drive.google.com/drive/folders/1c3PssBsvvbV-h64_2hsEKXahMG8qDVNt?usp=sharing). No download is required for the default run.

### Replay with the saved classifier and rankers

Download only **replay.py**, **07_fusion.zip** and **10_matcher.npz** (about 5.1 MB total). Place all three in a folder named Drive_Weight next to the repository directory. Leave 07_fusion.zip intact. Run from the submission root using the environment above and a new output filename.

~~~sh
python ../Drive_Weight/replay.py . outputs/verified_joint.csv
~~~

This uses the supplied candidate and encoder intermediates. It loads the saved metadata classifier and both final rankers and checks the same reference CSV hash. It does not rerun GPU retrieval or encoder inference.

### GPU inference from raw inputs

Run on the original course files and frozen weights with a BF16-capable CUDA GPU. The tested hardware for development was an RTX 5060 Ti with 16 GB. Use the matching CUDA build of PyTorch and the Python environment in training/requirements.txt. Allow at least 30 GB of additional disk space for extracted weights, generated features and scoring batches. Expect many hours of GPU computation.

Keep the nine numbered ZIP archives and 10_matcher.npz together in ../Drive_Weight. Put catalog.json, train_gold.json, test_queries.json and category_taxonomy.txt in ../data/project_release. The launcher checks their hashes against manifests shipped with the code.

~~~sh
python -m pip install -r training/requirements.txt
python main.py --inference --release ../data/project_release --weights ../Drive_Weight --work-dir ../inference_89joint
~~~

For an interrupted run, repeat the same command with --resume. Start in an empty directory for an independent run. Resume only your own trusted working directory with unchanged inputs and code. Keep it outside the submission folder. Do not share it because it contains the course data. Use only one process per work directory.

This path stages inference scripts, builds the BM25 and BERT pool, selects the RoBERTa shortlist from ELECTRA scores, expands candidates with the category graph and review models, then scores 40 candidates. It loads the frozen rankers and metadata matcher, recomputes the dense and ELECTRA boundary updates and writes outputs/89joint_inference.csv. It does not load artifacts/ or train neural networks. The final SHA-256 check raises an error on mismatch. The upstream training workflow remains separate.

**GPU verification completed for the initial stages.** Starting from the course release and frozen weights, we reproduced the BM25 and BERT retrieval results and fused candidate pool for all 19,858 test queries. All 219 input-view batches (including development queries) matched the original run. ELECTRA candidates and scores matched exactly for the first 36 test batches (3,600 queries, 100 candidates per query). We stopped the GPU run at this point and retained the completed batches for resumption. The remaining GPU stages and final CSV were not verified end to end from raw inputs. The byte-for-byte CSV verification below applies to the default run from supplied intermediates.

### Verify or restore all checkpoints

Download all 16 files (10.84 GB) into the same folder. Keep the numbered archives intact. The first command verifies archive and member hashes. The second also extracts into a new directory and requires another 11 GB of free space.

~~~sh
python ../Drive_Weight/restore.py
python ../Drive_Weight/restore.py ../restored_89joint
~~~

The archive includes trained checkpoints, calibration parameters and public model inputs. See inventory.csv for individual paths and hashes. Restoration is separate from the training workflow. The GPU inference command reads the original archive files directly.

## Verified reproduction of the best submission

Both `python main.py` and `python main.py --refit --output outputs/refit.csv` ran to completion from a freshly extracted submission ZIP in a separate CPU environment. **Both CSVs matched the original 0.88165 Kaggle submission byte for byte**, including the order of all 19,858 queries and their ten distinct product IDs. The current test suite includes ten checks for data integrity, ranking and inference staging. See [verification results](docs/results.md).

The verified pipeline starts from the supplied 40 candidates per query and intermediate retrieval and encoder outputs. It reconstructs 61 features, loads or refits the linear and LambdaRank models, computes the dense bonus and boundary adjustment, trains the same-product classifier and applies the cross-query penalty. It reads no final top-ten predictions as inputs.

The [upstream training workflow](training/README.md) uses the course release and [public checkpoints](docs/models.md) to generate the intermediates. A complete GPU rerun takes more than 13 hours on an RTX 5060 Ti 16 GB. A separate fresh run completed BM25 retrieval and was stopped before transformer training. The verification above covers the complete artifact-to-CSV pipeline. GPU training is not bitwise deterministic, so retrained checkpoints can differ slightly from ours. Checks that compare a stage with the original run therefore print a warning instead of stopping. The CPU replay includes all required intermediates. See the [14 training stages](training/README.md#report-experiments-and-source) for the upstream source and input requirements.

![Architecture of the submitted system](docs/pipeline.png)

## Other runs

~~~sh
python main.py --refit --output outputs/refit.csv
python main.py --variant full
python main.py --variant 83A
python main.py --evaluate
python -m unittest discover -s tests -v
~~~

| Command option | Scope | Result |
|---|---|---|
| Default | Joint ranking with all adjustments | 0.88165 public |
| --refit | Refit linear softmax and LambdaRank, then run joint ranking | Same submission hash on the tested system |
| --variant full | Apply the full-data encoder adjustment to 83A | 0.86876 public |
| --variant 83A | Use the original 40-candidate ensemble | 0.86856 public |
| --evaluate | Paired five-fold development evaluation of 83A | 1,516 / 1,340 / 1,585 hits |

The MLP has a fixed 35-iteration budget. Scikit-learn can issue a ConvergenceWarning at that limit. This occurred in the original run as well. Changing the budget changes the experiment. A checksum difference raises an error even if a valid CSV was written. In that case check the software versions and the exact candidate ordering.

## Repository map

| Path | Purpose |
|---|---|
| main.py, run_all.sh | CLI and shell wrapper |
| src/data.py | Integrity, stable top-k and CSV validation |
| src/features.py | Retrieval, temporal and behavioral features |
| src/ranking.py | Linear ranker and LightGBM LambdaRank |
| src/joint.py | Updated BERT and ELECTRA scores, match classifier and competition |
| src/evaluate.py | Grouped out-of-fold evaluation |
| scripts/export_artifacts.py | Convert research caches and course files to portable inputs |
| training/ | Training stages, candidate generation and GPU launcher |
| docs/ | Pipeline diagram, model sources, metrics and reproducibility checks |

See [evaluation notes](docs/results.md) and [artifact schema](docs/artifacts.md). The intermediates contain only numeric values derived from the course data and no review text.

## Experiment history

The [experiments branch](https://github.com/jwj-studio/20262R0136DATA30400/tree/experiments) preserves the earlier notebooks and development history. The default branch contains the final implementation.
