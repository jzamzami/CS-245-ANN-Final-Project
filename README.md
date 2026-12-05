# CS 245 ANN Final Project

This project benchmarks the six specified nearest-neighbor search methods using FAISS. And reports Recall@k, queries per second (QPS), index memory, training time, adding time, and total build time. Each benchmark run writes a CSV, a four-panel figure, two individual figures, and a printed fastest-configuration summary.

## 1. Project layout

Run commands from the `ann-benchmark/` directory:

```text
ann-benchmark/
├── algorithms/       # FAISS index implementations
├── datasets/         # Synthetic and SIFT1M data loaders
├── evaluation/       # Ground truth, metrics, timing, results, and plots
├── experiments/      # Parameter sweeps and experiment orchestration
├── tests/            # Supplementary test scripts
├── benchmark.py      # Main command-line benchmark
├── config.py         # Default benchmark configuration
└── requirements.txt  # Python dependencies
```

Generated datasets, cached ground truth, CSV files, and plots are written to runtime output directories. They are not included in this source archive.

## 2. Build the environment

The benchmark requires Python and the packages pinned in `requirements.txt`. Python 3.12 is a suitable environment for this dependency set.

From the repository root:

```bash
cd ann-benchmark
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Then install the dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The pinned dependencies are:

- `faiss-cpu==1.12.0`
- `numpy==2.2.6`
- `matplotlib==3.8.4`


## 3. Obtain the SIFT1M data

For SIFT1M, obtain the standard ANN_SIFT1M dataset from the INRIA TexMex corpus:

- Dataset page: http://corpus-texmex.irisa.fr/
- Archive: `sift.tar.gz`

Download and extract the archive into `ann-benchmark/data/sift1m/`. The loader expects these files:

```text
ann-benchmark/data/sift1m/
├── sift_base.fvecs
├── sift_query.fvecs
└── sift_groundtruth.ivecs
```

For example, on a system with `wget` and `tar`:

```bash
mkdir -p data/sift1m data/sift1m_unpack && cd data/sift1m_unpack && wget ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz && tar -xzf sift.tar.gz && find . -type f \( -name 'sift_base.fvecs' -o -name 'sift_query.fvecs' -o -name 'sift_groundtruth.ivecs' \) -exec cp {} ../sift1m/ \; && cd ../.. && rm -rf data/sift1m_unpack
```

If the archive extracts its files directly into the current directory rather than a `sift/` subdirectory, move the three required files into `data/sift1m/` instead.

The benchmark reads the database and query vectors from the `.fvecs` files. When the official `.ivecs` ground-truth file is present and the full 1,000,000-vector SIFT1M dataset is selected, the benchmark also compares its computed exact ground truth with the official neighbors as an additional validation step.

The SIFT100K experiment uses the first 100,000 database vectors from the same SIFT1M base file and the selected query vectors.

## 4. Reproduce the report experiments and figures

Activate the virtual environment and remain in `ann-benchmark/` before running the commands below.

Each command runs the complete six-method benchmark for one dataset. It generates all required figures for that run:

1. `four_panel_benchmark.png`
   - Recall@k versus QPS
   - Recall@k versus index memory
   - Index memory versus QPS at the target recall, with the fastest qualifying configuration for each method
   - Build time, with training and adding time distinguished
2. `recall_vs_qps.png`
3. `recall_vs_memory.png`

It also writes a CSV containing one row per tested method/configuration and prints the fastest configuration reaching the target recall (0.90 by default), or indicates when a method does not reach it.

### 4.1 Uniform synthetic dataset

This command reproduces the uniform-data benchmark used for the report:

```bash
python -u benchmark.py --dataset uniform --n 20000 --nq 1000 --d 128 --k 10 --seed 42 --num-threads 1 --repeats 5 --warmup 1 --training-size 20000 --results-dir results/uniform --plots-dir plots/uniform --ground-truth-dir results/ground_truth
```

### 4.2 Clustered synthetic dataset

This command reproduces the clustered-data benchmark used for the report:

```bash
python -u benchmark.py --dataset clustered --n 1000000 --nq 10000 --d 128 --k 10 --seed 42 --n-clusters 100 --intrinsic-dim 16 --num-threads 1 --repeats 5 --warmup 1 --training-size 20000 --results-dir results/clustered --plots-dir plots/clustered --ground-truth-dir results/ground_truth
```

### 4.3 SIFT100K

This command uses the SIFT1M files downloaded in Section 3, but benchmarks only the first 100,000 database vectors:

```bash
python -u benchmark.py --dataset sift1m --n 100000 --nq 10000 --k 10 --seed 42 --sift-data-dir data/sift1m --num-threads 1 --repeats 5 --warmup 1 --training-size 20000 --results-dir results/sift100k --plots-dir plots/sift100k --ground-truth-dir results/ground_truth
```

### 4.4 SIFT1M

This command benchmarks all 1,000,000 database vectors:

```bash
python -u benchmark.py --dataset sift1m --n 1000000 --nq 10000 --k 10 --seed 42 --sift-data-dir data/sift1m --num-threads 1 --repeats 5 --warmup 1 --training-size 20000 --results-dir results/sift1m --plots-dir plots/sift1m --ground-truth-dir results/ground_truth
```


## 5. Output files

For each run, the benchmark creates:

- A timestamped CSV in the directory passed to `--results-dir`.
- A timestamped plot directory in the directory passed to `--plots-dir`.
- A cached exact ground-truth file in the directory passed to `--ground-truth-dir`.

The CSV includes the algorithm and configuration parameters, recall, QPS, memory usage, training time, adding time, total build time, and relevant run metadata.

The plot directory contains:

```text
four_panel_benchmark.png
recall_vs_qps.png
recall_vs_memory.png
```

The exact filenames include the dataset name, database size, and run timestamp. Re-running a command creates a new timestamped result rather than overwriting a previous run.

## 6. Benchmark parameters

Unless overridden on the command line, `config.py` defines the parameter sweeps. The main defaults include:

| Method | Parameters swept |
|---|---|
| Exact | No search parameter |
| LSH | Code lengths of 64, 128, and 256 bits |
| IVF-Flat | `nlist` values 50, 100, and 200; several `nprobe` values |
| IVF-PQ | IVF probing values; 16 product-quantization subquantizers with 8 bits each |
| IVF-PQ + reranking | IVF probing values and reranking candidate counts |
| HNSW | `efSearch` values 16, 32, 64, 128, 256, and 512 |

Other default settings include `k=10`, random seed 42, 20,000 training vectors, one FAISS CPU thread, five timing repetitions, one warm-up search, and target recall 0.90.

The command-line interface can be inspected with:

```bash
python benchmark.py --help
```

## 7. Supplementary phase tests

`tests/main_tests.py` contains supplementary small-scale checks for Exact, LSH, IVF, and HNSW on uniform and clustered synthetic data. These checks are separate from the main benchmark and do not generate the report CSV files or figures.

Run them from `ann-benchmark/` with:

```bash
PYTHONPATH=. python tests/main_tests.py
```

The report figures should be reproduced using the four `benchmark.py` commands in Section 4, not the supplementary phase-test script.