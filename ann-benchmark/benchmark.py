
from pathlib import Path
from datetime import datetime
import argparse

import faiss
import numpy as np

from config import BenchmarkConfig

from datasets.synthetic import load_synthetic
from datasets.sift import (
    load_sift1m,
    load_sift_ground_truth,
)

from datasets.preprocessing import (
    select_training_vectors,
    validate_dataset,
)

from evaluation.ground_truth import load_or_compute_ground_truth
from evaluation.metrics import recall_at_k
from evaluation.results import save_results
from evaluation.plots import generate_plots

from experiments.runner import run_all_experiments


# ============================================================
# AVAILABLE METHODS
# ============================================================

AVAILABLE_METHODS = [
    "exact",
    "lsh",
    "ivf",
    "ivf_pq",
    "ivf_pq_rerank",
    "hnsw",
]


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset(config):
    """Load the selected synthetic or real-world dataset."""

    if config.dataset.lower() == "sift1m":

        xb, xq = load_sift1m(
            data_dir=config.sift_data_dir,
            n=config.n,
            nq=config.nq,
        )

    else:

        xb, xq = load_synthetic(
            dataset=config.dataset,
            n=config.n,
            nq=config.nq,
            d=config.d,
            seed=config.seed,
            n_clusters=config.n_clusters,
            intrinsic_dim=config.intrinsic_dim,
        )

    return validate_dataset(xb, xq)


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_config(config):
    """Validate dataset, execution and algorithm parameters."""

    if config.dataset not in [
        "uniform",
        "clustered",
        "sift1m",
    ]:
        raise ValueError("Unknown dataset.")

    if config.n <= 0:
        raise ValueError("n must be positive.")

    if config.nq <= 0:
        raise ValueError("nq must be positive.")

    if config.k <= 0 or config.k > config.n:
        raise ValueError(
            "k must be between 1 and the database size."
        )

    if config.dataset == "sift1m":
        config.d = 128

    if config.d <= 0:
        raise ValueError("d must be positive.")

    if config.num_threads <= 0:
        raise ValueError("num_threads must be positive.")

    if config.repeats <= 0:
        raise ValueError("repeats must be positive.")

    if config.warmup < 0:
        raise ValueError("warmup cannot be negative.")

    if config.query_batch_size <= 0:
        raise ValueError(
            "query_batch_size must be positive."
        )

    if config.training_size <= 0:
        raise ValueError(
            "training_size must be positive."
        )

    if not 0 <= config.target_recall <= 1:
        raise ValueError(
            "target_recall must be between 0 and 1."
        )

    # --------------------------------------------------------
    # Methods
    # --------------------------------------------------------

    if not config.methods:
        raise ValueError(
            "At least one method must be selected."
        )

    unknown_methods = (
        set(config.methods) - set(AVAILABLE_METHODS)
    )

    if unknown_methods:
        raise ValueError(
            f"Unknown methods: {sorted(unknown_methods)}"
        )

    # --------------------------------------------------------
    # IVF parameters
    # --------------------------------------------------------

    if config.nlist <= 0:
        raise ValueError("nlist must be positive.")

    if config.nlist > config.n:
        raise ValueError(
            "nlist cannot exceed the database size."
        )

    if not config.ivf_nlist:
        raise ValueError(
            "At least one IVF cell count is required."
        )

    if any(
        value <= 0 or value > config.n
        for value in config.ivf_nlist
    ):
        raise ValueError(
            "Every IVF cell count must be between 1 and n."
        )

    if not config.ivf_nprobe:
        raise ValueError(
            "At least one IVF nprobe value is required."
        )

    if any(value <= 0 for value in config.ivf_nprobe):
        raise ValueError(
            "All IVF nprobe values must be positive."
        )

    # --------------------------------------------------------
    # LSH parameters
    # --------------------------------------------------------

    if not config.lsh_bits:
        raise ValueError(
            "At least one LSH code length is required."
        )

    if any(
        value <= 0 or value % 8 != 0
        for value in config.lsh_bits
    ):
        raise ValueError(
            "LSH code lengths must be positive multiples of 8."
        )

    # --------------------------------------------------------
    # PQ parameters
    # --------------------------------------------------------

    if config.pq_M <= 0 or config.d % config.pq_M != 0:
        raise ValueError(
            "PQ M must be positive and divide the dimension."
        )

    if not 1 <= config.pq_nbits <= 8:
        raise ValueError(
            "PQ nbits must be between 1 and 8."
        )

    if not config.pq_nprobe:
        raise ValueError(
            "At least one PQ nprobe value is required."
        )

    if any(value <= 0 for value in config.pq_nprobe):
        raise ValueError(
            "All PQ nprobe values must be positive."
        )

    # --------------------------------------------------------
    # Reranking parameters
    # --------------------------------------------------------

    if not config.rerank_nprobe:
        raise ValueError(
            "At least one reranking nprobe value is required."
        )

    if any(value <= 0 for value in config.rerank_nprobe):
        raise ValueError(
            "All reranking nprobe values must be positive."
        )

    if not config.rerank_candidates:
        raise ValueError(
            "At least one reranking candidate count is required."
        )

    if any(
        value < config.k or value > config.n
        for value in config.rerank_candidates
    ):
        raise ValueError(
            "Reranking candidate counts must be between k and n."
        )

    # --------------------------------------------------------
    # HNSW parameters
    # --------------------------------------------------------

    if config.hnsw_M <= 0:
        raise ValueError("HNSW M must be positive.")

    if config.hnsw_efConstruction <= 0:
        raise ValueError(
            "HNSW efConstruction must be positive."
        )

    if not config.hnsw_efSearch:
        raise ValueError(
            "At least one HNSW efSearch value is required."
        )

    if any(value <= 0 for value in config.hnsw_efSearch):
        raise ValueError(
            "All HNSW efSearch values must be positive."
        )

    # --------------------------------------------------------
    # Training sample
    # --------------------------------------------------------

    effective_training_size = min(
        config.training_size,
        config.n,
    )

    required_centroids = []

    if "ivf" in config.methods:
        required_centroids.extend(config.ivf_nlist)

    if "ivf_pq" in config.methods:
        required_centroids.append(config.nlist)

    if "ivf_pq_rerank" in config.methods:
        required_centroids.append(config.nlist)

    if required_centroids and (
        effective_training_size < max(required_centroids)
    ):
        raise ValueError(
            "The training sample must contain at least "
            "as many vectors as the largest IVF nlist."
        )


# ============================================================
# TARGET RECALL SUMMARY
# ============================================================

def print_target_recall_summary(results, target_recall):
    """Print the fastest configuration reaching target recall."""

    print("\n" + "=" * 75)

    print(
        f"FASTEST CONFIGURATION AT TARGET RECALL "
        f"({target_recall:.2f})"
    )

    print("=" * 75)

    algorithms = sorted(
        set(row["algorithm"] for row in results)
    )

    for algorithm in algorithms:

        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]

        eligible = [
            row for row in rows
            if row["recall_at_k"] >= target_recall
        ]

        if not eligible:

            best_recall = max(
                rows,
                key=lambda row: row["recall_at_k"],
            )

            print(f"\n{algorithm.upper()}: TARGET NOT REACHED")

            print(
                f"  Best achieved recall: "
                f"{best_recall['recall_at_k']:.4f}"
            )

            print(
                f"  Best configuration: "
                f"{best_recall['parameters']}"
            )

            continue

        best = max(
            eligible,
            key=lambda row: row["qps"],
        )

        print(f"\n{algorithm.upper()}")

        print(
            f"  Recall: "
            f"{best['recall_at_k']:.4f}"
        )

        print(
            f"  QPS: "
            f"{best['qps']:.2f}"
        )

        print(
            f"  Memory: "
            f"{best['total_memory_mb']:.3f} MB"
        )

        print(
            f"  Training time: "
            f"{best['training_time_seconds']:.3f} seconds"
        )

        print(
            f"  Adding time: "
            f"{best['construction_time_seconds']:.3f} seconds"
        )

        print(
            f"  Total build time: "
            f"{best['total_build_time_seconds']:.3f} seconds"
        )

        print(
            f"  Parameters: "
            f"{best['parameters']}"
        )


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def build_argument_parser():
    """Create the command-line interface."""

    defaults = BenchmarkConfig()

    parser = argparse.ArgumentParser(
        description="FAISS Approximate Nearest Neighbor Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --------------------------------------------------------
    # Dataset settings
    # --------------------------------------------------------

    parser.add_argument(
        "--dataset",
        type=str,
        choices=["uniform", "clustered", "sift1m"],
        default=defaults.dataset,
        help="Dataset to benchmark.",
    )

    parser.add_argument(
        "--n",
        type=int,
        default=defaults.n,
        help="Number of database vectors.",
    )

    parser.add_argument(
        "--nq",
        type=int,
        default=defaults.nq,
        help="Number of query vectors.",
    )

    parser.add_argument(
        "--d",
        type=int,
        default=defaults.d,
        help="Vector dimensionality.",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=defaults.k,
        help="Number of nearest neighbors.",
    )

    parser.add_argument(
        "--n-clusters",
        type=int,
        default=defaults.n_clusters,
        help="Number of clusters in synthetic clustered data.",
    )

    parser.add_argument(
        "--intrinsic-dim",
        type=int,
        default=defaults.intrinsic_dim,
        help="Intrinsic dimension of clustered synthetic data.",
    )

    # --------------------------------------------------------
    # Method selection
    # --------------------------------------------------------

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=AVAILABLE_METHODS,
        default=defaults.methods,
        help="Algorithms to benchmark.",
    )

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help="Random seed.",
    )

    # --------------------------------------------------------
    # Execution settings
    # --------------------------------------------------------

    parser.add_argument(
        "--num-threads",
        type=int,
        default=defaults.num_threads,
        help="Number of FAISS CPU threads.",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=defaults.repeats,
        help="Number of search timing repetitions.",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=defaults.warmup,
        help="Number of warmup searches.",
    )

    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=defaults.query_batch_size,
        help="Batch size for search and ground-truth computation.",
    )

    # --------------------------------------------------------
    # Training settings
    # --------------------------------------------------------

    parser.add_argument(
        "--training-size",
        type=int,
        default=defaults.training_size,
        help="Number of vectors used to train indexes.",
    )

    # --------------------------------------------------------
    # Evaluation settings
    # --------------------------------------------------------

    parser.add_argument(
        "--target-recall",
        type=float,
        default=defaults.target_recall,
        help="Target recall used in benchmark summaries.",
    )

    # --------------------------------------------------------
    # File locations
    # --------------------------------------------------------

    parser.add_argument(
        "--sift-data-dir",
        "--data-dir",
        dest="sift_data_dir",
        type=str,
        default=defaults.sift_data_dir,
        help="Directory containing SIFT1M files.",
    )

    parser.add_argument(
        "--results-dir",
        type=str,
        default=defaults.results_dir,
        help="Directory for CSV results.",
    )

    parser.add_argument(
        "--plots-dir",
        type=str,
        default=defaults.plots_dir,
        help="Directory for generated plots.",
    )

    parser.add_argument(
        "--ground-truth-dir",
        type=str,
        default=defaults.ground_truth_dir,
        help="Directory for cached exact ground truth.",
    )

    # ========================================================
    # LSH parameters
    # ========================================================

    parser.add_argument(
        "--lsh-bits",
        nargs="+",
        type=int,
        default=defaults.lsh_bits,
        help="LSH binary code lengths in bits.",
    )

    # ========================================================
    # IVF parameters
    # ========================================================

    parser.add_argument(
        "--nlist",
        type=int,
        default=defaults.nlist,
        help="Number of IVF cells for IVF-PQ methods.",
    )

    parser.add_argument(
        "--ivf-nlist",
        nargs="+",
        type=int,
        default=defaults.ivf_nlist,
        help="IVF cell counts to compare.",
    )

    parser.add_argument(
        "--ivf-nprobe",
        nargs="+",
        type=int,
        default=defaults.ivf_nprobe,
        help="IVF cells to probe.",
    )

    # ========================================================
    # IVF-PQ parameters
    # ========================================================

    parser.add_argument(
        "--pq-m",
        type=int,
        default=defaults.pq_M,
        help="Number of PQ sub-quantizers.",
    )

    parser.add_argument(
        "--pq-nbits",
        type=int,
        default=defaults.pq_nbits,
        help="Bits per PQ sub-quantizer.",
    )

    parser.add_argument(
        "--pq-nprobe",
        nargs="+",
        type=int,
        default=defaults.pq_nprobe,
        help="IVF cells to probe for IVF-PQ.",
    )

    # ========================================================
    # IVF-PQ reranking parameters
    # ========================================================

    parser.add_argument(
        "--rerank-nprobe",
        nargs="+",
        type=int,
        default=defaults.rerank_nprobe,
        help="IVF cells to probe for reranking.",
    )

    parser.add_argument(
        "--rerank-candidates",
        nargs="+",
        type=int,
        default=defaults.rerank_candidates,
        help="Number of candidates to rerank exactly.",
    )

    # ========================================================
    # HNSW parameters
    # ========================================================

    parser.add_argument(
        "--hnsw-m",
        type=int,
        default=defaults.hnsw_M,
        help="Maximum graph connections per HNSW node.",
    )

    parser.add_argument(
        "--hnsw-ef-construction",
        type=int,
        default=defaults.hnsw_efConstruction,
        help="HNSW construction beam width.",
    )

    parser.add_argument(
        "--hnsw-ef-search",
        nargs="+",
        type=int,
        default=defaults.hnsw_efSearch,
        help="HNSW search beam widths.",
    )

    return parser


# ============================================================
# CONFIGURATION FROM ARGUMENTS
# ============================================================

def config_from_args(args):
    """Convert command-line arguments into BenchmarkConfig."""

    return BenchmarkConfig(
        dataset=args.dataset,
        n=args.n,
        nq=args.nq,
        d=args.d,
        k=args.k,
        seed=args.seed,

        methods=args.methods,

        num_threads=args.num_threads,
        repeats=args.repeats,
        warmup=args.warmup,
        query_batch_size=args.query_batch_size,

        training_size=args.training_size,

        n_clusters=args.n_clusters,
        intrinsic_dim=args.intrinsic_dim,

        target_recall=args.target_recall,

        sift_data_dir=args.sift_data_dir,

        results_dir=args.results_dir,
        plots_dir=args.plots_dir,
        ground_truth_dir=args.ground_truth_dir,

        lsh_bits=args.lsh_bits,

        nlist=args.nlist,
        ivf_nlist=args.ivf_nlist,
        ivf_nprobe=args.ivf_nprobe,

        pq_M=args.pq_m,
        pq_nbits=args.pq_nbits,
        pq_nprobe=args.pq_nprobe,

        rerank_nprobe=args.rerank_nprobe,
        rerank_candidates=args.rerank_candidates,

        hnsw_M=args.hnsw_m,
        hnsw_efConstruction=args.hnsw_ef_construction,
        hnsw_efSearch=args.hnsw_ef_search,
    )


# ============================================================
# GROUND-TRUTH VALIDATION
# ============================================================

def validate_official_sift_ground_truth(
    config,
    xb,
    ground_truth_ids,
):
    """
    Optionally compare our own exact SIFT1M ground truth
    against the official TEXMEX ground-truth file.

    The official file is used only for validation.
    It never replaces our own exact computation.
    """

    if config.dataset != "sift1m":
        return

    if xb.shape[0] != 1_000_000:
        return

    official_path = (
        Path(config.sift_data_dir)
        / "sift_groundtruth.ivecs"
    )

    compressed_path = (
        Path(config.sift_data_dir)
        / "sift_groundtruth.ivecs.gz"
    )

    if not official_path.is_file() and not compressed_path.is_file():

        print(
            "Official SIFT ground truth not found. "
            "Skipping optional validation."
        )

        return

    print(
        "\nComparing our exact ground truth "
        "against official SIFT ground truth..."
    )

    official_ids = load_sift_ground_truth(
        data_dir=config.sift_data_dir,
        nq=config.nq,
        k=config.k,
    )

    validation_recall = recall_at_k(
        ground_truth_ids,
        official_ids,
    )

    print(
        f"Agreement with official SIFT ground truth: "
        f"{validation_recall:.6f}"
    )


# ============================================================
# MAIN BENCHMARK
# ============================================================

def main(config=None):
    """Execute the complete ANN benchmark."""

    if config is None:
        config = BenchmarkConfig()

    # --------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------

    validate_config(config)

    # --------------------------------------------------------
    # Dataset loading
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ANN BENCHMARK")
    print("=" * 60)

    print("\nSelected methods:", ", ".join(config.methods))

    print("\nLoading dataset...")

    xb, xq = load_dataset(config)

    print("Dataset:", config.dataset)
    print("Database shape:", xb.shape)
    print("Query shape:", xq.shape)
    print("Dimensions:", xb.shape[1])
    print("k:", config.k)
    print("Target recall:", config.target_recall)

    # --------------------------------------------------------
    # Training sample
    # --------------------------------------------------------

    training_vectors = select_training_vectors(
        xb,
        training_size=config.training_size,
        seed=config.seed,
    )

    print(
        "Training vectors:",
        training_vectors.shape[0],
    )

    # --------------------------------------------------------
    # Ground truth
    # --------------------------------------------------------

    print("\nPreparing exact ground truth...")

    ground_truth_path = (
        Path(config.ground_truth_dir)
        / (
            f"{config.dataset}_"
            f"n{xb.shape[0]}_"
            f"nq{xq.shape[0]}_"
            f"d{xb.shape[1]}_"
            f"k{config.k}_"
            f"seed{config.seed}.npz"
        )
    )

    print(
        "Computing/loading ground truth using "
        "exact brute-force search..."
    )

    ground_truth_distances, ground_truth_ids = (
        load_or_compute_ground_truth(
            path=ground_truth_path,
            xb=xb,
            xq=xq,
            k=config.k,
            num_threads=config.num_threads,
            query_batch_size=config.query_batch_size,
        )
    )

    ground_truth_ids = np.asarray(
        ground_truth_ids,
        dtype=np.int64,
    )

    # --------------------------------------------------------
    # Validate ground truth
    # --------------------------------------------------------

    expected_shape = (
        xq.shape[0],
        config.k,
    )

    if ground_truth_ids.shape != expected_shape:
        raise ValueError(
            f"Ground-truth shape {ground_truth_ids.shape} "
            f"does not match {expected_shape}."
        )

    if (
        np.any(ground_truth_ids < 0)
        or np.any(ground_truth_ids >= xb.shape[0])
    ):
        raise ValueError(
            "Ground-truth IDs are outside the database range."
        )

    if not np.isfinite(ground_truth_distances).all():
        raise ValueError(
            "Ground-truth distances contain invalid values."
        )

    print("Ground truth ready.")
    print("Ground-truth shape:", ground_truth_ids.shape)
    print("Ground truth:", ground_truth_path)

    # --------------------------------------------------------
    # Optional official SIFT validation
    # --------------------------------------------------------

    validate_official_sift_ground_truth(
        config=config,
        xb=xb,
        ground_truth_ids=ground_truth_ids,
    )

    # --------------------------------------------------------
    # Run experiments
    # --------------------------------------------------------

    previous_threads = faiss.omp_get_max_threads()

    faiss.omp_set_num_threads(
        config.num_threads
    )

    try:

        results = run_all_experiments(
            xb=xb,
            xq=xq,
            training_vectors=training_vectors,
            ground_truth_ids=ground_truth_ids,
            config=config,
        )

    finally:

        faiss.omp_set_num_threads(
            previous_threads
        )

    if not results:
        raise RuntimeError(
            "No experiments were completed."
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        Path(config.results_dir)
        / (
            f"{config.dataset}_"
            f"n{xb.shape[0]}_"
            f"nq{xq.shape[0]}_"
            f"benchmark_{timestamp}.csv"
        )
    )

    save_results(
        results,
        output_path,
    )

    # --------------------------------------------------------
    # Generate plots
    # --------------------------------------------------------

    plot_dir = (
        Path(config.plots_dir)
        / (
            f"{config.dataset}_"
            f"n{xb.shape[0]}_"
            f"{timestamp}"
        )
    )

    generate_plots(
        results,
        output_dir=plot_dir,
        target_recall=config.target_recall,
    )

    # --------------------------------------------------------
    # Target recall summary
    # --------------------------------------------------------

    print_target_recall_summary(
        results,
        config.target_recall,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETED")
    print("=" * 60)

    print("Dataset:", config.dataset)
    print("Methods:", ", ".join(config.methods))
    print("Experiments completed:", len(results))
    print("Results:", output_path)
    print("Plots:", plot_dir)

    return results


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = build_argument_parser()

    args = parser.parse_args()

    config = config_from_args(args)

    main(config)
