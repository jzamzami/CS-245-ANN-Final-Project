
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
from evaluation.results import save_results
from evaluation.plots import generate_plots

from experiments.runner import run_all_experiments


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

    # Dataset settings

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

    # Reproducibility

    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help="Random seed.",
    )

    # Execution settings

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
        help="Batch size for exact ground-truth computation.",
    )

    # Training settings

    parser.add_argument(
        "--training-size",
        type=int,
        default=defaults.training_size,
        help="Number of vectors used to train indexes.",
    )

    # Evaluation settings

    parser.add_argument(
        "--target-recall",
        type=float,
        default=defaults.target_recall,
        help="Target recall used in benchmark summaries.",
    )

    # File locations

    parser.add_argument(
        "--sift-data-dir",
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
        num_threads=args.num_threads,
        repeats=args.repeats,
        warmup=args.warmup,
        query_batch_size=args.query_batch_size,
        training_size=args.training_size,
        target_recall=args.target_recall,
        sift_data_dir=args.sift_data_dir,
        results_dir=args.results_dir,
        plots_dir=args.plots_dir,
        ground_truth_dir=args.ground_truth_dir,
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

    if config.n <= 0:
        raise ValueError("n must be positive.")

    if config.nq <= 0:
        raise ValueError("nq must be positive.")

    if config.k <= 0 or config.k > config.n:
        raise ValueError(
            "k must be between 1 and the database size."
        )

    if config.nlist > config.n:
        raise ValueError(
            "nlist cannot exceed the database size."
        )

    if config.num_threads <= 0:
        raise ValueError(
            "num_threads must be positive."
        )

    if not 0 <= config.target_recall <= 1:
        raise ValueError(
            "target_recall must be between 0 and 1."
        )

    if config.dataset.lower() == "sift1m":
        config.d = 128

    # --------------------------------------------------------
    # Dataset loading
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ANN BENCHMARK")
    print("=" * 60)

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

    print("\nLoading ground truth...")

    if (
        config.dataset.lower() == "sift1m"
        and xb.shape[0] == 1_000_000
    ):

        print("Using official SIFT1M ground truth...")

        ground_truth_ids = load_sift_ground_truth(
            data_dir=config.sift_data_dir,
            nq=xq.shape[0],
            k=config.k,
        )

        ground_truth_ids = np.asarray(
            ground_truth_ids,
            dtype=np.int64,
        )

    else:

        if config.dataset.lower() == "sift1m":
            print(
                "Computing exact ground truth "
                "for the selected SIFT subset..."
            )
        else:
            print("Computing/loading synthetic ground truth...")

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

        _, ground_truth_ids = load_or_compute_ground_truth(
            path=ground_truth_path,
            xb=xb,
            xq=xq,
            k=config.k,
            num_threads=config.num_threads,
            query_batch_size=config.query_batch_size,
        )

    ground_truth_ids = np.asarray(
        ground_truth_ids,
        dtype=np.int64,
    )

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

    print("Ground truth ready.")
    print("Ground-truth shape:", ground_truth_ids.shape)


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
