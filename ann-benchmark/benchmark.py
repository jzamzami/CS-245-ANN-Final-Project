from pathlib import Path
from datetime import datetime
import faiss
from config import BenchmarkConfig
from datasets.synthetic import load_synthetic
from datasets.sift import load_sift1m
from datasets.preprocessing import select_training_vectors, validate_dataset
from evaluation.ground_truth import load_or_compute_ground_truth
from evaluation.results import save_results
from evaluation.plots import generate_plots
from experiments.runner import run_all_experiments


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

def main(config=None):
    """Execute the complete ANN benchmark."""
    if config is None:
        config = BenchmarkConfig()
    if config.k <= 0 or config.k > config.n:
        raise ValueError(
            "k must be between 1 and the database size."
        )
    if config.nlist > config.n:
        raise ValueError(
            "nlist cannot exceed the database size."
        )
    if config.num_threads <= 0:
        raise ValueError("num_threads must be positive.")
    if config.dataset.lower() == "sift1m":
        config.d = 128

    # --------------------------------------------------
    # Dataset loading
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Training sample
    # --------------------------------------------------

    training_vectors = select_training_vectors(
        xb,
        training_size=config.training_size,
        seed=config.seed,
    )

    print(
        "Training vectors:",
        training_vectors.shape[0],
    )

    # --------------------------------------------------
    # Ground truth
    # --------------------------------------------------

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

    print("\nComputing/loading exact ground truth...")

    _, ground_truth_ids = load_or_compute_ground_truth(
        path=ground_truth_path,
        xb=xb,
        xq=xq,
        k=config.k,
        num_threads=config.num_threads,
        query_batch_size=config.query_batch_size,
    )

    print("Ground truth ready.")

    # --------------------------------------------------
    # Run experiments
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        Path(config.results_dir)
        / (
            f"{config.dataset}_"
            f"benchmark_{timestamp}.csv"
        )
    )

    save_results(
        results,
        output_path,
    )

    # --------------------------------------------------
    # Generate plots
    # --------------------------------------------------

    plot_dir = (
        Path(config.plots_dir)
        / (
            f"{config.dataset}_"
            f"{timestamp}"
        )
    )

    generate_plots(
        results,
        plot_dir,
    )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETED")
    print("=" * 60)
    print("Experiments completed:", len(results))
    print("Results:", output_path)
    print("Plots:", plot_dir)
    print("\nBEST RECALL BY ALGORITHM")

    algorithms = sorted(
        set(row["algorithm"] for row in results)
    )

    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        best = max(
            rows,
            key=lambda row: row["recall_at_k"],
        )
        print(
            f"{algorithm:20s} "
            f"Recall: {best['recall_at_k']:.4f} "
            f"QPS: {best['qps']:.2f}"
        )
    return results

if __name__ == "__main__":
    main()