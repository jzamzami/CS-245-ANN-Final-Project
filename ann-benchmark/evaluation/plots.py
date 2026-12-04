from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

def _save_plot(path):
    plt.tight_layout()
    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    print(f"Plot saved: {path}")

def generate_plots(results, output_dir="plots"):
    """Generate benchmark comparison plots."""
    if not results:
        raise ValueError("No results available for plotting.")
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    algorithms = sorted(
        set(row["algorithm"] for row in results)
    )

    # --------------------------------------------------
    # 1. Recall versus QPS
    # --------------------------------------------------

    plt.figure(figsize=(10, 7))

    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        plt.scatter(
            [row["qps"] for row in rows],
            [row["recall_at_k"] for row in rows],
            label=algorithm,
            alpha=0.8,
        )

    plt.xlabel("Queries per second (QPS)")
    plt.ylabel("Recall@k")
    plt.title("Recall versus Search Throughput")
    plt.xscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()

    _save_plot(
        output_dir / "recall_vs_qps.png"
    )

    # --------------------------------------------------
    # 2. Recall versus memory
    # --------------------------------------------------

    plt.figure(figsize=(10, 7))

    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        plt.scatter(
            [row["total_memory_mb"] for row in rows],
            [row["recall_at_k"] for row in rows],
            label=algorithm,
            alpha=0.8,
        )

    plt.xlabel("Total Memory (MiB)")
    plt.ylabel("Recall@k")
    plt.title("Recall versus Memory Consumption")
    plt.grid(True, alpha=0.3)
    plt.legend()

    _save_plot(
        output_dir / "recall_vs_memory.png"
    )

    # --------------------------------------------------
    # 3. QPS by algorithm
    # --------------------------------------------------

    plt.figure(figsize=(11, 7))

    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        plt.scatter(
            [algorithm] * len(rows),
            [row["qps"] for row in rows],
            alpha=0.8,
        )

    plt.ylabel("Queries per second (QPS)")
    plt.title("Search Throughput by Algorithm")
    plt.yscale("log")
    plt.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=20)

    _save_plot(
        output_dir / "qps_by_algorithm.png"
    )

    # --------------------------------------------------
    # 4. Construction time by algorithm
    # --------------------------------------------------

    plt.figure(figsize=(11, 7))

    build_times = []

    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        build_times.append([
            row["total_build_time_seconds"]
            for row in rows
        ])

    plt.boxplot(
        build_times,
        tick_labels=algorithms,
    )

    plt.ylabel("Training + Construction Time (seconds)")
    plt.title("Index Build Time by Algorithm")
    plt.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=20)

    _save_plot(
        output_dir / "build_time_by_algorithm.png"
    )