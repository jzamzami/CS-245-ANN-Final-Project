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

def _get_algorithms(results):
    return sorted(
        set(row["algorithm"] for row in results)
    )

def _plot_recall_vs_qps(ax, results, algorithms):
    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        rows = sorted(
            rows,
            key=lambda row: row["qps"],
        )
        qps = [row["qps"] for row in rows]
        recall = [
            row["recall_at_k"]
            for row in rows
        ]
        ax.plot(
            qps,
            recall,
            marker="o",
            markersize=4,
            label=algorithm,
        )
    ax.set_xlabel("Queries per second (QPS)")
    ax.set_ylabel("Recall@k")
    ax.set_title("(a) Recall vs Search Throughput")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)

def _plot_recall_vs_memory(ax, results, algorithms):
    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        rows = sorted(
            rows,
            key=lambda row: row["total_memory_mb"],
        )
        memory = [
            row["total_memory_mb"]
            for row in rows
        ]
        recall = [
            row["recall_at_k"]
            for row in rows
        ]
        ax.plot(
            memory,
            recall,
            marker="o",
            markersize=4,
            label=algorithm,
        )
    ax.set_xlabel("Index Size (MB)")
    ax.set_ylabel("Recall@k")
    ax.set_title("(b) Recall vs Index Size")
    ax.grid(True, alpha=0.3)


def _plot_target_recall(ax, results, algorithms, target_recall):
    selected = []
    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
            and row["recall_at_k"] >= target_recall
        ]
        if not rows:
            continue
        best = max(
            rows,
            key=lambda row: row["qps"],
        )
        selected.append(best)
    for row in selected:
        algorithm = row["algorithm"]
        ax.scatter(
            row["total_memory_mb"],
            row["qps"],
            s=65,
            label=algorithm,
        )
        ax.annotate(
            row["parameters"],
            (
                row["total_memory_mb"],
                row["qps"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7,
        )
    missing = [
        algorithm
        for algorithm in algorithms
        if algorithm not in {
            row["algorithm"]
            for row in selected
        }
    ]
    if missing:
        ax.text(
            0.02,
            0.98,
            "Target not reached: " + ", ".join(missing),
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=8,
            color="red",
        )
    ax.set_xlabel("Index Size (MB)")
    ax.set_ylabel("Queries per second (QPS)")
    ax.set_title(
        f"(c) Memory vs QPS at Recall@k >= {target_recall}"
    )
    ax.grid(True, alpha=0.3)

def _plot_build_time(ax, results, algorithms):
    training_times = []
    construction_times = []
    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        training_times.append(
            np.median([
                row["training_time_seconds"]
                for row in rows
            ])
        )
        construction_times.append(
            np.median([
                row["construction_time_seconds"]
                for row in rows
            ])
        )
    positions = np.arange(len(algorithms))
    ax.barh(
        positions,
        training_times,
        label="Training",
    )
    ax.barh(
        positions,
        construction_times,
        left=training_times,
        label="Adding vectors",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(algorithms)
    ax.invert_yaxis()
    ax.set_xlabel("Time (seconds)")
    ax.set_title("(d) Index Build Time")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend()

def _generate_four_panel(results, output_dir, target_recall):
    algorithms = _get_algorithms(results)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 11),
    )
    _plot_recall_vs_qps(
        axes[0, 0],
        results,
        algorithms,
    )
    _plot_recall_vs_memory(
        axes[0, 1],
        results,
        algorithms,
    )
    _plot_target_recall(
        axes[1, 0],
        results,
        algorithms,
        target_recall,
    )
    _plot_build_time(
        axes[1, 1],
        results,
        algorithms,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(len(labels), 6),
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        "Approximate Nearest Neighbor Benchmark",
        fontsize=16,
        y=1.02,
    )
    fig.tight_layout(
        rect=[0, 0, 1, 0.94],
    )
    path = output_dir / "four_panel_benchmark.png"
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Plot saved: {path}")

def _generate_individual_plots(results, output_dir):
    algorithms = _get_algorithms(results)
    # Recall versus QPS
    plt.figure(figsize=(10, 7))
    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        rows = sorted(
            rows,
            key=lambda row: row["qps"],
        )
        plt.plot(
            [row["qps"] for row in rows],
            [row["recall_at_k"] for row in rows],
            marker="o",
            label=algorithm,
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
    # Recall versus memory
    plt.figure(figsize=(10, 7))
    for algorithm in algorithms:
        rows = [
            row for row in results
            if row["algorithm"] == algorithm
        ]
        rows = sorted(
            rows,
            key=lambda row: row["total_memory_mb"],
        )
        plt.plot(
            [row["total_memory_mb"] for row in rows],
            [row["recall_at_k"] for row in rows],
            marker="o",
            label=algorithm,
        )
    plt.xlabel("Total Memory (MB)")
    plt.ylabel("Recall@k")
    plt.title("Recall versus Memory Consumption")
    plt.grid(True, alpha=0.3)
    plt.legend()
    _save_plot(
        output_dir / "recall_vs_memory.png"
    )

def generate_plots(
    results,
    output_dir="plots",
    target_recall=0.90,
):
    """Generate the required four-panel figure and supplementary plots."""
    if not results:
        raise ValueError(
            "No results available for plotting."
        )
    if not 0 <= target_recall <= 1:
        raise ValueError(
            "target_recall must be between 0 and 1."
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    _generate_four_panel(
        results,
        output_dir,
        target_recall,
    )
    _generate_individual_plots(
        results,
        output_dir,
    )