import csv

from evaluation.plots import generate_plots

with open(
    "results/uniform_benchmark_20261204_042151.csv",
    newline="",
    encoding="utf-8",
) as file:
    results = list(csv.DictReader(file))
for row in results:
    for key in [
        "qps",
        "recall_at_k",
        "total_memory_mb",
        "training_time_seconds",
        "construction_time_seconds",
    ]:
        row[key] = float(row[key])

generate_plots(
    results,
    output_dir="plots/test_output",
    target_recall=0.90,
)