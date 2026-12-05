import csv
from evaluation.results import save_results

# Load the existing benchmark results.
with open(
    "results/uniform_benchmark_20261204_042151.csv",
    newline="",
    encoding="utf-8",
) as file:
    old_results = list(csv.DictReader(file))

# Convert numeric fields.
numeric_fields = [
    "recall_at_k",
    "qps",
    "total_memory_mb",
    "training_time_seconds",
    "construction_time_seconds",
    "total_build_time_seconds",
]

for row in old_results:
    for field in numeric_fields:
        row[field] = float(row[field])
    # Reconstruct the original parameter dictionary.
    import ast
    row["parameters"] = ast.literal_eval(
        row["parameters"]
    )

save_results(
    old_results,
    "results/test_required_schema.csv",
)

print("\nCSV SCHEMA TEST PASSED")