import csv
from pathlib import Path

def save_results(results, output_path):
    """Save benchmark results to a CSV file."""
    if not results:
        raise ValueError("No benchmark results to save.")
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    # Include all columns encountered in the results.
    fieldnames = list(
        dict.fromkeys(
            key
            for result in results
            for key in result
        )
    )
    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to: {output_path}")