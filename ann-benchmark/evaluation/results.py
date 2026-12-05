import csv
from pathlib import Path

FAMILIES = {
    "exact": "exact baseline",
    "lsh": "hashing",
    "ivf": "partitioning",
    "ivf_pq": "partitioning + compression",
    "ivf_pq_rerank": "compression + reranking",
    "hnsw": "graph",
}

def get_knob(algorithm, parameters):
    """Identify the search-time parameter or parameters."""
    if algorithm == "exact":
        return "none", "none"
    if algorithm == "lsh":
        return "code_length_bits", parameters["n_bits"]
    if algorithm in ("ivf", "ivf_pq"):
        return "nprobe", parameters["nprobe"]
    if algorithm == "ivf_pq_rerank":
        return (
            "nprobe + rerank_candidates",
            (
                f"{parameters['nprobe']} + "
                f"{parameters['rerank_candidates']}"
            ),
        )
    if algorithm == "hnsw":
        return "efSearch", parameters["efSearch"]
    raise ValueError(
        f"Unknown algorithm: {algorithm}"
    )

def prepare_result(result):
    """Convert an internal experiment result to the required CSV format."""
    algorithm = result["algorithm"]
    parameters = result.get("parameters", {})
    if isinstance(parameters, str):
        import ast
        parameters = ast.literal_eval(parameters)
    knob_name, knob_value = get_knob(
        algorithm,
        parameters,
    )
    prepared = {
        "family": FAMILIES[algorithm],
        "method": algorithm,
        "knob_name": knob_name,
        "knob_value": knob_value,
        "recall": result["recall_at_k"],
        "qps": result["qps"],
        "memory_mb": result["total_memory_mb"],
        "train_time": result["training_time_seconds"],
        "add_time": result["construction_time_seconds"],
        "total_build_time": result["total_build_time_seconds"],
    }
    # Preserve useful experimental metadata and individual parameters.
    prepared.update({
        key: value
        for key, value in result.items()
        if key not in prepared
        and key != "parameters"
    })
    prepared["parameters"] = str(parameters)
    return prepared

def save_results(results, output_path):
    """Save benchmark results using the project-required CSV schema."""
    if not results:
        raise ValueError(
            "No benchmark results to save."
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    prepared_results = [
        prepare_result(result)
        for result in results
    ]
    # Required columns appear first.
    required_columns = [
        "family",
        "method",
        "knob_name",
        "knob_value",
        "recall",
        "qps",
        "memory_mb",
        "train_time",
        "add_time",
        "total_build_time",
    ]
    additional_columns = list(dict.fromkeys(
        key
        for result in prepared_results
        for key in result
        if key not in required_columns
    ))
    fieldnames = (
        required_columns + additional_columns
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
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(prepared_results)
    print(
        f"Results saved to: {output_path}"
    )