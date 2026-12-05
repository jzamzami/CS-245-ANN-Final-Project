from experiments.parameter_sweeps import get_parameter_sweeps

from evaluation.runner import (
    create_index,
    build_index,
    evaluate_index,
)

def get_build_key(algorithm, parameters):
    """
    Return parameters that determine the index construction.
    Search-time parameters are deliberately excluded.
    """
    if algorithm == "exact":
        return ()
    if algorithm == "lsh":
        return (
            parameters["n_bits"],
        )
    if algorithm == "ivf":
        return (
            parameters["nlist"],
        )
    if algorithm in ("ivf_pq", "ivf_pq_rerank"):
        return (
            parameters["nlist"],
            parameters["M"],
            parameters["nbits"],
        )
    if algorithm == "hnsw":
        return (
            parameters["M"],
            parameters["efConstruction"],
        )
    raise ValueError(
        f"Unknown algorithm: {algorithm}"
    )

def run_all_experiments(
    xb,
    xq,
    training_vectors,
    ground_truth_ids,
    config,
):
    """Run parameter sweeps while reusing compatible indexes."""
    sweeps = get_parameter_sweeps(config)
    all_results = []
    for algorithm, configurations in sweeps.items():
        print("\n" + "=" * 60)
        print(f"ALGORITHM: {algorithm.upper()}")
        print("=" * 60)
        # Group configurations by their build-time parameters.
        groups = {}
        for parameters in configurations:
            if (
                "rerank_candidates" in parameters
                and parameters["rerank_candidates"] > xb.shape[0]
            ):
                print(
                    "Skipping configuration: "
                    "rerank_candidates exceeds database size."
                )
                continue
            key = get_build_key(
                algorithm,
                parameters,
            )
            groups.setdefault(key, []).append(
                parameters
            )
        for build_key, group in groups.items():
            print(
                f"\nBuilding {algorithm} index "
                f"for configuration: {build_key}"
            )
            # Use the first configuration to initialize the index.
            initial_parameters = group[0]
            index = create_index(
                algorithm,
                xb.shape[1],
                initial_parameters,
                config.seed,
            )
            # Train and add vectors only once per build group.
            training_time, construction_time = build_index(
                algorithm,
                index,
                xb,
                training_vectors,
            )
            print(
                f"\nSweeping {len(group)} "
                f"search configurations..."
            )
            for parameters in group:
                print(
                    f"\nRunning {algorithm}: {parameters}"
                )
                result = evaluate_index(
                    name=algorithm,
                    index=index,
                    parameters=parameters,
                    xb=xb,
                    xq=xq,
                    ground_truth_ids=ground_truth_ids,
                    config=config,
                    training_time=training_time,
                    construction_time=construction_time,
                )
                result["dataset"] = config.dataset
                result["seed"] = config.seed
                # Record which configurations shared an index.
                result["build_group"] = str(build_key)
                all_results.append(result)
                
    return all_results