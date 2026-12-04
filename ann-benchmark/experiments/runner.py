from experiments.parameter_sweeps import get_parameter_sweeps
from evaluation.runner import run_experiment

def run_all_experiments(
    xb,
    xq,
    training_vectors,
    ground_truth_ids,
    config,
):
    """Run every algorithm across all parameter configurations."""
    sweeps = get_parameter_sweeps(config)
    all_results = []
    for algorithm, configurations in sweeps.items():
        print("\n" + "=" * 60)
        print(f"ALGORITHM: {algorithm.upper()}")
        print("=" * 60)
        for parameters in configurations:
            # Skip configurations that exceed the database size.
            if (
                "rerank_candidates" in parameters
                and parameters["rerank_candidates"] > xb.shape[0]
            ):
                continue
            result = run_experiment(
                name=algorithm,
                parameters=parameters,
                xb=xb,
                xq=xq,
                training_vectors=training_vectors,
                ground_truth_ids=ground_truth_ids,
                config=config,
            )
            result["dataset"] = config.dataset
            result["seed"] = config.seed
            all_results.append(result)
    return all_results