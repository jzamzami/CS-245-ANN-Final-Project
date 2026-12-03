from dataclasses import dataclass

@dataclass
class BenchmarkConfig:
    """Shared defaults for the ANN benchmark."""

    dataset: str = "uniform"
    n: int = 100_000
    nq: int = 1_000
    d: int = 128
    k: int = 10
    seed: int = 42
    num_threads: int = 1
    target_recall: float = 0.90

    # Synthetic clustered dataset parameters.
    n_clusters: int = 100
    intrinsic_dim: int = 16

    # Evaluation parameters.
    repeats: int = 5
    warmup: int = 1
    query_batch_size: int = 256

    # Training sample size for methods that need training.
    training_size: int = 100_000