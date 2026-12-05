
from dataclasses import dataclass, field


@dataclass
class BenchmarkConfig:
    """Shared configuration for the ANN benchmark."""

    # ==================================================
    # Dataset configuration
    # ==================================================

    dataset: str = "sift1m"

    n: int = 1_000_000
    nq: int = 10_000
    d: int = 128
    k: int = 10

    seed: int = 42

    sift_data_dir: str = "data/sift1m"

    # ==================================================
    # Algorithm selection
    # ==================================================

    methods: list = field(
        default_factory=lambda: [
            "exact",
            "lsh",
            "ivf",
            "ivf_pq",
            "ivf_pq_rerank",
            "hnsw",
        ]
    )

    # ==================================================
    # Execution settings
    # ==================================================

    num_threads: int = 1

    repeats: int = 5

    warmup: int = 1

    query_batch_size: int = 256

    # ==================================================
    # Training settings
    # ==================================================

    training_size: int = 20_000

    # ==================================================
    # Synthetic clustered dataset
    # ==================================================

    n_clusters: int = 100

    intrinsic_dim: int = 16

    # ==================================================
    # Target recall
    # ==================================================

    target_recall: float = 0.90

    # ==================================================
    # Output directories
    # ==================================================

    results_dir: str = "results"

    plots_dir: str = "plots"

    ground_truth_dir: str = "results/ground_truth"

    # ==================================================
    # LSH parameters
    # ==================================================

    lsh_bits: list = field(
        default_factory=lambda: [
            64,
            128,
            256,
        ]
    )

    # ==================================================
    # IVF parameters
    # ==================================================

    # Default number of cells for IVF-PQ methods.
    nlist: int = 100

    # Number of IVF cells to compare.
    ivf_nlist: list = field(
        default_factory=lambda: [
            50,
            100,
            200,
        ]
    )

    # Number of cells probed.
    ivf_nprobe: list = field(
        default_factory=lambda: [
            1,
            2,
            4,
            8,
            16,
            32,
            50,
            64,
            100,
            200,
        ]
    )

    # ==================================================
    # IVF-PQ parameters
    # ==================================================

    pq_M: int = 16

    pq_nbits: int = 8

    pq_nprobe: list = field(
        default_factory=lambda: [
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            100,
        ]
    )

    # ==================================================
    # IVF-PQ reranking parameters
    # ==================================================

    rerank_nprobe: list = field(
        default_factory=lambda: [
            1,
            4,
            16,
            64,
            100,
        ]
    )

    rerank_candidates: list = field(
        default_factory=lambda: [
            20,
            50,
            100,
            200,
            500,
            1000,
        ]
    )

    # ==================================================
    # HNSW parameters
    # ==================================================

    hnsw_M: int = 16

    hnsw_efConstruction: int = 100

    hnsw_efSearch: list = field(
        default_factory=lambda: [
            16,
            32,
            64,
            128,
            256,
            512,
        ]
    )