from config import BenchmarkConfig
from datasets.synthetic import load_synthetic
from datasets.preprocessing import select_training_vectors
from evaluation.ground_truth import compute_ground_truth
from experiments.runner import run_all_experiments

config = BenchmarkConfig()

# Small test dataset to keep the test quick.
config.n = 2000
config.nq = 50
config.d = 128
config.k = 10

# Reduce sweeps for this test.
config.lsh_bits = [64, 128]
config.nlist = 20
config.ivf_nlist = [20]
config.ivf_nprobe = [1, 5, 10, 20]
config.pq_nprobe = [1, 5, 10, 20]
config.rerank_nprobe = [1, 5]
config.rerank_candidates = [20, 50]
config.hnsw_efSearch = [16, 32, 64]

# Generate dataset.
xb, xq = load_synthetic(
    dataset="uniform",
    n=config.n,
    nq=config.nq,
    d=config.d,
    seed=config.seed,
    n_clusters=config.n_clusters,
    intrinsic_dim=config.intrinsic_dim,
)

# Training vectors.
training_vectors = select_training_vectors(
    xb,
    training_size=config.training_size,
    seed=config.seed,
)

# Exact ground truth.
_, ground_truth_ids = compute_ground_truth(
    xb,
    xq,
    k=config.k,
)

# Run the experiment.
results = run_all_experiments(
    xb=xb,
    xq=xq,
    training_vectors=training_vectors,
    ground_truth_ids=ground_truth_ids,
    config=config,
)

print("\nINDEX REUSE TEST")
print("=" * 50)
print("Total configurations:", len(results))

for algorithm in sorted(
    set(row["algorithm"] for row in results)
):
    rows = [
        row for row in results
        if row["algorithm"] == algorithm
    ]
    groups = set(
        row["build_group"]
        for row in rows
    )
    print(
        f"{algorithm}: "
        f"{len(rows)} configurations, "
        f"{len(groups)} index builds"
    )

print("\nINDEX REUSE TEST COMPLETED")