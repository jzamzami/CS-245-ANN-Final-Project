import time
import faiss
from datasets.synthetic import uniform_data
from algorithms.exact import ExactIndex
from algorithms.hnsw import HNSWIndex
from evaluation.ground_truth import compute_ground_truth
from evaluation.metrics import recall_at_k
from evaluation.timing import measure_search

# --------------------------------------------------
# Configuration
# --------------------------------------------------

n = 20000
nq = 300
d = 128
k = 10
seed = 42
M = 16
efConstruction = 100

efSearch_values = [
    16,
    32,
    64,
    128,
    256,
    512,
]

# --------------------------------------------------
# Generate dataset
# --------------------------------------------------

xb, xq = uniform_data(
    n=n,
    nq=nq,
    d=d,
    seed=seed,
)

# --------------------------------------------------
# Compute exact ground truth
# --------------------------------------------------

print("\nComputing exact ground truth...")

gt_distances, gt_ids = compute_ground_truth(
    xb,
    xq,
    k=k,
    num_threads=1,
)

# --------------------------------------------------
# Exact baseline
# --------------------------------------------------

print("\nEXACT BASELINE")
exact = ExactIndex(d)
exact.add(xb)

_, exact_ids = exact.search(
    xq,
    k,
)

exact_recall = recall_at_k(
    exact_ids,
    gt_ids,
)

print("Recall:", exact_recall)

# --------------------------------------------------
# HNSW construction
# --------------------------------------------------

print("\nHNSW GRAPH CONSTRUCTION")
previous_threads = faiss.omp_get_max_threads()
faiss.omp_set_num_threads(1)

try:
    build_start = time.perf_counter()
    hnsw = HNSWIndex(
        dimension=d,
        M=M,
        efConstruction=efConstruction,
        efSearch=16,
    )
    hnsw.add(xb)
    build_time = (
        time.perf_counter() - build_start
    )

finally:
    faiss.omp_set_num_threads(previous_threads)

print("M:", M)
print("efConstruction:", efConstruction)
print("Construction time:", build_time, "seconds")
print(
    "Index memory (MB):",
    hnsw.memory_usage() / (1024 ** 2),
)

# --------------------------------------------------
# HNSW search experiments
# --------------------------------------------------

print("\nHNSW SEARCH")

for efSearch in efSearch_values:
    print(
        f"\nTesting HNSW with efSearch={efSearch}"
    )
    hnsw.set_search_parameter(
        efSearch
    )
    distances, ids = hnsw.search(
        xq,
        k,
    )
    recall = recall_at_k(
        ids,
        gt_ids,
    )
    timing = measure_search(
        hnsw,
        xq,
        k,
        repeats=5,
        warmup=1,
        num_threads=1,
    )
    print("Recall:", recall)
    print("QPS:", timing["qps"])
    print(
        "Average query time (ms):",
        timing["elapsed_seconds"] * 1000 / nq,
    )
    print(
        "Index memory (MB):",
        hnsw.memory_usage() / (1024 ** 2),
    )

print("\nPHASE 4 TESTS COMPLETED")