import faiss
import numpy as np

from datasets.synthetic import uniform_data, clustered_data
from algorithms.exact import ExactIndex
from evaluation.ground_truth import compute_ground_truth
from evaluation.metrics import recall_at_k
from evaluation.timing import measure_search

# Generate uniform dataset
xb, xq = uniform_data(
    n=20000,
    nq=300,
    d=128,
    seed=42,
)

# Build exact index
index = ExactIndex(128)
index.add(xb)

# Search
distances, ids = index.search(xq, 10)

# Compute ground truth
gt_distances, gt_ids = compute_ground_truth(
    xb,
    xq,
    k=10,
)

# Calculate recall
recall = recall_at_k(ids, gt_ids)

# Measure search performance
timing = measure_search(
    index.index,
    xq,
    k=10,
)

print("FAISS:", faiss.__version__)
print("Database shape:", xb.shape)
print("Query shape:", xq.shape)
print("Recall:", recall)
print("QPS:", timing["qps"])
print(
    "Index memory (MB):",
    index.memory_usage() / (1024 ** 2),
)

assert recall == 1.0

print("PHASE 1 TESTS COMPLETED")