import faiss
import numpy as np
from datasets.synthetic import uniform_data
from datasets.preprocessing import select_training_vectors
from algorithms.exact import ExactIndex
from algorithms.lsh import LSHIndex
from algorithms.ivf import IVFIndex
from evaluation.ground_truth import compute_ground_truth
from evaluation.metrics import recall_at_k
from evaluation.timing import measure_search

# --------------------------------------------------
# Generate dataset
# --------------------------------------------------

n = 20000
nq = 300
d = 128
k = 10
seed = 42

xb, xq = uniform_data(
    n=n,
    nq=nq,
    d=d,
    seed=seed,
)

# Select reproducible training sample.
training_vectors = select_training_vectors(
    xb,
    training_size=20000,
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
)

# --------------------------------------------------
# Exact baseline
# --------------------------------------------------

print("\nEXACT SEARCH")
exact = ExactIndex(d)
exact.add(xb)
exact_distances, exact_ids = exact.search(
    xq,
    k,
)
exact_recall = recall_at_k(
    exact_ids,
    gt_ids,
)
print("Recall:", exact_recall)

# --------------------------------------------------
# LSH
# --------------------------------------------------

print("\nLSH SEARCH")

lsh_bits = [64, 128, 256]

for bits in lsh_bits:
    print(f"\nTesting LSH with {bits} bits")
    lsh = LSHIndex(
        dimension=d,
        n_bits=bits,
        seed=seed,
    )
    lsh.train(training_vectors)
    lsh.add(xb)
    distances, ids = lsh.search(
        xq,
        k,
    )
    recall = recall_at_k(
        ids,
        gt_ids,
    )
    timing = measure_search(
        lsh,
        xq,
        k,
        repeats=5,
        warmup=1,
        num_threads=1,
    )
    print("Recall:", recall)
    print("QPS:", timing["qps"])
    print(
        "Memory (MB):",
        lsh.memory_usage() / (1024 ** 2),
    )

# --------------------------------------------------
# IVF
# --------------------------------------------------

print("\nIVF SEARCH")

nlist = 100

ivf = IVFIndex(
    dimension=d,
    nlist=nlist,
    nprobe=1,
)

# Train IVF.
ivf.train(training_vectors)

# Add database vectors.
ivf.add(xb)

nprobe_values = [
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    100,
]

for nprobe in nprobe_values:
    if nprobe > nlist:
        continue
    print(f"\nTesting IVF with nprobe={nprobe}")
    ivf.set_search_parameter(nprobe)
    distances, ids = ivf.search(
        xq,
        k,
    )
    recall = recall_at_k(
        ids,
        gt_ids,
    )
    timing = measure_search(
        ivf,
        xq,
        k,
        repeats=5,
        warmup=1,
        num_threads=1,
    )
    print("Recall:", recall)
    print("QPS:", timing["qps"])
    print(
        "Memory (MB):",
        ivf.memory_usage() / (1024 ** 2),
    )

print("\nPHASE 2 TESTS COMPLETED")