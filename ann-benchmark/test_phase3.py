import faiss
from datasets.synthetic import uniform_data
from datasets.preprocessing import select_training_vectors
from algorithms.exact import ExactIndex
from algorithms.ivf_pq import IVFPQIndex
from algorithms.ivf_pq_rerank import IVFPQRerankIndex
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
nlist = 100
M = 16
nbits = 8

xb, xq = uniform_data(
    n=n,
    nq=nq,
    d=d,
    seed=seed,
)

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

print("\nEXACT BASELINE")

exact = ExactIndex(d)
exact.add(xb)

_, exact_ids = exact.search(
    xq,
    k,
)

print(
    "Recall:",
    recall_at_k(exact_ids, gt_ids),
)

# --------------------------------------------------
# IVF-PQ
# --------------------------------------------------

print("\nIVF-PQ SEARCH")

pq = IVFPQIndex(
    dimension=d,
    nlist=nlist,
    M=M,
    nbits=nbits,
    nprobe=1,
    seed=seed,
)

print("Training IVF-PQ...")
pq.train(training_vectors)

print("Adding vectors...")
pq.add(xb)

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
    print(
        f"\nTesting IVF-PQ with nprobe={nprobe}"
    )
    pq.set_search_parameter(nprobe)
    distances, ids = pq.search(
        xq,
        k,
    )
    recall = recall_at_k(
        ids,
        gt_ids,
    )
    timing = measure_search(
        pq,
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
        pq.memory_usage() / (1024 ** 2),
    )

# --------------------------------------------------
# IVF-PQ with exact reranking
# --------------------------------------------------

print("\nIVF-PQ WITH EXACT RERANKING")

rerank = IVFPQRerankIndex(
    dimension=d,
    nlist=nlist,
    M=M,
    nbits=nbits,
    nprobe=1,
    rerank_candidates=100,
    seed=seed,
)

print("Training IVF-PQ reranking index...")
rerank.train(training_vectors)

print("Adding vectors...")
rerank.add(xb)

rerank_nprobe_values = [
    1,
    4,
    16,
    64,
    100,
]

candidate_values = [
    20,
    50,
    100,
    200,
    500,
    1000,
]

for nprobe in rerank_nprobe_values:
    rerank.set_search_parameter(nprobe)
    for candidates in candidate_values:
        rerank.set_rerank_candidates(
            candidates
        )
        print(
            f"\nTesting reranking: "
            f"nprobe={nprobe}, "
            f"candidates={candidates}"
        )
        distances, ids = rerank.search(
            xq,
            k,
        )
        recall = recall_at_k(
            ids,
            gt_ids,
        )
        timing = measure_search(
            rerank,
            xq,
            k,
            repeats=5,
            warmup=1,
            num_threads=1,
        )
        print("Recall:", recall)
        print("QPS:", timing["qps"])
        print(
            "Compressed index memory (MB):",
            rerank.memory_usage() / (1024 ** 2),
        )
        print(
            "Original vector storage (MB):",
            rerank.rerank_storage_bytes() / (1024 ** 2),
        )
        print(
            "Total storage (MB):",
            (
                rerank.memory_usage()
                + rerank.rerank_storage_bytes()
            ) / (1024 ** 2),
        )

print("\nPHASE 3 TESTS COMPLETED")