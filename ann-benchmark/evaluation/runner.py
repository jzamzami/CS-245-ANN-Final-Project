import time
from algorithms.exact import ExactIndex
from algorithms.lsh import LSHIndex
from algorithms.ivf import IVFIndex
from algorithms.ivf_pq import IVFPQIndex
from algorithms.ivf_pq_rerank import IVFPQRerankIndex
from algorithms.hnsw import HNSWIndex
from evaluation.metrics import recall_at_k
from evaluation.timing import measure_search


def create_index(name, dimension, parameters, seed):
    """Create an ANN index using its selected configuration."""
    if name == "exact":
        return ExactIndex(dimension)
    if name == "lsh":
        return LSHIndex(
            dimension,
            n_bits=parameters["n_bits"],
            seed=seed,
        )
    if name == "ivf":
        return IVFIndex(
            dimension,
            nlist=parameters["nlist"],
            nprobe=parameters["nprobe"],
        )
    if name == "ivf_pq":
        return IVFPQIndex(
            dimension,
            nlist=parameters["nlist"],
            M=parameters["M"],
            nbits=parameters["nbits"],
            nprobe=parameters["nprobe"],
            seed=seed,
        )
    if name == "ivf_pq_rerank":
        return IVFPQRerankIndex(
            dimension,
            nlist=parameters["nlist"],
            M=parameters["M"],
            nbits=parameters["nbits"],
            nprobe=parameters["nprobe"],
            rerank_candidates=parameters["rerank_candidates"],
            seed=seed,
        )
    if name == "hnsw":
        return HNSWIndex(
            dimension,
            M=parameters["M"],
            efConstruction=parameters["efConstruction"],
            efSearch=parameters["efSearch"],
        )
    raise ValueError(f"Unknown algorithm: {name}")

def run_experiment(
    name,
    parameters,
    xb,
    xq,
    training_vectors,
    ground_truth_ids,
    config,
):
    """Run one complete experiment and return its measurements."""
    print(f"\nRunning {name}: {parameters}")
    index = create_index(
        name,
        xb.shape[1],
        parameters,
        config.seed,
    )
    # Train the index.
    training_start = time.perf_counter()
    index.train(training_vectors)
    training_time = (
        time.perf_counter() - training_start
    )
    # Build the index by adding database vectors.
    construction_start = time.perf_counter()
    index.add(xb)
    construction_time = (
        time.perf_counter() - construction_start
    )
    # Measure search quality.
    _, approximate_ids = index.search(
        xq,
        config.k,
    )
    recall = recall_at_k(
        approximate_ids,
        ground_truth_ids,
    )
    # Measure search performance.
    timing = measure_search(
        index,
        xq,
        config.k,
        repeats=config.repeats,
        warmup=config.warmup,
        num_threads=config.num_threads,
        query_batch_size=config.query_batch_size,
    )
    # Measure index storage.
    index_memory = index.memory_usage()
    additional_memory = 0
    if name == "ivf_pq_rerank":
        additional_memory = index.rerank_storage_bytes()
    total_memory = (
        index_memory + additional_memory
    )
    result = {
        "algorithm": name,
        "parameters": str(parameters),
        "recall_at_k": recall,
        "qps": timing["qps"],
        "search_time_seconds": timing["elapsed_seconds"],
        "average_query_time_ms": (
            timing["elapsed_seconds"]
            / xq.shape[0]
            * 1000
        ),
        "training_time_seconds": training_time,
        "construction_time_seconds": construction_time,
        "total_build_time_seconds": (
            training_time + construction_time
        ),
        "index_memory_bytes": index_memory,
        "additional_memory_bytes": additional_memory,
        "total_memory_bytes": total_memory,
        "index_memory_mb": index_memory / (1024 ** 2),
        "additional_memory_mb": additional_memory / (1024 ** 2),
        "total_memory_mb": total_memory / (1024 ** 2),
        "database_size": xb.shape[0],
        "query_count": xq.shape[0],
        "dimension": xb.shape[1],
        "k": config.k,
        "num_threads": config.num_threads,
    }
    # Include individual parameter values as CSV columns.
    result.update(parameters)
    print(
        f"Recall: {recall:.4f} | "
        f"QPS: {timing['qps']:.2f} | "
        f"Memory: {result['total_memory_mb']:.3f} MB"
    )
    return result