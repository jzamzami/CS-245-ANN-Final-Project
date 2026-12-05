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
    """Create an ANN index using its build-time configuration."""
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
            nprobe=parameters.get("nprobe", 1),
        )

    if name == "ivf_pq":
        return IVFPQIndex(
            dimension,
            nlist=parameters["nlist"],
            M=parameters["M"],
            nbits=parameters["nbits"],
            nprobe=parameters.get("nprobe", 1),
            seed=seed,
        )

    if name == "ivf_pq_rerank":
        return IVFPQRerankIndex(
            dimension,
            nlist=parameters["nlist"],
            M=parameters["M"],
            nbits=parameters["nbits"],
            nprobe=parameters.get("nprobe", 1),
            rerank_candidates=parameters.get(
                "rerank_candidates", 100
            ),
            seed=seed,
        )

    if name == "hnsw":
        return HNSWIndex(
            dimension,
            M=parameters["M"],
            efConstruction=parameters["efConstruction"],
            efSearch=parameters.get("efSearch", 32),
        )

    raise ValueError(f"Unknown algorithm: {name}")


def build_index(name, index, xb, training_vectors):
    """Train and populate an index exactly once."""
    training_start = time.perf_counter()
    index.train(training_vectors)
    training_time = time.perf_counter() - training_start

    construction_start = time.perf_counter()
    index.add(xb)
    construction_time = time.perf_counter() - construction_start

    print(
        f"Index built: {name} | "
        f"Training: {training_time:.4f}s | "
        f"Adding: {construction_time:.4f}s",
        flush=True,
    )

    return training_time, construction_time


def configure_search(index, name, parameters):
    """Update search-time parameters without rebuilding the index."""
    if name in ("ivf", "ivf_pq", "ivf_pq_rerank"):
        index.set_search_parameter(parameters["nprobe"])

    elif name == "hnsw":
        index.set_search_parameter(parameters["efSearch"])

    if name == "ivf_pq_rerank":
        index.set_rerank_candidates(
            parameters["rerank_candidates"]
        )


def evaluate_index(
    name,
    index,
    parameters,
    xb,
    xq,
    ground_truth_ids,
    config,
    training_time,
    construction_time,
):
    """Evaluate an already-built index."""

    configure_search(index, name, parameters)

    if name == "exact":
        # One exact search provides BOTH recall and timing.
        # Avoid repeating the expensive 1M-vector search.
        print(
            "Running one exact search for recall and QPS...",
            flush=True,
        )

        start_time = time.perf_counter()

        _, approximate_ids = index.search(
            xq,
            config.k,
        )

        elapsed = time.perf_counter() - start_time

        recall = recall_at_k(
            approximate_ids,
            ground_truth_ids,
        )

        timing = {
            "elapsed_seconds": elapsed,
            "qps": xq.shape[0] / elapsed,
            "repeat_seconds": [elapsed],
            "repeats": 1,
            "warmup": 0,
            "query_count": xq.shape[0],
            "query_batch_size": xq.shape[0],
            "num_threads": config.num_threads,
        }

    else:
        # Standard evaluation for approximate algorithms.
        _, approximate_ids = index.search(
            xq,
            config.k,
        )

        recall = recall_at_k(
            approximate_ids,
            ground_truth_ids,
        )

        timing = measure_search(
            index,
            xq,
            config.k,
            repeats=config.repeats,
            warmup=config.warmup,
            num_threads=config.num_threads,
            query_batch_size=config.query_batch_size,
        )

    index_memory = index.memory_usage()

    additional_memory = 0

    if name == "ivf_pq_rerank":
        additional_memory = index.rerank_storage_bytes()

    total_memory = index_memory + additional_memory

    result = {
        "algorithm": name,
        "parameters": str(parameters),
        "recall_at_k": recall,
        "qps": timing["qps"],
        "search_time_seconds": timing["elapsed_seconds"],
        "average_query_time_ms": (
            timing["elapsed_seconds"] / xq.shape[0] * 1000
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

    result.update(parameters)

    print(
        f"Recall: {recall:.4f} | "
        f"QPS: {timing['qps']:.2f} | "
        f"Memory: {result['total_memory_mb']:.3f} MB",
        flush=True,
    )

    return result


def run_experiment(
    name,
    parameters,
    xb,
    xq,
    training_vectors,
    ground_truth_ids,
    config,
):
    """Run one standalone experiment."""
    print(f"\nRunning {name}: {parameters}", flush=True)

    index = create_index(
        name,
        xb.shape[1],
        parameters,
        config.seed,
    )

    training_time, construction_time = build_index(
        name,
        index,
        xb,
        training_vectors,
    )

    return evaluate_index(
        name=name,
        index=index,
        parameters=parameters,
        xb=xb,
        xq=xq,
        ground_truth_ids=ground_truth_ids,
        config=config,
        training_time=training_time,
        construction_time=construction_time,
    )