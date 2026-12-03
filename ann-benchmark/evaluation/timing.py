import time
import numpy as np
import faiss
from datasets.preprocessing import as_float32_matrix

def measure_search(
    index,
    xq: np.ndarray,
    k: int,
    repeats: int = 5,
    warmup: int = 1,
    num_threads: int = 1,
    query_batch_size: int | None = None,
) -> dict:
    """
    Measure batched search throughput over the full query set.
    Returns median elapsed time and median QPS across repetitions.
    """
    if repeats <= 0 or warmup < 0 or num_threads <= 0:
        raise ValueError(
            "Invalid repeats, warmup, or thread count."
        )
    xq = as_float32_matrix(xq, "xq")
    if query_batch_size is None:
        query_batch_size = xq.shape[0]
    if query_batch_size <= 0:
        raise ValueError(
            "query_batch_size must be positive."
        )
    def run_once():
        final_distances = None
        final_ids = None
        for start in range(
            0,
            xq.shape[0],
            query_batch_size,
        ):
            end = min(
                start + query_batch_size,
                xq.shape[0],
            )
            final_distances, final_ids = index.search(
                xq[start:end],
                k,
            )
        return final_distances, final_ids
    previous_threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(num_threads)
    try:
        for _ in range(warmup):
            run_once()
        elapsed = []
        for _ in range(repeats):
            start_time = time.perf_counter()
            run_once()
            elapsed.append(
                time.perf_counter() - start_time
            )
    finally:
        faiss.omp_set_num_threads(previous_threads)
    median_seconds = float(
        np.median(elapsed)
    )
    total_queries = xq.shape[0]
    return {
        "elapsed_seconds": median_seconds,
        "qps": total_queries / median_seconds,
        "repeat_seconds": [
            float(value)
            for value in elapsed
        ],
        "repeats": repeats,
        "warmup": warmup,
        "query_count": total_queries,
        "query_batch_size": query_batch_size,
        "num_threads": num_threads,
    }