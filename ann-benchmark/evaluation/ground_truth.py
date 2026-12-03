from pathlib import Path
import numpy as np
import faiss
from datasets.preprocessing import validate_dataset

def compute_ground_truth(
    xb: np.ndarray,
    xq: np.ndarray,
    k: int = 10,
    num_threads: int = 1,
    query_batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact top-k L2 neighbors using FAISS IndexFlatL2.
    Returns:
        distances: squared L2 distances
        ids: exact nearest-neighbor IDs
    """
    xb, xq = validate_dataset(xb, xq)
    if k <= 0 or k > xb.shape[0]:
        raise ValueError(
            "k must be between 1 and the database size."
        )
    if query_batch_size <= 0:
        raise ValueError(
            "query_batch_size must be positive."
        )
    if num_threads <= 0:
        raise ValueError(
            "num_threads must be positive."
        )
    previous_threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(num_threads)
    try:
        index = faiss.IndexFlatL2(xb.shape[1])
        index.add(xb)
        all_distances = np.empty(
            (xq.shape[0], k),
            dtype=np.float32,
        )
        all_ids = np.empty(
            (xq.shape[0], k),
            dtype=np.int64,
        )
        for start in range(
            0,
            xq.shape[0],
            query_batch_size,
        ):
            end = min(
                start + query_batch_size,
                xq.shape[0],
            )
            distances, ids = index.search(
                xq[start:end],
                k,
            )
            all_distances[start:end] = distances
            all_ids[start:end] = ids
    finally:
        faiss.omp_set_num_threads(previous_threads)
    return all_distances, all_ids


def save_ground_truth(
    path: str | Path,
    distances: np.ndarray,
    ids: np.ndarray,
) -> None:
    """Save exact distances and IDs in a compressed NumPy archive."""
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    np.savez_compressed(
        path,
        distances=np.asarray(
            distances,
            dtype=np.float32,
        ),
        ids=np.asarray(
            ids,
            dtype=np.int64,
        ),
    )

def load_ground_truth(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a previously computed ground-truth archive."""
    with np.load(path) as data:
        distances = data["distances"]
        ids = data["ids"]
    if distances.shape != ids.shape:
        raise ValueError(
            "Ground-truth distances and IDs have different shapes."
        )
    return distances, ids

def load_or_compute_ground_truth(
    path: str | Path,
    xb: np.ndarray,
    xq: np.ndarray,
    k: int = 10,
    num_threads: int = 1,
    query_batch_size: int = 256,
    force_recompute: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reuse cached ground truth when available.
    Otherwise, compute exact neighbors and save them.
    """
    path = Path(path)
    if path.is_file() and not force_recompute:
        distances, ids = load_ground_truth(path)
        expected_shape = (
            xq.shape[0],
            k,
        )
        if ids.shape == expected_shape:
            return distances, ids
    distances, ids = compute_ground_truth(
        xb=xb,
        xq=xq,
        k=k,
        num_threads=num_threads,
        query_batch_size=query_batch_size,
    )
    save_ground_truth(
        path,
        distances,
        ids,
    )
    return distances, ids