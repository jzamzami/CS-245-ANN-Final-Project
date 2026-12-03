import numpy as np

def recall_at_k(
    approximate_ids: np.ndarray,
    ground_truth_ids: np.ndarray,
) -> float:
    """
    Calculate mean Recall@k.
    For each query, recall is the fraction of exact top-k IDs
    present in the approximate result.
    The final score is averaged across all queries.
    """
    approximate_ids = np.asarray(approximate_ids)
    ground_truth_ids = np.asarray(ground_truth_ids)
    if (
        approximate_ids.ndim != 2
        or ground_truth_ids.ndim != 2
    ):
        raise ValueError(
            "Neighbor ID arrays must both be 2-D."
        )
    if approximate_ids.shape[0] != ground_truth_ids.shape[0]:
        raise ValueError(
            "Both arrays must contain the same number of queries."
        )
    if (
        approximate_ids.shape[1] == 0
        or ground_truth_ids.shape[1] == 0
    ):
        raise ValueError(
            "Neighbor ID arrays cannot have zero columns."
        )
    if approximate_ids.shape[1] != ground_truth_ids.shape[1]:
        raise ValueError(
            "Both arrays must use the same k."
        )
    k = ground_truth_ids.shape[1]
    recalls = []
    for approx, truth in zip(
        approximate_ids,
        ground_truth_ids,
    ):
        truth_set = set(
            int(idx)
            for idx in truth
            if idx >= 0
        )
        approx_set = set(
            int(idx)
            for idx in approx
            if idx >= 0
        )
        if not truth_set:
            raise ValueError(
                "Ground-truth row contains no valid neighbor IDs."
            )
        recalls.append(
            len(approx_set & truth_set) / k
        )
    return float(np.mean(recalls))

def recall_at_k_per_query(
    approximate_ids: np.ndarray,
    ground_truth_ids: np.ndarray,
) -> np.ndarray:
    """Return Recall@k separately for each query."""
    approximate_ids = np.asarray(approximate_ids)
    ground_truth_ids = np.asarray(ground_truth_ids)
    if approximate_ids.shape != ground_truth_ids.shape:
        raise ValueError(
            "Neighbor ID arrays must have identical shapes."
        )
    if approximate_ids.ndim != 2:
        raise ValueError(
            "Neighbor ID arrays must be 2-D."
        )
    k = ground_truth_ids.shape[1]
    output = np.empty(
        ground_truth_ids.shape[0],
        dtype=np.float64,
    )
    for i, (approx, truth) in enumerate(
        zip(approximate_ids, ground_truth_ids)
    ):
        truth_set = set(
            int(idx)
            for idx in truth
            if idx >= 0
        )
        approx_set = set(
            int(idx)
            for idx in approx
            if idx >= 0
        )
        output[i] = len(approx_set & truth_set) / k
    return output