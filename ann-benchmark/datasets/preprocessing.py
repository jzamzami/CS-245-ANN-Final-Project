import numpy as np

def as_float32_matrix(
    vectors: np.ndarray,
    name: str = "vectors",
    dimension: int | None = None,
) -> np.ndarray:
    array = np.asarray(vectors)
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be a 2-D array; got shape {array.shape}."
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty.")
    if dimension is not None and array.shape[1] != dimension:
        raise ValueError(
            f"{name} has dimension {array.shape[1]}, expected {dimension}."
        )
    array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return array

def validate_dataset(
    xb: np.ndarray,
    xq: np.ndarray,
    dimension: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    xb = as_float32_matrix(xb, "xb", dimension)
    xq = as_float32_matrix(xq, "xq", xb.shape[1])
    return xb, xq

def select_training_vectors(
    xb: np.ndarray,
    training_size: int,
    seed: int,
) -> np.ndarray:
    """
    Select a reproducible training sample without replacement.
    If training_size is at least the database size,
    the full database is returned.
    """
    xb = as_float32_matrix(xb, "xb")
    if training_size <= 0:
        raise ValueError("training_size must be positive.")
    if training_size >= xb.shape[0]:
        return xb
    rng = np.random.default_rng(seed)
    indices = rng.choice(
        xb.shape[0],
        size=training_size,
        replace=False,
    )
    return np.ascontiguousarray(
        xb[indices],
        dtype=np.float32,
    )