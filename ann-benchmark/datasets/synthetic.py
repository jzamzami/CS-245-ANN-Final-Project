import math
import numpy as np

def uniform_data(
    n: int,
    nq: int,
    d: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate database and query vectors uniformly from [0, 1)^d.
    This follows Appendix A of the CS245 project guide.
    """
    if min(n, nq, d) <= 0:
        raise ValueError("n, nq, and d must all be positive.")
    rng = np.random.default_rng(seed)
    xb = rng.random((n, d), dtype=np.float32)
    xq = rng.random((nq, d), dtype=np.float32)
    return np.ascontiguousarray(xb), np.ascontiguousarray(xq)

def clustered_data(
    n: int,
    nq: int,
    d: int,
    n_clusters: int,
    intrinsic_dim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate clustered vectors with low intrinsic dimension.
    Gaussian-mixture centers are generated in intrinsic_dim dimensions,
    projected into d dimensions, and combined with small Gaussian noise.
    """
    if min(n, nq, d, n_clusters, intrinsic_dim) <= 0:
        raise ValueError(
            "n, nq, d, n_clusters, and intrinsic_dim must all be positive."
        )
    if intrinsic_dim > d:
        raise ValueError("intrinsic_dim cannot exceed d.")
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, intrinsic_dim))
    projection = (
        rng.normal(size=(intrinsic_dim, d)) / math.sqrt(intrinsic_dim)
    )
    def sample(m: int) -> np.ndarray:
        latent = (
            centers[rng.integers(n_clusters, size=m)]
            + rng.normal(size=(m, intrinsic_dim))
        )
        vectors = (
            latent @ projection
            + 0.1 * rng.normal(size=(m, d))
        )
        return vectors.astype(np.float32)
    xb = sample(n)
    xq = sample(nq)
    return np.ascontiguousarray(xb), np.ascontiguousarray(xq)


def load_synthetic(
    dataset: str,
    n: int,
    nq: int,
    d: int = 128,
    seed: int = 42,
    n_clusters: int = 100,
    intrinsic_dim: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = dataset.lower()
    if dataset == "uniform":
        return uniform_data(n=n, nq=nq, d=d, seed=seed)
    if dataset == "clustered":
        return clustered_data(
            n=n,
            nq=nq,
            d=d,
            n_clusters=n_clusters,
            intrinsic_dim=intrinsic_dim,
            seed=seed,
        )
    raise ValueError(
        f"Unknown synthetic dataset '{dataset}'. "
        "Expected 'uniform' or 'clustered'."
    )