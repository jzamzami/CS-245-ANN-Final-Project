import gzip
from pathlib import Path
import numpy as np

def _read_vector_file(
    path: str | Path,
    dtype: np.dtype,
) -> np.ndarray:
    """
    Read a TEXMEX fvecs/ivecs file.
    Each vector is stored as:
        int32 dimension
        dimension values of the requested dtype
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Could not find vector file: {path}"
        )
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as file:
        raw = file.read()
    values = np.frombuffer(raw, dtype=np.int32)
    if values.size == 0:
        raise ValueError(f"Vector file is empty: {path}")
    dimension = int(values[0])
    if dimension <= 0:
        raise ValueError(
            f"Invalid vector dimension {dimension} in {path}."
        )
    row_width = dimension + 1
    if values.size % row_width != 0:
        raise ValueError(
            f"File size is inconsistent with dimension "
            f"{dimension}: {path}"
        )
    rows = values.reshape(-1, row_width)
    if not np.all(rows[:, 0] == dimension):
        raise ValueError(
            f"Inconsistent vector dimensions in {path}."
        )
    vectors = rows[:, 1:].copy().view(dtype)
    return np.ascontiguousarray(
        vectors.reshape(-1, dimension)
    )

def read_fvecs(path: str | Path) -> np.ndarray:
    """Read float32 vectors from a TEXMEX .fvecs file."""
    return _read_vector_file(
        path,
        np.dtype(np.float32),
    )

def read_ivecs(path: str | Path) -> np.ndarray:
    """Read int32 vectors from a TEXMEX .ivecs file."""
    return _read_vector_file(
        path,
        np.dtype(np.int32),
    )

def _find_file(data_dir: Path, stem: str) -> Path:
    candidates = [
        data_dir / stem,
        data_dir / f"{stem}.gz",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {stem} or {stem}.gz in {data_dir}."
    )

def load_sift1m(
    data_dir: str | Path,
    n: int = 1_000_000,
    nq: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the SIFT1M database and query vectors.
    Expected files:
        sift_base.fvecs
        sift_query.fvecs
    Files may optionally remain gzip-compressed.
    """
    data_dir = Path(data_dir)
    if n <= 0 or nq <= 0:
        raise ValueError("n and nq must be positive.")
    xb_path = _find_file(
        data_dir,
        "sift_base.fvecs",
    )
    xq_path = _find_file(
        data_dir,
        "sift_query.fvecs",
    )
    xb = read_fvecs(xb_path)
    xq = read_fvecs(xq_path)
    if xb.shape[1] != 128 or xq.shape[1] != 128:
        raise ValueError(
            "SIFT1M vectors should have 128 dimensions; "
            f"got xb={xb.shape[1]}, xq={xq.shape[1]}."
        )
    if n > xb.shape[0]:
        raise ValueError(
            f"Requested n={n}, but the SIFT database "
            f"contains {xb.shape[0]} vectors."
        )
    if nq > xq.shape[0]:
        raise ValueError(
            f"Requested nq={nq}, but the SIFT query file "
            f"contains {xq.shape[0]} queries."
        )
    xb = np.ascontiguousarray(
        xb[:n],
        dtype=np.float32,
    )
    xq = np.ascontiguousarray(
        xq[:nq],
        dtype=np.float32,
    )
    return xb, xq

def load_sift_ground_truth(
    data_dir: str | Path,
    nq: int = 10_000,
    k: int = 100,
) -> np.ndarray:
    """
    Load the official SIFT ground-truth file for validation.
    This must not replace our own exact ground-truth computation.
    """
    path = _find_file(
        Path(data_dir),
        "sift_groundtruth.ivecs",
    )
    ground_truth = read_ivecs(path)
    if nq > ground_truth.shape[0] or k > ground_truth.shape[1]:
        raise ValueError(
            f"Requested ground truth shape ({nq}, {k}), "
            f"but file contains {ground_truth.shape}."
        )
    return np.ascontiguousarray(
        ground_truth[:nq, :k],
        dtype=np.int64,
    )