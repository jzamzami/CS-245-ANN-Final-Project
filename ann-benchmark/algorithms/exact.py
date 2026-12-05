
import faiss
import numpy as np

from algorithms.base import ANNIndex
from datasets.preprocessing import as_float32_matrix


class ExactIndex(ANNIndex):
    """Exact brute-force L2 search using FAISS IndexFlatL2."""

    def __init__(self, dimension: int):
        super().__init__(dimension)
        self.index = faiss.IndexFlatL2(dimension)
        self.is_trained = True

    def train(self, training_vectors: np.ndarray) -> None:
        """IndexFlatL2 does not require training."""
        self.is_trained = True

    def add(self, xb: np.ndarray) -> None:
        xb = as_float32_matrix(
            xb,
            "xb",
            self.dimension,
        )
        self.index.add(xb)
        self.is_added = True

    def search(
        self,
        xq: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:

        if not self.is_added:
            raise RuntimeError(
                "Add database vectors before searching."
            )

        if k <= 0:
            raise ValueError("k must be positive.")

        xq = as_float32_matrix(
            xq,
            "xq",
            self.dimension,
        )

        if k > self.index.ntotal:
            raise ValueError(
                f"k={k} exceeds the number of indexed "
                f"vectors ({self.index.ntotal})."
            )

        return self.index.search(xq, k)

    def memory_usage(self) -> int:
        """Calculate exact index storage without serializing it."""
        return int(
            self.index.ntotal
            * self.dimension
            * np.dtype(np.float32).itemsize
        )
