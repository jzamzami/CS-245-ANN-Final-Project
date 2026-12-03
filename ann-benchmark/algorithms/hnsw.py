import faiss
import numpy as np
from algorithms.base import ANNIndex
from datasets.preprocessing import as_float32_matrix

class HNSWIndex(ANNIndex):
    """
    Hierarchical Navigable Small World index using FAISS.
    HNSW constructs a multi-layer graph connecting nearby vectors.
    Search navigates this graph to find approximate nearest neighbors.
    Original vectors are stored without compression.
    Distances are squared L2 distances.
    """
    def __init__(
        self,
        dimension: int,
        M: int = 16,
        efConstruction: int = 100,
        efSearch: int = 32,
    ):
        super().__init__(dimension)
        if M <= 0:
            raise ValueError("M must be positive.")
        if efConstruction <= 0:
            raise ValueError(
                "efConstruction must be positive."
            )
        if efSearch <= 0:
            raise ValueError(
                "efSearch must be positive."
            )
        self.M = M
        self.efConstruction = efConstruction
        self.efSearch = efSearch
        # Create the HNSW index using squared L2 distance.
        self.index = faiss.IndexHNSWFlat(
            dimension,
            M,
            faiss.METRIC_L2,
        )
        # Set graph construction and search parameters.
        self.index.hnsw.efConstruction = efConstruction
        self.index.hnsw.efSearch = efSearch
        # HNSW does not require a separate training stage.
        self.is_trained = True

    def train(self, training_vectors: np.ndarray) -> None:
        """HNSW does not require a separate training stage."""
        self.is_trained = True

    def add(self, xb: np.ndarray) -> None:
        """Add database vectors and construct the HNSW graph."""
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
        """
        Search the HNSW graph for the k nearest neighbors.
        Returns:
            distances: squared L2 distances
            ids: nearest-neighbor IDs
        """
        if not self.is_added:
            raise RuntimeError(
                "Add database vectors before searching."
            )
        if k <= 0 or k > self.index.ntotal:
            raise ValueError(
                "k must be between 1 and the number of indexed vectors."
            )
        xq = as_float32_matrix(
            xq,
            "xq",
            self.dimension,
        )
        return self.index.search(
            xq,
            k,
        )

    def set_search_parameter(self, value) -> None:
        """
        Change efSearch without rebuilding the graph.
        Higher efSearch generally improves recall
        at the cost of search speed.
        """
        if not isinstance(value, (int, np.integer)):
            raise TypeError(
                "efSearch must be an integer."
            )
        if value <= 0:
            raise ValueError(
                "efSearch must be positive."
            )
        self.efSearch = int(value)
        self.index.hnsw.efSearch = self.efSearch

    def memory_usage(self) -> int:
        """Return the serialized HNSW index size in bytes."""
        return int(
            faiss.serialize_index(self.index).nbytes
        )