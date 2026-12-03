import faiss
import numpy as np
from algorithms.base import ANNIndex
from datasets.preprocessing import as_float32_matrix

class IVFIndex(ANNIndex):
    """
    Inverted File Index using FAISS IndexIVFFlat.
    Vectors are assigned to clusters using k-means.
    Queries search only a selected number of clusters.
    The original vectors are stored without compression,
    and distances are calculated using squared L2 distance.
    """
    def __init__(
        self,
        dimension: int,
        nlist: int = 100,
        nprobe: int = 1,
    ):
        super().__init__(dimension)
        if nlist <= 0:
            raise ValueError(
                "nlist must be positive."
            )
        if nprobe <= 0 or nprobe > nlist:
            raise ValueError(
                "nprobe must be between 1 and nlist."
            )
        self.nlist = nlist
        self.nprobe = nprobe
        # Exact L2 index used as the IVF quantizer.
        self.quantizer = faiss.IndexFlatL2(dimension)
        # IVF index storing the original, uncompressed vectors.
        self.index = faiss.IndexIVFFlat(
            self.quantizer,
            dimension,
            nlist,
            faiss.METRIC_L2,
        )
        self.index.nprobe = nprobe
        self.is_trained = False

    def train(self, training_vectors: np.ndarray) -> None:
        """
        Train the IVF index using k-means clustering.
        The training vectors determine the cluster centroids.
        """
        training_vectors = as_float32_matrix(
            training_vectors,
            "training_vectors",
            self.dimension,
        )
        if training_vectors.shape[0] < self.nlist:
            raise ValueError(
                "Training set must contain at least nlist vectors."
            )
        self.index.train(training_vectors)
        self.is_trained = self.index.is_trained
        if not self.is_trained:
            raise RuntimeError(
                "FAISS failed to train the IVF index."
            )

    def add(self, xb: np.ndarray) -> None:
        """Add database vectors to their corresponding IVF clusters."""
        if not self.is_trained:
            raise RuntimeError(
                "Train the IVF index before adding vectors."
            )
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
        Search the nprobe closest IVF clusters.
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
        Change nprobe without rebuilding the IVF index.
        nprobe determines how many clusters are searched.
        """
        if not isinstance(value, (int, np.integer)):
            raise TypeError(
                "nprobe must be an integer."
            )
        if value <= 0 or value > self.nlist:
            raise ValueError(
                f"nprobe must be between 1 and {self.nlist}."
            )
        self.nprobe = int(value)
        self.index.nprobe = self.nprobe

    def memory_usage(self) -> int:
        """Return the serialized IVF index size in bytes."""
        return int(
            faiss.serialize_index(self.index).nbytes
        )