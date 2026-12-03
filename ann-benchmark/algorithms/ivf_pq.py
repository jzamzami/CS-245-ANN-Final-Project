import faiss
import numpy as np
from algorithms.base import ANNIndex
from datasets.preprocessing import as_float32_matrix

class IVFPQIndex(ANNIndex):
    
    """
    IVF with Product Quantization using FAISS IndexIVFPQ.
    Vectors are first assigned to IVF clusters and then
    compressed using Product Quantization.
    Search uses approximate distances calculated from
    the compressed representations.
    """

    def __init__(
        self,
        dimension: int,
        nlist: int = 100,
        M: int = 16,
        nbits: int = 8,
        nprobe: int = 1,
        seed: int = 42,
    ):
        super().__init__(dimension)
        if nlist <= 0:
            raise ValueError("nlist must be positive.")
        if M <= 0 or dimension % M != 0:
            raise ValueError(
                "M must be positive and divide the dimension."
            )
        if nbits < 1 or nbits > 8:
            raise ValueError(
                "nbits must be between 1 and 8."
            )
        if nprobe <= 0 or nprobe > nlist:
            raise ValueError(
                "nprobe must be between 1 and nlist."
            )
        self.nlist = nlist
        self.M = M
        self.nbits = nbits
        self.nprobe = nprobe
        self.seed = seed
        self.quantizer = faiss.IndexFlatL2(dimension)
        self.index = faiss.IndexIVFPQ(
            self.quantizer,
            dimension,
            nlist,
            M,
            nbits,
            faiss.METRIC_L2,
        )
        # Make clustering reproducible.
        self.index.cp.seed = seed
        self.index.pq.cp.seed = seed
        self.index.nprobe = nprobe
        self.is_trained = False
    def train(self, training_vectors: np.ndarray) -> None:
        """Train IVF centroids and PQ codebooks."""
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
                "FAISS failed to train the IVF-PQ index."
            )

    def add(self, xb: np.ndarray) -> None:
        """Add and compress database vectors."""
        if not self.is_trained:
            raise RuntimeError(
                "Train the IVF-PQ index before adding vectors."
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
        Search the selected IVF clusters using PQ distances.
        Returns:
            distances: approximate squared L2 distances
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
        return self.index.search(xq, k)

    def set_search_parameter(self, value) -> None:
        """Change nprobe without rebuilding the index."""
        if not isinstance(value, (int, np.integer)):
            raise TypeError("nprobe must be an integer.")
        if value <= 0 or value > self.nlist:
            raise ValueError(
                f"nprobe must be between 1 and {self.nlist}."
            )
        self.nprobe = int(value)
        self.index.nprobe = self.nprobe

    def memory_usage(self) -> int:
        """Return serialized IVF-PQ index size in bytes."""
        return int(
            faiss.serialize_index(self.index).nbytes
        )